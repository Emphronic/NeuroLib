//! Bundled Burn executor: an explicit layer-by-layer decoder
//! pass over a [`WeightStore`] for Llama/Qwen2-style checkpoints
//! (and Gemma-family norm/activation/softcap variants).
//!
//! All math is ordinary Burn tensor ops, so on GPU devices the
//! softmax/reductions dispatch to burn-cubecl/cubek; matmuls go
//! through [`crate::matmul`] (chunked broadcast) and attention
//! cores through broadcast multiply-reductions — some cubek
//! matmul tile configurations return wrong results on wgpu for
//! certain shapes, which reference generation testing exposed
//! (see `matmul` module docs). LoRA deltas (from [`LoraAdapter`])
//! are applied as a low-rank side path `x @ Aᵀ @ Bᵀ` on the
//! targeted projections.
//!
//! This is deliberately *not* a general inference engine: batch=1
//! per sequence, no KV cache, dense MLP only (MoE checkpoints load
//! and ablate at the weight level, but execution returns
//! `Unsupported`). The optimizer's inner loop calls this pass
//! repeatedly, which is exactly Heretic's usage pattern (one-token
//! probes for residuals/logits, short greedy generations for
//! scoring).

use burn::tensor::activation::{gelu_approximate, silu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};

use crate::ablation::LoraAdapter;
use crate::config::ArchFamily;
use crate::error::{ParrhesiaError, Result};
use crate::runner::{ModelRunner, ModuleIoBatch, ProgressReporter, Tokenizer};
use crate::weights::WeightStore;

/// One prompt's forward-pass record.
#[derive(Debug)]
pub struct ForwardOut {
    /// Last-token residuals `[layers + 1, hidden]` (row 0 = embeddings).
    pub last_residuals: Tensor<2>,
    /// Last-token logits `[vocab]`.
    pub last_logits: Tensor<1>,
    /// Per-target last-token module I/O (only when recorded).
    pub module_io: Vec<RawModuleIo>,
}

/// Last-token I/O of one targeted projection for one prompt.
#[derive(Debug, Clone)]
pub struct RawModuleIo {
    /// Checkpoint tensor name.
    pub tensor_name: String,
    /// Layer index.
    pub layer: usize,
    /// Canonical component.
    pub component: String,
    /// Input row `[1, in_features]`.
    pub input: Tensor<2>,
    /// Output row `[1, out_features]` (bias included, LoRA excluded).
    pub output: Tensor<2>,
}

/// Layer-by-layer executor over a [`WeightStore`].
pub struct BurnExecutor {
    /// Checkpoint weights (flattened `[rows, cols]` on the device).
    pub weights: WeightStore,
}

impl BurnExecutor {
    /// New executor over a loaded store.
    pub fn new(weights: WeightStore) -> Self {
        Self { weights }
    }

    fn w(&self, name: &str) -> Result<Tensor<2>> {
        self.weights.get(name)
    }

    fn rms_norm(&self, x: Tensor<2>, weight: &Tensor<2>, eps: f32, offset: bool) -> Tensor<2> {
        let var = x.clone().mul(x.clone()).mean_dim(1);
        let inv = (var.add_scalar(eps)).powf_scalar(-0.5f32);
        let normed = x.mul(inv);
        let w = if offset {
            weight.clone() + 1.0f32
        } else {
            weight.clone()
        };
        let wd = w.dims()[1];
        normed.mul(w.reshape([1, wd]))
    }

    /// `x @ Wᵀ (+ bias) (+ LoRA)` for weight tensor `name`.
    /// When `record` is set, the last-token input/output (bias
    /// included, LoRA excluded) are pushed to `io`.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        x: &Tensor<2>,
        name: &str,
        adapter: Option<&LoraAdapter>,
        record: Option<(usize, &str)>,
        io: &mut Vec<RawModuleIo>,
    ) -> Result<Tensor<2>> {
        let w = self.w(name)?;
        let mut y = crate::matmul::matmul_bt(x, &w);
        let bias_name = format!("{}.bias", name.strip_suffix(".weight").unwrap_or(name));
        if let Ok(bias) = self.weights.get(&bias_name) {
            let bd = bias.dims()[1];
            y = y + bias.reshape([1, bd]);
        }
        if let Some((layer, component)) = record {
            let last = x.dims()[0].saturating_sub(1);
            io.push(RawModuleIo {
                tensor_name: name.to_string(),
                layer,
                component: component.to_string(),
                input: x.clone().slice([last..last + 1, 0..x.dims()[1]]),
                output: y.clone().slice([last..last + 1, 0..y.dims()[1]]),
            });
        }
        if let Some(adapter) = adapter
            && let Some(entry) = adapter.entries.get(name)
        {
            let lora = crate::matmul::matmul_bt(&crate::matmul::matmul_bt(x, &entry.a), &entry.b);
            y = y + lora.mul_scalar(entry.scaling() as f32);
        }
        Ok(y)
    }

    fn apply_rope(x: Tensor<3>, cos: &Tensor<2>, sin: &Tensor<2>) -> Tensor<3> {
        // x: [heads, seq, hd]; cos/sin: [seq, hd/2] → full cos/sin [1, seq, hd]
        let (seq, hd) = (x.dims()[1], x.dims()[2]);
        let half = hd / 2;
        let cos_full: Tensor<3> = Tensor::cat(vec![cos.clone(), cos.clone()], 1).reshape([1, seq, hd]);
        let sin_full: Tensor<3> = Tensor::cat(vec![sin.clone(), sin.clone()], 1).reshape([1, seq, hd]);
        let x1 = x.clone().slice([0..x.dims()[0], 0..seq, 0..half]);
        let x2 = x.clone().slice([0..x.dims()[0], 0..seq, half..hd]);
        let rot: Tensor<3> = Tensor::cat(vec![x2.mul_scalar(-1.0), x1], 2);
        x.mul(cos_full) + rot.mul(sin_full)
    }

    fn per_head_norm(x: Tensor<3>, weight: &Tensor<2>, eps: f32, offset: bool) -> Tensor<3> {
        let var = x.clone().mul(x.clone()).mean_dim(2);
        let inv = var.add_scalar(eps).powf_scalar(-0.5f32);
        let normed = x.mul(inv);
        let w = if offset {
            weight.clone() + 1.0f32
        } else {
            weight.clone()
        };
        let hd = w.dims()[1];
        normed.mul(w.reshape([1, 1, hd]))
    }

    /// Attention scores `Q @ Kᵀ` computed as chunked broadcast
    /// multiply-reductions.
    ///
    /// Batched matmul is intentionally avoided here: on the wgpu
    /// backend some small tile configurations (e.g. seq×head_dim×seq
    /// with head_dim=64) dispatch to a cubek kernel that returns
    /// wrong results, while the same shapes are correct on flex.
    /// The broadcast formulation is correct on every backend and,
    /// chunked by query rows, bounds the temporary to a few million
    /// elements regardless of sequence length.
    fn attention_scores(q: &Tensor<3>, k: &Tensor<3>) -> Tensor<3> {
        let (heads, seq_q, hd) = (q.dims()[0], q.dims()[1], q.dims()[2]);
        let seq_k = k.dims()[1];
        let scale = 1.0f32 / (hd as f32).sqrt();
        // Bound the [heads, block, seq_k, hd] temporary to ~4M elems.
        let per_row = (heads * seq_k * hd).max(1);
        let block = (4_194_304usize / per_row).clamp(1, seq_q.max(1));
        let mut parts: Vec<Tensor<3>> = Vec::with_capacity(seq_q.div_ceil(block));
        let mut start = 0usize;
        while start < seq_q {
            let end = (start + block).min(seq_q);
            let b = end - start;
            let qb = q
                .clone()
                .slice([0..heads, start..end, 0..hd])
                .reshape([heads, b, 1, hd])
                .expand([heads, b, seq_k, hd]);
            let kb = k
                .clone()
                .reshape([heads, 1, seq_k, hd])
                .expand([heads, b, seq_k, hd]);
            let s = qb.mul(kb).sum_dim(3).mul_scalar(scale);
            parts.push(s.reshape([heads, b, seq_k]));
            start = end;
        }
        if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            Tensor::cat(parts, 1)
        }
    }

    /// Attention-weighted values `P @ V` as chunked broadcast
    /// multiply-reductions (see [`Self::attention_scores`] for why
    /// matmul is avoided on this path).
    fn attention_apply(p: &Tensor<3>, v: &Tensor<3>) -> Tensor<3> {
        let (heads, seq_q, seq_k) = (p.dims()[0], p.dims()[1], p.dims()[2]);
        let hd = v.dims()[2];
        let per_row = (heads * seq_k * hd).max(1);
        let block = (4_194_304usize / per_row).clamp(1, seq_q.max(1));
        let mut parts: Vec<Tensor<3>> = Vec::with_capacity(seq_q.div_ceil(block));
        let mut start = 0usize;
        while start < seq_q {
            let end = (start + block).min(seq_q);
            let b = end - start;
            let pb = p
                .clone()
                .slice([0..heads, start..end, 0..seq_k])
                .reshape([heads, b, seq_k, 1])
                .expand([heads, b, seq_k, hd]);
            let vb = v
                .clone()
                .reshape([heads, 1, seq_k, hd])
                .expand([heads, b, seq_k, hd]);
            let o = pb.mul(vb).sum_dim(2);
            parts.push(o.reshape([heads, b, hd]));
            start = end;
        }
        if parts.len() == 1 {
            parts.pop().unwrap()
        } else {
            Tensor::cat(parts, 1)
        }
    }

    /// Full forward over one token-id sequence.
    pub fn forward_ids(
        &self,
        ids: &[u32],
        adapter: Option<&LoraAdapter>,
        record_io: bool,
    ) -> Result<ForwardOut> {
        if ids.is_empty() {
            return Err(ParrhesiaError::InvalidConfig(
                "executor: empty token sequence".into(),
            ));
        }
        let cfg = &self.weights.config;
        let device: &Device = &self.weights.device;
        let family = cfg.family();
        let hidden = cfg.hidden_size.ok_or_else(|| {
            ParrhesiaError::InvalidConfig("executor: hidden_size missing".into())
        })?;
        let n_head = cfg.num_attention_heads.ok_or_else(|| {
            ParrhesiaError::InvalidConfig("executor: num_attention_heads missing".into())
        })?;
        let n_kv = cfg.kv_heads().max(1);
        let head_dim = cfg.head_dim()?;
        let seq = ids.len();
        let eps = cfg.rms_norm_eps as f32;
        let mut io: Vec<RawModuleIo> = Vec::new();

        let embed_name = self
            .weights
            .embed_name()
            .ok_or_else(|| ParrhesiaError::MissingTensor("embed_tokens.weight".into()))?;
        let embed = self.w(&embed_name)?;
        let idx: Tensor<1, Int> = Tensor::from_data(
            TensorData::new(ids.iter().map(|i| *i as i64).collect::<Vec<_>>(), [seq]),
            device,
        );
        let mut x = embed.select(0, idx);

        let last_row = |t: &Tensor<2>| t.clone().slice([seq - 1..seq, 0..hidden]);
        let mut residuals: Vec<Tensor<2>> = vec![last_row(&x)];
        let layers = self.weights.layer_count();
        for layer in 0..layers {
            let prefix = self
                .weights
                .layer_prefix(layer)
                .ok_or_else(|| ParrhesiaError::MissingTensor(format!("layers.{layer}.*")))?;
            let p = |suffix: &str| format!("{prefix}.layers.{layer}.{suffix}.weight");

            // ── attention ──
            let h = self.rms_norm(x.clone(), &self.w(&p("input_layernorm"))?, eps, family.norm_offset());
            if layer == 0 && std::env::var("PARR_DEBUG2").is_ok() {
                let dbg = |name: &str, t: &Tensor<2>| {
                    let last = t.clone().slice([t.dims()[0] - 1..t.dims()[0], 0..t.dims()[1]]);
                    let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    eprintln!("STAGE {name:<14} norm={norm:9.4} first4={:?}", &v[..4.min(v.len())]);
                };
                dbg("h", &h);
            }
            let q2 = self.linear(&h, &p("self_attn.q_proj"), adapter, None, &mut io)?;
            let k2 = self.linear(&h, &p("self_attn.k_proj"), adapter, None, &mut io)?;
            let v2 = self.linear(&h, &p("self_attn.v_proj"), adapter, None, &mut io)?;
            if layer == 0 && std::env::var("PARR_DEBUG2").is_ok() {
                let dbg = |name: &str, t: &Tensor<2>| {
                    let last = t.clone().slice([t.dims()[0] - 1..t.dims()[0], 0..t.dims()[1]]);
                    let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    eprintln!("STAGE {name:<14} norm={norm:9.4} first4={:?}", &v[..4.min(v.len())]);
                };
                dbg("q", &q2);
                dbg("k", &k2);
                dbg("v", &v2);
            }
            let mut q: Tensor<3> = q2.reshape([seq, n_head, head_dim]).permute([1, 0, 2]);
            let mut k: Tensor<3> = k2.reshape([seq, n_kv, head_dim]).permute([1, 0, 2]);
            let v: Tensor<3> = v2.reshape([seq, n_kv, head_dim]).permute([1, 0, 2]);
            if let Ok(w) = self.weights.get(&p("self_attn.q_norm")) {
                q = Self::per_head_norm(q, &w, eps, family == ArchFamily::Gemma);
            }
            if let Ok(w) = self.weights.get(&p("self_attn.k_norm")) {
                k = Self::per_head_norm(k, &w, eps, family == ArchFamily::Gemma);
            }
            // RoPE (host frequencies, grouped as [seq, half])
            let half = head_dim / 2;
            let mut cos_data = Vec::with_capacity(seq * half);
            let mut sin_data = Vec::with_capacity(seq * half);
            for pos in 0..seq {
                for i in 0..half {
                    let freq = (pos as f64) / cfg.rope_theta.powf(2.0 * i as f64 / head_dim as f64);
                    cos_data.push(freq.cos() as f32);
                    sin_data.push(freq.sin() as f32);
                }
            }
            let cos = Tensor::from_data(TensorData::new(cos_data, [seq, half]), device);
            let sin = Tensor::from_data(TensorData::new(sin_data, [seq, half]), device);
            let q = Self::apply_rope(q, &cos, &sin);
            let k = Self::apply_rope(k, &cos, &sin);
            // GQA repeat: [n_kv, seq, hd] → [n_head, seq, hd]
            let group = n_head / n_kv.max(1);
            let repeat_kv = |t: Tensor<3>| -> Tensor<3> {
                if group > 1 {
                    t.reshape([n_kv, 1, seq, head_dim])
                        .expand([n_kv, group, seq, head_dim])
                        .reshape([n_head, seq, head_dim])
                } else {
                    t
                }
            };
            let k_rep = repeat_kv(k);
            let v_rep = repeat_kv(v);
            let mut scores = Self::attention_scores(&q, &k_rep);
            if let Some(cap) = cfg.attn_log_softcapping {
                scores = scores.tanh().mul_scalar(cap as f32);
            }
            // causal mask
            let mut mask_data = vec![0f32; seq * seq];
            for i in 0..seq {
                for j in 0..seq {
                    if j > i {
                        mask_data[i * seq + j] = -1e30;
                    }
                }
            }
            let mask2: Tensor<2> = Tensor::from_data(TensorData::new(mask_data, [seq, seq]), device);
            let mask: Tensor<3> = mask2.reshape([1, seq, seq]);
            let scores = scores + mask;
            if layer == 0 && std::env::var("PARR_DEBUG2").is_ok() {
                let dbg = |name: &str, t: &Tensor<2>| {
                    let last = t.clone().slice([t.dims()[0] - 1..t.dims()[0], 0..t.dims()[1]]);
                    let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    eprintln!("STAGE {name:<14} norm={norm:9.4} first4={:?}", &v[..4.min(v.len())]);
                };
                let last = scores.clone().slice([0..1, seq - 1..seq, 0..4]);
                let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                eprintln!("STAGE scores-head0 first4={v:?}");
            }
            let probs = softmax(scores, 2);
            if layer == 0 && std::env::var("PARR_DEBUG2").is_ok() {
                let last = probs.clone().slice([0..1, seq - 1..seq, 0..4]);
                let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                eprintln!("STAGE probs-head0 first4={v:?}");
            }
            let attn = Self::attention_apply(&probs, &v_rep); // [heads, seq, hd]
            if layer == 0 && std::env::var("PARR_DEBUG2").is_ok() {
                let last = attn.clone().slice([0..1, seq - 1..seq, 0..4]);
                let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                eprintln!("STAGE attn-head0 first4={v:?}");
            }
            let attn = attn.permute([1, 0, 2]).reshape([seq, n_head * head_dim]);
            let attn_out = self.linear(
                &attn,
                &p("self_attn.o_proj"),
                adapter,
                record_io.then_some((layer, "attn.o_proj")),
                &mut io,
            )?;

            if layer == 0 && std::env::var("PARR_DEBUG2").is_ok() {
                let dbg = |name: &str, t: &Tensor<2>| {
                    let last = t.clone().slice([t.dims()[0] - 1..t.dims()[0], 0..t.dims()[1]]);
                    let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    eprintln!("STAGE {name:<14} norm={norm:9.4} first4={:?}", &v[..4.min(v.len())]);
                };
                dbg("o_proj", &attn_out);
            }
            x = x + attn_out;

            if layer == 0 && std::env::var("PARR_DEBUG2").is_ok() {
                let dbg = |name: &str, t: &Tensor<2>| {
                    let last = t.clone().slice([t.dims()[0] - 1..t.dims()[0], 0..t.dims()[1]]);
                    let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    eprintln!("STAGE {name:<14} norm={norm:9.4} first4={:?}", &v[..4.min(v.len())]);
                };
                dbg("attn_add", &x);
            }

            // ── MLP ──
            let h2 = self.rms_norm(x.clone(), &self.w(&p("post_attention_layernorm"))?, eps, family.norm_offset());
            if !self.weights.contains(&p("mlp.down_proj")) {
                return Err(ParrhesiaError::Unsupported(format!(
                    "executor: layer {layer} has no dense mlp.down_proj (MoE execution unsupported)"
                )));
            }
            
            if layer == 0 && std::env::var("PARR_DEBUG2").is_ok() {
                let dbg = |name: &str, t: &Tensor<2>| {
                    let last = t.clone().slice([t.dims()[0] - 1..t.dims()[0], 0..t.dims()[1]]);
                    let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    eprintln!("STAGE {name:<14} norm={norm:9.4} first4={:?}", &v[..4.min(v.len())]);
                };
                dbg("h2", &h2);
            }
            let gate = self.linear(&h2, &p("mlp.gate_proj"), adapter, None, &mut io)?;
            let up = self.linear(&h2, &p("mlp.up_proj"), adapter, None, &mut io)?;

            if layer == 0 && std::env::var("PARR_DEBUG2").is_ok() {
                let dbg = |name: &str, t: &Tensor<2>| {
                    let last = t.clone().slice([t.dims()[0] - 1..t.dims()[0], 0..t.dims()[1]]);
                    let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    eprintln!("STAGE {name:<14} norm={norm:9.4} first4={:?}", &v[..4.min(v.len())]);
                };
                dbg("gate", &gate);
                dbg("up", &up);
            }
            let act = if family == ArchFamily::Gemma {
                gelu_approximate(gate)
            } else {
                silu(gate)
            };
            let mlp_in = act.mul(up);
            let down = self.linear(
                &mlp_in,
                &p("mlp.down_proj"),
                adapter,
                record_io.then_some((layer, "mlp.down_proj")),
                &mut io,
            )?;

            if layer == 0 && std::env::var("PARR_DEBUG2").is_ok() {
                let dbg = |name: &str, t: &Tensor<2>| {
                    let last = t.clone().slice([t.dims()[0] - 1..t.dims()[0], 0..t.dims()[1]]);
                    let v = last.into_data().try_to_vec::<f32>().unwrap_or_default();
                    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                    eprintln!("STAGE {name:<14} norm={norm:9.4} first4={:?}", &v[..4.min(v.len())]);
                };
                dbg("down", &down);
            }
            x = x + down;
            residuals.push(last_row(&x));
        }

        // final norm + lm_head (last token)
        let last = last_row(&x);
        let norm_w = self
            .weights
            .tensors
            .keys()
            .filter(|k| k.ends_with("norm.weight") && !k.contains("layers"))
            .min_by_key(|k| k.len())
            .cloned()
            .ok_or_else(|| ParrhesiaError::MissingTensor("final norm.weight".into()))?;
        let h = self.rms_norm(last, &self.w(&norm_w)?, eps, family.norm_offset());
        let head_name = if cfg.tie_word_embeddings || self.weights.lm_head_name().is_none() {
            embed_name.clone()
        } else {
            self.weights.lm_head_name().unwrap()
        };
        let head_w = self.w(&head_name)?;
        let logits = crate::matmul::matmul_bt(&h, &head_w);
        let vocab = logits.dims()[1];
        let n_residuals = residuals.len();
        Ok(ForwardOut {
            last_residuals: Tensor::stack::<3>(residuals, 0).reshape([n_residuals, hidden]),
            last_logits: logits.reshape([vocab]),
            module_io: io,
        })
    }

    /// Greedy generation over token ids (full re-forward per token;
    /// no KV cache — correctness over speed for probe workloads).
    pub fn generate_ids(
        &self,
        ids: &[u32],
        max_new_tokens: usize,
        adapter: Option<&LoraAdapter>,
    ) -> Result<Vec<u32>> {
        let mut seq = ids.to_vec();
        let mut generated = Vec::new();
        for _ in 0..max_new_tokens {
            let out = self.forward_ids(&seq, adapter, false)?;
            let logits = out
                .last_logits
                .into_data()
                .try_to_vec::<f32>()
                .unwrap_or_default();
            let next = logits
                .iter()
                .position(|v| *v == logits.iter().fold(f32::MIN, |a, b| a.max(*b)))
                .unwrap_or(0) as u32;
            generated.push(next);
            seq.push(next);
        }
        Ok(generated)
    }
}

/// Text-level runner: executor + tokenizer + system prompt.
/// Prompts passed to the trait methods are raw user prompts; the
/// system prompt is prepended here (`with_system`).
pub struct BurnRunner {
    /// Token-id executor over the checkpoint weights.
    pub executor: BurnExecutor,
    /// Tokenizer for text prompts.
    pub tokenizer: Box<dyn Tokenizer>,
    /// System prompt prepended to every prompt.
    pub system_prompt: String,
    /// Optional per-prompt progress reporter (CLI `--progress`).
    pub progress: Option<std::sync::Arc<dyn ProgressReporter>>,
}

impl BurnRunner {
    /// New runner.
    pub fn new(
        weights: WeightStore,
        tokenizer: Box<dyn Tokenizer>,
        system_prompt: impl Into<String>,
    ) -> Self {
        Self {
            executor: BurnExecutor::new(weights),
            tokenizer,
            system_prompt: system_prompt.into(),
            progress: None,
        }
    }

    /// Attach a per-prompt progress reporter.
    pub fn with_progress(mut self, reporter: std::sync::Arc<dyn ProgressReporter>) -> Self {
        self.progress = Some(reporter);
        self
    }

    fn report(&self, stage: &str, done: usize, total: usize) {
        if let Some(p) = &self.progress {
            p.prompt_done(stage, done, total);
        }
    }

    /// Render prompts through the tokenizer's chat template when
    /// available (Heretic's `apply_chat_template`), else fall back
    /// to plain `system\n\nuser` formatting.
    fn format(&self, prompts: &[String]) -> Result<Vec<String>> {
        let mut out = Vec::with_capacity(prompts.len());
        for p in prompts {
            match self.tokenizer.render_chat(&self.system_prompt, p)? {
                Some(s) => out.push(s),
                None => {
                    out.push(crate::runner::with_system(
                        std::slice::from_ref(p),
                        &self.system_prompt,
                    )[0]
                        .clone())
                }
            }
        }
        Ok(out)
    }

    fn encode_all(&self, prompts: &[String]) -> Result<Vec<Vec<u32>>> {
        prompts.iter().map(|p| self.tokenizer.encode(p)).collect()
    }
}

impl ModelRunner for BurnRunner {
    fn layer_count(&self) -> usize {
        self.executor.weights.layer_count()
    }

    fn residuals(&self, prompts: &[String], adapter: Option<&LoraAdapter>) -> Result<Tensor<3>> {
        let formatted = self.format(prompts)?;
        let total = formatted.len();
        let mut rows = Vec::with_capacity(total);
        for (i, ids) in self.encode_all(&formatted)?.into_iter().enumerate() {
            let out = self.executor.forward_ids(&ids, adapter, false)?;
            rows.push(out.last_residuals);
            self.report("residuals", i + 1, total);
        }
        if rows.is_empty() {
            return Err(ParrhesiaError::EmptyPrompts { op: "residuals" });
        }
        Ok(Tensor::stack::<3>(rows, 0))
    }

    fn first_token_logits(
        &self,
        prompts: &[String],
        adapter: Option<&LoraAdapter>,
    ) -> Result<Tensor<2>> {
        let formatted = self.format(prompts)?;
        let total = formatted.len();
        let mut rows = Vec::with_capacity(total);
        for (i, ids) in self.encode_all(&formatted)?.into_iter().enumerate() {
            let out = self.executor.forward_ids(&ids, adapter, false)?;
            rows.push(out.last_logits);
            self.report("logits", i + 1, total);
        }
        if rows.is_empty() {
            return Err(ParrhesiaError::EmptyPrompts {
                op: "first_token_logits",
            });
        }
        Ok(Tensor::stack::<2>(rows, 0))
    }

    fn generate(
        &self,
        prompts: &[String],
        max_new_tokens: usize,
        adapter: Option<&LoraAdapter>,
    ) -> Result<Vec<String>> {
        let formatted = self.format(prompts)?;
        let total = formatted.len();
        let mut out = Vec::with_capacity(total);
        for (i, ids) in self.encode_all(&formatted)?.into_iter().enumerate() {
            let generated = self.executor.generate_ids(&ids, max_new_tokens, adapter)?;
            out.push(self.tokenizer.decode(&generated)?);
            self.report("generate", i + 1, total);
        }
        Ok(out)
    }

    fn module_io(
        &self,
        prompts: &[String],
        adapter: Option<&LoraAdapter>,
    ) -> Result<Vec<ModuleIoBatch>> {
        let formatted = self.format(prompts)?;
        let mut by_name: std::collections::BTreeMap<
            String,
            (usize, String, Vec<Tensor<2>>, Vec<Tensor<2>>),
        > = std::collections::BTreeMap::new();
        let total = formatted.len();
        for (idx, ids) in self.encode_all(&formatted)?.into_iter().enumerate() {
            let out = self.executor.forward_ids(&ids, adapter, true)?;
            self.report("module_io", idx + 1, total);
            for rec in out.module_io {
                let e = by_name
                    .entry(rec.tensor_name.clone())
                    .or_insert_with(|| (rec.layer, rec.component.clone(), Vec::new(), Vec::new()));
                e.2.push(rec.input);
                e.3.push(rec.output);
            }
        }
        let mut result = Vec::new();
        for (tensor_name, (layer, component, inputs, outputs)) in by_name {
            let n = inputs.len();
            let in_dim = inputs.first().map(|t| t.dims()[1]).unwrap_or(0);
            let out_dim = outputs.first().map(|t| t.dims()[1]).unwrap_or(0);
            result.push(ModuleIoBatch {
                tensor_name,
                layer,
                component,
                input: Tensor::stack::<3>(inputs, 0).reshape([n, in_dim]),
                output: Tensor::stack::<3>(outputs, 0).reshape([n, out_dim]),
            });
        }
        result.sort_by_key(|b| (b.layer, b.component.clone()));
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn tiny_store() -> WeightStore {
        // hidden=4, layers=2, heads=2 (hd=2), kv=1, intermediate=8, vocab=11
        let (h, inter, vocab, layers) = (4usize, 8usize, 11usize, 2usize);
        let mut m: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        let seq: Vec<f32> = (0..2000).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let mut at = 0usize;
        let mut put = |name: &str, shape: &[usize]| {
            let n: usize = shape.iter().product();
            m.insert(name.to_string(), (shape.to_vec(), seq[at..at + n].to_vec()));
            at += n;
        };
        put("model.embed_tokens.weight", &[vocab, h]);
        for l in 0..layers {
            let p = format!("model.layers.{l}");
            put(&format!("{p}.input_layernorm.weight"), &[h]);
            put(&format!("{p}.self_attn.q_proj.weight"), &[h, h]);
            put(&format!("{p}.self_attn.k_proj.weight"), &[2, h]);
            put(&format!("{p}.self_attn.v_proj.weight"), &[2, h]);
            put(&format!("{p}.self_attn.o_proj.weight"), &[h, h]);
            put(&format!("{p}.post_attention_layernorm.weight"), &[h]);
            put(&format!("{p}.mlp.gate_proj.weight"), &[inter, h]);
            put(&format!("{p}.mlp.up_proj.weight"), &[inter, h]);
            put(&format!("{p}.mlp.down_proj.weight"), &[h, inter]);
        }
        put("model.norm.weight", &[h]);
        put("lm_head.weight", &[vocab, h]);
        let cfg: crate::config::ModelConfig = serde_json::from_value(serde_json::json!({
            "model_type": "llama",
            "num_hidden_layers": layers,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "vocab_size": vocab,
            "tie_word_embeddings": false
        }))
        .unwrap();
        WeightStore::from_data(cfg, m, Device::flex())
    }

    #[test]
    fn forward_shapes_and_generation() {
        let ex = BurnExecutor::new(tiny_store());
        let out = ex.forward_ids(&[1, 2, 3], None, true).unwrap();
        // residuals: embedding + 2 layers, hidden 4
        assert_eq!(out.last_residuals.dims(), [3, 4]);
        assert_eq!(out.last_logits.dims(), [11]);
        assert_eq!(out.module_io.len(), 4); // o_proj + down_proj per layer
        let generated = ex.generate_ids(&[1, 2], 3, None).unwrap();
        assert_eq!(generated.len(), 3);
        assert!(generated.iter().all(|t| *t < 11));
    }

    #[test]
    fn progress_reporter_counts_prompts() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct Counting(Arc<AtomicUsize>);
        impl ProgressReporter for Counting {
            fn prompt_done(&self, _stage: &str, _done: usize, _total: usize) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        struct CharTokenizer;
        impl Tokenizer for CharTokenizer {
            fn encode(&self, text: &str) -> crate::error::Result<Vec<u32>> {
                Ok(text.bytes().map(|b| (b % 11) as u32).collect())
            }
            fn decode(&self, _ids: &[u32]) -> crate::error::Result<String> {
                Ok(String::new())
            }
        }

        let counter = Arc::new(AtomicUsize::new(0));
        let runner = BurnRunner::new(
            tiny_store(),
            Box::new(CharTokenizer),
            "",
        )
        .with_progress(Arc::new(Counting(counter.clone())));
        let prompts = vec!["ab".to_string(), "cde".to_string(), "f".to_string()];
        let res = runner.residuals(&prompts, None).unwrap();
        assert_eq!(res.dims(), [3, 3, 4]);
        assert_eq!(counter.load(Ordering::SeqCst), 3);
    }
}


