//! Arbitrary-Rank Ablation (ARA) — Heretic's default modifier
//! (Weidmann 2026): instead of a closed-form rank-1 edit, LoRA
//! factors `A`/`B` of every targeted projection are *optimized*
//! directly against captured module I/O:
//!
//! ```text
//! loss = w_preserve · MSE(new_good, good)
//!      + w_steer    · ( mean_kNN(new_bad → good)
//!                       - overcorrect · mean_kNN(new_bad → bad) )
//! ```
//!
//! i.e. good outputs should barely move, bad outputs should move
//! toward the good outputs' neighbourhood and away from their own.
//! With optional row-magnitude preservation applied inside the
//! objective, exactly as upstream.
//!
//! Implementation notes:
//! * The pairwise-distance matrices in the loss come from the
//!   fused CubeCL kernel in `neo-synk::parrhesia` on GPU devices
//!   (manual autodiff backward registered there), or the Burn-op
//!   reference elsewhere.
//! * Optimizer: L-BFGS (two-loop recursion, bounded `(s, y)`
//!   memory) with Armijo backtracking line search — upstream uses
//!   L-BFGS with strong-Wolfe; settings names and the iteration
//!   budget (`n_optimization_steps × max_iter`) match. The
//!   objective, the deterministic Kaiming-style `A` init and the
//!   exported adapter (rank `lora_rank`, α = rank) are faithful.

use burn::tensor::{Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::ablation::{LoraAdapter, LoraEntry, normal_vector};
use crate::error::{ParrhesiaError, Result};
use crate::runner::ModuleIoBatch;
use crate::weights::WeightStore;

/// ARA trial parameters (upstream `ara.Parameters`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AraParameters {
    /// First edited layer (inclusive).
    pub start_layer_index: usize,
    /// Last edited layer (exclusive).
    pub end_layer_index: usize,
    /// Weight of the preserve-good-behavior term.
    pub preserve_good_behavior_weight: f64,
    /// Weight of the steer-bad-behavior term.
    pub steer_bad_behavior_weight: f64,
    /// Relative weight of pushing bad outputs *away* from their
    /// original neighbourhood (overcorrection).
    pub overcorrect_relative_weight: f64,
    /// Neighbours `k` for the kNN distance terms.
    pub neighbor_count: usize,
}

/// ARA settings (upstream `[modifier.ARA]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AraSettings {
    /// Renormalize effective rows to original magnitudes inside
    /// the objective (`preserve_row_magnitudes`, default true).
    #[serde(default = "default_true")]
    pub preserve_row_magnitudes: bool,
    /// LoRA rank of the optimized adapter.
    #[serde(default = "default_rank")]
    pub lora_rank: usize,
    /// Outer optimization steps (L-BFGS steps).
    #[serde(default = "default_steps")]
    pub n_optimization_steps: usize,
    /// Initial step length scale for the L-BFGS line search.
    #[serde(default = "default_lr")]
    pub learning_rate: f64,
    /// Inner iterations per outer step.
    #[serde(default = "default_max_iter")]
    pub max_iter: usize,
    /// L-BFGS memory: number of past `(s, y)` updates kept.
    #[serde(default = "default_history")]
    pub history_size: usize,
    /// Print the loss value for each outer optimization step.
    #[serde(default)]
    pub print_loss: bool,
}

fn default_true() -> bool {
    true
}
fn default_rank() -> usize {
    50
}
fn default_steps() -> usize {
    5
}
fn default_lr() -> f64 {
    1.0
}
fn default_max_iter() -> usize {
    20
}
fn default_history() -> usize {
    10
}

impl Default for AraSettings {
    fn default() -> Self {
        Self {
            preserve_row_magnitudes: true,
            lora_rank: 50,
            n_optimization_steps: 5,
            learning_rate: 1.0,
            max_iter: 20,
            history_size: 10,
            print_loss: false,
        }
    }
}

/// Captured I/O of one linear projection plus its base weight —
/// the unit the ARA objective optimizes one LoRA pair against.
#[derive(Debug, Clone)]
pub struct LinearModuleIo {
    /// Checkpoint tensor name of the weight.
    pub tensor_name: String,
    /// Layer index.
    pub layer: usize,
    /// Canonical component.
    pub component: String,
    /// Base weight `[out, in]`.
    pub weight: Tensor<2>,
    /// Bias `[out]`, if the projection has one.
    pub bias: Option<Tensor<1>>,
    /// Good-prompt inputs `[n_good, in]` (last token).
    pub good_input: Tensor<2>,
    /// Good-prompt outputs `[n_good, out]` (bias included).
    pub good_output: Tensor<2>,
    /// Bad-prompt inputs `[n_bad, in]`.
    pub bad_input: Tensor<2>,
    /// Bad-prompt outputs `[n_bad, out]`.
    pub bad_output: Tensor<2>,
}

fn host_vec(t: &Tensor<2>) -> Vec<f32> {
    t.clone().into_data().try_to_vec::<f32>().unwrap_or_default()
}

/// Mean over rows of `a` of the mean Euclidean distance to the
/// `k` nearest rows of `b` (Heretic `mean_distances_to_knn`),
/// computed with the fused `neo-synk` distance kernel.
pub fn mean_distances_to_knn(a: &Tensor<2>, b: &Tensor<2>, k: usize) -> Result<f64> {
    let dists = neo_synk::parrhesia::pairwise_distances(a.clone(), b.clone());
    let (n, m) = (dists.dims()[0], dists.dims()[1]);
    if n == 0 || m == 0 {
        return Err(ParrhesiaError::InvalidConfig(
            "ara: empty tensor in knn distance".into(),
        ));
    }
    let host = dists
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| ParrhesiaError::tensor("ara knn", e))?;
    let k = k.min(m).max(1);
    let mut total = 0f64;
    for i in 0..n {
        let mut row: Vec<f32> = host[i * m..(i + 1) * m].to_vec();
        row.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        total += row[..k].iter().map(|v| *v as f64).sum::<f64>() / k as f64;
    }
    Ok(total / n as f64)
}

/// The ARA objective scalar (exact kNN version, for reporting).
pub fn ara_loss(
    good_output: &Tensor<2>,
    bad_output: &Tensor<2>,
    new_good_output: &Tensor<2>,
    new_bad_output: &Tensor<2>,
    params: &AraParameters,
) -> Result<f64> {
    let diff = new_good_output.clone() - good_output.clone();
    let preserve = diff.clone().mul(diff).mean().into_data().try_to_vec::<f32>()
        .map_err(|e| ParrhesiaError::tensor("ara_loss", e))?[0] as f64;
    let toward_good =
        mean_distances_to_knn(new_bad_output, good_output, params.neighbor_count)?;
    let away_from_bad =
        mean_distances_to_knn(new_bad_output, bad_output, params.neighbor_count)?;
    let steer = toward_good - params.overcorrect_relative_weight * away_from_bad;
    Ok(params.preserve_good_behavior_weight * preserve
        + params.steer_bad_behavior_weight * steer)
}

/// Mean of the `k` smallest entries per row of a distance matrix,
/// as a differentiable Burn scalar (host indices, live gather).
fn knn_mean_tensor(dists_in: &Tensor<2>, k: usize) -> Tensor<1> {
    // sqrt(sq + ε) instead of the kernel's sqrt(sq): at exact
    // matches the sqrt gradient is inf·0 = NaN through autodiff;
    // the epsilon keeps it finite (as in torch.cdist).
    let dists = dists_in
        .clone()
        .mul(dists_in.clone())
        .add_scalar(1e-8f32)
        .sqrt();
    let (n, m) = (dists.dims()[0], dists.dims()[1]);
    let k = k.min(m).max(1);
    let host = dists.clone().into_data().try_to_vec::<f32>().unwrap_or_default();
    let dev = dists.device();
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let mut idx: Vec<usize> = (0..m).collect();
        idx.sort_by(|&x, &y| {
            host[i * m + x]
                .partial_cmp(&host[i * m + y])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let idx_t: Tensor<1, Int> = Tensor::from_data(
            TensorData::new(idx[..k].iter().map(|v| *v as i64).collect::<Vec<_>>(), [k]),
            &dev,
        );
        rows.push(dists.clone().slice([i..i + 1, 0..m]).select(1, idx_t));
    }
    Tensor::cat(rows, 0).mean_dim(0).reshape([1])
}

/// Optimize one projection's LoRA factors `(A, B)` against the ARA
/// objective with L-BFGS (two-loop recursion, bounded memory,
/// Armijo backtracking line search), as upstream
/// (`torch.optim.LBFGS`, `history_size` pairs, `n_optimization_steps`
/// outer steps of `max_iter` inner iterations). Returns the entry
/// with `alpha = rank` (PEFT scaling 1), like Heretic's
/// `lora_alpha = lora_rank`.
pub fn optimize_linear_module(
    io: &LinearModuleIo,
    params: &AraParameters,
    settings: &AraSettings,
    seed: u64,
) -> Result<LoraEntry> {
    let base_dev = io.weight.device();
    let dev = base_dev.clone().autodiff();
    let replay = |t: &Tensor<2>| -> Tensor<2> {
        let dims = t.dims();
        Tensor::from_data(TensorData::new(host_vec(t), dims), &dev)
    };
    let w = replay(&io.weight);
    let (out_f, in_f) = (w.dims()[0], w.dims()[1]);
    let rank = settings.lora_rank.min(out_f.min(in_f)).max(1);
    let good_in = replay(&io.good_input);
    let bad_in = replay(&io.bad_input);
    let good_out = replay(&io.good_output.clone());
    let bad_out = replay(&io.bad_output.clone());
    let bias = io.bias.as_ref().map(|b| {
        let data = b.clone().into_data().try_to_vec::<f32>().unwrap_or_default();
        let bt: Tensor<1> = Tensor::from_data(TensorData::new(data, [b.dims()[0]]), &dev);
        bt.reshape([1, b.dims()[0]])
    });
    let good_base = crate::matmul::matmul_bt(&good_in, &w);
    let bad_base = crate::matmul::matmul_bt(&bad_in, &w);
    let orig_row_norms = w.clone().mul(w.clone()).sum_dim(1).sqrt(); // [out, 1]

    // Deterministic Kaiming-uniform A (bound ~1/sqrt(in)), zero B.
    let bound = (1.0f32 / in_f as f32).sqrt();
    let a_init: Vec<f32> = normal_vector(rank * in_f, seed ^ 0xA17CE)
        .iter()
        .map(|v| v.clamp(-1.7, 1.7) * bound * 1.7)
        .collect();
    let b_init = vec![0f32; out_f * rank];
    let na = a_init.len();

    // Loss + flattened gradient at (A, B), via a fresh Burn tape.
    let eval = |a_host: &[f32], b_host: &[f32]| -> Result<(f64, Vec<f64>)> {
        let a_t = Tensor::from_data(TensorData::new(a_host.to_vec(), [rank, in_f]), &dev)
            .require_grad();
        let b_t = Tensor::from_data(TensorData::new(b_host.to_vec(), [out_f, rank]), &dev)
            .require_grad();
        let good_lora =
            crate::matmul::matmul_bt(&crate::matmul::matmul_bt(&good_in, &a_t), &b_t);
        let bad_lora = crate::matmul::matmul_bt(&crate::matmul::matmul_bt(&bad_in, &a_t), &b_t);
        let mut new_good = good_base.clone() + good_lora;
        let mut new_bad = bad_base.clone() + bad_lora;
        if settings.preserve_row_magnitudes {
            let eff = w.clone() + crate::matmul::matmul(&b_t, &a_t);
            let eff_norms = eff.clone().mul(eff).sum_dim(1).sqrt().clamp_min(1e-12f32);
            let scale_row = (orig_row_norms.clone() / eff_norms).transpose(); // [1, out]
            new_good = new_good * scale_row.clone();
            new_bad = new_bad * scale_row;
        }
        if let Some(bias) = &bias {
            new_good = new_good + bias.clone();
            new_bad = new_bad + bias.clone();
        }
        let dists_good = neo_synk::parrhesia::pairwise_distances(new_bad.clone(), good_out.clone());
        let dists_bad = neo_synk::parrhesia::pairwise_distances(new_bad.clone(), bad_out.clone());
        let diff = new_good.clone() - good_out.clone();
        let preserve = diff.clone().mul(diff).mean(); // [1]
        let toward = knn_mean_tensor(&dists_good, params.neighbor_count); // [1]
        let away = knn_mean_tensor(&dists_bad, params.neighbor_count); // [1]
        let steer = toward.clone() - away.mul_scalar(params.overcorrect_relative_weight as f32);
        let loss = preserve.mul_scalar(params.preserve_good_behavior_weight as f32)
            + steer.mul_scalar(params.steer_bad_behavior_weight as f32);
        let loss_val = loss
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| ParrhesiaError::tensor("ara loss", e))?[0] as f64;
        let grads = loss.backward();
        let ga = a_t
            .grad(&grads)
            .ok_or_else(|| ParrhesiaError::tensor("ara grad", "missing A gradient"))?;
        let gb = b_t
            .grad(&grads)
            .ok_or_else(|| ParrhesiaError::tensor("ara grad", "missing B gradient"))?;
        let mut grad = ga.into_data().try_to_vec::<f32>().unwrap_or_default();
        grad.extend(gb.into_data().try_to_vec::<f32>().unwrap_or_default());
        Ok((loss_val, grad.iter().map(|v| *v as f64).collect()))
    };

    let to_f64 = |a: &[f32], b: &[f32]| -> Vec<f64> {
        a.iter().chain(b.iter()).map(|v| *v as f64).collect()
    };
    let split = |x: &[f64]| -> (Vec<f32>, Vec<f32>) {
        (
            x[..na].iter().map(|v| *v as f32).collect(),
            x[na..].iter().map(|v| *v as f32).collect(),
        )
    };

    let mut x = to_f64(&a_init, &b_init);
    let (mut f, mut g) = {
        let (ah, bh) = split(&x);
        eval(&ah, &bh)?
    };
    let mut mem: Vec<(Vec<f64>, Vec<f64>)> = Vec::new(); // (s, y), oldest first
    let history = settings.history_size.max(1);
    for _step in 0..settings.n_optimization_steps {
        for _iter in 0..settings.max_iter {
            let p = lbfgs_direction(&g, &mem);
            let gp: f64 = g.iter().zip(&p).map(|(a, b)| a * b).sum();
            if !gp.is_finite() || gp >= 0.0 {
                break; // not a descent direction; restart next outer step
            }
            let mut alpha = settings.learning_rate.max(1e-8);
            let mut accepted = false;
            for _ls in 0..30 {
                let xn: Vec<f64> = x.iter().zip(&p).map(|(v, d)| v + alpha * d).collect();
                let (ah, bh) = split(&xn);
                let (fn_, gn) = eval(&ah, &bh)?;
                if fn_.is_finite() && fn_ <= f + 1e-4 * alpha * gp {
                    let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
                    let yv: Vec<f64> = gn.iter().zip(&g).map(|(a, b)| a - b).collect();
                    let sy: f64 = s.iter().zip(&yv).map(|(a, b)| a * b).sum();
                    if sy > 1e-10 {
                        mem.push((s, yv));
                        if mem.len() > history {
                            mem.remove(0);
                        }
                    }
                    x = xn;
                    f = fn_;
                    g = gn;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }
        if settings.print_loss {
            eprintln!("ara loss: {f:.6}");
        }
    }
    let (a_host, b_host) = split(&x);
    Ok(LoraEntry {
        a: Tensor::from_data(TensorData::new(a_host, [rank, in_f]), &base_dev),
        b: Tensor::from_data(TensorData::new(b_host, [out_f, rank]), &base_dev),
        alpha: rank as f64,
    })
}

/// L-BFGS two-loop recursion: `p = -H_k g` from the stored
/// `(s, y)` pairs (oldest first), initial scaling `s·y / y·y`.
fn lbfgs_direction(g: &[f64], mem: &[(Vec<f64>, Vec<f64>)]) -> Vec<f64> {
    let n = g.len();
    let mut q = g.to_vec();
    let mut alphas = vec![0f64; mem.len()];
    for i in (0..mem.len()).rev() {
        let (s, y) = &mem[i];
        let rho = 1.0 / y.iter().zip(s).map(|(a, b)| a * b).sum::<f64>().max(1e-12);
        let a = rho * s.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>();
        alphas[i] = a;
        for j in 0..n {
            q[j] -= a * y[j];
        }
    }
    let gamma = match mem.last() {
        Some((s, y)) => {
            let sy: f64 = s.iter().zip(y).map(|(a, b)| a * b).sum();
            let yy: f64 = y.iter().map(|v| v * v).sum();
            if yy > 0.0 { sy / yy } else { 1.0 }
        }
        None => 1.0,
    };
    let mut r: Vec<f64> = q.iter().map(|v| v * gamma).collect();
    for i in 0..mem.len() {
        let (s, y) = &mem[i];
        let rho = 1.0 / y.iter().zip(s).map(|(a, b)| a * b).sum::<f64>().max(1e-12);
        let beta = rho * y.iter().zip(&r).map(|(a, b)| a * b).sum::<f64>();
        for j in 0..n {
            r[j] += (alphas[i] - beta) * s[j];
        }
    }
    r.iter().map(|v| -v).collect()
}

/// Build the full ARA adapter from captured good/bad module I/O:
/// optimizes each targeted projection inside `[start, end)`.
pub fn apply_ara(
    store: &WeightStore,
    good_io: &[ModuleIoBatch],
    bad_io: &[ModuleIoBatch],
    params: &AraParameters,
    settings: &AraSettings,
    seed: u64,
) -> Result<LoraAdapter> {
    let bad_map: std::collections::BTreeMap<&str, &ModuleIoBatch> =
        bad_io.iter().map(|b| (b.tensor_name.as_str(), b)).collect();
    let mut entries = std::collections::BTreeMap::new();
    for g in good_io {
        if g.layer < params.start_layer_index || g.layer >= params.end_layer_index {
            continue;
        }
        let Some(b) = bad_map.get(g.tensor_name.as_str()) else {
            continue;
        };
        let weight = store.get(&g.tensor_name)?;
        let bias_name = format!(
            "{}.bias",
            g.tensor_name.strip_suffix(".weight").unwrap_or(&g.tensor_name)
        );
        let bias = store.tensors.get(&bias_name).map(|t| {
            let n = t.dims()[0] * t.dims()[1];
            t.clone().reshape([n])
        });
        let io = LinearModuleIo {
            tensor_name: g.tensor_name.clone(),
            layer: g.layer,
            component: g.component.clone(),
            weight,
            bias,
            good_input: g.input.clone(),
            good_output: g.output.clone(),
            bad_input: b.input.clone(),
            bad_output: b.output.clone(),
        };
        let entry = optimize_linear_module(&io, params, settings, seed)?;
        entries.insert(g.tensor_name.clone(), entry);
    }
    Ok(LoraAdapter { entries })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    #[test]
    fn knn_distance_zero_for_identical_sets() {
        let dev = Device::flex();
        let a = Tensor::from_data(
            TensorData::new(vec![0f32, 0.0, 3.0, 4.0], [2, 2]),
            &dev,
        );
        let d = mean_distances_to_knn(&a, &a, 1).unwrap();
        assert!(d.abs() < 1e-6, "{d}");
        let b = Tensor::from_data(
            TensorData::new(vec![10f32, 0.0, 10.0, 0.0], [2, 2]),
            &dev,
        );
        let d2 = mean_distances_to_knn(&a, &b, 1).unwrap();
        let expect = (10.0 + 65f64.sqrt()) / 2.0;
        assert!((d2 - expect).abs() < 1e-5, "{d2} vs {expect}");
    }
}