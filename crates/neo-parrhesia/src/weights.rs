//! Checkpoint I/O on Burn tensors: loading Hugging Face
//! `safetensors` (single file or sharded via
//! `model.safetensors.index.json`), discovering the ablatable
//! target modules (`o_proj` / `down_proj` and their architecture
//! variants), and exporting merged weights or PEFT-style LoRA
//! adapters.
//!
//! Storage model: every checkpoint tensor is held on the target
//! device as a flattened `Tensor<2>` `[rows, cols]` (row-major,
//! original shape kept alongside for export). Float tensors are
//! normalized to F32 at load (Heretic computes directions and
//! adapters in float32 regardless of storage dtype); all other
//! dtypes are decoded numerically to F32 as well — merged exports
//! are therefore F32 safetensors.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use burn::tensor::{Device, Tensor, TensorData};
use safetensors::tensor::{Dtype as StDtype, TensorView};
use serde_json::Value;

use crate::ablation::LoraAdapter;
use crate::config::ModelConfig;
use crate::error::{ParrhesiaError, Result};

/// One ablatable linear projection: a `(layer, component)` slot
/// holding a concrete checkpoint tensor.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct TargetModule {
    /// 0-based decoder layer index.
    pub layer: usize,
    /// Canonical component name: `"attn.o_proj"` or `"mlp.down_proj"`
    /// (Heretic's component keys, whatever the checkpoint calls the
    /// projection internally).
    pub component: String,
    /// Full checkpoint tensor name, e.g.
    /// `model.layers.3.self_attn.o_proj.weight`.
    pub tensor_name: String,
}

impl TargetModule {
    /// PEFT module path (tensor name without the trailing `.weight`).
    pub fn module_path(&self) -> &str {
        self.tensor_name
            .strip_suffix(".weight")
            .unwrap_or(&self.tensor_name)
    }
}

/// Classify a checkpoint tensor name into `(layer, component)`, or
/// `None` if it is not an ablatable output projection. Mirrors the
/// module discovery in Heretic's `model.py:get_layer_modules`
/// (standard attention/MLP, MoE experts, hybrid variants), expressed
/// over tensor names instead of Python module objects.
pub fn classify_target(tensor_name: &str) -> Option<(usize, String)> {
    let marker = ".layers.";
    let pos = tensor_name.find(marker)?;
    let rest = &tensor_name[pos + marker.len()..];
    let layer: usize = rest.split('.').next()?.parse().ok()?;
    let suffix = &tensor_name[pos..];
    let is_attn = suffix.contains("self_attn.o_proj")
        || suffix.contains("linear_attn.out_proj")
        || suffix.contains("self_attn.o_b_proj")
        || suffix.contains(".conv.out_proj");
    let is_mlp = suffix.contains("mlp.down_proj")
        || (suffix.contains("experts") && suffix.contains("down_proj"))
        || (suffix.contains("shared_expert") && suffix.contains("down_proj"))
        || suffix.contains("feed_forward.w2")
        || suffix.contains("block_sparse_moe.experts")
        || suffix.contains("output_linear");
    if suffix.ends_with(".weight") && is_attn {
        return Some((layer, "attn.o_proj".into()));
    }
    if suffix.ends_with(".weight") && is_mlp {
        return Some((layer, "mlp.down_proj".into()));
    }
    None
}

/// Decode a safetensors view to `(shape, f32 data)`.
fn decode_view(view: &TensorView) -> Result<(Vec<usize>, Vec<f32>)> {
    let shape = view.shape().to_vec();
    let data = view.data();
    let numel: usize = shape.iter().product::<usize>().max(1);
    let mut out = Vec::with_capacity(numel);
    match view.dtype() {
        StDtype::F32 => {
            for c in data.chunks_exact(4) {
                out.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
        }
        StDtype::F16 => {
            for c in data.chunks_exact(2) {
                out.push(half::f16::from_bits(u16::from_le_bytes(c.try_into().unwrap())).to_f32());
            }
        }
        StDtype::BF16 => {
            for c in data.chunks_exact(2) {
                out.push(half::bf16::from_bits(u16::from_le_bytes(c.try_into().unwrap())).to_f32());
            }
        }
        StDtype::F64 => {
            for c in data.chunks_exact(8) {
                out.push(f64::from_le_bytes(c.try_into().unwrap()) as f32);
            }
        }
        StDtype::I64 => {
            for c in data.chunks_exact(8) {
                out.push(i64::from_le_bytes(c.try_into().unwrap()) as f32);
            }
        }
        StDtype::I32 => {
            for c in data.chunks_exact(4) {
                out.push(i32::from_le_bytes(c.try_into().unwrap()) as f32);
            }
        }
        StDtype::U32 => {
            for c in data.chunks_exact(4) {
                out.push(u32::from_le_bytes(c.try_into().unwrap()) as f32);
            }
        }
        StDtype::U8 | StDtype::I8 => {
            for &b in data {
                out.push(b as f32);
            }
        }
        other => {
            return Err(ParrhesiaError::Unsupported(format!(
                "safetensors dtype {other:?} not supported"
            )))
        }
    }
    Ok((shape, out))
}

/// Read one shard file into `(name) -> (shape, f32 data)`.
fn read_shard(path: &Path) -> Result<HashMap<String, (Vec<usize>, Vec<f32>)>> {
    let bytes = std::fs::read(path).map_err(|e| ParrhesiaError::Io {
        path: path.display().to_string(),
        source: e,
    })?;
    let st = safetensors::SafeTensors::deserialize(&bytes)
        .map_err(|e| ParrhesiaError::load(path.display(), e))?;
    let mut out = HashMap::new();
    for (name, view) in st.tensors() {
        out.insert(name, decode_view(&view)?);
    }
    Ok(out)
}

/// In-memory checkpoint: HF config + all tensors on one Burn device,
/// each flattened to `Tensor<2>` `[rows, cols]` (original shapes kept
/// for export).
#[derive(Debug, Clone)]
pub struct WeightStore {
    /// HF `config.json` subset.
    pub config: ModelConfig,
    /// Flattened tensors `[rows, cols]` on `device`.
    pub tensors: HashMap<String, Tensor<2>>,
    /// Original checkpoint shapes per tensor.
    pub shapes: HashMap<String, Vec<usize>>,
    /// Device all tensors live on.
    pub device: Device,
    /// Source checkpoint path (for copying `config.json` on export).
    pub source: Option<PathBuf>,
}

impl WeightStore {
    /// Build from an in-memory map of `(shape, f32 data)` (tests,
    /// embeddings of other loaders).
    pub fn from_data(
        config: ModelConfig,
        data: HashMap<String, (Vec<usize>, Vec<f32>)>,
        device: Device,
    ) -> Self {
        let mut tensors = HashMap::with_capacity(data.len());
        let mut shapes = HashMap::with_capacity(data.len());
        for (name, (shape, values)) in data {
            // Rank-1 tensors are stored as [1, n] (so dims()[1] is the
            // vector length, as the executor's norm code expects);
            // rank>=2 keep their first dim as rows.
            let rows = if shape.len() <= 1 { 1 } else { shape[0] };
            let cols = values.len() / rows.max(1);
            tensors.insert(
                name.clone(),
                Tensor::from_data(TensorData::new(values, [rows, cols]), &device),
            );
            shapes.insert(name, shape);
        }
        Self {
            config,
            tensors,
            shapes,
            device,
            source: None,
        }
    }

    /// Load a checkpoint directory or a single `.safetensors` file.
    /// Sharded checkpoints are resolved through
    /// `model.safetensors.index.json` when present.
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let (config, data, source) = if path.is_dir() {
            let config_path = path.join("config.json");
            let config = ModelConfig::from_file(&config_path)?;
            let index_path = path.join("model.safetensors.index.json");
            let mut data: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
            if index_path.exists() {
                let text = std::fs::read_to_string(&index_path).map_err(|e| ParrhesiaError::Io {
                    path: index_path.display().to_string(),
                    source: e,
                })?;
                let index: Value =
                    serde_json::from_str(&text).map_err(|e| ParrhesiaError::load(index_path.display(), e))?;
                let weight_map = index
                    .get("weight_map")
                    .and_then(|w| w.as_object())
                    .ok_or_else(|| ParrhesiaError::load(index_path.display(), "missing weight_map"))?;
                let mut shards: Vec<String> = weight_map
                    .values()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect();
                shards.sort();
                shards.dedup();
                for shard in shards {
                    data.extend(read_shard(&path.join(&shard))?);
                }
            } else {
                let file = path.join("model.safetensors");
                if !file.exists() {
                    return Err(ParrhesiaError::load(
                        path.display(),
                        "no model.safetensors or index found",
                    ));
                }
                data = read_shard(&file)?;
            }
            (config, data, Some(path.to_path_buf()))
        } else if path.is_file() {
            let config = match path.parent().and_then(|p| p.join("config.json").exists().then(|| p.join("config.json"))) {
                Some(cp) => ModelConfig::from_file(&cp)?,
                None => serde_json::from_str("{}").expect("empty config parses"),
            };
            let data = read_shard(path)?;
            (config, data, path.parent().map(|p| p.to_path_buf()))
        } else {
            return Err(ParrhesiaError::load(path.display(), "path does not exist"));
        };
        let mut store = Self::from_data(config, data, device.clone());
        store.source = source;
        Ok(store)
    }

    /// Flattened `[rows, cols]` tensor by name.
    pub fn get(&self, name: &str) -> Result<Tensor<2>> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| ParrhesiaError::MissingTensor(name.to_string()))
    }

    /// Whether a tensor exists.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Original shape of a tensor.
    pub fn shape_of(&self, name: &str) -> Option<&[usize]> {
        self.shapes.get(name).map(|s| s.as_slice())
    }

    /// Layer count: from config, else inferred from tensor names.
    pub fn layer_count(&self) -> usize {
        if let Ok(n) = self.config.layers() {
            return n;
        }
        self.tensor_layer_count()
    }

    /// Layer count inferred from tensor names.
    pub fn tensor_layer_count(&self) -> usize {
        self.tensors
            .keys()
            .filter_map(|k| parse_layer_of(k))
            .max()
            .map(|m| m + 1)
            .unwrap_or(0)
    }

    /// All ablatable target modules, sorted by (layer, component, name).
    pub fn target_modules(&self) -> Vec<TargetModule> {
        let mut out: Vec<TargetModule> = self
            .tensors
            .keys()
            .filter_map(|name| {
                classify_target(name).map(|(layer, component)| TargetModule {
                    layer,
                    component,
                    tensor_name: name.clone(),
                })
            })
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Distinct canonical components present (`attn.o_proj`,
    /// `mlp.down_proj`), sorted — Heretic's modifiable components.
    pub fn components(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .target_modules()
            .iter()
            .map(|t| t.component.clone())
            .collect();
        v.sort();
        v.dedup();
        v
    }

    /// Checkpoint prefix of decoder layer `i` (the part before
    /// `.layers.{i}.`), e.g. `model` or `language_model.model`.
    pub fn layer_prefix(&self, layer: usize) -> Option<String> {
        let marker = format!(".layers.{layer}.");
        self.tensors
            .keys()
            .filter_map(|k| k.find(&marker).map(|p| k[..p].to_string()))
            .min_by_key(|s| s.len())
    }

    /// Embedding tensor name (`...embed_tokens.weight`, shortest).
    pub fn embed_name(&self) -> Option<String> {
        self.tensors
            .keys()
            .filter(|k| k.ends_with("embed_tokens.weight"))
            .min_by_key(|s| s.len())
            .cloned()
    }

    /// lm_head tensor name, if present separately.
    pub fn lm_head_name(&self) -> Option<String> {
        self.tensors
            .keys()
            .filter(|k| k.ends_with("lm_head.weight"))
            .min_by_key(|s| s.len())
            .cloned()
    }

    /// A cloned tensor map with the adapter merged in, as
    /// `(name, original_shape, f32 data)` triples for safetensors
    /// export (the store itself is left untouched — Heretic's
    /// `lora_only` semantics).
    pub fn merged_data(
        &self,
        adapter: &LoraAdapter,
    ) -> Result<BTreeMap<String, (Vec<usize>, Vec<f32>)>> {
        let mut out: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        for name in self.tensors.keys() {
            let mut t = self.get(name)?;
            if let Some(entry) = adapter.entries.get(name) {
                t = t + entry.delta()?;
            }
            out.insert(name.clone(), (self.shape_of(name).unwrap_or(&[0]).to_vec(), tensor_to_vec(&t)));
        }
        Ok(out)
    }

    /// Serialize `(shape, f32 data)` triples as a single-file
    /// safetensors checkpoint.
    pub fn save_data(
        path: &Path,
        data: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> Result<()> {
        let mut views: std::collections::HashMap<String, TensorView<'_>> = std::collections::HashMap::new();
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, (shape, values)) in data {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            owned.push((name.clone(), shape.clone(), bytes));
        }
        for (name, shape, bytes) in &owned {
            views.insert(
                name.clone(),
                TensorView::new(StDtype::F32, shape.clone(), bytes)
                    .map_err(|e| ParrhesiaError::tensor("safetensors view", e))?,
            );
        }
        safetensors::serialize_to_file(views, None, path)
            .map_err(|e| ParrhesiaError::tensor("safetensors save", e))
    }

    /// Save a flattened tensor map (all tensors F32) with their
    /// original shapes.
    pub fn save_tensors(
        path: &Path,
        tensors: &std::collections::HashMap<String, Tensor<2>>,
        shapes: &HashMap<String, Vec<usize>>,
    ) -> Result<()> {
        let mut data: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        for (name, t) in tensors {
            let shape = shapes.get(name).cloned().unwrap_or_else(|| t.dims().to_vec());
            data.insert(name.clone(), (shape, tensor_to_vec(t)));
        }
        Self::save_data(path, &data)
    }

    /// Export the merged model (base + adapter) to `out_dir` as
    /// `model.safetensors` + `config.json`.
    pub fn export_merged(&self, out_dir: &Path, adapter: &LoraAdapter) -> Result<()> {
        std::fs::create_dir_all(out_dir).map_err(|e| ParrhesiaError::Io {
            path: out_dir.display().to_string(),
            source: e,
        })?;
        let data = self.merged_data(adapter)?;
        Self::save_data(&out_dir.join("model.safetensors"), &data)?;
        let cfg = serde_json::to_string_pretty(&self.config).map_err(|e| ParrhesiaError::Serialize {
            path: out_dir.display().to_string(),
            detail: e.to_string(),
        })?;
        std::fs::write(out_dir.join("config.json"), cfg).map_err(|e| ParrhesiaError::Io {
            path: out_dir.join("config.json").display().to_string(),
            source: e,
        })?;
        Ok(())
    }
}

/// Host f32 values of a flattened tensor (row-major).
pub fn tensor_to_vec(t: &Tensor<2>) -> Vec<f32> {
    t.clone().into_data().try_to_vec::<f32>().unwrap_or_default()
}

/// Parse the layer index out of a `...layers.{i}...` tensor name.
pub fn parse_layer_of(tensor_name: &str) -> Option<usize> {
    let marker = ".layers.";
    let pos = tensor_name.find(marker)?;
    tensor_name[pos + marker.len()..]
        .split('.')
        .next()?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_discovery_covers_families() {
        let cases = [
            ("model.layers.3.self_attn.o_proj.weight", Some((3, "attn.o_proj"))),
            ("model.layers.3.mlp.down_proj.weight", Some((3, "mlp.down_proj"))),
            ("model.layers.0.self_attn.q_proj.weight", None),
            ("language_model.model.layers.7.mlp.experts.2.down_proj.weight", Some((7, "mlp.down_proj"))),
            ("model.layers.1.linear_attn.out_proj.weight", Some((1, "attn.o_proj"))),
            ("model.layers.2.self_attn.o_b_proj.weight", Some((2, "attn.o_proj"))),
            ("model.embed_tokens.weight", None),
        ];
        for (name, want) in cases {
            let got = classify_target(name);
            let want_owned = want.map(|(l, c)| (l, c.to_string()));
            assert_eq!(got, want_owned, "{name}");
        }
    }
}
