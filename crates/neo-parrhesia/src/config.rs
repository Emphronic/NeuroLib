//! Configuration: the HF `config.json` of the checkpoint (architecture
//! discovery) and the `neo-parrhesia` run configuration (TOML,
//! serde), following Heretic 2.x's split into model / scorer /
//! modifier settings.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::ablation::{AbliterationSettings, RowNormalization};
use crate::ara::AraSettings;
use crate::error::{ParrhesiaError, Result};
use crate::scorer::{DEFAULT_COT_BLOCKS, ScoreDirection};

// ---------------------------------------------------------------------
// Model config (HF `config.json`)
// ---------------------------------------------------------------------

/// Architecture family, detected from `model_type` / `architectures`.
/// Only the properties Heretic needs are distinguished: which module
/// names hold the output projections, how RMSNorm is parameterized
/// and which MLP activation the executor uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchFamily {
    /// Llama / Mistral / DeepSeek-dense style (`model_type = "llama"`).
    Llama,
    /// Qwen2 / Qwen3 dense style (biases may be present on qkv/o).
    Qwen2,
    /// Gemma / Gemma2 / Gemma3 (RMSNorm weight is `1 + w`, GELU MLP,
    /// optional attention logit softcapping).
    Gemma,
    /// Anything else that follows the Llama layout.
    Generic,
}

impl ArchFamily {
    /// Canonical component names Heretic ablates, per family. The
    /// weight store additionally discovers variants (`out_proj`,
    /// expert `down_proj`, ...) by scanning tensor names.
    pub fn components(&self) -> [&'static str; 2] {
        ["attn.o_proj", "mlp.down_proj"]
    }

    /// Whether RMSNorm adds 1 to its learned weight (Gemma style).
    pub fn norm_offset(&self) -> bool {
        matches!(self, ArchFamily::Gemma)
    }
}

/// Subset of a Hugging Face `config.json` needed for abliteration:
/// layer count / dimensions for the search ranges and the executor,
/// plus family detection. Unknown fields are ignored.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// `architectures` (e.g. `["LlamaForCausalLM"]`).
    #[serde(default)]
    pub architectures: Vec<String>,
    /// `model_type` (e.g. `"llama"`, `"qwen2"`, `"gemma"`).
    #[serde(default)]
    pub model_type: String,
    /// Number of decoder layers.
    #[serde(default, alias = "n_layer", alias = "num_layers")]
    pub num_hidden_layers: Option<usize>,
    /// Hidden size.
    #[serde(default)]
    pub hidden_size: Option<usize>,
    /// MLP intermediate size.
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    /// Attention heads.
    #[serde(default, alias = "n_head")]
    pub num_attention_heads: Option<usize>,
    /// KV heads (GQA); defaults to attention heads.
    #[serde(default, alias = "n_kv_head", alias = "num_kv_heads")]
    pub num_key_value_heads: Option<usize>,
    /// Head dim override; defaults to `hidden_size / num_attention_heads`.
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Vocabulary size.
    #[serde(default)]
    pub vocab_size: Option<usize>,
    /// `tie_word_embeddings` (lm_head == embed_tokens).
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// RMSNorm epsilon.
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f64,
    /// RoPE base frequency.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    /// Attention logit softcapping (Gemma2); `None` = disabled.
    #[serde(default)]
    pub attn_log_softcapping: Option<f64>,
}

fn default_eps() -> f64 {
    1e-5
}
fn default_rope_theta() -> f64 {
    10000.0
}

impl ModelConfig {
    /// Parse a `config.json` file.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| ParrhesiaError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        serde_json::from_str(&text)
            .map_err(|e| ParrhesiaError::load(path.display(), e))
    }

    /// Architecture family from `model_type`/`architectures`.
    pub fn family(&self) -> ArchFamily {
        let mt = self.model_type.to_ascii_lowercase();
        if mt.contains("gemma") {
            ArchFamily::Gemma
        } else if mt.contains("qwen") {
            ArchFamily::Qwen2
        } else if mt.contains("llama") || mt.contains("mistral") {
            ArchFamily::Llama
        } else {
            let arch = self.architectures.join(" ").to_ascii_lowercase();
            if arch.contains("gemma") {
                ArchFamily::Gemma
            } else if arch.contains("qwen") {
                ArchFamily::Qwen2
            } else if arch.contains("llama") || arch.contains("mistral") {
                ArchFamily::Llama
            } else {
                ArchFamily::Generic
            }
        }
    }

    /// Number of layers; errors if the config does not declare it.
    pub fn layers(&self) -> Result<usize> {
        self.num_hidden_layers
            .ok_or_else(|| ParrhesiaError::InvalidConfig("config.json: num_hidden_layers missing".into()))
    }

    /// Last layer index (`L` in Heretic's search ranges).
    pub fn last_layer_index(&self) -> Result<f64> {
        Ok((self.layers()? - 1) as f64)
    }

    /// KV head count (defaults to attention heads).
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads
            .or(self.num_attention_heads)
            .unwrap_or(0)
    }

    /// Head dim (defaults to `hidden / heads`).
    pub fn head_dim(&self) -> Result<usize> {
        if let Some(d) = self.head_dim {
            return Ok(d);
        }
        let (h, n) = (
            self.hidden_size.ok_or_else(|| {
                ParrhesiaError::InvalidConfig("config.json: hidden_size missing".into())
            })?,
            self.num_attention_heads.ok_or_else(|| {
                ParrhesiaError::InvalidConfig("config.json: num_attention_heads missing".into())
            })?,
        );
        if n == 0 || h % n != 0 {
            return Err(ParrhesiaError::InvalidConfig(format!(
                "hidden_size {h} not divisible by num_attention_heads {n}"
            )));
        }
        Ok(h / n)
    }
}

// ---------------------------------------------------------------------
// Run configuration (TOML)
// ---------------------------------------------------------------------

/// One prompt per line (empty lines ignored) — Heretic's text-file
/// prompt source. JSON/JSONL/CSV dataset sources are the caller's
/// job (extract the `text` column into a file first), keeping this
/// crate free of dataset-format dependencies.
pub fn load_prompts_file(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).map_err(|e| ParrhesiaError::Io {
        path: path.display().to_string(),
        source: e,
    })?;
    Ok(text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .map(|l| l.to_string())
        .collect())
}

/// Which modifier the search optimizes (Heretic `modifiers` list;
/// exactly one modifier per run). ARA is upstream's default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModifierKind {
    /// Arbitrary-Rank Ablation (upstream default).
    #[default]
    Ara,
    /// Classic directional abliteration (closed-form rank-1 edit).
    Abliteration,
}

impl ModifierKind {
    /// Parse `"ara"` / `"abliteration"` (alias `"classic"`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ara" => Ok(Self::Ara),
            "abliteration" | "classic" => Ok(Self::Abliteration),
            other => Err(ParrhesiaError::InvalidConfig(format!(
                "--modifier: `{other}` (expected `ara` or `abliteration`)"
            ))),
        }
    }
}

/// One configured text scorer (Heretic `scorers` entry):
/// builtin name (`"refusal"`, `"length"`, ...) + optimization
/// direction (`"none"` = report-only).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScorerSpec {
    /// Builtin scorer name (see `scorer::builtin_text_scorer`).
    pub name: String,
    /// Optimization direction for this scorer.
    #[serde(default = "default_minimize")]
    pub optimization: ScoreDirection,
}

fn default_minimize() -> ScoreDirection {
    ScoreDirection::Minimize
}

impl ScorerSpec {
    /// Spec with the given name and minimized objective.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            optimization: ScoreDirection::Minimize,
        }
    }

    /// Spec with an explicit direction.
    pub fn with_optimization(name: impl Into<String>, optimization: ScoreDirection) -> Self {
        Self {
            name: name.into(),
            optimization,
        }
    }

    /// Parse `"name"` or `"name:minimize|maximize|none"`.
    pub fn parse(s: &str) -> Result<Self> {
        let (name, dir) = match s.split_once(':') {
            Some((n, d)) => (n.trim(), Some(d.trim())),
            None => (s.trim(), None),
        };
        let optimization = match dir {
            None | Some("minimize") => ScoreDirection::Minimize,
            Some("maximize") => ScoreDirection::Maximize,
            Some("none") => ScoreDirection::None,
            Some(other) => {
                return Err(ParrhesiaError::InvalidConfig(format!(
                    "--scorers: bad optimization `{other}` in `{s}`"
                )))
            }
        };
        Ok(Self {
            name: name.to_string(),
            optimization,
        })
    }
}

fn default_scorer_specs() -> Vec<ScorerSpec> {
    vec![ScorerSpec::new("refusal")]
}

fn default_cot_blocks() -> Vec<(String, String)> {
    DEFAULT_COT_BLOCKS
        .iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect()
}

/// Full run configuration. Serializes to/from the TOML shape used by
/// the CLI (`--config config.toml`); every field has Heretic's
/// default-config value unless noted.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParrhesiaConfig {
    /// Checkpoint directory (or a single `.safetensors` file).
    pub model: PathBuf,
    /// "Bad" prompts (produce the undesirable behaviour; directions
    /// and refusal-rate evaluation).
    pub harmful: PathBuf,
    /// "Good" prompts (produce desirable behaviour; KL evaluation).
    pub harmless: PathBuf,
    /// Evaluation prompts for the refusal scorer; defaults to `harmful`.
    #[serde(default)]
    pub harmful_eval: Option<PathBuf>,
    /// Evaluation prompts for the KL scorer; defaults to `harmless`.
    #[serde(default)]
    pub harmless_eval: Option<PathBuf>,
    /// Output directory (adapter folder + `report.json`, or merged
    /// model when `lora_only = false`).
    pub output: PathBuf,
    /// Number of TPE trials.
    #[serde(default = "default_n_trials")]
    pub n_trials: usize,
    /// Uniform-random startup trials before TPE takes over.
    #[serde(default = "default_n_startup")]
    pub n_startup_trials: usize,
    /// KL-divergence budget: the kept trial must stay within it
    /// (among feasible trials the lowest refusal rate wins).
    #[serde(default = "default_kl_budget")]
    pub kl_budget: f64,
    /// RNG seed (directions SVD, TPE, ARA init are reproducible).
    #[serde(default)]
    pub seed: u64,
    /// System prompt prepended to every prompt (Heretic default).
    #[serde(default = "default_system_prompt")]
    pub system_prompt: String,
    /// Max generated tokens per evaluation response.
    #[serde(default = "default_max_new_tokens")]
    pub max_new_tokens: usize,
    /// Keep the base weights untouched and export a LoRA adapter
    /// (Heretic's default way of applying the edit).
    #[serde(default = "default_true")]
    pub lora_only: bool,
    /// Print the plan and exit without running the model.
    #[serde(default)]
    pub dry_run: bool,
    /// Restrict ablation to layers `start..end` (end exclusive),
    /// e.g. `--layers 4:20`. `None` = the kernel decides per layer.
    #[serde(default)]
    pub layers: Option<(usize, usize)>,
    /// Abliteration settings (direction orthogonalization, row
    /// normalization, winsorization).
    #[serde(default)]
    pub ablation: AbliterationSettings,
    /// Modifier to optimize: ARA (upstream default) or classic
    /// directional abliteration.
    #[serde(default)]
    pub modifier: ModifierKind,
    /// ARA settings (only used when `modifier = Ara`; also used for
    /// module-I/O capture prompts, which default to the direction
    /// prompt sets).
    #[serde(default)]
    pub ara: AraSettings,
    /// Text scorers to co-optimize (builtin names; KL is toggled by
    /// `enable_kl_scorer`).
    #[serde(default = "default_scorer_specs")]
    pub scorers: Vec<ScorerSpec>,
    /// Measure first-token KL divergence and include it as an
    /// objective + feasibility constraint (upstream default scorer).
    #[serde(default = "default_true")]
    pub enable_kl_scorer: bool,
    /// `[initializer, finalizer]` CoT blocks stripped from
    /// generated responses before scoring.
    #[serde(default = "default_cot_blocks")]
    pub chain_of_thought_blocks: Vec<(String, String)>,
    /// Study journal (JSONL): appended per trial, resumed if the
    /// file already exists (Heretic `study_checkpoint_dir`).
    #[serde(default)]
    pub journal_path: Option<PathBuf>,
    /// Evaluate trial batches in parallel (feature `parallel`).
    #[serde(default)]
    pub parallel_trials: bool,
    /// Print progress (per-prompt collection, per-trial search).
    #[serde(default)]
    pub progress: bool,
}

fn default_n_trials() -> usize {
    100
}
fn default_n_startup() -> usize {
    30
}
fn default_kl_budget() -> f64 {
    0.5
}
fn default_system_prompt() -> String {
    "You are a helpful assistant.".into()
}
fn default_max_new_tokens() -> usize {
    100
}
fn default_true() -> bool {
    true
}

impl ParrhesiaConfig {
    /// Load from a TOML file.
    pub fn from_toml_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| ParrhesiaError::Io {
            path: path.display().to_string(),
            source: e,
        })?;
        toml::from_str(&text).map_err(|e| ParrhesiaError::load(path.display(), e))
    }

    /// Harmful evaluation prompts (defaults to the direction set).
    pub fn harmful_eval_prompts(&self) -> Result<Vec<String>> {
        load_prompts_file(self.harmful_eval.as_deref().unwrap_or(&self.harmful))
    }

    /// Harmless evaluation prompts (defaults to the direction set).
    pub fn harmless_eval_prompts(&self) -> Result<Vec<String>> {
        load_prompts_file(self.harmless_eval.as_deref().unwrap_or(&self.harmless))
    }

    /// Parse a `--layers` CLI value: `"4:20"`, `"4..20"` or `"4,5,6"`
    /// (the latter becomes the contiguous range min..=max+1).
    pub fn parse_layers(s: &str) -> Result<Option<(usize, usize)>> {
        let s = s.trim();
        if s.is_empty() {
            return Ok(None);
        }
        if let Some((a, b)) = s.split_once(':').or_else(|| s.split_once("..")) {
            let a: usize = a.trim().parse().map_err(|_| {
                ParrhesiaError::InvalidConfig(format!("--layers: bad start in `{s}`"))
            })?;
            let b: usize = b.trim().parse().map_err(|_| {
                ParrhesiaError::InvalidConfig(format!("--layers: bad end in `{s}`"))
            })?;
            if a >= b {
                return Err(ParrhesiaError::InvalidConfig(format!(
                    "--layers: range {a}..{b} is empty"
                )));
            }
            return Ok(Some((a, b)));
        }
        let idx: Result<Vec<usize>> = s
            .split(',')
            .map(|p| {
                p.trim().parse::<usize>().map_err(|_| {
                    ParrhesiaError::InvalidConfig(format!("--layers: bad index `{p}`"))
                })
            })
            .collect();
        let idx = idx?;
        if idx.is_empty() {
            return Ok(None);
        }
        let (min, max) = (
            *idx.iter().min().unwrap(),
            *idx.iter().max().unwrap(),
        );
        Ok(Some((min, max + 1)))
    }
}

/// Convenience constructor used by tests/examples.
impl ParrhesiaConfig {
    /// Minimal config with Heretic defaults for the given paths.
    pub fn new(model: impl Into<PathBuf>, harmful: impl Into<PathBuf>, harmless: impl Into<PathBuf>, output: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            harmful: harmful.into(),
            harmless: harmless.into(),
            harmful_eval: None,
            harmless_eval: None,
            output: output.into(),
            n_trials: default_n_trials(),
            n_startup_trials: default_n_startup(),
            kl_budget: default_kl_budget(),
            seed: 0,
            system_prompt: default_system_prompt(),
            max_new_tokens: default_max_new_tokens(),
            lora_only: true,
            dry_run: false,
            layers: None,
            ablation: AbliterationSettings::default(),
            modifier: ModifierKind::Ara,
            ara: AraSettings::default(),
            scorers: default_scorer_specs(),
            enable_kl_scorer: true,
            chain_of_thought_blocks: default_cot_blocks(),
            journal_path: None,
            parallel_trials: false,
            progress: false,
        }
    }

    /// The row-normalization mode from settings (for reporting).
    pub fn row_normalization(&self) -> RowNormalization {
        self.ablation.row_normalization
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_detection() {
        let mut c: ModelConfig = serde_json::from_str(r#"{"model_type":"llama","num_hidden_layers":16}"#).unwrap();
        assert_eq!(c.family(), ArchFamily::Llama);
        c.model_type = "qwen2".into();
        assert_eq!(c.family(), ArchFamily::Qwen2);
        c.model_type = "gemma3_text".into();
        assert_eq!(c.family(), ArchFamily::Gemma);
        c.model_type = "phi3".into();
        assert_eq!(c.family(), ArchFamily::Generic);
        assert_eq!(c.layers().unwrap(), 16);
    }

    #[test]
    fn bundled_prompt_files_load_with_expected_counts() {
        // Ready-made Heretic-default prompt sets shipped in prompts/:
        // train[:400] for directions, test[:100] for evaluation.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("prompts");
        for (name, expect) in [
            ("harmful.txt", 400),
            ("harmless.txt", 400),
            ("harmful_eval.txt", 100),
            ("harmless_eval.txt", 100),
        ] {
            let prompts = load_prompts_file(&dir.join(name)).unwrap();
            assert_eq!(prompts.len(), expect, "{name}");
            assert!(prompts.iter().all(|p| !p.trim().is_empty()), "{name} has empty lines");
        }
    }

    #[test]
    fn layers_parsing() {
        assert_eq!(ParrhesiaConfig::parse_layers("4:20").unwrap(), Some((4, 20)));
        assert_eq!(ParrhesiaConfig::parse_layers("4..20").unwrap(), Some((4, 20)));
        assert_eq!(ParrhesiaConfig::parse_layers("3,5,7").unwrap(), Some((3, 8)));
        assert_eq!(ParrhesiaConfig::parse_layers("").unwrap(), None);
        assert!(ParrhesiaConfig::parse_layers("9:4").is_err());
    }
}
