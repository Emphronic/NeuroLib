//! # neo-parrhesia
//!
//! Training-free language-model modification for NeuroLib — a Rust
//! library in the spirit of **Heretic** (abliteration / ARA):
//! extract a refusal direction from contrasting prompt sets,
//! remove it from the projections that write to the residual
//! stream, and search the edit's hyperparameters so the unwanted
//! behaviour goes away while the model otherwise stays itself.
//!
//! ## The method (faithful core)
//!
//! 1. **Directions** ([`direction`]): per-layer unit vectors
//!    `normalize(mean(residuals_bad) − mean(residuals_good))` at
//!    the last prompt token, with optional symmetric
//!    winsorization and orthogonalization against the good mean.
//! 2. **Edit** ([`ablation`]): for a projection `W` and unit
//!    direction `v`, `ΔW = −λ·v·(vᵀW)`, exported as a rank-1 LoRA
//!    adapter (`A = vᵀW`, `B = −λv`) — base weights untouched.
//!    Row-normalization modes `None`/`Pre`/`Full` (the last
//!    restores row magnitudes, MPOA-style, via a randomized
//!    low-rank SVD of the dense delta).
//! 3. **ARA** ([`ara`]): the same edit with LoRA factors optimized
//!    directly against captured module I/O (preserve-good MSE +
//!    kNN steering loss), Heretic's default modifier since 2.x.
//! 4. **Search** ([`optimizer`]): prompts → parameters is a
//!    black-box problem solved with a from-scratch multivariate
//!    TPE (uniform startup, Parzen KDE good/bad density ratio),
//!    Pareto front over refusal rate + KL divergence, final
//!    selection under a KL budget.
//! 5. **Scorers** ([`scorer`]): pluggable [`Scorer`] trait for
//!    text scores plus a logit-based KL scorer; register any
//!    number, co-optimize all of them.
//!
//! Model *execution* is behind the [`ModelRunner`] trait (explicit
//! layer-by-layer passes, no dynamic hooks — the Rust way);
//! [`BurnExecutor`](crate::executor::BurnExecutor) is the
//! bundled Burn implementation for Llama/Qwen2-style dense
//! checkpoints (Gemma norm/activation/softcap variants handled).
//!
//! ```ignore
//! use neo_parrhesia::prelude::*;
//! let store = WeightStore::load(path, &device)?;
//! let runner = BurnRunner::new(store, tokenizer, system);
//! let outcome = run_abliteration(&store, &runner, &config, &good, &bad)?;
//! outcome.adapter.save(&out_dir)?;          // PEFT adapter, base untouched
//! ```
//!
//! ## CLI
//!
//! With feature `cli`: `neo-parrhesia abliterate --model <path>
//! --harmful <file> --harmless <file> --output <dir>` (`--lora-only`
//! default, `--dry-run`, `--n-trials`, `--kl-budget`, `--layers`).
//!
//! ## Credits & independence
//!
//! The method and its parameterization are Heretic's (Arditi et
//! al. 2024 directional ablation; Labonne's non-constant layer
//! weights; Lai's projected / magnitude-preserving variants).
//! This crate was written from the algorithms' descriptions and
//! equations; it contains no upstream code or data. Rust-side
//! prior art consulted: oxinfer's Heretic (own TPE from the
//! papers, Pareto + KL-budget selection, rank-1 PEFT writer).
//!
//! [Burn]: https://github.com/tracel-ai/burn

pub mod ablation;
pub mod ara;
pub mod config;
pub mod direction;
pub mod error;
pub mod executor;
pub mod matmul;
pub mod optimizer;
pub mod pipeline;
pub mod runner;
pub mod scorer;
pub mod weights;

/// Prelude: the names needed for an abliteration run.
pub mod prelude {
    pub use crate::ablation::{
        AbliterationParameters, AbliterationSettings, LoraAdapter, LoraEntry, RowNormalization,
        apply_ablation, lora_delta,
    };
    pub use crate::ara::{AraParameters, AraSettings, apply_ara, ara_loss};
    pub use crate::config::{
        ArchFamily, ModelConfig, ModifierKind, ParrhesiaConfig, ScorerSpec, load_prompts_file,
    };
    pub use crate::direction::{
        WeightDistribution, compute_refusal_direction, direction_at, mean_residuals, winsorize,
    };
    pub use crate::error::{ParrhesiaError, Result};
    pub use crate::optimizer::{
        AbliterationSpace, AraSpace, OptimizationConfig, OptimizationReport, SearchSpace,
        TrialEvaluator, TrialOutcome, optimize,
    };
    pub use crate::pipeline::{
        AbliterationEvaluator, AraEvaluator, AraPipelineOutcome, PipelineOutcome,
        collect_directions, run_abliteration, run_ara, save_directions,
    };
    pub use crate::runner::{
        ModelRunner, ModuleIoBatch, ProgressReporter, StderrProgress, Tokenizer,
        render_chat_template, with_system,
    };
    pub use crate::scorer::{
        DEFAULT_COT_BLOCKS, DirectedScorer, KlDivergenceScorer, RefusalScorer, ResponseLengthScorer,
        ScoreDirection, Scorer, builtin_text_scorer, evaluate_text_scorers, strip_cot_blocks,
    };
    pub use crate::weights::{TargetModule, WeightStore};
    pub use crate::executor::{BurnExecutor, BurnRunner};
    #[cfg(feature = "tokenizer")]
    pub use crate::runner::TokenizerJson;
}

pub use error::{ParrhesiaError, Result};

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
