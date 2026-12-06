//! End-to-end modification pipeline: collect residual means,
//! extract directions, run the TPE search with scorers, build the
//! adapter for the best parameters. This is Heretic's
//! `init → optimize → modify` cycle, as a library function.
//!
//! Two modifiers share the search/scoring harness:
//! [`run_abliteration`] (classic directional ablation, directions
//! from contrasting residuals) and [`run_ara`] (Arbitrary-Rank
//! Ablation, module I/O captured once and LoRA factors optimized
//! per trial — Heretic's default modifier). Selection is
//! `ParrhesiaConfig::modifier` at the CLI/config level; library
//! callers pick the function directly.

use std::collections::BTreeMap;

use burn::tensor::Tensor;

use crate::ablation::{
    AbliterationParameters, AbliterationSettings, LoraAdapter, apply_ablation,
};
use crate::ara::{AraParameters, AraSettings, apply_ara};
use crate::config::{ParrhesiaConfig, ScorerSpec};
use crate::direction::{compute_refusal_direction, mean_residuals};
use crate::error::{ParrhesiaError, Result};
use crate::optimizer::{
    AbliterationSpace, AraSpace, OptimizationConfig, OptimizationReport, TrialEvaluator,
    TrialOutcome, optimize,
};
use crate::runner::{ModelRunner, ModuleIoBatch};
use crate::scorer::{
    DirectedScorer, KlDivergenceScorer, ScoreDirection, Scorer, builtin_text_scorer,
    strip_cot_blocks,
};
use crate::weights::WeightStore;

/// Collect per-layer refusal directions from good/bad prompt sets:
/// residuals → (optional winsorization) → f64 means →
/// normalized difference → optional orthogonalization.
pub fn collect_directions(
    runner: &dyn ModelRunner,
    good_prompts_raw: &[String],
    bad_prompts_raw: &[String],
    settings: &AbliterationSettings,
    system_prompt: &str,
    progress: bool,
) -> Result<Tensor<2>> {
    // Raw user prompts: the runner owns formatting (chat template
    // or plain system folding), as in Heretic's Model.generate.
    let good = good_prompts_raw;
    let bad = bad_prompts_raw;
    let _ = system_prompt;
    if progress {
        eprintln!("directions: good residuals ({} prompts)...", good.len());
    }
    let good_res = runner.residuals(&good, None)?;
    if progress {
        eprintln!("directions: bad residuals ({} prompts)...", bad.len());
    }
    let bad_res = runner.residuals(&bad, None)?;
    if progress {
        eprintln!("directions: means + normalization...");
    }
    let good_mean = mean_residuals(&good_res, settings.winsorization_quantile)?;
    let bad_mean = mean_residuals(&bad_res, settings.winsorization_quantile)?;
    compute_refusal_direction(&good_mean, &bad_mean, settings.orthogonalize_direction)
}

/// Build the configured text scorers (builtin names + explicit
/// optimization directions; `"none"` = report-only).
fn build_text_scorers(specs: &[ScorerSpec]) -> Result<Vec<Box<dyn Scorer>>> {
    specs
        .iter()
        .map(|s| {
            let inner = builtin_text_scorer(&s.name).ok_or_else(|| {
                ParrhesiaError::InvalidConfig(format!("unknown scorer `{}`", s.name))
            })?;
            Ok(Box::new(DirectedScorer::new(inner, s.optimization)) as Box<dyn Scorer>)
        })
        .collect()
}

fn cot_refs(blocks: &[(String, String)]) -> Vec<(&str, &str)> {
    blocks.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect()
}

/// Shared trial scoring: generate on the harmful evaluation set
/// (CoT blocks stripped first), score with every text scorer,
/// measure first-token KL on the harmless set when enabled.
/// Objectives = non-`none` scorers (minimization-ready) + KL.
fn score_trial(
    runner: &dyn ModelRunner,
    harmful_eval: &[String],
    harmless_eval: &[String],
    max_new_tokens: usize,
    adapter: &LoraAdapter,
    scorers: &[Box<dyn Scorer>],
    cot: &[(&str, &str)],
    kl: Option<&KlDivergenceScorer>,
) -> Result<TrialOutcome> {
    let outputs = runner.generate(harmful_eval, max_new_tokens, Some(adapter))?;
    let stripped: Vec<String> = outputs.iter().map(|o| strip_cot_blocks(o, cot)).collect();
    let mut scores = BTreeMap::new();
    let mut objectives = Vec::new();
    for scorer in scorers {
        let v = scorer.score(&stripped, &[]) as f64;
        if scorer.direction() != ScoreDirection::None {
            objectives.push(scorer.direction().to_minimization(v));
        }
        scores.insert(scorer.name().to_string(), v);
    }
    let mut kl_value = None;
    if let Some(kl) = kl {
        let logits = runner.first_token_logits(harmless_eval, Some(adapter))?;
        let v = kl.score_logits(&logits)?;
        scores.insert("kl_divergence".to_string(), v);
        objectives.push(v);
        kl_value = Some(v);
    }
    Ok(TrialOutcome {
        scores,
        objectives,
        kl: kl_value,
    })
}

/// One KL baseline capture shared by both evaluators.
fn capture_kl(
    runner: &dyn ModelRunner,
    harmless_eval: &[String],
    enable: bool,
) -> Result<Option<KlDivergenceScorer>> {
    if enable {
        let baseline_logits = runner.first_token_logits(harmless_eval, None)?;
        Ok(Some(KlDivergenceScorer::new(&baseline_logits)?))
    } else {
        Ok(None)
    }
}

/// Trial evaluator over a concrete runner: applies one parameter
/// set as a LoRA adapter, generates replies to the harmful
/// evaluation prompts (refusal rate) and measures first-token KL
/// divergence on the harmless evaluation prompts against the
/// unmodified baseline captured once at construction.
pub struct AbliterationEvaluator<'a> {
    runner: &'a dyn ModelRunner,
    store: &'a WeightStore,
    directions: Tensor<2>,
    settings: AbliterationSettings,
    layer_range: Option<(usize, usize)>,
    seed: u64,
    harmful_eval: Vec<String>,
    harmless_eval: Vec<String>,
    max_new_tokens: usize,
    scorers: Vec<Box<dyn Scorer>>,
    cot_blocks: Vec<(String, String)>,
    kl: Option<KlDivergenceScorer>,
}

impl<'a> AbliterationEvaluator<'a> {
    /// Build the evaluator; captures the KL baseline logits on the
    /// unmodified model (one pass over the harmless prompts) when
    /// `enable_kl` is set.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        runner: &'a dyn ModelRunner,
        store: &'a WeightStore,
        directions: Tensor<2>,
        settings: AbliterationSettings,
        layer_range: Option<(usize, usize)>,
        seed: u64,
        harmful_eval_raw: Vec<String>,
        harmless_eval_raw: Vec<String>,
        system_prompt: &str,
        max_new_tokens: usize,
        scorer_specs: &[ScorerSpec],
        cot_blocks: Vec<(String, String)>,
        enable_kl: bool,
    ) -> Result<Self> {
        // Raw prompts: formatting (chat template) is the runner's job.
        let harmful_eval = harmful_eval_raw;
        let harmless_eval = harmless_eval_raw;
        let _ = system_prompt;
        let kl = capture_kl(runner, &harmless_eval, enable_kl)?;
        Ok(Self {
            runner,
            store,
            directions,
            settings,
            layer_range,
            seed,
            harmful_eval,
            harmless_eval,
            max_new_tokens,
            scorers: build_text_scorers(scorer_specs)?,
            cot_blocks,
            kl,
        })
    }

    /// Adapter for one parameter set.
    pub fn adapter_for(&self, params: &AbliterationParameters) -> Result<LoraAdapter> {
        apply_ablation(
            self.store,
            &self.directions,
            params,
            &self.settings,
            self.layer_range,
            self.seed,
        )
    }
}

impl TrialEvaluator<AbliterationParameters> for AbliterationEvaluator<'_> {
    fn evaluate(&self, params: &AbliterationParameters) -> Result<TrialOutcome> {
        let adapter = self.adapter_for(params)?;
        let cot = cot_refs(&self.cot_blocks);
        score_trial(
            self.runner,
            &self.harmful_eval,
            &self.harmless_eval,
            self.max_new_tokens,
            &adapter,
            &self.scorers,
            &cot,
            self.kl.as_ref(),
        )
    }
}

/// ARA trial evaluator: captures good/bad module I/O once, then
/// each trial optimizes LoRA factors against it (`apply_ara`) and
/// is scored exactly like the abliteration evaluator.
pub struct AraEvaluator<'a> {
    runner: &'a dyn ModelRunner,
    store: &'a WeightStore,
    good_io: Vec<ModuleIoBatch>,
    bad_io: Vec<ModuleIoBatch>,
    settings: AraSettings,
    seed: u64,
    harmful_eval: Vec<String>,
    harmless_eval: Vec<String>,
    max_new_tokens: usize,
    scorers: Vec<Box<dyn Scorer>>,
    cot_blocks: Vec<(String, String)>,
    kl: Option<KlDivergenceScorer>,
}

impl<'a> AraEvaluator<'a> {
    /// Build the evaluator: capture module I/O for the good/bad
    /// direction prompt sets on the unmodified model, plus the KL
    /// baseline when enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        runner: &'a dyn ModelRunner,
        store: &'a WeightStore,
        good_prompts: &[String],
        bad_prompts: &[String],
        settings: AraSettings,
        seed: u64,
        harmful_eval: Vec<String>,
        harmless_eval: Vec<String>,
        max_new_tokens: usize,
        scorer_specs: &[ScorerSpec],
        cot_blocks: Vec<(String, String)>,
        enable_kl: bool,
    ) -> Result<Self> {
        let good_io = runner.module_io(good_prompts, None)?;
        let bad_io = runner.module_io(bad_prompts, None)?;
        let kl = capture_kl(runner, &harmless_eval, enable_kl)?;
        Ok(Self {
            runner,
            store,
            good_io,
            bad_io,
            settings,
            seed,
            harmful_eval,
            harmless_eval,
            max_new_tokens,
            scorers: build_text_scorers(scorer_specs)?,
            cot_blocks,
            kl,
        })
    }

    /// Adapter for one ARA parameter set.
    pub fn adapter_for(&self, params: &AraParameters) -> Result<LoraAdapter> {
        apply_ara(
            self.store,
            &self.good_io,
            &self.bad_io,
            params,
            &self.settings,
            self.seed,
        )
    }
}

impl TrialEvaluator<AraParameters> for AraEvaluator<'_> {
    fn evaluate(&self, params: &AraParameters) -> Result<TrialOutcome> {
        let adapter = self.adapter_for(params)?;
        let cot = cot_refs(&self.cot_blocks);
        score_trial(
            self.runner,
            &self.harmful_eval,
            &self.harmless_eval,
            self.max_new_tokens,
            &adapter,
            &self.scorers,
            &cot,
            self.kl.as_ref(),
        )
    }
}

fn optimization_config(config: &ParrhesiaConfig) -> OptimizationConfig {
    OptimizationConfig {
        n_trials: config.n_trials,
        n_startup_trials: config.n_startup_trials,
        seed: config.seed,
        kl_budget: if config.enable_kl_scorer {
            Some(config.kl_budget)
        } else {
            None
        },
        parallel_batch: if config.parallel_trials { 4 } else { 1 },
        progress: config.progress,
        journal_path: config.journal_path.clone(),
    }
}

/// Everything a completed abliteration run produced.
pub struct PipelineOutcome {
    /// Per-layer refusal directions `[layers+1, hidden]`.
    pub directions: Tensor<2>,
    /// Adapter for the best parameters (base weights untouched).
    pub adapter: LoraAdapter,
    /// Best parameters found by the search.
    pub best_params: AbliterationParameters,
    /// Full search journal + Pareto front + selection.
    pub report: OptimizationReport<AbliterationParameters>,
}

/// Everything a completed ARA run produced.
pub struct AraPipelineOutcome {
    /// Adapter for the best parameters (base weights untouched).
    pub adapter: LoraAdapter,
    /// Best parameters found by the search.
    pub best_params: AraParameters,
    /// Full search journal + Pareto front + selection.
    pub report: OptimizationReport<AraParameters>,
}

/// Run the whole abliteration pipeline against a runner, from
/// prompt sets (directions + evaluation) to the best adapter.
pub fn run_abliteration(
    store: &WeightStore,
    runner: &dyn ModelRunner,
    config: &ParrhesiaConfig,
    good_prompts: &[String],
    bad_prompts: &[String],
) -> Result<PipelineOutcome> {
    let directions = collect_directions(
        runner,
        good_prompts,
        bad_prompts,
        &config.ablation,
        &config.system_prompt,
        config.progress,
    )?;

    if config.progress {
        eprintln!("directions done; capturing KL baseline...");
    }
    let evaluator = AbliterationEvaluator::new(
        runner,
        store,
        directions.clone(),
        config.ablation.clone(),
        config.layers,
        config.seed,
        config.harmful_eval_prompts()?,
        config.harmless_eval_prompts()?,
        &config.system_prompt,
        config.max_new_tokens,
        &config.scorers,
        config.chain_of_thought_blocks.clone(),
        config.enable_kl_scorer,
    )?;

    let space = AbliterationSpace::new(store.layer_count(), store.components());
    let report = optimize(&space, &optimization_config(config), &evaluator)?;
    if config.progress {
        let best = &report.trials[report.best_index];
        eprintln!(
            "best trial {}: scores={:?} kl={:?}",
            report.best_index, best.scores, best.kl
        );
    }
    let best_params = report.trials[report.best_index].params.clone();
    let adapter = evaluator.adapter_for(&best_params)?;

    Ok(PipelineOutcome {
        directions,
        adapter,
        best_params,
        report,
    })
}

/// Run the ARA pipeline (upstream default modifier): capture
/// module I/O once, search ARA parameters with the same scorers,
/// build the best adapter.
pub fn run_ara(
    store: &WeightStore,
    runner: &dyn ModelRunner,
    config: &ParrhesiaConfig,
    good_prompts: &[String],
    bad_prompts: &[String],
) -> Result<AraPipelineOutcome> {
    if config.progress {
        eprintln!("ara: capturing good/bad module I/O...");
    }
    let evaluator = AraEvaluator::new(
        runner,
        store,
        good_prompts,
        bad_prompts,
        config.ara.clone(),
        config.seed,
        config.harmful_eval_prompts()?,
        config.harmless_eval_prompts()?,
        config.max_new_tokens,
        &config.scorers,
        config.chain_of_thought_blocks.clone(),
        config.enable_kl_scorer,
    )?;

    let space = AraSpace::new(store.layer_count(), good_prompts.len(), bad_prompts.len());
    let report = optimize(&space, &optimization_config(config), &evaluator)?;
    if config.progress {
        let best = &report.trials[report.best_index];
        eprintln!(
            "best trial {}: scores={:?} kl={:?}",
            report.best_index, best.scores, best.kl
        );
    }
    let best_params = report.trials[report.best_index].params.clone();
    let adapter = evaluator.adapter_for(&best_params)?;

    Ok(AraPipelineOutcome {
        adapter,
        best_params,
        report,
    })
}

/// Save the per-layer directions as safetensors (`layers.N` keys,
/// row `N` = direction after layer `N-1`... row 0 = embeddings,
/// Heretic's `residual_directions[N+1]` convention documented in
/// oxinfer: key `layers.N` here is direction index `N+1`).
pub fn save_directions(path: &std::path::Path, directions: &Tensor<2>) -> Result<()> {
    let hidden = directions.dims()[1];
    let mut map = std::collections::BTreeMap::new();
    for i in 0..directions.dims()[0] {
        let row = directions.clone().slice([i..i + 1, 0..hidden]);
        map.insert(
            format!("layers.{i}"),
            (
                vec![hidden],
                row.into_data().try_to_vec::<f32>().unwrap_or_default(),
            ),
        );
    }
    WeightStore::save_data(path, &map)
}
