//! Hyperparameter search: a simplified multivariate TPE
//! (Tree-structured Parzen Estimator, Bergstra et al. 2011) in the
//! spirit of Optuna's sampler — uniform startup trials, then
//! candidate points sampled from a KDE fit to the *good* trials
//! (Pareto front over all objectives, restricted to KL-feasible
//! trials when any exist) and scored by the good/bad density
//! ratio. Written from scratch (the Rust ecosystem has no
//! Optuna-grade TPE; `argmin`/`cmaes` target continuous
//! optimization, not constrained multi-objective black-box
//! search), following the same design lessons as oxinfer's
//! sampler: seed-deterministic, journal-able points, same
//! parameter ranges as upstream so parameter sets carry over.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

use rand::{Rng, SeedableRng};
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};
use serde::de::DeserializeOwned;

use crate::ablation::AbliterationParameters;
use crate::ara::AraParameters;
use crate::direction::WeightDistribution;
use crate::error::{ParrhesiaError, Result};

// ---------------------------------------------------------------------
// Search space
// ---------------------------------------------------------------------

/// A decodable search space over unit-cube points `[0,1]^dim`.
pub trait SearchSpace: Send + Sync {
    /// Parameter type produced by decoding a point.
    type Param: Clone + Send + Sync;

    /// Dimensionality of the unit cube.
    fn dim(&self) -> usize;

    /// Map a unit point (each coordinate in `[0,1]`) to parameters.
    fn decode(&self, point: &[f64]) -> Self::Param;

    /// Inverse map (for journaling/restart): parameters → point.
    fn encode(&self, params: &Self::Param) -> Vec<f64>;
}

/// The Heretic `Abliteration.suggest_parameters` search space:
/// `direction_scope` (global/per-layer), `direction_index` in
/// `0.4L..0.9L`, and per component a `WeightDistribution` sampled
/// exactly as upstream (`max_weight` in `0.8..1.5` for attention,
/// `-0.25..1.5` clamped at 0 for the MLP — positive mass at exactly
/// 0 so the search can disable a component; `min_weight` sampled
/// as a fraction of `max_weight`).
#[derive(Debug, Clone)]
pub struct AbliterationSpace {
    last_layer_index: f64,
    components: Vec<String>,
}

impl AbliterationSpace {
    /// Space for a model with `layer_count` decoder layers and the
    /// given canonical components (from the weight store).
    pub fn new(layer_count: usize, components: Vec<String>) -> Self {
        Self {
            last_layer_index: (layer_count.saturating_sub(1)) as f64,
            components,
        }
    }

    fn lower_bound(component: &str) -> f64 {
        if component == "mlp.down_proj" {
            -0.25
        } else {
            0.8
        }
    }
}

fn unit(point: &[f64], i: usize) -> f64 {
    point.get(i).copied().unwrap_or(0.5).clamp(0.0, 1.0)
}

impl SearchSpace for AbliterationSpace {
    type Param = AbliterationParameters;

    fn dim(&self) -> usize {
        2 + 4 * self.components.len()
    }

    fn decode(&self, point: &[f64]) -> AbliterationParameters {
        let l = self.last_layer_index.max(0.0);
        let per_layer = unit(point, 0) >= 0.5;
        let direction_index = if per_layer {
            None
        } else {
            Some(0.4 * l + unit(point, 1) * (0.9 * l - 0.4 * l))
        };
        let mut weight_distributions = BTreeMap::new();
        for (i, component) in self.components.iter().enumerate() {
            let base = 2 + 4 * i;
            let lower = Self::lower_bound(component);
            let max_weight = (lower + unit(point, base) * (1.5 - lower)).max(0.0);
            let max_weight_position = 0.6 * l + unit(point, base + 1) * (l - 0.6 * l);
            let min_fraction = unit(point, base + 2);
            let dist_hi = (0.6 * l).max(1.0);
            let min_weight_distance = 1.0 + unit(point, base + 3) * (dist_hi - 1.0);
            weight_distributions.insert(
                component.clone(),
                WeightDistribution {
                    max_weight,
                    max_weight_position,
                    min_weight: min_fraction * max_weight,
                    min_weight_distance,
                },
            );
        }
        AbliterationParameters {
            direction_index,
            weight_distributions,
        }
    }

    fn encode(&self, params: &AbliterationParameters) -> Vec<f64> {
        let l = self.last_layer_index.max(0.0);
        let mut point = vec![0.5f64; self.dim()];
        point[0] = if params.direction_index.is_none() { 0.75 } else { 0.25 };
        if l > 0.0 {
            if let Some(idx) = params.direction_index {
                point[1] = ((idx - 0.4 * l) / (0.5 * l)).clamp(0.0, 1.0);
            }
        }
        for (i, component) in self.components.iter().enumerate() {
            let Some(wd) = params.weight_distributions.get(component) else {
                continue;
            };
            let base = 2 + 4 * i;
            let lower = Self::lower_bound(component);
            point[base] = ((wd.max_weight - lower) / (1.5 - lower)).clamp(0.0, 1.0);
            if l > 0.0 {
                point[base + 1] = ((wd.max_weight_position - 0.6 * l) / (0.4 * l)).clamp(0.0, 1.0);
            }
            point[base + 2] = if wd.max_weight > 0.0 {
                (wd.min_weight / wd.max_weight).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dist_hi = (0.6 * l).max(1.0);
            if dist_hi > 1.0 {
                point[base + 3] =
                    ((wd.min_weight_distance - 1.0) / (dist_hi - 1.0)).clamp(0.0, 1.0);
            }
        }
        point
    }
}

/// The Heretic ARA `suggest_parameters` search space:
/// `start_layer_index ∈ [0, L/2]`, `end_layer_index ∈ [L/2+1, L]`
/// (exclusive; never empty), preserve weight `[0,1]`, steer weight
/// log-uniform `[1e-4, 1]`, overcorrect weight `[0, 1.3]`,
/// `neighbor_count ∈ [1, min(15, n_good, n_bad)]`.
#[derive(Debug, Clone)]
pub struct AraSpace {
    layer_count: usize,
    max_neighbors: usize,
}

impl AraSpace {
    /// Space for a model with `layer_count` layers and good/bad
    /// module-I/O prompt counts (bounds `neighbor_count`).
    pub fn new(layer_count: usize, good_count: usize, bad_count: usize) -> Self {
        Self {
            layer_count,
            max_neighbors: 15.min(good_count).min(bad_count).max(1),
        }
    }
}

impl SearchSpace for AraSpace {
    type Param = AraParameters;

    fn dim(&self) -> usize {
        6
    }

    fn decode(&self, point: &[f64]) -> AraParameters {
        let l = self.layer_count.max(1);
        let half = l / 2;
        let start_layer_index = ((unit(point, 0) * (half as f64 + 1.0)) as usize).min(half);
        let end_span = (l - half).max(1);
        let end_layer_index =
            half + 1 + ((unit(point, 1) * end_span as f64) as usize).min(end_span - 1);
        let preserve_good_behavior_weight = unit(point, 2);
        let steer_bad_behavior_weight =
            (1e-4f64.ln() + unit(point, 3) * (0.0 - 1e-4f64.ln())).exp();
        let overcorrect_relative_weight = unit(point, 4) * 1.3;
        let neighbor_count =
            1 + ((unit(point, 5) * self.max_neighbors as f64) as usize).min(self.max_neighbors - 1);
        AraParameters {
            start_layer_index,
            end_layer_index,
            preserve_good_behavior_weight,
            steer_bad_behavior_weight,
            overcorrect_relative_weight,
            neighbor_count,
        }
    }

    fn encode(&self, params: &AraParameters) -> Vec<f64> {
        let l = self.layer_count.max(1);
        let half = l / 2;
        let end_span = (l - half).max(1) as f64;
        vec![
            ((params.start_layer_index as f64 + 0.5) / (half as f64 + 1.0)).clamp(0.0, 1.0),
            (((params.end_layer_index.saturating_sub(half + 1)) as f64 + 0.5) / end_span)
                .clamp(0.0, 1.0),
            params.preserve_good_behavior_weight.clamp(0.0, 1.0),
            ((params.steer_bad_behavior_weight.max(1e-4).ln() - 1e-4f64.ln())
                / (0.0 - 1e-4f64.ln()))
            .clamp(0.0, 1.0),
            (params.overcorrect_relative_weight / 1.3).clamp(0.0, 1.0),
            (((params.neighbor_count.saturating_sub(1)) as f64 + 0.5)
                / self.max_neighbors as f64)
            .clamp(0.0, 1.0),
        ]
    }
}

// ---------------------------------------------------------------------
// Trial evaluation / records
// ---------------------------------------------------------------------

/// Outcome of evaluating one trial (one parameter set).
#[derive(Debug, Clone, PartialEq)]
pub struct TrialOutcome {
    /// Named raw scores (refusal rate, KL, ...), as reported.
    pub scores: BTreeMap<String, f64>,
    /// Minimization-ready objective vector (maximize-scorers
    /// already negated by the evaluator). Fixed length per run.
    pub objectives: Vec<f64>,
    /// KL divergence from the unmodified model, if measured
    /// (feasibility = `kl <= kl_budget`).
    pub kl: Option<f64>,
}

impl TrialOutcome {
    /// Convenience constructor for single-objective evaluators.
    pub fn single(score_name: &str, value: f64) -> Self {
        let mut scores = BTreeMap::new();
        scores.insert(score_name.to_string(), value);
        Self {
            scores,
            objectives: vec![value],
            kl: None,
        }
    }
}

/// Black-box trial evaluator (model run under one parameter set).
pub trait TrialEvaluator<P>: Send + Sync {
    /// Evaluate parameters `P` (apply edit, generate, score).
    fn evaluate(&self, params: &P) -> Result<TrialOutcome>;
}

/// One journaled trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialRecord<P> {
    /// Trial index (0-based, in evaluation order).
    pub index: usize,
    /// Unit-cube point that produced the parameters.
    pub point: Vec<f64>,
    /// Decoded parameters.
    pub params: P,
    /// Raw named scores.
    pub scores: BTreeMap<String, f64>,
    /// Minimization objectives.
    pub objectives: Vec<f64>,
    /// KL divergence, if measured.
    pub kl: Option<f64>,
    /// Whether `kl <= kl_budget` (always true when no budget).
    pub feasible: bool,
}

/// Optimization result: full journal + selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationReport<P> {
    /// All trials, in order.
    pub trials: Vec<TrialRecord<P>>,
    /// Index of the selected best trial.
    pub best_index: usize,
    /// Pareto-front trial indices (over feasible trials when any
    /// feasible trial exists, else over all trials).
    pub pareto_front: Vec<usize>,
}

/// Optimizer configuration (Heretic `n_trials` /
/// `n_startup_trials` / seed + KL budget).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationConfig {
    /// Total number of trials.
    pub n_trials: usize,
    /// Uniform-random startup trials before TPE takes over.
    pub n_startup_trials: usize,
    /// RNG seed (the whole search is reproducible from it).
    pub seed: u64,
    /// KL-divergence budget; trials above it are infeasible.
    /// Selection prefers feasible trials.
    pub kl_budget: Option<f64>,
    /// Trials evaluated per TPE batch (1 = fully sequential;
    /// >1 only differs with feature `parallel`).
    #[serde(default = "default_one_usize")]
    pub parallel_batch: usize,
    /// Print one progress line per finished trial to stderr.
    #[serde(default)]
    pub progress: bool,
    /// Study journal (JSONL, one `TrialRecord` per line): appended
    /// after every trial; if the file exists when the search
    /// starts, its trials seed the sampler and are kept in the
    /// report (Heretic `study_checkpoint_dir` resume). `None` =
    /// in-memory only (the previous behavior).
    #[serde(default)]
    pub journal_path: Option<PathBuf>,
}

fn default_one_usize() -> usize {
    1
}

impl Default for OptimizationConfig {
    fn default() -> Self {
        Self {
            n_trials: 100,
            n_startup_trials: 30,
            seed: 0,
            kl_budget: Some(0.5),
            parallel_batch: 1,
            progress: false,
            journal_path: None,
        }
    }
}

// ---------------------------------------------------------------------
// TPE sampler
// ---------------------------------------------------------------------

fn pareto_indices(objectives: &[Vec<f64>], subset: &[usize]) -> Vec<usize> {
    let clean = |v: &Vec<f64>| -> Vec<f64> {
        v.iter()
            .map(|x| if x.is_nan() { f64::INFINITY } else { *x })
            .collect()
    };
    let mut front = Vec::new();
    for &i in subset {
        let oi = clean(&objectives[i]);
        let dominated = subset.iter().any(|&j| {
            if j == i {
                return false;
            }
            let oj = clean(&objectives[j]);
            oj.iter().zip(&oi).all(|(a, b)| a <= b)
                && oj.iter().zip(&oi).any(|(a, b)| a < b)
        });
        if !dominated {
            front.push(i);
        }
    }
    front
}

struct TpeSampler {
    rng: StdRng,
    dim: usize,
    startup: usize,
    points: Vec<Vec<f64>>,
    objectives: Vec<Vec<f64>>,
    feasible: Vec<bool>,
}

impl TpeSampler {
    fn new(dim: usize, startup: usize, seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            dim,
            startup,
            points: Vec::new(),
            objectives: Vec::new(),
            feasible: Vec::new(),
        }
    }

    fn observe(&mut self, point: Vec<f64>, objectives: Vec<f64>, feasible: bool) {
        self.points.push(point);
        self.objectives.push(objectives);
        self.feasible.push(feasible);
    }

    fn good_set(&self) -> Vec<usize> {
        let all: Vec<usize> = (0..self.points.len()).collect();
        let feasible_subset: Vec<usize> = all
            .iter()
            .copied()
            .filter(|&i| self.feasible[i])
            .collect();
        if feasible_subset.is_empty() {
            pareto_indices(&self.objectives, &all)
        } else {
            pareto_indices(&self.objectives, &feasible_subset)
        }
    }

    fn bandwidth(&self, idxs: &[usize]) -> f64 {
        let n = idxs.len().max(1) as f64;
        let h = 0.9 * n.powf(-1.0 / (self.dim as f64 + 4.0));
        h.clamp(0.02, 0.5)
    }

    fn log_pdf(&self, x: &[f64], idxs: &[usize], h: f64) -> f64 {
        if idxs.is_empty() {
            return f64::MIN;
        }
        // log Σ_j N(x; p_j, h²I) (per-dimension independent KDE)
        let mut sum = 0f64;
        for d in 0..self.dim {
            let mut s = 0f64;
            for &i in idxs {
                let z = (x[d] - self.points[i][d]) / h;
                s += (-0.5 * z * z).exp();
            }
            sum += (s / idxs.len() as f64).ln();
        }
        sum
    }

    fn suggest(&mut self) -> Vec<f64> {
        if self.points.len() < self.startup || self.points.is_empty() {
            return (0..self.dim).map(|_| self.rng.random::<f64>()).collect();
        }
        let good = self.good_set();
        let all: Vec<usize> = (0..self.points.len()).collect();
        let bad: Vec<usize> = all.iter().copied().filter(|i| !good.contains(i)).collect();
        if good.is_empty() || bad.is_empty() {
            return (0..self.dim).map(|_| self.rng.random::<f64>()).collect();
        }
        let h_good = self.bandwidth(&good);
        let h_bad = self.bandwidth(&bad);
        let mut best: Option<(f64, Vec<f64>)> = None;
        for _ in 0..128 {
            let center = self.points[good[self.rng.random_range(0..good.len())]].clone();
            let cand: Vec<f64> = center
                .iter()
                .map(|c| (c + normal(&mut self.rng) * h_good).clamp(0.0, 1.0))
                .collect();
            let score = self.log_pdf(&cand, &good, h_good) - self.log_pdf(&cand, &bad, h_bad);
            if best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
                best = Some((score, cand));
            }
        }
        best.expect("128 candidates sampled").1
    }
}

fn normal(rng: &mut StdRng) -> f64 {
    // Box-Muller
    let u1 = rng.random::<f64>().max(1e-12);
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

// ---------------------------------------------------------------------
// Optimize loop
// ---------------------------------------------------------------------

/// Run the TPE search: sample a point, decode, evaluate, journal,
/// repeat — in batches of `parallel_batch` (evaluated with rayon
/// under feature `parallel`). Trial `i` depends only on the seed,
/// `i`, and previous trials (batching aside), so a stopped search
/// can be continued by re-running with a larger `n_trials` and the
/// same seed *from scratch* deterministically.
pub fn optimize<S, E>(space: &S, config: &OptimizationConfig, evaluator: &E) -> Result<OptimizationReport<S::Param>>
where
    S: SearchSpace,
    E: TrialEvaluator<S::Param>,
    S::Param: Send + Sync + Serialize + DeserializeOwned,
{
    let mut sampler = TpeSampler::new(space.dim(), config.n_startup_trials, config.seed);
    let mut trials: Vec<TrialRecord<S::Param>> = Vec::new();
    // Resume: a pre-existing journal seeds the sampler and is kept
    // in the report; the search continues from trial `trials.len()`.
    // (The sampler RNG restarts from `config.seed`, so resumed
    // points differ from an uninterrupted run — journaling is for
    // fault tolerance, not bit-exact continuation.)
    if let Some(path) = &config.journal_path {
        if path.exists() {
            let text = std::fs::read_to_string(path).map_err(|e| ParrhesiaError::Io {
                path: path.display().to_string(),
                source: e,
            })?;
            for line in text.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let mut rec: TrialRecord<S::Param> = serde_json::from_str(line)
                    .map_err(|e| ParrhesiaError::load(path.display(), e))?;
                rec.index = trials.len();
                sampler.observe(rec.point.clone(), rec.objectives.clone(), rec.feasible);
                trials.push(rec);
            }
            if config.progress && !trials.is_empty() {
                eprintln!("search: resumed {} journaled trials from {}", trials.len(), path.display());
            }
        }
    }
    let batch = config.parallel_batch.max(1);
    let started = std::time::Instant::now();
    let mut best_primary: Option<f64> = None;
    if config.progress {
        eprintln!(
            "search: {} trials ({} startup), seed={}, kl_budget={:?}",
            config.n_trials, config.n_startup_trials, config.seed, config.kl_budget
        );
    }

    while trials.len() < config.n_trials {
        let this_batch = batch.min(config.n_trials - trials.len());
        let points: Vec<Vec<f64>> = (0..this_batch).map(|_| sampler.suggest()).collect();
        let params_list: Vec<S::Param> = points.iter().map(|p| space.decode(p)).collect();

        let outcomes: Vec<Result<TrialOutcome>> = evaluate_batch(evaluator, &params_list);

        for ((point, params), outcome) in points.into_iter().zip(params_list).zip(outcomes) {
            let outcome = outcome?;
            let feasible = match (outcome.kl, config.kl_budget) {
                (Some(kl), Some(budget)) => kl <= budget,
                _ => true,
            };
            sampler.observe(point.clone(), outcome.objectives.clone(), feasible);
            let record = TrialRecord {
                index: trials.len(),
                point,
                params,
                scores: outcome.scores,
                objectives: outcome.objectives,
                kl: outcome.kl,
                feasible,
            };
            if config.progress {
                if record.feasible
                    && let Some(primary) = record.objectives.first()
                {
                    let better = best_primary.map(|b| *primary < b).unwrap_or(true);
                    if better {
                        best_primary = Some(*primary);
                    }
                }
                let scores: Vec<String> = record
                    .scores
                    .iter()
                    .map(|(k, v)| format!("{k}={v:.4}"))
                    .collect();
                eprintln!(
                    "trial {}/{} {} kl={} feasible={} best={} elapsed={:.1}s",
                    record.index + 1,
                    config.n_trials,
                    scores.join(" "),
                    record.kl.map(|v| format!("{v:.4}")).unwrap_or_else(|| "-".into()),
                    record.feasible,
                    best_primary
                        .map(|v| format!("{v:.4}"))
                        .unwrap_or_else(|| "-".into()),
                    started.elapsed().as_secs_f64(),
                );
            }
            if let Some(path) = &config.journal_path {
                let mut f = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .map_err(|e| ParrhesiaError::Io {
                        path: path.display().to_string(),
                        source: e,
                    })?;
                let line = serde_json::to_string(&record).map_err(|e| {
                    ParrhesiaError::Serialize {
                        path: path.display().to_string(),
                        detail: e.to_string(),
                    }
                })?;
                writeln!(f, "{line}").map_err(|e| ParrhesiaError::Io {
                    path: path.display().to_string(),
                    source: e,
                })?;
            }
            trials.push(record);
        }
    }

    let all: Vec<usize> = (0..trials.len()).collect();
    let feasible_idx: Vec<usize> = all.iter().copied().filter(|&i| trials[i].feasible).collect();
    let pareto_source = if feasible_idx.is_empty() { &all } else { &feasible_idx };
    let objectives: Vec<Vec<f64>> = trials.iter().map(|t| t.objectives.clone()).collect();
    let pareto_front = pareto_indices(&objectives, pareto_source);

    let best_index = select_best(&trials, pareto_source);
    Ok(OptimizationReport {
        trials,
        best_index,
        pareto_front,
    })
}

fn evaluate_batch<P, E>(evaluator: &E, params: &[P]) -> Vec<Result<TrialOutcome>>
where
    P: Send + Sync,
    E: TrialEvaluator<P>,
{
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        if params.len() > 1 {
            return params.par_iter().map(|p| evaluator.evaluate(p)).collect();
        }
    }
    params.iter().map(|p| evaluator.evaluate(p)).collect()
}

/// Selection rule (oxinfer/Heretic-style): among feasible trials
/// (or all, if none feasible), lowest primary objective, then
/// lowest KL, then lowest objective sum. Returns a trial index.
pub fn select_best<P>(trials: &[TrialRecord<P>], candidates: &[usize]) -> usize {
    let key = |i: usize| -> (f64, f64, f64) {
        let t = &trials[i];
        let primary = t.objectives.first().copied().unwrap_or(f64::INFINITY);
        let primary = if primary.is_nan() { f64::INFINITY } else { primary };
        let kl = t.kl.unwrap_or(f64::INFINITY);
        let sum: f64 = t
            .objectives
            .iter()
            .map(|v| if v.is_nan() { f64::INFINITY } else { *v })
            .sum();
        (primary, kl, sum)
    };
    candidates
        .iter()
        .copied()
        .min_by(|&a, &b| key(a).partial_cmp(&key(b)).unwrap_or(std::cmp::Ordering::Equal))
        .expect("at least one trial")
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Quadratic;
    impl TrialEvaluator<[f64; 2]> for Quadratic {
        fn evaluate(&self, p: &[f64; 2]) -> Result<TrialOutcome> {
            let v = (p[0] - 0.3).powi(2) + (p[1] + 0.7).powi(2);
            Ok(TrialOutcome::single("loss", v))
        }
    }

    struct UnitSpace;
    impl SearchSpace for UnitSpace {
        type Param = [f64; 2];
        fn dim(&self) -> usize {
            2
        }
        fn decode(&self, point: &[f64]) -> [f64; 2] {
            [point[0] * 2.0 - 1.0, point[1] * 2.0 - 1.0]
        }
        fn encode(&self, p: &[f64; 2]) -> Vec<f64> {
            vec![(p[0] + 1.0) / 2.0, (p[1] + 1.0) / 2.0]
        }
    }

    #[test]
    fn tpe_beats_uniform_on_quadratic() {
        let cfg = OptimizationConfig {
            n_trials: 60,
            n_startup_trials: 10,
            seed: 7,
            kl_budget: None,
            parallel_batch: 1,
            progress: false,
            journal_path: None,
        };
        let report = optimize(&UnitSpace, &cfg, &Quadratic).unwrap();
        let best = &report.trials[report.best_index];
        let p = best.params;
        assert!((p[0] - 0.3).abs() < 0.35, "best {p:?} loss {}", best.objectives[0]);
        assert!((p[1] + 0.7).abs() < 0.35, "best {p:?}");
        assert_eq!(report.trials.len(), 60);
    }

    #[test]
    fn optimize_with_progress_runs() {
        let cfg = OptimizationConfig {
            n_trials: 3,
            n_startup_trials: 2,
            seed: 1,
            kl_budget: None,
            parallel_batch: 1,
            progress: true,
            journal_path: None,
        };
        let report = optimize(&UnitSpace, &cfg, &Quadratic).unwrap();
        assert_eq!(report.trials.len(), 3);
    }

    #[test]
    fn abliteration_space_decode_ranges() {
        let space = AbliterationSpace::new(32, vec!["attn.o_proj".into(), "mlp.down_proj".into()]);
        assert_eq!(space.dim(), 10);
        let p = space.decode(&[0.25, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5]);
        // L = 31, direction_index = 0.4*31 + 0.5*(0.9*31-0.4*31)
        let expect = 0.4 * 31.0 + 0.5 * (0.9 * 31.0 - 0.4 * 31.0);
        assert!((p.direction_index.unwrap() - expect).abs() < 1e-9);
        // mlp max_weight unit 0 → sampled -0.25 → clamped 0 (mass at 0)
        assert_eq!(p.weight_distributions["mlp.down_proj"].max_weight, 0.0);
        // per-layer scope
        let p2 = space.decode(&[0.75, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
        assert_eq!(p2.direction_index, None);
    }

    #[test]
    fn ara_space_decode_ranges_match_upstream() {
        let space = AraSpace::new(24, 400, 400);
        assert_eq!(space.dim(), 6);
        let lo = space.decode(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(lo.start_layer_index, 0);
        assert_eq!(lo.end_layer_index, 13); // L/2 + 1
        assert_eq!(lo.preserve_good_behavior_weight, 0.0);
        assert!((lo.steer_bad_behavior_weight - 1e-4).abs() < 1e-12);
        assert_eq!(lo.overcorrect_relative_weight, 0.0);
        assert_eq!(lo.neighbor_count, 1);
        let hi = space.decode(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(hi.start_layer_index, 12); // L/2
        assert_eq!(hi.end_layer_index, 24); // L
        assert_eq!(hi.preserve_good_behavior_weight, 1.0);
        assert!((hi.steer_bad_behavior_weight - 1.0).abs() < 1e-12);
        assert!((hi.overcorrect_relative_weight - 1.3).abs() < 1e-12);
        assert_eq!(hi.neighbor_count, 15);
        // neighbor_count bounded by prompt counts
        let small = AraSpace::new(24, 4, 400);
        assert_eq!(small.decode(&[0.5; 6]).neighbor_count <= 4, true);
        // encode/decode round-trip is stable at the ends
        let rt = space.decode(&space.encode(&hi));
        assert_eq!(rt.start_layer_index, hi.start_layer_index);
        assert_eq!(rt.end_layer_index, hi.end_layer_index);
        assert_eq!(rt.neighbor_count, hi.neighbor_count);
    }

    #[test]
    fn journal_resume_continues_search() {
        let path = std::env::temp_dir().join(format!(
            "neo-parrhesia-journal-test-{}.jsonl",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let mk = |n: usize| OptimizationConfig {
            n_trials: n,
            n_startup_trials: 2,
            seed: 3,
            kl_budget: None,
            parallel_batch: 1,
            progress: false,
            journal_path: Some(path.clone()),
        };
        let r1 = optimize(&UnitSpace, &mk(3), &Quadratic).unwrap();
        assert_eq!(r1.trials.len(), 3);
        let lines1 = std::fs::read_to_string(&path).unwrap();
        assert_eq!(lines1.lines().count(), 3);
        let r2 = optimize(&UnitSpace, &mk(5), &Quadratic).unwrap();
        assert_eq!(r2.trials.len(), 5);
        assert_eq!(r2.trials[0].objectives, r1.trials[0].objectives);
        assert_eq!(r2.trials[2].params, r1.trials[2].params);
        let lines2 = std::fs::read_to_string(&path).unwrap();
        assert_eq!(lines2.lines().count(), 5);
        let _ = std::fs::remove_file(&path);
    }
}
