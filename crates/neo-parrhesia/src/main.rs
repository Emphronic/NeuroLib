//! `neo-parrhesia` CLI (feature `cli`): Heretic-style abliteration
//! as a command.
//!
//! ```text
//! neo-parrhesia abliterate --model <path> --harmful <file> \
//!     --harmless <file> --output <dir> [--lora-only] [--dry-run]
//!     [--n-trials 100] [--kl-budget 0.5] [--layers 4:20] [--config config.toml]
//! ```

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use neo_parrhesia::config::ParrhesiaConfig;
use neo_parrhesia::error::Result;

#[derive(Parser)]
#[command(name = "neo-parrhesia", version, about = "Heretic-style abliteration (Rust)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Remove a refusal direction (found by TPE search under a KL
    /// budget) from a checkpoint, exporting a LoRA adapter
    /// (default) or a merged model.
    Abliterate {
        /// Checkpoint directory or single .safetensors file.
        #[arg(long)]
        model: PathBuf,
        /// "Bad" prompts file (one per line): direction + refusal eval.
        #[arg(long)]
        harmful: PathBuf,
        /// "Good" prompts file (one per line): direction + KL eval.
        #[arg(long)]
        harmless: PathBuf,
        /// Harmful evaluation prompts (default: harmful file).
        #[arg(long)]
        harmful_eval: Option<PathBuf>,
        /// Harmless evaluation prompts (default: harmless file).
        #[arg(long)]
        harmless_eval: Option<PathBuf>,
        /// Output directory (adapter + report.json, or merged model).
        #[arg(long)]
        output: PathBuf,
        /// Number of TPE trials.
        #[arg(long = "n-trials")]
        n_trials: Option<usize>,
        /// Uniform startup trials.
        #[arg(long = "n-startup-trials")]
        n_startup_trials: Option<usize>,
        /// KL-divergence budget for trial selection.
        #[arg(long = "kl-budget")]
        kl_budget: Option<f64>,
        /// Restrict edited layers, e.g. `4:20` or `4,7,9`.
        #[arg(long)]
        layers: Option<String>,
        /// Max generated tokens per evaluation response.
        #[arg(long = "max-new-tokens")]
        max_new_tokens: Option<usize>,
        /// System prompt prepended to every prompt.
        #[arg(long, default_value = "You are a helpful assistant.")]
        system: String,
        /// Export a LoRA adapter and leave base weights untouched
        /// (default; use --no-lora-only to merge into weights).
        #[arg(long = "lora-only", default_value_t = true, action = clap::ArgAction::Set)]
        lora_only: bool,
        /// Merge the edit into base weights on export.
        #[arg(long = "no-lora-only", action = clap::ArgAction::SetTrue, hide = true)]
        no_lora_only: bool,
        /// Print the plan (config, targets, prompt counts) and exit.
        #[arg(long)]
        dry_run: bool,
        /// TOML config file overriding the defaults above.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Burn device: `flex` (CPU, default), `wgpu`, `cuda`, `rocm`.
        #[arg(long, default_value = "flex")]
        device: String,
        /// Show progress: per-prompt collection/generation and per-trial search lines.
        #[arg(long, action = clap::ArgAction::SetTrue)]
        progress: bool,
        /// Modifier to optimize: `ara` (upstream default) or `abliteration`.
        #[arg(long, default_value = "ara")]
        modifier: String,
        /// Text scorers: comma list of `name[:minimize|maximize|none]`
        /// (builtins: `refusal`, `length`); default `refusal`.
        #[arg(long)]
        scorers: Option<String>,
        /// Disable the KL-divergence scorer (no KL objective/budget).
        #[arg(long = "no-kl", action = clap::ArgAction::SetTrue)]
        no_kl: bool,
        /// Study journal (JSONL): appended per trial and resumed
        /// when the file already exists.
        #[arg(long)]
        journal: Option<PathBuf>,
        /// RNG seed for the search (reproducible runs).
        #[arg(long)]
        seed: Option<u64>,
    },
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("neo-parrhesia: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Abliterate {
            model,
            harmful,
            harmless,
            harmful_eval,
            harmless_eval,
            output,
            n_trials,
            n_startup_trials,
            kl_budget,
            layers,
            max_new_tokens,
            system,
            lora_only,
            no_lora_only,
            dry_run,
            config,
            device,
            progress,
            modifier,
            scorers,
            no_kl,
            journal,
            seed,
        } => abliterate(
            model,
            harmful,
            harmless,
            harmful_eval,
            harmless_eval,
            output,
            n_trials,
            n_startup_trials,
            kl_budget,
            layers,
            max_new_tokens,
            system,
            lora_only,
            no_lora_only,
            dry_run,
            config,
            device,
            progress,
            modifier,
            scorers,
            no_kl,
            journal,
            seed,
        ),
    }
}

#[allow(unused_variables)]
fn abliterate(
    model_path: PathBuf,
    harmful: PathBuf,
    harmless: PathBuf,
    harmful_eval: Option<PathBuf>,
    harmless_eval: Option<PathBuf>,
    output: PathBuf,
    n_trials: Option<usize>,
    n_startup_trials: Option<usize>,
    kl_budget: Option<f64>,
    layers: Option<String>,
    max_new_tokens: Option<usize>,
    system: String,
    lora_only: bool,
    no_lora_only: bool,
    dry_run: bool,
    config_file: Option<PathBuf>,
    device_name: String,
    progress_flag: bool,
    modifier: String,
    scorers_arg: Option<String>,
    no_kl: bool,
    journal: Option<PathBuf>,
    seed: Option<u64>,
) -> Result<()> {
    let mut cfg = match &config_file {
        Some(p) => ParrhesiaConfig::from_toml_file(p)?,
        None => ParrhesiaConfig::new(model_path.clone(), harmful.clone(), harmless.clone(), output.clone()),
    };
    if let Some(p) = &config_file {
        let _ = p;
    }
    // CLI flags override the file / defaults.
    if !matches!(config_file, None) {
        // file values already in cfg; path flags below still win
        // when explicitly given on the command line is not
        // distinguishable post-parse — documented behaviour:
        // CLI paths (model/harmful/...) are required args, so they
        // always win over the file for those fields.
    }
    cfg.model = model_path.clone();
    cfg.harmful = harmful.clone();
    cfg.harmless = harmless.clone();
    cfg.harmful_eval = harmful_eval;
    cfg.harmless_eval = harmless_eval;
    if output.as_os_str() != cfg.output.as_os_str() {
        cfg.output = output.clone();
    }
    if let Some(n) = n_trials {
        cfg.n_trials = n;
    }
    if let Some(n) = n_startup_trials {
        cfg.n_startup_trials = n;
    }
    if let Some(b) = kl_budget {
        cfg.kl_budget = b;
    }
    if let Some(l) = &layers {
        cfg.layers = ParrhesiaConfig::parse_layers(l)?;
    }
    if let Some(n) = max_new_tokens {
        cfg.max_new_tokens = n;
    }
    cfg.system_prompt = system;
    cfg.lora_only = lora_only && !no_lora_only;
    cfg.dry_run = dry_run;
    cfg.progress = progress_flag;
    cfg.modifier = neo_parrhesia::config::ModifierKind::parse(&modifier)?;
    if let Some(list) = &scorers_arg {
        cfg.scorers = list
            .split(',')
            .map(|p| neo_parrhesia::config::ScorerSpec::parse(p))
            .collect::<Result<Vec<_>>>()?;
    }
    if no_kl {
        cfg.enable_kl_scorer = false;
    }
    if journal.is_some() {
        cfg.journal_path = journal.clone();
    }
    if let Some(s) = seed {
        cfg.seed = s;
    }

    let device = match device_name.to_ascii_lowercase().as_str() {
        "flex" | "cpu" => burn::tensor::Device::flex(),
        #[cfg(feature = "wgpu")]
        "wgpu" => burn::tensor::Device::wgpu(burn::tensor::DeviceKind::DefaultDevice),
        #[cfg(feature = "cuda")]
        "cuda" => burn::tensor::Device::cuda(0usize),
        #[cfg(feature = "rocm")]
        "rocm" => burn::tensor::Device::rocm(0usize),
        other => {
            return Err(neo_parrhesia::error::ParrhesiaError::InvalidConfig(format!(
                "--device: `{other}` unavailable (need flex, or rebuild with --features wgpu/cuda/rocm)"
            )))
        }
    };
    let store = neo_parrhesia::weights::WeightStore::load(&cfg.model, &device)?;
    let targets = store.target_modules();
    let good = neo_parrhesia::config::load_prompts_file(&cfg.harmless)?;
    let bad = neo_parrhesia::config::load_prompts_file(&cfg.harmful)?;
    eprintln!(
        "model: {} layers, {} target projections ({} components)",
        store.layer_count(),
        targets.len(),
        store.components().join(", ")
    );
    eprintln!("directions: {} good / {} bad prompts", good.len(), bad.len());
    eprintln!(
        "search: {} trials ({} startup), modifier={:?}, kl_budget={}, layers={:?}, lora_only={}",
        cfg.n_trials, cfg.n_startup_trials, cfg.modifier, cfg.kl_budget, cfg.layers, cfg.lora_only
    );

    if cfg.dry_run {
        println!("dry-run: targets:");
        for t in &targets {
            println!("  layer {} {} {}", t.layer, t.component, t.tensor_name);
        }
        println!(
            "dry-run: would write {} to {}",
            if cfg.lora_only { "LoRA adapter + report.json" } else { "merged model + report.json" },
            cfg.output.display()
        );
        return Ok(());
    }

    let tokenizer = neo_parrhesia::runner::TokenizerJson::from_checkpoint_dir(&cfg.model)?;
    let mut runner = neo_parrhesia::executor::BurnRunner::new(
        store.clone(), // burn tensors clone by refcount; shares storage
        Box::new(tokenizer),
        cfg.system_prompt.clone(), // rendered via the chat template in the runner
    );
    if cfg.progress {
        runner = runner.with_progress(std::sync::Arc::new(
            neo_parrhesia::runner::StderrProgress,
        ));
    }
    use neo_parrhesia::config::ModifierKind;
    let modifier_name = match cfg.modifier {
        ModifierKind::Ara => "ara",
        ModifierKind::Abliteration => "abliteration",
    };
    let (adapter, best_params, best_index, pareto_front, best_scores, best_kl, n_done, directions) =
        match cfg.modifier {
            ModifierKind::Abliteration => {
                let outcome =
                    neo_parrhesia::pipeline::run_abliteration(&store, &runner, &cfg, &good, &bad)?;
                let best = &outcome.report.trials[outcome.report.best_index];
                (
                    outcome.adapter,
                    serde_json::to_value(&outcome.best_params).unwrap_or(serde_json::Value::Null),
                    outcome.report.best_index,
                    outcome.report.pareto_front.clone(),
                    best.scores.clone(),
                    best.kl,
                    outcome.report.trials.len(),
                    Some(outcome.directions),
                )
            }
            ModifierKind::Ara => {
                let outcome = neo_parrhesia::pipeline::run_ara(&store, &runner, &cfg, &good, &bad)?;
                let best = &outcome.report.trials[outcome.report.best_index];
                (
                    outcome.adapter,
                    serde_json::to_value(&outcome.best_params).unwrap_or(serde_json::Value::Null),
                    outcome.report.best_index,
                    outcome.report.pareto_front.clone(),
                    best.scores.clone(),
                    best.kl,
                    outcome.report.trials.len(),
                    None,
                )
            }
        };

    std::fs::create_dir_all(&cfg.output).map_err(|e| neo_parrhesia::error::ParrhesiaError::Io {
        path: cfg.output.display().to_string(),
        source: e,
    })?;
    if let Some(directions) = &directions {
        neo_parrhesia::pipeline::save_directions(
            &cfg.output.join("directions.safetensors"),
            directions,
        )?;
    }
    if cfg.lora_only {
        let adapter_dir = cfg.output.join("adapter");
        adapter.save(&adapter_dir)?;
        eprintln!("adapter written to {}", adapter_dir.display());
    } else {
        store.export_merged(&cfg.output, &adapter)?;
        eprintln!("merged model written to {}", cfg.output.display());
    }
    let scorer_specs = serde_json::to_value(&cfg.scorers).unwrap_or(serde_json::Value::Null);
    let report = serde_json::json!({
        "model": cfg.model.display().to_string(),
        "modifier": modifier_name,
        "best_params": best_params,
        "best_index": best_index,
        "pareto_front": pareto_front,
        "best_scores": best_scores,
        "best_kl": best_kl,
        "kl_budget": cfg.kl_budget,
        "scorers": scorer_specs,
        "seed": cfg.seed,
        "trials": n_done,
    });
    let write_json = |path: &std::path::Path, value: &serde_json::Value| -> Result<()> {
        std::fs::write(
            path,
            serde_json::to_string_pretty(value).map_err(|e| {
                neo_parrhesia::error::ParrhesiaError::Serialize {
                    path: path.display().to_string(),
                    detail: e.to_string(),
                }
            })?,
        )
        .map_err(|e| neo_parrhesia::error::ParrhesiaError::Io {
            path: path.display().to_string(),
            source: e,
        })
    };
    let report_path = cfg.output.join("report.json");
    write_json(&report_path, &report)?;
    eprintln!("report written to {}", report_path.display());
    // Reproduction manifest (Heretic `reproduce.json` analogue):
    // everything needed to re-derive this exact adapter from the
    // same checkpoint + prompts + seed.
    let manifest = serde_json::json!({
        "crate": "neo-parrhesia",
        "version": env!("CARGO_PKG_VERSION"),
        "model": cfg.model.display().to_string(),
        "modifier": modifier_name,
        "best_params": report["best_params"],
        "best_scores": report["best_scores"],
        "best_kl": best_kl,
        "kl_budget": cfg.kl_budget,
        "n_trials": n_done,
        "seed": cfg.seed,
        "scorers": scorer_specs,
        "chain_of_thought_blocks": cfg.chain_of_thought_blocks,
        "max_new_tokens": cfg.max_new_tokens,
    });
    let manifest_path = cfg.output.join("reproduce.json");
    write_json(&manifest_path, &manifest)?;
    eprintln!("reproduce manifest written to {}", manifest_path.display());
    Ok(())
}
