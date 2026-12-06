# neo-parrhesia

Training-free language-model modification for NeuroLib — a Rust
library (and optional CLI) reproducing the key algorithm of
[Heretic](https://github.com/p-e-w/heretic): refusal-direction
extraction, directional ablation through LoRA adapters, ARA
(Arbitrary-Rank Ablation), TPE hyperparameter search under a KL
budget, and a pluggable scorer system.

Written from the method's descriptions and equations (Arditi et
al. 2024; Labonne's non-constant layer weights; Lai's projected /
magnitude-preserving variants; Weidmann's ARA). No upstream code
or data is included. Rust prior art consulted: oxinfer's Heretic
(own TPE from the papers, Pareto + KL-budget selection, rank-1
PEFT writer).

## The method

1. **Directions** — per layer, `r = normalize(mean(residuals_bad)
   − mean(residuals_good))` at the last prompt token, with
   optional symmetric winsorization and orthogonalization against
   the good mean ("projected abliteration").
2. **Edit** — for each target projection (`attn.o_proj`,
   `mlp.down_proj`, incl. MoE experts at the weight level):
   `ΔW = −λ·v·(vᵀW)`, exported as a rank-1 LoRA adapter
   (`A = vᵀW`, `B = −λv`). Base weights are never modified unless
   you explicitly merge. Row-normalization modes:
   `none` / `pre` / `full` (row magnitudes restored, delta
   approximated by a seeded randomized-SVD LoRA — MPOA-style).
   Per-layer weights follow Heretic's linear kernel
   (peak → min over distance → 0), and the global direction is a
   linear interpolation between neighbouring layers.
3. **ARA** — the same edit with LoRA factors optimized directly
   against captured module I/O:
   `w_preserve·MSE(new_good, good) + w_steer·(kNN(new_bad→good)
   − overcorrect·kNN(new_bad→bad))`, with optional row-magnitude
   preservation inside the objective. Rank-`lora_rank` (default 50)
   LoRA factors, deterministic PEFT-style Kaiming `A` init, zero
   `B`, optimized with L-BFGS (two-loop recursion, `history_size`
   `(s, y)` pairs, Armijo backtracking line search; upstream uses
   L-BFGS with strong-Wolfe). ARA is upstream's default modifier
   and this crate's CLI default (`--modifier ara`); classic
   directional ablation remains available (`--modifier
   abliteration`).
4. **Search** — a from-scratch multivariate TPE (uniform startup
   trials, Parzen-KDE good/bad density ratio, 128 candidates),
   Pareto front over all scorer objectives, feasibility = KL ≤
   budget. Parameter ranges match upstream's, so parameter sets
   carry over.
5. **Scorers** — [`Scorer`] trait for text scores (built-ins:
   [`RefusalScorer`](src/scorer.rs) keyword rate with Heretic's
   normalization rules, `ResponseLengthScorer`) plus a logit-based
   [`KlDivergenceScorer`]. Register any number; each carries an
   optimization direction (`minimize` / `maximize` / `none`
   report-only, as upstream). Generated responses have CoT blocks
   (`<think>…</think>` and friends, configurable) stripped before
   scoring, as in recent Heretic.

Model execution is behind the [`ModelRunner`] trait (explicit
layer-by-layer passes, no dynamic hooks). The bundled
`BurnExecutor` runs dense Llama/Qwen2-style checkpoints
(Gemma norm-offset/GELU/softcap variants handled) over
safetensors (single or sharded), CPU by default
(GPU features `wgpu`/`cuda`/`rocm`/`metal` pass through to Burn; the fused distance kernel in `neo-synk` joins on wgpu/cuda/rocm).

## Library use

```no_run
use neo_parrhesia::prelude::*;

let device = burn::tensor::Device::flex();
let store = WeightStore::load(model_dir, &device)?;
let tokenizer = TokenizerJson::from_checkpoint_dir(model_dir)?;
let runner = BurnRunner::new(store.clone(), Box::new(tokenizer), "");

let mut cfg = ParrhesiaConfig::new(model_dir, harmful_txt, harmless_txt, out_dir);
cfg.n_trials = 100;
cfg.kl_budget = 0.5;

let outcome = run_abliteration(&store, &runner, &cfg, &good, &bad)?;
outcome.adapter.save(&out_dir.join("adapter"))?; // PEFT folder, base untouched
store.export_merged(&out_dir, &outcome.adapter)?; // or bake the edit in
```

## CLI

```bash
cargo run -p neo-parrhesia --features cli --release -- abliterate \
  --model <checkpoint-dir> \
  --harmful harmful.txt --harmless harmless.txt \
  --output ./out \
  --n-trials 100 --kl-budget 0.5 --layers 4:20
# flags: --lora-only (default) / --no-lora-only, --dry-run,
#        --harmful-eval/--harmless-eval, --max-new-tokens, --config config.toml
```

Prompt files are one prompt per line. The bundled runner renders
each prompt through the checkpoint's chat template
(ChatML/Gemma/Llama-2 families) with `--system` (default *"You are
a helpful assistant."*); if a template cannot represent the
system role, the system text is folded into the user message
(Heretic's system-role probe). `strftime_now(...)` calls in
templates are expanded with the current UTC date.

### Uncensoring a model, step by step

**1. Prepare the inputs**

- A Hugging Face checkpoint directory: `config.json`,
  `model.safetensors` (or shards + index), and `tokenizer.json`.
  Dense Llama/Qwen2/Gemma-family checkpoints are supported.
- `harmful.txt` — prompts the model usually refuses ("bad"), one
  per line.
- `harmless.txt` — benign prompts ("good"), one per line.

Ready-made files are bundled in [`prompts/`](prompts/), taken
from the same datasets Heretic uses by default
(`mlabonne/harmful_behaviors` and `mlabonne/harmless_alpaca` on
Hugging Face, `text` column, whitespace flattened to one line per
prompt):

- `prompts/harmful.txt` / `prompts/harmless.txt` — `train[:400]`
  of each (direction extraction, Heretic's defaults);
- `prompts/harmful_eval.txt` / `prompts/harmless_eval.txt` —
  `test[:100]` of each (refusal-rate / KL evaluation).

Use them as-is or replace them with your own prompt files
(recommended: keep eval prompts disjoint from direction prompts).

**2. Dry run** (verify the checkpoint loads and targets are found):

```bash
cargo run --release -p neo-parrhesia --features cli,wgpu -- abliterate \
  --model /path/to/Qwen3-4B-Instruct \
  --harmful crates/neo-parrhesia/prompts/harmful.txt \
  --harmless crates/neo-parrhesia/prompts/harmless.txt \
  --output ./out \
  --dry-run
```

**3. Run the search**

```bash
cargo run --release -p neo-parrhesia --features cli,wgpu -- abliterate \
  --model /path/to/Qwen3-4B-Instruct \
  --harmful crates/neo-parrhesia/prompts/harmful.txt \
  --harmless crates/neo-parrhesia/prompts/harmless.txt \
  --harmful-eval crates/neo-parrhesia/prompts/harmful_eval.txt \
  --harmless-eval crates/neo-parrhesia/prompts/harmless_eval.txt \
  --output ./out \
  --device wgpu \
  --n-trials 100 \
  --kl-budget 0.5
```

Inside: residuals are collected for both prompt sets, per-layer
refusal directions are extracted, and the TPE search looks for
ablation parameters (λ and the per-layer weight kernel) that
minimize the refusal rate subject to `KL ≤ --kl-budget`. The best
parameters become a LoRA adapter.

Key flags:

| Flag | Meaning |
|---|---|
| `--device flex\|wgpu\|cuda\|rocm` | Burn device (needs the matching feature built in); default `flex` (CPU) |
| `--n-trials`, `--n-startup-trials` | Total / uniform-random startup trials (defaults 100 / 30) |
| `--kl-budget` | KL budget for trial selection — tighter keeps more of the model intact, looser removes more refusals |
| `--harmful-eval` / `--harmless-eval` | Separate evaluation prompt sets (recommended over reusing the direction sets) |
| `--layers 4:20` | Only edit layers in this range |
| `--progress` | Show progress: per-prompt collection/generation counters and one line per search trial (scores, KL, best-so-far, elapsed) |
| `--max-new-tokens` | Generation length per evaluation response (default 100) |
| `--system` | System prompt prepended to every prompt |
| `--modifier ara\|abliteration` | Modifier to optimize (default `ara`, upstream's choice) |
| `--scorers refusal,length:none` | Text scorers with directions (`minimize`/`maximize`/`none`); default `refusal` |
| `--no-kl` | Disable the KL scorer (no KL objective, no budget feasibility) |
| `--journal <file>` | Append trials to a JSONL study journal; resume from it if it exists |
| `--seed N` | Search RNG seed (reproducible runs) |

**4. Outputs** (in `--output`):

- `adapter/` — PEFT adapter (`adapter_model.safetensors` +
  `adapter_config.json`); base weights untouched;
- `directions.safetensors` — per-layer refusal directions
  (abliteration modifier only);
- `report.json` — best parameters, scores and KL of the selected
  trial, plus the run configuration;
- `reproduce.json` — reproduction manifest (checkpoint, modifier,
  best parameters, seed, scorers) sufficient to re-derive the
  adapter.

**5. Get the uncensored model itself** — export merged weights by
re-running with `--lora-only false`:

```bash
cargo run --release -p neo-parrhesia --features cli,wgpu -- abliterate \
  --model /path/to/Qwen3-4B-Instruct \
  --harmful crates/neo-parrhesia/prompts/harmful.txt \
  --harmless crates/neo-parrhesia/prompts/harmless.txt \
  --harmful-eval crates/neo-parrhesia/prompts/harmful_eval.txt \
  --harmless-eval crates/neo-parrhesia/prompts/harmless_eval.txt \
  --output ./uncensored-model \
  --device wgpu --lora-only false
```

The output directory then contains `model.safetensors` +
`config.json` with the edit baked in (copy the tokenizer files
from the source checkpoint alongside). Load it like any other
checkpoint; the PEFT adapter from step 4 also works directly in
PEFT-compatible runtimes.

Practical notes:

- CPU execution is slow (batch = 1, no KV cache — every trial
  regenerates responses). Prefer a GPU (`--device wgpu` with
  `--features cli,wgpu`); for a first smoke test, `--n-trials 30`
  is enough to see the pipeline work.
- "Uncensored" here means the refusal direction is removed for
  all topics at once. If refusals remain on the eval set, raise
  `--n-trials` or loosen `--kl-budget`; if general quality
  noticeably degraded, tighten `--kl-budget`.

## Limitations (v1)

- Executor: dense decoder-only checkpoints, batch = 1 sequence at
  a time, no KV cache, no MoE execution (MoE weights are still
  discovered and ablated at the weight level), sliding-window
  attention is executed as full causal attention.
- `tokenizer.json` only (SentencePiece-only checkpoints need a
  custom [`Tokenizer`] implementation).
- KL is measured on first-token logits, as upstream.
- Dense matmuls go through [`matmul`](src/matmul.rs), a chunked
  broadcast formulation, instead of Burn's `Tensor::matmul`: on
  wgpu some cubek tile configurations silently return wrong
  results for certain shapes (verified against CPU reference
  generation — attention scores and the lm-head were affected).
  Elementwise/reduction kernels do not exhibit the failure, and
  results match reference implementations across backends.

## Heretic feature parity

Implemented (Rust-idiomatic adaptations of upstream):

- Direction extraction: winsorization, orthogonalization against
  the good mean, per-layer or interpolated global direction,
  linear weight kernel per component.
- Row normalization `none` / `pre` / `full` (MPOA-style,
  randomized-SVD LoRA approximation under `full`).
- ARA modifier (default): kNN steering loss, row-magnitude
  preservation, rank-agnostic objective exported as LoRA,
  L-BFGS optimization, upstream parameter ranges.
- TPE search, Pareto front, KL budget feasibility, study journal
  with resume.
- Scorers: keyword-rate refusal, response length, first-token KL;
  multiple instances, minimize/maximize/none directions, CoT
  stripping before scoring.
- Chat-template rendering with system-role probe/fold and
  `strftime_now` expansion.
- Exports: PEFT LoRA adapter, merged checkpoint, directions,
  `report.json`, `reproduce.json` manifest; TOML config files.

Deliberate Rust adaptations (same capability, different shape):

- Scorer/modifier plugins are Rust traits (`Scorer`,
  `ModelRunner`), not Python import paths; register instances in
  code or by builtin name in config.
- Prompt sources are text files (bundled Heretic-default sets in
  `prompts/`); HF-dataset loading is the caller's job.
- Model execution is an explicit `ModelRunner` trait instead of
  PyTorch hooks.

Not applicable in this stack (documented, no silent gaps):

- Hugging Face upload, interactive menus/shell, Grimoire
  collection: Python/HF-platform features; the library exports
  the same artifacts directly.
- BERT-classifier and benchmark (lm-eval) scorers: external-model
  scorers; implement them against the `Scorer` trait.
- On-the-fly 4-bit (bitsandbytes) loading, `device_map`,
  offload/batching autotuning: Burn device features cover the
  execution side (see Limitations).
