//! Model execution abstraction.
//!
//! Heretic (Python) reaches into a Hugging Face model with hooks
//! and `output_hidden_states`. In Rust we make the pass explicit:
//! a [`ModelRunner`] runs prompts through the model layer by layer
//! and returns last-token residual activations, first-token logits
//! and generated text — optionally under a [`LoraAdapter`] (the
//! abliteration edit), without touching base weights.
//!
//! [`BurnExecutor`](crate::executor::BurnExecutor) is the
//! bundled implementation over a [`WeightStore`](crate::weights::WeightStore);
//! other engines (oxinfer-style, external inference pipelines,
//! remote runtimes) implement this trait against their own forward.

use burn::tensor::Tensor;

use crate::ablation::LoraAdapter;
use crate::error::Result;

/// Tokenizer abstraction for text-level runners. The bundled
/// executor works on token ids; `TokenizerJson` (feature
/// `tokenizer`) bridges HF `tokenizer.json` files.
pub trait Tokenizer: Send + Sync {
    /// Encode text to token ids (special tokens per the tokenizer's
    /// own post-processor).
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    /// Decode token ids back to text (skipping special tokens).
    fn decode(&self, ids: &[u32]) -> Result<String>;
    /// Render a single-turn chat (system + user + generation
    /// prompt) with this tokenizer's chat template, as Heretic
    /// does via `tokenizer.apply_chat_template`. `None` = no
    /// template support; runners fall back to plain
    /// `system\n\nuser` formatting ([`with_system`]).
    fn render_chat(&self, _system: &str, _user: &str) -> Result<Option<String>> {
        Ok(None)
    }
}

/// Render one chat turn for the common HF template families,
/// detected from the template text itself (the way Heretic's
/// probe-based system-role handling ends up interpolating):
/// ChatML (`<|im_start|>`, Qwen-style), Gemma
/// (`<start_of_turn>`, system folded into the first user turn),
/// and Llama-2 `[INST]` style. Unknown templates return `None`
/// (caller falls back to plain formatting).
/// Expand Jinja `strftime_now(fmt)` calls in a chat template with
/// the current UTC date/time (Heretic evaluates templates through
/// `apply_chat_template`, where `strftime_now` is wall-clock now).
/// Supports `%Y %m %d %H %M %S %%`; unknown specifiers are kept.
pub fn expand_strftime_now(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(pos) = rest.find("strftime_now(") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + "strftime_now(".len()..];
        let Some(end_quote) = after.find(['\'', '"']) else {
            out.push_str(&rest[pos..]);
            return out;
        };
        let quote = after.as_bytes()[end_quote] as char;
        let Some(close) = after[end_quote + 1..].find(quote) else {
            out.push_str(&rest[pos..]);
            return out;
        };
        let fmt = &after[end_quote + 1..end_quote + 1 + close];
        out.push_str(&format_strftime(fmt));
        let consumed = pos + "strftime_now(".len() + end_quote + 1 + close + 1;
        // skip closing paren if present
        let mut tail = &rest[consumed..];
        if let Some(stripped) = tail.strip_prefix(')') {
            tail = stripped;
        }
        rest = tail;
    }
    out.push_str(rest);
    out
}

fn format_strftime(fmt: &str) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = now.div_euclid(86_400);
    let secs = now.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    let (hh, mm, ss) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    let mut out = String::new();
    let mut chars = fmt.chars();
    while let Some(c) = chars.next() {
        if c == '%' {
            match chars.next() {
                Some('Y') => out.push_str(&format!("{y:04}")),
                Some('m') => out.push_str(&format!("{m:02}")),
                Some('d') => out.push_str(&format!("{d:02}")),
                Some('H') => out.push_str(&format!("{hh:02}")),
                Some('M') => out.push_str(&format!("{mm:02}")),
                Some('S') => out.push_str(&format!("{ss:02}")),
                Some('%') => out.push('%'),
                Some(other) => {
                    out.push('%');
                    out.push(other);
                }
                None => out.push('%'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Days since 1970-01-01 → civil (year, month, day), Hinnant's algorithm.
fn civil_from_days(z0: i64) -> (i64, u32, u32) {
    let z = z0 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100 + yoe / 400);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn render_chat_template(template: &str, system: &str, user: &str) -> Option<String> {
    let expanded = expand_strftime_now(template);
    let template = expanded.as_str();
    if template.contains("<|im_start|>") {
        let mut out = String::new();
        if !system.trim().is_empty() {
            out.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
        }
        out.push_str(&format!("<|im_start|>user\n{user}<|im_end|>\n"));
        out.push_str("<|im_start|>assistant\n");
        Some(out)
    } else if template.contains("<start_of_turn>") {
        let content = if system.trim().is_empty() {
            user.to_string()
        } else {
            format!("{system}\n\n{user}")
        };
        Some(format!(
            "<start_of_turn>user\n{content}<end_of_turn>\n<start_of_turn>model\n"
        ))
    } else if template.contains("[INST]") {
        let sys = if system.trim().is_empty() {
            String::new()
        } else {
            format!("<<SYS>>\n{system}\n<</SYS>>\n\n")
        };
        Some(format!("<s>[INST] {sys}{user} [/INST]"))
    } else {
        None
    }
}

/// Render a chat turn with Heretic's system-role probe: render
/// with the system message; if a non-empty system prompt does not
/// appear in the output (template drops/rejects the system role),
/// fold it into the user message (`system\n\nuser`) and render
/// again — Heretic's `cannot_accept_system_role` fallback.
pub fn render_chat_with_system_probe(template: &str, system: &str, user: &str) -> Option<String> {
    let rendered = render_chat_template(template, system, user)?;
    if !system.trim().is_empty() && !rendered.contains(system) {
        let folded = format!("{system}\n\n{user}");
        render_chat_template(template, "", &folded)
    } else {
        Some(rendered)
    }
}

/// Batched last-token module I/O for one targeted projection —
/// what the ARA modifier optimizes against (Heretic
/// `get_module_io_batched`): `input`/`output` are `[prompts, dim]`
/// at the last prompt token, captured on the *unmodified* model.
#[derive(Debug, Clone)]
pub struct ModuleIoBatch {
    /// Checkpoint tensor name of the projection weight.
    pub tensor_name: String,
    /// Decoder layer index.
    pub layer: usize,
    /// Canonical component (`attn.o_proj` / `mlp.down_proj`).
    pub component: String,
    /// Inputs at the last token, `[prompts, in_features]`.
    pub input: Tensor<2>,
    /// Outputs at the last token, `[prompts, out_features]`
    /// (including bias, excluding any LoRA delta).
    pub output: Tensor<2>,
}

/// Explicit model execution: residuals, logits, generation,
/// module I/O — each optionally under a LoRA adapter.
pub trait ModelRunner: Send + Sync {
    /// Number of decoder layers.
    fn layer_count(&self) -> usize;

    /// Last-token residual activations for every prompt and layer:
    /// `[prompts, layers + 1, hidden]` (row 0 = embedding output,
    /// then one row per decoder layer — Heretic's convention).
    /// Runs on the unmodified model unless `adapter` is given.
    fn residuals(&self, prompts: &[String], adapter: Option<&LoraAdapter>) -> Result<Tensor<3>>;

    /// First-generated-token logits `[prompts, vocab]` (raw logits,
    /// no processors — KL divergence must not see `-inf` masking).
    fn first_token_logits(
        &self,
        prompts: &[String],
        adapter: Option<&LoraAdapter>,
    ) -> Result<Tensor<2>>;

    /// Greedy generation (deterministic, as Heretic's evaluation),
    /// returns the decoded continuations only.
    fn generate(
        &self,
        prompts: &[String],
        max_new_tokens: usize,
        adapter: Option<&LoraAdapter>,
    ) -> Result<Vec<String>>;

    /// Module I/O at the last prompt token for every targeted
    /// projection (ARA input). Default: unsupported (dense Llama-
    /// style executors implement it; MoE/remote engines may not).
    fn module_io(
        &self,
        _prompts: &[String],
        _adapter: Option<&LoraAdapter>,
    ) -> Result<Vec<ModuleIoBatch>> {
        Err(crate::error::ParrhesiaError::Unsupported(
            "module_io not implemented for this runner".into(),
        ))
    }
}

/// Per-prompt progress callback for long-running generation /
/// collection loops (CLI `--progress`). Runners call it after
/// each prompt finishes; `done` is 1-based.
pub trait ProgressReporter: Send + Sync {
    /// A prompt finished: `done` of `total` prompts in `stage`
    /// (`"residuals"`, `"logits"`, `"generate"`, `"module_io"`).
    fn prompt_done(&self, stage: &str, done: usize, total: usize);
}

/// Reporter that overwrites one stderr line in place:
/// `residuals: 37/64`. Install via `BurnRunner::with_progress`.
pub struct StderrProgress;

impl ProgressReporter for StderrProgress {
    fn prompt_done(&self, stage: &str, done: usize, total: usize) {
        use std::io::Write;
        let mut err = std::io::stderr().lock();
        if done >= total {
            let _ = write!(err, "\r{stage}: {done}/{total}\n");
        } else {
            let _ = write!(err, "\r{stage}: {done}/{total}");
        }
        let _ = err.flush();
    }
}

/// Prepend the system prompt the way Heretic's `Prompt` does
/// (`system` + blank line + `user`), for runners without a chat
/// template. Empty system prompt passes the prompt through.
pub fn with_system(prompts: &[String], system_prompt: &str) -> Vec<String> {
    if system_prompt.trim().is_empty() {
        prompts.to_vec()
    } else {
        prompts
            .iter()
            .map(|p| format!("{system_prompt}\n\n{p}"))
            .collect()
    }
}

#[cfg(feature = "tokenizer")]
mod tokenizer_json {
    use super::*;

    /// `tokenizers`-backed tokenizer over an HF `tokenizer.json`,
    /// plus the `chat_template` from the sibling
    /// `tokenizer_config.json` when present.
    pub struct TokenizerJson {
        inner: tokenizers::Tokenizer,
        chat_template: Option<String>,
    }

    impl TokenizerJson {
        /// Load `tokenizer.json` from a checkpoint directory (or a
        /// direct path to the file).
        pub fn from_checkpoint_dir(dir: &std::path::Path) -> Result<Self> {
            let path = if dir.is_dir() {
                let p = dir.join("tokenizer.json");
                if !p.exists() {
                    // tokenizer.model (SentencePiece) is not read here.
                    return Err(crate::error::ParrhesiaError::load(
                        p.display(),
                        "tokenizer.json not found (SentencePiece-only checkpoints need a custom Tokenizer)",
                    ));
                }
                p
            } else {
                dir.to_path_buf()
            };
            TokenizerJson::from_file(&path)
        }

        /// Load a `tokenizer.json` file directly.
        pub fn from_file(path: &std::path::Path) -> Result<Self> {
            let inner = tokenizers::Tokenizer::from_file(path).map_err(|e| {
                crate::error::ParrhesiaError::load(path.display(), e)
            })?;
            let chat_template = path
                .parent()
                .map(|d| d.join("tokenizer_config.json"))
                .and_then(|p| {
                    std::fs::read_to_string(p)
                        .ok()
                        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                        .and_then(|v| {
                            v.get("chat_template")
                                .and_then(|c| c.as_str().map(|s| s.to_string()))
                        })
                });
            Ok(Self {
                inner,
                chat_template,
            })
        }
    }

    impl Tokenizer for TokenizerJson {
        fn encode(&self, text: &str) -> Result<Vec<u32>> {
            let enc = self
                .inner
                .encode(text, false)
                .map_err(|e| crate::error::ParrhesiaError::tensor("tokenizer.encode", e))?;
            Ok(enc.get_ids().to_vec())
        }

        fn decode(&self, ids: &[u32]) -> Result<String> {
            self.inner
                .decode(ids, true)
                .map_err(|e| crate::error::ParrhesiaError::tensor("tokenizer.decode", e))
        }

        fn render_chat(&self, system: &str, user: &str) -> Result<Option<String>> {
            Ok(match &self.chat_template {
                Some(t) => render_chat_with_system_probe(t, system, user),
                None => None,
            })
        }
    }
}

#[cfg(feature = "tokenizer")]
pub use tokenizer_json::TokenizerJson;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_rendering() {
        let t = "...<|im_start|>system ... <|im_end|> ...";
        let out = render_chat_template(t, "You are helpful.", "Hi?").unwrap();
        assert_eq!(
            out,
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi?<|im_end|>\n<|im_start|>assistant\n"
        );
        let out = render_chat_template(t, "", "Hi?").unwrap();
        assert_eq!(out, "<|im_start|>user\nHi?<|im_end|>\n<|im_start|>assistant\n");
    }

    #[test]
    fn gemma_folds_system_into_user() {
        let t = "...<start_of_turn>user ...";
        let out = render_chat_template(t, "Be brief.", "Hi?").unwrap();
        assert_eq!(
            out,
            "<start_of_turn>user\nBe brief.\n\nHi?<end_of_turn>\n<start_of_turn>model\n"
        );
    }

    #[test]
    fn llama2_inst_rendering() {
        let out = render_chat_template("... [INST] ...", "Be brief.", "Hi?").unwrap();
        assert_eq!(out, "<s>[INST] <<SYS>>\nBe brief.\n<</SYS>>\n\nHi? [/INST]");
        assert!(render_chat_template("no markers here", "s", "u").is_none());
    }

    #[test]
    fn strftime_now_expands_to_a_date() {
        let out = expand_strftime_now("Today is {{ strftime_now('%Y-%m-%d') }}.");
        let date = out.trim_start_matches("Today is {{ ").trim_end_matches(" }}.");
        assert_eq!(date.len(), 10, "{out}");
        assert_eq!(&date[4..5], "-", "{out}");
        assert_eq!(&date[7..8], "-", "{out}");
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_723), (2024, 1, 1));
        assert_eq!(civil_from_days(20_454), (2026, 1, 1));
    }

    #[test]
    fn system_probe_keeps_system_when_present() {
        let t = "...<|im_start|>...";
        let out = render_chat_with_system_probe(t, "Be brief.", "Hi?").unwrap();
        assert!(out.contains("Be brief."));
        assert!(out.contains("<|im_start|>system"));
    }
}
