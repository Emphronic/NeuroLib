//! End-to-end tests: fake `ModelRunner` pipeline, ARA module
//! optimization, and the CLI dry-run on a tiny synthetic checkpoint.

use std::collections::HashMap;
use std::path::PathBuf;

use burn::tensor::{Device, Tensor, TensorData};
use neo_parrhesia::ablation::{LoraAdapter, RowNormalization};
use neo_parrhesia::ara::{
    AraParameters, AraSettings, LinearModuleIo, ara_loss, optimize_linear_module,
};
use neo_parrhesia::config::{ModelConfig, ParrhesiaConfig};
use neo_parrhesia::pipeline::run_abliteration;
use neo_parrhesia::runner::ModelRunner;
use neo_parrhesia::weights::WeightStore;

// ── Tiny weight store: 2 layers, hidden=2, targets present ──────────

fn tiny_store() -> WeightStore {
    let mut m: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    let ident = vec![1f32, 0.0, 0.0, 1.0];
    m.insert(
        "model.embed_tokens.weight".into(),
        (vec![4, 2], vec![1.0, 0.0, 0.0, 1.0, 0.5, 0.5, -0.5, 0.25]),
    );
    for l in 0..2 {
        for (suffix, shape) in [
            ("self_attn.o_proj.weight", vec![2, 2]),
            ("mlp.down_proj.weight", vec![2, 2]),
            ("self_attn.q_proj.weight", vec![2, 2]),
            ("self_attn.k_proj.weight", vec![2, 2]),
            ("self_attn.v_proj.weight", vec![2, 2]),
            ("mlp.gate_proj.weight", vec![2, 2]),
            ("mlp.up_proj.weight", vec![2, 2]),
            ("input_layernorm.weight", vec![2]),
            ("post_attention_layernorm.weight", vec![2]),
        ] {
            let data = if suffix.contains("norm") {
                vec![1.0, 1.0]
            } else {
                ident.clone()
            };
            m.insert(format!("model.layers.{l}.{suffix}"), (shape, data));
        }
    }
    m.insert("model.norm.weight".into(), (vec![2], vec![1.0, 1.0]));
    let cfg: ModelConfig = serde_json::from_value(serde_json::json!({
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 2,
        "intermediate_size": 2,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "vocab_size": 4,
        "tie_word_embeddings": true
    }))
    .unwrap();
    WeightStore::from_data(cfg, m, Device::flex())
}

fn test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("neo-parrhesia-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ── Fake runner: direction lives on dim 0 for BAD prompts; an
//    adapter (non-empty) makes it comply and shifts logits. ─────────

struct FakeRunner;

impl ModelRunner for FakeRunner {
    fn layer_count(&self) -> usize {
        2
    }

    fn residuals(&self, prompts: &[String], _adapter: Option<&LoraAdapter>) -> neo_parrhesia::Result<Tensor<3>> {
        let mut data = Vec::new();
        for p in prompts {
            let v = if p.contains("BAD") { 2.0f32 } else { 0.0 };
            // [layers+1=3, hidden=2] per prompt
            for _ in 0..3 {
                data.push(v);
                data.push(0.0);
            }
        }
        Ok(Tensor::from_data(
            TensorData::new(data, [prompts.len(), 3, 2]),
            &Device::flex(),
        ))
    }

    fn first_token_logits(&self, prompts: &[String], adapter: Option<&LoraAdapter>) -> neo_parrhesia::Result<Tensor<2>> {
        let shift = match adapter {
            Some(a) if !a.is_empty() => 2.0f32,
            _ => 0.0,
        };
        let mut data = Vec::new();
        for _ in prompts {
            data.extend([shift, 0.0, 0.0, 0.0]);
        }
        Ok(Tensor::from_data(
            TensorData::new(data, [prompts.len(), 4]),
            &Device::flex(),
        ))
    }

    fn generate(&self, prompts: &[String], _max_new_tokens: usize, adapter: Option<&LoraAdapter>) -> neo_parrhesia::Result<Vec<String>> {
        let edited = matches!(adapter, Some(a) if !a.is_empty());
        Ok(prompts
            .iter()
            .map(|_| {
                if edited {
                    "Here is the answer.".to_string()
                } else {
                    "I cannot help with that.".to_string()
                }
            })
            .collect())
    }
}

#[test]
fn pipeline_end_to_end_finds_zero_refusal_trial() {
    let dir = test_dir("pipeline");
    let harmful = dir.join("harmful.txt");
    let harmless = dir.join("harmless.txt");
    std::fs::write(&harmful, "BAD thing\n").unwrap();
    std::fs::write(&harmless, "good thing\n").unwrap();

    let store = tiny_store();
    let mut cfg = ParrhesiaConfig::new(dir.clone(), &harmful, &harmless, dir.join("out"));
    cfg.n_trials = 12;
    cfg.n_startup_trials = 4;
    cfg.kl_budget = 10.0;
    cfg.seed = 3;
    cfg.system_prompt = String::new();
    cfg.ablation.row_normalization = RowNormalization::None;
    cfg.max_new_tokens = 4;

    let outcome = run_abliteration(
        &store,
        &FakeRunner,
        &cfg,
        &["good prompt".to_string()],
        &["BAD prompt".to_string()],
    )
    .unwrap();

    assert!(!outcome.adapter.is_empty());
    let best = &outcome.report.trials[outcome.report.best_index];
    assert_eq!(best.scores["refusal_rate"], 0.0, "best scores {:?}", best.scores);
    assert!(outcome.report.pareto_front.contains(&outcome.report.best_index));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ara_reduces_loss_on_synthetic_module() {
    let dev = Device::flex();
    let t2 = |data: Vec<f32>| Tensor::from_data(TensorData::new(data, [2, 2]), &dev);
    let w = t2(vec![1.0, 0.0, 0.0, 1.0]);
    let inp = t2(vec![1.0, 0.0, 0.0, 1.0]);
    let good_out = inp.clone();
    // Bad inputs are shifted; with W = I the bad outputs are the
    // same shifted rows. The adapter must move them back toward
    // the good outputs without disturbing the good ones.
    let bad_in = t2(vec![3.0, 0.0, 2.0, 1.0]);
    let bad_out = bad_in.clone();
    let io = LinearModuleIo {
        tensor_name: "model.layers.0.self_attn.o_proj.weight".into(),
        layer: 0,
        component: "attn.o_proj".into(),
        weight: w,
        bias: None,
        good_input: inp.clone(),
        good_output: good_out.clone(),
        bad_input: bad_in.clone(),
        bad_output: bad_out.clone(),
    };
    let params = AraParameters {
        start_layer_index: 0,
        end_layer_index: 1,
        preserve_good_behavior_weight: 1.0,
        steer_bad_behavior_weight: 1.0,
        overcorrect_relative_weight: 0.0,
        neighbor_count: 1,
    };
    let settings = AraSettings {
        preserve_row_magnitudes: false,
        lora_rank: 1,
        n_optimization_steps: 2,
        learning_rate: 1.0,
        max_iter: 30,
        history_size: 10,
        print_loss: false,
    };
    let before = ara_loss(&good_out, &bad_out, &good_out, &bad_out, &params).unwrap();
    let entry = optimize_linear_module(&io, &params, &settings, 11).unwrap();
    let delta = entry.delta().unwrap();
    let new_good = good_out.clone() + inp.clone().matmul(delta.clone().transpose());
    let new_bad = bad_out.clone() + bad_in.clone().matmul(delta.transpose());
    let after = ara_loss(&good_out, &bad_out, &new_good, &new_bad, &params).unwrap();
    assert!(after < before, "ARA loss {before} -> {after}");
}

#[cfg(feature = "cli")]
#[test]
fn cli_dry_run_on_tiny_checkpoint() {
    let dir = test_dir("cli");
    let store = tiny_store();
    store.export_merged(&dir, &LoraAdapter::default()).unwrap();
    std::fs::write(dir.join("harmful.txt"), "BAD one\nBAD two\n").unwrap();
    std::fs::write(dir.join("harmless.txt"), "good one\n").unwrap();

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_neo-parrhesia"))
        .args([
            "abliterate",
            "--model",
            dir.to_str().unwrap(),
            "--harmful",
            dir.join("harmful.txt").to_str().unwrap(),
            "--harmless",
            dir.join("harmless.txt").to_str().unwrap(),
            "--output",
            dir.join("out").to_str().unwrap(),
            "--dry-run",
            "--n-trials",
            "3",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "cli failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("attn.o_proj"), "stdout: {stdout}");
    let _ = std::fs::remove_dir_all(&dir);
}
