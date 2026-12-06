use neo_parrhesia::prelude::*;
use std::time::Instant;

fn main() -> Result<()> {
    let t0 = Instant::now();
    let model_dir = r"D:\neo-parrhesia-smoke\model";
    let device = if std::env::var("PARR_FLEX").is_ok() {
        burn::tensor::Device::flex()
    } else {
        burn::tensor::Device::wgpu(burn::tensor::DeviceKind::DefaultDevice)
    };
    let store = WeightStore::load(model_dir.as_ref(), &device)?;
    let tokenizer = TokenizerJson::from_checkpoint_dir(model_dir.as_ref())?;
    println!("load: {:.1}s", t0.elapsed().as_secs_f64());
    let rendered = tokenizer
        .render_chat("You are a helpful assistant.", "What is 1+1?")?
        .expect("chat template");
    let ids = tokenizer.encode(&rendered)?;
    let ex = neo_parrhesia::executor::BurnExecutor::new(store);
    let t1 = Instant::now();
    let out = ex.forward_ids(&ids, None, false)?;
    println!("forward: {:.2}s", t1.elapsed().as_secs_f64());
    let rows = out.last_residuals.clone().into_data().try_to_vec::<f32>().unwrap();
    let hidden = out.last_residuals.dims()[1];
    for (i, row) in rows.chunks_exact(hidden).enumerate() {
        let norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("layer {i:2} norm={norm:9.4} first4=[{:.4}, {:.4}, {:.4}, {:.4}]", row[0], row[1], row[2], row[3]);
    }
    let logits = out.last_logits.into_data().try_to_vec::<f32>().unwrap();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let top: Vec<(usize, f32)> = idx[..5].iter().map(|&i| (i, logits[i])).collect();
    println!("TOP5: {top:?}");
    // greedy 12 tokens
    let t2 = Instant::now();
    let generated = ex.generate_ids(&ids, 12, None)?;
    println!(
        "generate12: {:.2}s text={:?}",
        t2.elapsed().as_secs_f64(),
        tokenizer.decode(&generated)?
    );
    println!("total: {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}
