use burn::tensor::{Device, Tensor, TensorData};
use neo_parrhesia::matmul::matmul_bt;

fn mk(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5) * scale
        })
        .collect()
}

fn main() {
    let dev = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
    let (seq, hidden) = (26usize, 896usize);
    // 24 residual matmul layers, weights kept alive in a Vec like a WeightStore.
    let weights: Vec<Tensor<2>> = (0..24)
        .map(|l| {
            Tensor::<2>::from_data(
                TensorData::new(mk(100 + l as u32, hidden * hidden, 0.02), [hidden, hidden]),
                &dev,
            )
        })
        .collect();
    let x0_data = mk(7, seq * hidden, 1.0);
    for run in 0..8 {
        let mut x = Tensor::<2>::from_data(TensorData::new(x0_data.clone(), [seq, hidden]), &dev);
        for w in &weights {
            let y = matmul_bt(&x, w);
            x = x + y;
        }
        let last = x
            .clone()
            .slice([seq - 1..seq, 0..hidden])
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let norm: f32 = last.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("run {run}: final norm={norm:.4} first4={:?}", &last[..4]);
    }
    // flex reference for run comparison
    let fdev = Device::flex();
    let fweights: Vec<Tensor<2>> = (0..24)
        .map(|l| {
            Tensor::<2>::from_data(
                TensorData::new(mk(100 + l as u32, hidden * hidden, 0.02), [hidden, hidden]),
                &fdev,
            )
        })
        .collect();
    let mut x = Tensor::<2>::from_data(TensorData::new(x0_data.clone(), [seq, hidden]), &fdev);
    for w in &fweights {
        let y = matmul_bt(&x, w);
        x = x + y;
    }
    let last = x
        .clone()
        .slice([seq - 1..seq, 0..hidden])
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let norm: f32 = last.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!("flex reference: final norm={norm:.4} first4={:?}", &last[..4]);
}
