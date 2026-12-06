//! Bench for the `bba` reference kernels: complex scan throughput on the
//! selected device.
//!
//! ```text
//! cargo run --release -p neo-synk --features wgpu --example bba_scan_bench
//! ```

use std::time::Instant;

use burn::tensor::{Device, Tensor};
use neo_synk::bba::complex_scan_forward;

fn main() {
    #[cfg(feature = "cuda")]
    let device = Device::cuda(0usize);
    #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
    let device = Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
    #[cfg(not(any(feature = "wgpu", feature = "cuda", feature = "rocm")))]
    let device = Device::flex();
    #[cfg(all(feature = "rocm", not(any(feature = "wgpu", feature = "cuda"))))]
    let device = Device::rocm(0usize);

    let (b, t, f) = (4usize, 512usize, 64usize);
    let mut seed = 1u32;
    let mut data = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect::<Vec<f32>>()
    };
    let x_re = Tensor::<3>::from_data(
        burn::tensor::TensorData::new(data(b * t * f), [b, t, f]),
        &device,
    );
    let x_im = Tensor::<3>::from_data(
        burn::tensor::TensorData::new(data(b * t * f), [b, t, f]),
        &device,
    );
    let s_re = Tensor::<2>::from_data(burn::tensor::TensorData::new(data(b * f), [b, f]), &device);
    let s_im = Tensor::<2>::from_data(burn::tensor::TensorData::new(data(b * f), [b, f]), &device);
    let a_re = Tensor::<3>::ones([b, t, f], &device).mul_scalar(0.4);
    let a_im = Tensor::<3>::ones([b, t, f], &device).mul_scalar(0.3);

    // warmup
    let _ = complex_scan_forward(
        x_re.clone(),
        x_im.clone(),
        s_re.clone(),
        s_im.clone(),
        a_re.clone(),
        a_im.clone(),
    );
    let reps = 20;
    let start = Instant::now();
    for _ in 0..reps {
        let (y_re, y_im) = complex_scan_forward(
            x_re.clone(),
            x_im.clone(),
            s_re.clone(),
            s_im.clone(),
            a_re.clone(),
            a_im.clone(),
        );
        let _ = y_re.into_data().as_slice::<f32>().map(|s| s[0]);
        let _ = y_im;
    }
    let elapsed = start.elapsed();
    println!(
        "bba complex_scan {b}x{t}x{f}: {reps} reps in {:?} ({:.2} us/rep)",
        elapsed,
        elapsed.as_micros() as f64 / reps as f64
    );
    println!(
        "note: reference doubling scan; fused CubeCL kernel is the M5 follow-up (see neo-bba DESIGN.md)"
    );
}
