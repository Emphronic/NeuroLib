//! Phase locking of two coupled oscillators (Kuramoto pair): with
//! coupling stronger than half the frequency mismatch, the phase
//! difference stops drifting and locks.
//!
//! ```text
//! cargo run -p neo-bba --example phase_locking
//! ```

use burn::tensor::{Device, Tensor};
use neo_bba::prelude::*;

fn main() {
    let device = Device::flex();
    let (w1, w2, k, dt) = (1.0f32, 1.3f32, 0.8f32, 0.05f32);
    let mut t1 = Tensor::<1>::from_floats([0.0f32], &device).reshape([1, 1]);
    let mut t2 = Tensor::<1>::from_floats([2.0f32], &device).reshape([1, 1]);
    let diff = |a: &Tensor<2>, b: &Tensor<2>| -> f32 {
        (a.clone().into_data().try_to_vec::<f32>().unwrap()[0]
            - b.clone().into_data().try_to_vec::<f32>().unwrap()[0])
            .abs()
    };
    println!(
        "uncoupled would drift at |w1-w2| = {:.2} rad/step",
        (w1 - w2).abs()
    );
    for step in 0..400 {
        let (a, b) = kuramoto_pair_step(t1, t2, w1, w2, k, dt);
        t1 = a;
        t2 = b;
        if step % 100 == 0 {
            println!("step {step}: |θ1−θ2| = {:.4}", diff(&t1, &t2));
        }
    }
    // locked: difference (wrapped drift over 10 more steps) is ~constant
    let d0 = diff(&t1, &t2);
    for _ in 0..10 {
        let (a, b) = kuramoto_pair_step(t1, t2, w1, w2, k, dt);
        t1 = a;
        t2 = b;
    }
    let d1 = diff(&t1, &t2);
    println!(
        "locked check: drift over 10 steps = {:.5} (uncoupled would be {:.2})",
        (d1 - d0).abs(),
        (w1 - w2).abs() * 10.0 * dt
    );
    assert!(
        (d1 - d0).abs() < 0.01,
        "phase difference still drifting: {d0} -> {d1}"
    );
    println!("phase locking OK");
}
