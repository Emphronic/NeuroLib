//! Resonator reservoir + ridge readout on a temporal task (feature
//! `snn`): rising vs falling sequences; reservoir features pooled over
//! time feed a `neo-snn` `RidgeReadout`.
//!
//! ```text
//! cargo run -p neo-bba --features snn --example resonator_reservoir
//! ```

use burn::tensor::{Device, Tensor};
use neo_bba::prelude::*;
use neo_bba::reservoir::{ResonatorReservoirConfig, fit_readout, one_hot};

fn main() {
    let device = Device::flex();
    let (units, bins, steps) = (8usize, 3usize, 16usize);
    let reservoir = ResonatorReservoirConfig::new(units, bins).init(&device);

    // deterministic dataset: class 0 rising, class 1 falling (with wobble)
    let mut seed = 99u64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let (n_train, n_test) = (40usize, 20usize);
    let make =
        |n: usize, next: &mut dyn FnMut() -> f32| -> (Vec<Vec<SpectralTensor>>, Vec<usize>) {
            let mut seqs = Vec::new();
            let mut labels = Vec::new();
            for i in 0..n {
                let label = i % 2;
                labels.push(label);
                let mut seq = Vec::new();
                for t in 0..steps {
                    let base = if label == 0 {
                        t as f32 / steps as f32
                    } else {
                        1.0 - t as f32 / steps as f32
                    };
                    let v = base + next() * 0.1;
                    // embed: unit u gets v * (0.5 + u/16), bin (t % bins) gets the energy
                    let mut re = vec![0.0f32; units * bins];
                    for u in 0..units {
                        re[u * bins + (t % bins)] = v * (0.5 + u as f32 / 16.0);
                    }
                    seq.push(SpectralTensor::from_host(
                        1,
                        units,
                        bins,
                        re,
                        vec![0.0; units * bins],
                        &device,
                    ));
                }
                seqs.push(seq);
            }
            (seqs, labels)
        };
    let run_features = |seqs: &[Vec<SpectralTensor>]| -> Tensor<2> {
        let mut rows = Vec::new();
        for seq in seqs {
            let state = ResonatorState::zeros(1, units, bins, &device);
            let (outs, _) = reservoir.forward_seq(seq.clone(), &state);
            let f = reservoir.features(&outs).unwrap();
            rows.push(f);
        }
        Tensor::cat(rows, 0)
    };

    let (train_seqs, train_labels) = make(n_train, &mut next);
    let (test_seqs, test_labels) = make(n_test, &mut next);
    let x_train = run_features(&train_seqs);
    let x_test = run_features(&test_seqs);
    let y_train = one_hot(&train_labels, 2, &device).unwrap();
    let readout = fit_readout(x_train, y_train, 1e-3).unwrap();
    let pred = readout.classify(x_test).unwrap();
    let acc = neo_bba::reservoir::accuracy(&pred, &test_labels);
    println!("reservoir ridge accuracy: {acc:.2}");
    assert!(acc > 0.8, "expected >80% accuracy, got {acc}");
}
