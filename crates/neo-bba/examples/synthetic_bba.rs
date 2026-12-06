//! Synthetic two-class BBA training (cf. `synthetic_snn`): class 0 puts
//! its energy in bin 0, class 1 in bin 2. A `SpectralLinear` stack
//! (spectral mixing + resonator + saturation) learns it with Adam;
//! loss falls and accuracy reaches 100%.
//!
//! ```text
//! cargo run -p neo-bba --features demo --example synthetic_bba
//! ```

use burn::module::Module;
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::loss::cross_entropy_with_logits;
use burn::tensor::{Device, Tensor};
use neo_bba::prelude::*;

const UNITS: usize = 2;
const HIDDEN: usize = 8;
const BINS: usize = 4;
const CLASSES: usize = 2;
const STEPS: usize = 4;

#[derive(Module, Debug)]
struct Net {
    l1: SpectralLinear,
    sat: AmplitudeSaturation,
    l2: SpectralLinear,
}

impl Net {
    fn new(device: &Device) -> Self {
        Self {
            l1: SpectralLinear::new(
                &SpectralSynapseConfig::new(UNITS, HIDDEN, BINS),
                &ResonatorConfig::new(0.9),
                device,
            ),
            sat: AmplitudeSaturation::default(),
            l2: SpectralLinear::new(
                &SpectralSynapseConfig::new(HIDDEN, CLASSES, BINS),
                &ResonatorConfig::new(0.5),
                device,
            ),
        }
    }
    fn forward(&self, x: &SpectralTensor) -> Tensor<2> {
        let mut state1 = ResonatorState::zeros(x.batch(), HIDDEN, BINS, &x.device());
        let mut state2 = ResonatorState::zeros(x.batch(), CLASSES, BINS, &x.device());
        let mut cur = x.clone();
        for _ in 0..STEPS {
            let (h, s1) = self.l1.step_explicit(&cur, &state1);
            state1 = s1;
            let h = self.sat.forward(&h);
            // resonator state for layer2 is fed by its own dynamics on h:
            let (out, s2) = self.l2.step_explicit(&h, &state2);
            state2 = s2;
            cur = out;
        }
        // logits: mean magnitude over bins of final envelope
        let mag = cur.magnitude();
        mag.mean_dim(2).reshape([cur.batch(), CLASSES])
        // h from last iteration unused beyond recurrence (documented toy stack)
    }
}

fn make_batch(
    device: &Device,
    batch: usize,
    seed: &mut u64,
) -> (SpectralTensor, Tensor<2>, Vec<usize>) {
    let mut re = vec![0.0f32; batch * UNITS * BINS];
    let mut im = vec![0.0f32; batch * UNITS * BINS];
    let mut labels = Vec::with_capacity(batch);
    let mut onehot = vec![0.0f32; batch * CLASSES];
    for b in 0..batch {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let label = ((*seed >> 33) % 2) as usize;
        labels.push(label);
        onehot[b * CLASSES + label] = 1.0;
        // class 0: bin0 on unit0; class 1: bin2 on unit1 (+ small shared bin1)
        let (unit, bin) = if label == 0 {
            (0usize, 0usize)
        } else {
            (1usize, 2usize)
        };
        re[(b * UNITS + unit) * BINS + bin] = 1.0;
        re[(b * UNITS) * BINS + 1] = 0.2;
        im[(b * UNITS + unit) * BINS + bin] = 0.3;
    }
    (
        SpectralTensor::from_host(batch, UNITS, BINS, re, im, device),
        Tensor::<1>::from_floats(onehot.as_slice(), device).reshape([batch, CLASSES]),
        labels,
    )
}

fn main() {
    let device = Device::flex().autodiff();
    let mut model = Net::new(&device);
    let mut optim = AdamConfig::new().init();
    let mut seed = 12345u64;
    for epoch in 0..60 {
        let (x, target, labels) = make_batch(&device, 32, &mut seed);
        let logits = model.forward(&x);
        let correct = {
            let v = logits
                .clone()
                .detach()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            labels
                .iter()
                .enumerate()
                .filter(|pair| (v[pair.0 * CLASSES + 1] > v[pair.0 * CLASSES]) as usize == *pair.1)
                .count()
        };
        let loss = cross_entropy_with_logits(logits, target);
        let loss_val = loss.clone().into_data().try_to_vec::<f32>().unwrap()[0];
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(0.05, model, grads);
        if epoch % 10 == 0 || epoch == 59 {
            println!(
                "epoch {epoch}: loss {loss_val:.4} acc {:.2}",
                correct as f32 / labels.len() as f32
            );
        }
    }
    // final eval on a fresh batch
    let (x, _, labels) = make_batch(&device, 64, &mut seed);
    let logits = model.forward(&x).detach();
    let v = logits.into_data().try_to_vec::<f32>().unwrap();
    let acc = labels
        .iter()
        .enumerate()
        .filter(|pair| (v[pair.0 * CLASSES + 1] > v[pair.0 * CLASSES]) as usize == *pair.1)
        .count() as f32
        / labels.len() as f32;
    println!("final accuracy: {acc:.2}");
    assert!(acc > 0.9, "expected >90% accuracy, got {acc}");
}
