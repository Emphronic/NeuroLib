//! XOR solved by analog multiplication: `a` in bin 1 of one spectrum,
//! `b` in bin 1 of another; their mixer product puts `a*b/2` in the DC
//! bin. A two-parameter affine readout on that DC term learns XOR
//! (linearly inseparable without the mixer).
//!
//! ```text
//! cargo run -p neo-bba --features demo --example mixer_xor
//! ```

use burn::module::{Module, Param};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Device, Tensor};
use neo_bba::prelude::*;

const BINS: usize = 4;

#[derive(Module, Debug)]
struct XorNet {
    mixer: MixerNeuron,
    /// affine readout [weight, bias] on the DC real part
    readout: Param<Tensor<1>>,
}

impl XorNet {
    fn new(device: &Device) -> Self {
        Self {
            mixer: MixerNeuron::new(BINS, device),
            readout: Param::from_tensor(Tensor::from_floats([0.1f32, 0.0], device)),
        }
    }
    fn forward(&self, a: &SpectralTensor, b: &SpectralTensor) -> Tensor<2> {
        let prod = self.mixer.forward(a, Some(b));
        // DC bin real part: prod.re[:, 0, 0] -> [batch, 1]
        let [batch, _, _] = prod.dims();
        let dc = prod.re.slice([0..batch, 0..1, 0..1]).reshape([batch, 1]);
        let w = self.readout.val().reshape([1, 2]);
        dc.matmul(w.clone().slice([0..1, 0..1])).reshape([batch, 1])
            + w.slice([0..1, 1..2]).reshape([1, 1])
    }
}

fn spec(vals: &[f32], device: &Device) -> SpectralTensor {
    // bin1 real = value, single unit
    let batch = vals.len();
    let mut re = vec![0.0f32; batch * BINS];
    for (i, v) in vals.iter().enumerate() {
        re[i * BINS + 1] = *v;
    }
    SpectralTensor::from_host(batch, 1, BINS, re, vec![0.0; batch * BINS], device)
}

fn main() {
    let device = Device::flex().autodiff();
    let a = spec(&[-1.0, -1.0, 1.0, 1.0], &device);
    let b = spec(&[-1.0, 1.0, -1.0, 1.0], &device);
    let target_data = [0.0f32, 1.0, 1.0, 0.0]; // XOR
    let target = Tensor::<1>::from_floats(target_data, &device).reshape([4, 1]);

    let mut model = XorNet::new(&device);
    let mut optim = AdamConfig::new().init();
    for epoch in 0..300 {
        let out = model.forward(&a, &b);
        let diff = out.clone().sub(target.clone());
        let loss = diff.clone().mul(diff).mean();
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(0.1, model, grads);
        if epoch % 100 == 0 {
            println!(
                "epoch {epoch}: loss {:.5}",
                loss.into_data().try_to_vec::<f32>().unwrap()[0]
            );
        }
    }
    let out = model.forward(&a, &b).detach();
    let v = out.into_data().try_to_vec::<f32>().unwrap();
    println!("outputs: {v:?} target: {target_data:?}");
    for (o, t) in v.iter().zip(&target_data) {
        assert!((o - t).abs() < 0.25, "XOR not solved: {o} vs {t}");
    }
    println!("mixer XOR solved");
}
