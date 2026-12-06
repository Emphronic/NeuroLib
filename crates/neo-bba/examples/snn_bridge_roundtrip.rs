//! SNN bridge round-trip: a periodic spike train -> spectrum ->
//! envelope spikes (feature `snn`).
//!
//! ```text
//! cargo run -p neo-bba --features snn --example snn_bridge_roundtrip
//! ```

use burn::tensor::{Device, Tensor};
use neo_bba::bridge::snn::{SpikeSpectrumConfig, spikes_to_spectrum};
use neo_bba::bridge::spectrum_to_envelope_spikes;

fn main() {
    let device = Device::flex();
    // 16 steps, unit0 spikes every 4 steps, unit1 silent.
    let (b, t, u) = (1usize, 16usize, 2usize);
    let mut data = vec![0.0f32; b * t * u];
    for step in (0..t).step_by(4) {
        data[step * u] = 1.0;
    }
    let spikes = Tensor::<1>::from_floats(data.as_slice(), &device).reshape([b, t, u]);
    let z = spikes_to_spectrum(
        &spikes,
        &SpikeSpectrumConfig {
            bins: 8,
            smooth: false,
        },
    )
    .unwrap();
    let mags = z.magnitude().into_data().try_to_vec::<f32>().unwrap();
    // unit0 bins stride 8: peak at bin 4
    let u0: Vec<f32> = mags
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 8 < 8)
        .take(8)
        .map(|(_, v)| *v)
        .collect();
    let best = u0
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    println!("unit0 magnitude by bin: {u0:?} (peak bin {best})");
    assert_eq!(best, 4);

    let env = spectrum_to_envelope_spikes(&z, 0.02);
    let v = env.into_data().try_to_vec::<f32>().unwrap();
    println!("envelope spikes [batch, units]: {v:?}");
    assert_eq!(v, vec![1.0, 0.0]);
    println!("snn bridge round-trip OK");
}
