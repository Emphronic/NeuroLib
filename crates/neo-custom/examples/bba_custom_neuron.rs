//! A user-defined BBA (spectral) neuron, created entirely through
//! `neo_custom::bba` — no changes in `neo-bba` sources:
//! [`SaturatingResonator`] is a per-bin complex pole with a
//! phase-preserving soft saturation, wrapped in
//! [`CustomSpectralLayer`] and run through a [`Session`].
//!
//! Run: `cargo run -p neo-custom --example bba_custom_neuron`

use burn::tensor::Device;
use neo_bba::layer::Session;
use neo_bba::spectrum::SpectralTensor;
use neo_custom::bba::{
    CustomSpectralLayer, CustomSpectralNeuron, SaturatingResonator, SaturatingResonatorConfig,
};

fn main() {
    let device = Device::flex();
    let bins = 4;

    let model = SaturatingResonator::new(
        &SaturatingResonatorConfig {
            radius_init: 0.9,
            theta_init: 0.3,
            input_gain_init: 1.0,
            cap: 1.5,
        },
        bins,
        &device,
    );
    println!("definition: {:?}", model.definition());

    let layer = CustomSpectralLayer::new(model);
    let session = Session::new(layer, 1, &device);

    // Drive with a large impulse: the pole integrates it, the
    // saturation keeps |z| below ~cap while preserving phase.
    let x = SpectralTensor::from_host(1, 1, bins, vec![8.0, 0.0, 0.0, 0.0], vec![0.0; bins], &device);
    for t in 0..6 {
        let y = session.step(x.clone());
        let mag = y
            .magnitude()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        println!("t={t} |z| = {mag:?}");
        assert!(mag.iter().all(|v| *v < 1.5 + 1e-4));
    }
    println!("OK: custom BBA neuron saturates phase-preservingly");
}
