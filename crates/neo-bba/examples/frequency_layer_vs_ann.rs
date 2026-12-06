//! A spectral layer with gains tied across bins equals a dense ANN
//! layer exactly; with per-bin gains it fits a multiplexed task that
//! no scalar layer (one gain per physical connection) can fit — the
//! capacity argument in miniature, per physical connection.
//!
//! ```text
//! cargo run -p neo-bba --example frequency_layer_vs_ann
//! ```

use burn::tensor::{Device, Tensor};
use neo_bba::prelude::*;

fn host(z: &SpectralTensor) -> (Vec<f32>, Vec<f32>) {
    z.to_host().unwrap()
}

fn main() {
    let device = Device::flex();
    // One physical connection, K=2 bins. Multiplexed task:
    // bin0 must scale by 2, bin1 by -1.
    let x = SpectralTensor::from_host(1, 1, 2, vec![1.0, 2.0], vec![0.0, 0.0], &device);
    let target = SpectralTensor::from_host(1, 1, 2, vec![2.0, -2.0], vec![0.0, 0.0], &device);

    // Spectral synapse: different gain per bin -> exact fit.
    let spectral = SpectralSynapse::with_tensors(
        Tensor::<1>::from_floats([2.0f32, -1.0], &device).reshape([1, 1, 2]),
        Tensor::<3>::zeros([1, 1, 2], &device),
        GainParam::Cartesian,
        false,
    );
    let y = spectral.forward(&x);
    let (yre, _) = host(&y);
    println!("spectral layer output (re): {yre:?}  (target [2, -2])");

    // Scalar synapse: one gain for both bins -> best compromise g*(1,2)
    // cannot match (2,-2); show error for g=0 for scale (any g fails one bin).
    let scalar = ScalarSynapse::with_tensors(
        Tensor::<1>::from_floats([0.5f32], &device).reshape([1, 1]),
        Tensor::<2>::zeros([1, 1], &device),
    );
    let ys = scalar.forward(&x);
    let (ysre, _) = host(&ys);
    let err_spectral = spectral_mse(&y, &target)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
    let err_scalar = spectral_mse(&ys, &target)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
    println!("scalar-compromise output (re): {ysre:?}");
    println!("mse spectral={err_spectral:.6} scalar={err_scalar:.6}  (same 1 physical connection)");
    assert!(err_spectral < 1e-12 && err_scalar > 1.0);

    // ANN equivalence: tied spectral gains == scalar synapse == dense layer.
    let tied = SpectralSynapse::with_tensors(
        Tensor::<1>::from_floats([0.5f32, 0.5], &device).reshape([1, 1, 2]),
        Tensor::<3>::zeros([1, 1, 2], &device),
        GainParam::Cartesian,
        false,
    );
    let yt = tied.forward(&x);
    let (a, b) = (host(&yt).0, host(&ys).0);
    assert!(a.iter().zip(&b).all(|(p, q)| (p - q).abs() < 1e-6));
    println!("tied spectral == scalar synapse exactly: OK");
    println!(
        "capacity: {} physical connection carries {} scalars/interval here (10M/20M at K=100, 100k connections)",
        spectral.physical_connections(),
        spectral.scalar_parameters()
    );
}
