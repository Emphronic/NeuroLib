//! Integration tests for spectrum + synapse (M1): DFT round-trip,
//! superposition, delay slope, ANN equivalence, gradient checks.

use burn::tensor::{Device, Tensor};
use neo_bba::functional::spectral_mse;
use neo_bba::prelude::*;
use neo_bba::reference::{Cplx, delay_spectrum};

fn dev() -> Device {
    Device::flex()
}
fn t3(data: Vec<f32>, shape: [usize; 3]) -> Tensor<3> {
    Tensor::<1>::from_floats(data.as_slice(), &dev()).reshape(shape)
}
fn v3(t: Tensor<3>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}
fn close(a: &[f32], b: &[f32], eps: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() < eps, "{what}[{i}]: {x} vs {y}");
    }
}

#[test]
fn stft_synth_roundtrip_via_reference() {
    // cos frame -> stft_encode (tensor) -> bins match reference dft.
    let x: Vec<f32> = (0..16)
        .map(|n| (std::f32::consts::TAU * 2.0 * n as f32 / 16.0).cos())
        .collect();
    let z = stft_encode(
        &Tensor::<1>::from_floats(x.as_slice(), &dev()).reshape([1, 16]),
        8,
    );
    let (re, im) = z.to_host().unwrap();
    let want = neo_bba::reference::dft(&x.iter().map(|v| *v as f64).collect::<Vec<_>>());
    for k in 0..8 {
        assert!((re[k] as f64 - want[k].re / 16.0).abs() < 1e-5, "re bin{k}");
        assert!((im[k] as f64 - want[k].im / 16.0).abs() < 1e-5, "im bin{k}");
    }
    // Parseval on the kept bins is approximate (upper half dropped);
    // full-frame identity is covered in reference unit tests.
}

#[test]
fn synapse_superposition_linearity() {
    let device = dev();
    let syn = SpectralSynapseConfig::new(2, 3, 4)
        .with_init_scale(0.4)
        .init(&device);
    let a = SpectralTensor::from_host(2, 2, 4, vec![0.3; 16], vec![-0.2; 16], &device);
    let b = SpectralTensor::from_host(2, 2, 4, vec![-0.7; 16], vec![0.5; 16], &device);
    let lhs = syn.forward(&a.clone().add(b.clone()));
    let rhs = syn.forward(&a).add(syn.forward(&b));
    close(&v3(lhs.re), &v3(rhs.re), 1e-5, "superposition re");
    close(&v3(lhs.im), &v3(rhs.im), 1e-5, "superposition im");
}

#[test]
fn scalar_synapse_equals_dense_ann_layer() {
    let device = dev();
    // W = [[1, 2], [0, -1]] (out x in), real only.
    let w = t3(vec![1.0, 2.0, 0.0, -1.0], [2, 2, 1]);
    let _ = w;
    let scalar = ScalarSynapse::with_tensors(
        Tensor::<1>::from_floats([1.0f32, 2.0, 0.0, -1.0], &device).reshape([2, 2]),
        Tensor::<2>::zeros([2, 2], &device),
    );
    // x[batch=1, in=2] = [3, 4] on every bin -> y = [11, -4] every bin.
    let x = SpectralTensor::from_host(
        1,
        2,
        3,
        vec![3.0, 3.0, 3.0, 4.0, 4.0, 4.0],
        vec![0.0; 6],
        &device,
    );
    let y = scalar.forward(&x);
    close(
        &v3(y.re),
        &[11.0, 11.0, 11.0, -4.0, -4.0, -4.0],
        1e-5,
        "ann re",
    );
    close(&v3(y.im), &[0.0; 6], 1e-6, "ann im");

    // Tied spectral synapse == scalar synapse numerically.
    let tied = SpectralSynapse::with_tensors(
        Tensor::<1>::from_floats([1.0f32, 1.0, 2.0, 2.0, 0.0, 0.0, -1.0, -1.0], &device)
            .reshape([2, 2, 2]),
        Tensor::<3>::zeros([2, 2, 2], &device),
        GainParam::Cartesian,
        false,
    );
    let x2 = SpectralTensor::from_host(1, 2, 2, vec![3.0, 3.0, 4.0, 4.0], vec![0.0; 4], &device);
    let y2 = tied.forward(&x2);
    close(&v3(y2.re), &[11.0, 11.0, -4.0, -4.0], 1e-5, "tied re");
}

#[test]
fn delay_synapse_matches_reference_phase_slope() {
    let device = dev();
    let grid = FrequencyGrid::linear(3, 1000.0, 1000.0, 1e-3);
    let syn = DelaySynapseConfig::new(1, 1, 3)
        .with_delay_init(0.25)
        .with_grid(grid.clone())
        .init(&device);
    let x = SpectralTensor::from_host(1, 1, 3, vec![1.0, 1.0, 1.0], vec![0.0; 3], &device);
    let y = syn.forward(&x);
    let want = delay_spectrum(
        &[Cplx::new(1.0, 0.0); 3],
        &grid.frequencies_hz(),
        0.25,
        1e-3,
    );
    let (re, im) = y.to_host().unwrap();
    for k in 0..3 {
        assert!(
            (re[k] - want[k].re as f32).abs() < 1e-5,
            "re bin{k}: {} vs {}",
            re[k],
            want[k].re
        );
        assert!((im[k] - want[k].im as f32).abs() < 1e-5, "im bin{k}");
    }
}

#[test]
fn polar_and_passive_synapse_shapes_and_bounds() {
    let device = dev();
    let cfg = SpectralSynapseConfig::new(2, 2, 3)
        .with_gain_param(GainParam::Polar)
        .with_passive(true)
        .with_seed(7);
    let syn = cfg.init(&device);
    let (hre, him) = syn.effective_gains();
    let mag = SpectralTensor { re: hre, im: him }.magnitude();
    let mv = v3(mag);
    assert!(
        mv.iter().all(|m| *m <= 1.0 + 1e-6),
        "passive |H|<=1 violated: {mv:?}"
    );
    assert_eq!(syn.physical_connections(), 4);
    assert_eq!(syn.complex_parameters(), 12);
    assert_eq!(syn.scalar_parameters(), 24);
    // bin mismatch is a typed error
    let bad = SpectralTensor::zeros(1, 2, 2, &device);
    assert!(syn.try_forward(&bad).is_err());
}

#[test]
fn synapse_gradient_matches_finite_differences() {
    let device = Device::flex().autodiff();
    let cfg = SpectralSynapseConfig::new(2, 2, 2).with_seed(5);
    let syn = cfg.init(&device);
    let x = SpectralTensor::from_host(
        1,
        2,
        2,
        vec![0.7, -0.4, 1.2, 0.3],
        vec![0.1, 0.9, -0.6, 0.2],
        &device,
    );
    let target = SpectralTensor::zeros(1, 2, 2, &device);
    let y = syn.forward(&x);
    let loss = spectral_mse(&y, &target).sum();
    let grads = loss.backward();
    let g_auto = syn.gain_re.grad(&grads);
    let g_vec = g_auto
        .map(|g| g.into_data().try_to_vec::<f32>().unwrap())
        .unwrap_or_else(|| vec![0.0; 8]);
    // finite difference on entry 0 of gain_re (plain device for values)
    let plain = Device::flex();
    let loss_at = |delta: f32| -> f32 {
        let mut re = syn.gain_re.val().clone().detach();
        let mut data = re.clone().into_data().try_to_vec::<f32>().unwrap();
        data[0] += delta;
        re = t3(data, [2, 2, 2]);
        let s2 = SpectralSynapse::with_tensors(
            re,
            syn.gain_im.val().clone().detach(),
            GainParam::Cartesian,
            false,
        );
        let x2 = x.clone().detach().to_device(&plain);
        let yy = s2.forward(&x2);
        mse_val_plain(&yy)
    };
    let eps = 1e-3f32;
    let fd = (loss_at(eps) - loss_at(-eps)) / (2.0 * eps);
    assert!(
        (g_vec[0] - fd).abs() < 2e-2 * (1.0 + fd.abs()),
        "autodiff {} vs finite-diff {fd}",
        g_vec[0]
    );
}

// local plain-device MSE value helper (target = 0)
fn mse_val_plain(z: &SpectralTensor) -> f32 {
    let (re, im) = z.to_host().unwrap();
    let s: f32 = re.iter().chain(&im).map(|v| v * v).sum();
    s / re.len() as f32
}
