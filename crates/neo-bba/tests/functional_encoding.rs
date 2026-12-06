//! Integration tests for functional metrics + encoding (M3) and the
//! prelude completeness test (M4).

use burn::tensor::{Device, Tensor};
use neo_bba::functional::{
    capacity, capacity_table, crosstalk_from_grid, crosstalk_matrix, effective_capacity,
    mean_crosstalk,
};
use neo_bba::grid::FrequencyGrid;
use neo_bba::prelude::*;

fn dev() -> Device {
    Device::flex()
}

#[test]
fn capacity_table_exact() {
    assert_eq!(capacity(1000, 100, 1, false).scalars_per_interval, 100_000);
    assert_eq!(
        capacity(1000, 100, 10, false).scalars_per_interval,
        1_000_000
    );
    assert_eq!(
        capacity(1000, 100, 100, false).scalars_per_interval,
        10_000_000
    );
    assert_eq!(
        capacity(1000, 100, 100, true).scalars_per_interval,
        20_000_000
    );
    let t = capacity_table(1000, 100, &[1, 10, 100], true);
    assert_eq!(t[2].scalars_per_interval, 20_000_000);
    assert_eq!(t[0].physical_connections, 100_000);
}

#[test]
fn crosstalk_zero_orthogonal_positive_leaky() {
    let g = FrequencyGrid::linear(8, 0.0, 1000.0, 1e-3);
    assert!(mean_crosstalk(&crosstalk_from_grid(&g), 8) < 1e-9);
    assert!(mean_crosstalk(&crosstalk_matrix(&[10_500.0, 11_700.0], 1e-3), 2) > 0.05);
    let lg = FrequencyGrid::log(4, 1000.0, 1.3, 1e-3);
    assert!(mean_crosstalk(&crosstalk_from_grid(&lg), 4) > 0.005);
}

#[test]
fn effective_capacity_measures_separability() {
    let flat = SpectralTensor::from_host(2, 3, 8, vec![1.0; 48], vec![0.0; 48], &dev());
    assert!((effective_capacity(&flat).unwrap() * 8.0 - 8.0).abs() < 1e-4);
    let mut re = vec![0.0f32; 48];
    for i in (0..48).step_by(8) {
        re[i] = 1.0;
    }
    let single = SpectralTensor::from_host(2, 3, 8, re, vec![0.0; 48], &dev());
    assert!((effective_capacity(&single).unwrap() * 8.0 - 1.0).abs() < 1e-4);
}

#[test]
fn encoding_decoding_roundtrips() {
    let x2 = Tensor::<1>::from_floats([0.5f32, -1.5, 2.0, 0.25], &dev()).reshape([2, 2]);
    let z = amplitude_encode(&x2, 3);
    let mag = magnitude_decode(&z);
    assert_eq!(mag.dims(), [2, 2]);
    // amplitude_encode expands bin0 value to all bins -> mean = x
    let v = mag.into_data().try_to_vec::<f32>().unwrap();
    for (a, b) in v.iter().zip([0.5f32, 1.5, 2.0, 0.25]) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
    let p = phase_decode(&z);
    assert_eq!(p.dims(), [2, 2]);
    let pw = power_decode(&z);
    assert_eq!(pw.dims(), [2, 2]);
}

#[test]
fn losses_are_finite_and_ordered() {
    let device = dev();
    let pred = SpectralTensor::from_host(2, 2, 4, vec![1.0; 16], vec![0.0; 16], &device);
    let target = pred.clone();
    let mse = spectral_mse(&pred, &target)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
    assert!(mse < 1e-12);
    let pl = phase_loss(&pred, &target)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
    assert!(pl < 1e-5);
    let onehot = Tensor::<1>::from_floats([1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], &device)
        .reshape([2, 4]);
    let ce = magnitude_ce(&pred, &onehot)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
    assert!(ce.is_finite() && ce >= 0.0);
    assert!(try_spectral_mse(&pred, &SpectralTensor::zeros(1, 1, 1, &device)).is_err());
}

#[test]
fn noise_deterministic_and_quantization_bounded() {
    let device = dev();
    let z = SpectralTensor::from_host(1, 1, 4, vec![0.3; 4], vec![0.1; 4], &device);
    let cfg = NoiseConfig::new(3)
        .with_thermal_std(0.05)
        .with_quantization(4, 1.0);
    let a = apply_noise(&z, &cfg);
    let b = apply_noise(&z, &cfg);
    assert_eq!(a.to_host().unwrap().0, b.to_host().unwrap().0);
    let (re, _) = a.to_host().unwrap();
    assert!(re.iter().all(|v| v.abs() <= 1.0 + 1e-6), "{re:?}");
}
