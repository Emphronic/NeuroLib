//! Measurable separability: crosstalk between bins, effective
//! capacity (participation ratio), per-bin SNR, energy proxy, and
//! lateral inhibition across bins.

use burn::tensor::Tensor;

use crate::error::Result;
use crate::grid::FrequencyGrid;
use crate::spectrum::SpectralTensor;

/// Crosstalk (Gram) matrix of exponentials over one interval:
/// `G[k,j] = |sinc(π (f_k − f_j) T)|` with `sinc(x) = sin(x)/x`,
/// `sinc(0) = 1`. Row-major `[K, K]`.
///
/// On an orthogonal grid (`f_k` integer multiples of `1/T`) every
/// off-diagonal is ~0: channels are separable and the full `K`-fold
/// capacity claim holds. Off-grid (or log-spaced) bins leak: `> 0`.
pub fn crosstalk_matrix(freqs_hz: &[f64], interval_secs: f64) -> Vec<f64> {
    let k = freqs_hz.len();
    let mut g = vec![0.0f64; k * k];
    for (i, &fi) in freqs_hz.iter().enumerate() {
        for (j, &fj) in freqs_hz.iter().enumerate() {
            let x = std::f64::consts::PI * (fi - fj) * interval_secs;
            g[i * k + j] = if x.abs() < 1e-12 {
                1.0
            } else {
                (x.sin() / x).abs()
            };
        }
    }
    g
}

/// [`crosstalk_matrix`] for a [`FrequencyGrid`].
pub fn crosstalk_from_grid(grid: &FrequencyGrid) -> Vec<f64> {
    crosstalk_matrix(&grid.frequencies_hz(), grid.interval_secs())
}

/// Mean off-diagonal crosstalk of a `[K, K]` row-major matrix.
pub fn mean_crosstalk(matrix: &[f64], bins: usize) -> f64 {
    if bins <= 1 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..bins {
        for j in 0..bins {
            if i != j {
                sum += matrix[i * bins + j];
            }
        }
    }
    sum / ((bins * (bins - 1)) as f64)
}

/// Effective capacity: participation ratio of per-bin energies,
/// `(Σ_k E_k)² / (K Σ_k E_k²) ∈ [0, 1]`, times `K` gives the number of
/// effectively separable channels. `E_k` is the mean power in bin `k`
/// over batch and units. Returns `0` for an all-zero spectrum.
///
/// (SVD-based variants are equivalent up to the choice of statistic;
/// the participation ratio is the SVD-free form used here.)
pub fn effective_capacity(z: &SpectralTensor) -> Result<f32> {
    let [batch, units, bins] = z.dims();
    let power = crate::error::tensor_to_vec(z.power(), "effective_capacity")?;
    let mut e = vec![0.0f64; bins];
    for idx in 0..batch * units * bins {
        e[idx % bins] += power[idx] as f64;
    }
    let denom = (batch * units) as f64;
    for v in &mut e {
        *v /= denom;
    }
    let sum: f64 = e.iter().sum();
    let sq: f64 = e.iter().map(|v| v * v).sum();
    if sum <= 0.0 || sq <= 0.0 {
        return Ok(0.0);
    }
    Ok(((sum * sum) / (bins as f64 * sq)) as f32)
}

/// Per-bin SNR in dB: `10 log10(P_signal / P_noise)` per bin
/// (powers averaged over batch and units), returned as `[bins]`.
pub fn per_bin_snr(signal: &SpectralTensor, noise: &SpectralTensor) -> Result<Tensor<1>> {
    signal.try_check_same("per_bin_snr", noise)?;
    let [batch, units, bins] = signal.dims();
    let p = |z: &SpectralTensor| z.power().mean_dim(0).mean_dim(1).reshape([bins]);
    let _ = (batch, units);
    let ratio = p(signal).div(p(noise).add_scalar(1e-12));
    Ok(ratio
        .log()
        .div_scalar(std::f32::consts::LN_10)
        .mul_scalar(10.0))
}

/// Total per-sample energy proxy: `sum |z|²` over units and bins,
/// shape `[batch]`.
pub fn energy_proxy(z: &SpectralTensor) -> Tensor<1> {
    let [batch, _, _] = z.dims();
    z.power().sum_dim(1).sum_dim(2).reshape([batch])
}

/// Lateral inhibition across bins (cf. `neo_snn::functional::winner_take_all`,
/// here over frequency): per unit, subtract `strength * mean_bin|z|`
/// from every bin magnitude (ReLU), phase preserved.
pub fn lateral_inhibition(z: &SpectralTensor, strength: f32) -> SpectralTensor {
    let mag = z.magnitude();
    let mean = mag.clone().mean_dim(2); // [B,U,1]
    let excess = mag.clone().sub(mean.mul_scalar(strength)).clamp_min(0.0);
    let scale = excess.div(mag.add_scalar(crate::spectrum::MAG_EPS));
    SpectralTensor {
        re: z.re.clone().mul(scale.clone()),
        im: z.im.clone().mul(scale),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn dev() -> Device {
        Device::flex()
    }

    #[test]
    fn crosstalk_zero_on_orthogonal_grid_and_positive_off_grid() {
        let g = FrequencyGrid::linear(4, 0.0, 1000.0, 1e-3);
        let m = crosstalk_from_grid(&g);
        assert!(mean_crosstalk(&m, 4) < 1e-9, "{m:?}");
        // Shift bins off the orthogonal grid (diffs 1.2/T): leakage > 0.
        let leaky = crosstalk_matrix(&[500.0, 1700.0, 2900.0], 1e-3);
        assert!(mean_crosstalk(&leaky, 3) > 0.1, "{leaky:?}");
        // log grid leaks too.
        let lg = FrequencyGrid::log(4, 1000.0, 1.5, 1e-3);
        assert!(mean_crosstalk(&crosstalk_from_grid(&lg), 4) > 0.01);
    }

    #[test]
    fn effective_capacity_is_k_for_flat_spectrum_and_one_for_single_bin() {
        let flat = SpectralTensor::from_host(1, 1, 4, vec![1.0; 4], vec![0.0; 4], &dev());
        let single =
            SpectralTensor::from_host(1, 1, 4, vec![1.0, 0.0, 0.0, 0.0], vec![0.0; 4], &dev());
        // participation ratio (normalized) = 1 for flat, 1/K for single bin
        assert!((effective_capacity(&flat).unwrap() - 1.0).abs() < 1e-5);
        assert!((effective_capacity(&single).unwrap() - 0.25).abs() < 1e-5);
        let zero = SpectralTensor::zeros(1, 1, 4, &dev());
        assert_eq!(effective_capacity(&zero).unwrap(), 0.0);
    }

    #[test]
    fn lateral_inhibition_suppresses_below_mean_bins() {
        // mags [3, 0, 0... ] mean=1 -> bin0 stays ~3-0.5=2.5 scaled.
        let z = SpectralTensor::from_host(1, 1, 3, vec![3.0, 0.1, 0.0], vec![0.0; 3], &dev());
        let y = lateral_inhibition(&z, 0.5);
        let mags = y.magnitude().into_data().try_to_vec::<f32>().unwrap();
        assert!(mags[0] > mags[1], "{mags:?}");
        assert!(mags[1] < 0.1, "{mags:?}"); // below strength*mean -> ~0
    }

    #[test]
    fn snr_positive_when_signal_dominates() {
        let s = SpectralTensor::from_host(1, 1, 2, vec![2.0, 1.0], vec![0.0; 2], &dev());
        let n = SpectralTensor::from_host(1, 1, 2, vec![0.2, 0.1], vec![0.0; 2], &dev());
        let snr = per_bin_snr(&s, &n)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(snr.iter().all(|v| *v > 15.0), "{snr:?}"); // 20 dB
    }
}
