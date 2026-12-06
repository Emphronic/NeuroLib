//! SNN bridge (feature `snn`): spike train <-> spectrum.
//!
//! * spikes -> spectrum: per-interval Fourier coefficients of the spike
//!   times (DFT over the steps axis, optional `[0.25, 0.5, 0.25]` bin
//!   smoothing as a kernel-smoothing stand-in);
//! * spectrum -> spikes: threshold on the band envelope, or a `neo-snn`
//!   `Leaky` driven by the per-bin envelope sequence.

use burn::tensor::{Device, Tensor};

use crate::error::{BbaError, Result};
use crate::spectrum::SpectralTensor;

/// Configuration for [`spikes_to_spectrum`].
#[derive(Debug, Clone, Copy)]
pub struct SpikeSpectrumConfig {
    /// Number of output bins.
    pub bins: usize,
    /// Smooth adjacent bins with `[0.25, 0.5, 0.25]`.
    pub smooth: bool,
}

impl Default for SpikeSpectrumConfig {
    fn default() -> Self {
        Self {
            bins: 8,
            smooth: false,
        }
    }
}

/// Spike train `[batch, steps, units]` (0/1) -> spectrum
/// `[batch, units, bins]`: `X_k = (1/T) sum_t s[t] e^{-2πi k t / T}`.
pub fn spikes_to_spectrum(
    spikes: &Tensor<3>,
    config: &SpikeSpectrumConfig,
) -> Result<SpectralTensor> {
    let [batch, steps, units] = spikes.dims();
    if steps == 0 {
        return Err(BbaError::EmptySequence {
            op: "bridge::snn::spikes_to_spectrum",
        });
    }
    if config.bins == 0 || config.bins > steps {
        return Err(BbaError::Bins {
            op: "bridge::snn::spikes_to_spectrum",
            expected: steps,
            actual: config.bins,
        });
    }
    let device = spikes.device();
    let bins = config.bins;
    let mut cos_data = vec![0.0f32; steps * bins];
    let mut sin_data = vec![0.0f32; steps * bins];
    for t in 0..steps {
        for k in 0..bins {
            let ang = std::f32::consts::TAU * (k * t) as f32 / steps as f32;
            cos_data[t * bins + k] = ang.cos() / steps as f32;
            sin_data[t * bins + k] = ang.sin() / steps as f32;
        }
    }
    // [B,T,U] -> [B,U,T] -> [B*U, T]
    let series = spikes
        .clone()
        .permute([0, 2, 1])
        .reshape([batch * units, steps]);
    let cos_m = Tensor::<1>::from_floats(cos_data.as_slice(), &device).reshape([steps, bins]);
    let sin_m = Tensor::<1>::from_floats(sin_data.as_slice(), &device).reshape([steps, bins]);
    let mut re = series.clone().matmul(cos_m).reshape([batch, units, bins]);
    let mut im = series
        .matmul(sin_m)
        .mul_scalar(-1.0)
        .reshape([batch, units, bins]);
    if config.smooth && bins >= 3 {
        re = smooth_bins(re, batch, units, bins);
        im = smooth_bins(im, batch, units, bins);
    }
    Ok(SpectralTensor { re, im })
}

fn smooth_bins(x: Tensor<3>, batch: usize, units: usize, bins: usize) -> Tensor<3> {
    let device = x.device();
    let left = Tensor::cat(
        vec![
            x.clone().slice([0..batch, 0..units, 0..1]),
            x.clone().slice([0..batch, 0..units, 0..bins - 1]),
        ],
        2,
    );
    let right = Tensor::cat(
        vec![
            x.clone().slice([0..batch, 0..units, 1..bins]),
            x.clone().slice([0..batch, 0..units, bins - 1..bins]),
        ],
        2,
    );
    let _ = device;
    x.mul_scalar(0.5)
        .add(left.mul_scalar(0.25))
        .add(right.mul_scalar(0.25))
}

/// Spectrum -> spikes by LIF on the band envelope: the per-bin
/// magnitude sequence (bins as time steps) drives a `neo-snn` `Leaky`;
/// returns spikes `[batch, bins, units]` and the final state.
pub fn spectrum_to_spikes_lif(
    z: &SpectralTensor,
    leaky: &neo_snn::neuron::Leaky,
    surrogate: &(dyn neo_snn::surrogate::Surrogate + 'static),
) -> (Tensor<3>, neo_snn::state::NeuronState) {
    let [batch, units, bins] = z.dims();
    let device = z.device();
    let mag = z.magnitude();
    let mut state = neo_snn::state::NeuronState::zeros_mem_only(&device, batch, units);
    let mut spikes = Vec::with_capacity(bins);
    for k in 0..bins {
        let env = mag
            .clone()
            .slice([0..batch, 0..units, k..k + 1])
            .reshape([batch, units]);
        let (spk, next) = leaky.step(env, &state, surrogate);
        state = next;
        spikes.push(spk);
    }
    if spikes.is_empty() {
        return (Tensor::<3>::zeros([batch, 0, units], &device), state);
    }
    (Tensor::stack::<3>(spikes, 1), state)
}

/// Device helper for hosts constructing tensors.
pub fn device_of(z: &SpectralTensor) -> Device {
    z.device()
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn dev() -> Device {
        Device::flex()
    }

    #[test]
    fn periodic_spikes_peak_at_their_frequency() {
        // Units spike every 4 of 16 steps -> energy at bin 16/4 = 4.
        let (b, t, u) = (1usize, 16usize, 1usize);
        let mut data = vec![0.0f32; b * t * u];
        for step in (0..t).step_by(4) {
            data[step * u] = 1.0;
        }
        let spikes = Tensor::<1>::from_floats(data.as_slice(), &dev()).reshape([b, t, u]);
        let z = spikes_to_spectrum(
            &spikes,
            &SpikeSpectrumConfig {
                bins: 8,
                smooth: false,
            },
        )
        .unwrap();
        let mags = z.magnitude().into_data().try_to_vec::<f32>().unwrap();
        let best = mags
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(best, 4, "{mags:?}");
    }

    #[test]
    fn envelope_spikes_threshold() {
        let z = SpectralTensor::from_host(1, 2, 2, vec![2.0, 0.0, 0.0, 0.0], vec![0.0; 4], &dev());
        let s = spectrum_to_spikes_lif_check(&z);
        assert_eq!(s, vec![1.0, 0.0]);
    }

    fn spectrum_to_spikes_lif_check(z: &SpectralTensor) -> Vec<f32> {
        crate::bridge::spectrum_to_envelope_spikes(z, 0.5)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
    }
}
