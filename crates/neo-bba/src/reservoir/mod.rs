//! [`ResonatorReservoir`]: a random bank of resonators with sparse
//! spectral mixing and spectral-radius control (cf. `neo_snn`'s
//! `EchoStateNetwork`), feeding a ridge readout.
//!
//! Under feature `snn` the readout types are reused from `neo-snn`
//! ([`RidgeReadout`], [`pool_time`](neo_snn::reservoir::pool_time),
//! [`one_hot`](neo_snn::reservoir::one_hot), [`accuracy`](neo_snn::reservoir::accuracy),
//! [`nmse`](neo_snn::reservoir::nmse)) via [`fit_readout`]; without it
//! the reservoir still produces pooled features ([`ResonatorReservoir::features`]).

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor};

use crate::error::{BbaError, Result};
use crate::neuron::{ResonatorConfig, ResonatorNeuron, ResonatorState};
use crate::noise::LcgRng;
use crate::spectrum::SpectralTensor;

#[cfg(feature = "snn")]
pub use neo_snn::reservoir::{RidgeReadout, accuracy, nmse, one_hot, pool_time};

/// Reservoir configuration.
#[derive(Debug, Clone, Copy)]
pub struct ResonatorReservoirConfig {
    /// Reservoir units.
    pub units: usize,
    /// Bins `K`.
    pub bins: usize,
    /// Sparsity of the mixing (fraction of kept connections).
    pub density: f32,
    /// Target spectral radius of the mixing (per-bin average).
    pub spectral_radius: f32,
    /// Input scaling.
    pub input_scale: f32,
    /// Resonator radius init.
    pub radius_init: f32,
    /// Resonator theta init.
    pub theta_init: f32,
    /// Seed.
    pub seed: u64,
}

impl Default for ResonatorReservoirConfig {
    fn default() -> Self {
        Self {
            units: 32,
            bins: 4,
            density: 0.2,
            spectral_radius: 0.9,
            input_scale: 1.0,
            radius_init: 0.9,
            theta_init: 0.0,
            seed: 42,
        }
    }
}

impl ResonatorReservoirConfig {
    /// New with size.
    pub fn new(units: usize, bins: usize) -> Self {
        Self {
            units,
            bins,
            ..Default::default()
        }
    }
    /// Set target spectral radius.
    pub fn with_spectral_radius(mut self, spectral_radius: f32) -> Self {
        self.spectral_radius = spectral_radius;
        self
    }
    /// Set density.
    pub fn with_density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }
    /// Set seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    /// Create the reservoir.
    pub fn init(&self, device: &Device) -> ResonatorReservoir {
        ResonatorReservoir::new(self, device)
    }
}

/// Random resonator bank + sparse per-bin mixing. Parameters exist
/// (so the reservoir is a `Module`) but are not meant to be trained —
/// only the readout is, exactly like an echo-state network.
#[derive(Module, Debug)]
pub struct ResonatorReservoir {
    /// Resonator bank dynamics.
    pub resonator: ResonatorNeuron,
    /// Mixing gains `[units, units, bins]` (re).
    pub mix_re: Param<Tensor<3>>,
    /// Mixing gains (im).
    pub mix_im: Param<Tensor<3>>,
    /// Input scaling (not trained).
    #[module(skip)]
    input_scale: f32,
    /// Units.
    #[module(skip)]
    units: usize,
    /// Bins.
    #[module(skip)]
    bins: usize,
}

/// Power-iteration spectral radius of a real square matrix (host).
fn spectral_radius_host(m: &[f32], n: usize) -> f64 {
    let mut v = vec![1.0f64; n];
    for _ in 0..60 {
        let mut w = vec![0.0f64; n];
        for i in 0..n {
            for j in 0..n {
                w[i] += m[i * n + j] as f64 * v[j];
            }
        }
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
        for (x, y) in v.iter_mut().zip(&w) {
            *x = y / norm;
        }
    }
    let mut w = vec![0.0f64; n];
    for i in 0..n {
        for j in 0..n {
            w[i] += m[i * n + j] as f64 * v[j];
        }
    }
    let num: f64 = v.iter().zip(&w).map(|(a, b)| a * b).sum();
    let den: f64 = v.iter().map(|a| a * a).sum::<f64>().max(1e-300);
    (num / den).abs()
}

impl ResonatorReservoir {
    /// Create (deterministic under `config.seed`); mixing is scaled to
    /// the target spectral radius (averaged over bins).
    pub fn new(config: &ResonatorReservoirConfig, device: &Device) -> ResonatorReservoir {
        let (n, k) = (config.units, config.bins);
        let mut rng = LcgRng::new(config.seed);
        let total = n * n * k;
        let mut re = vec![0.0f32; total];
        let mut im = vec![0.0f32; total];
        for idx in 0..total {
            if rng.next_f32() < config.density {
                re[idx] = rng.gaussian();
                im[idx] = rng.gaussian();
            }
        }
        // Spectral radius per bin on |H| matrices, averaged, then scaled.
        let mut radii = vec![0.0f64; k];
        for (bin, slot) in radii.iter_mut().enumerate() {
            let mut m = vec![0.0f32; n * n];
            for o in 0..n {
                for i in 0..n {
                    let idx = (o * n + i) * k + bin;
                    m[o * n + i] = (re[idx] * re[idx] + im[idx] * im[idx]).sqrt();
                }
            }
            *slot = spectral_radius_host(&m, n);
        }
        let avg = radii.iter().sum::<f64>() / k as f64;
        if avg > 1e-12 {
            let scale = (config.spectral_radius as f64 / avg) as f32;
            for v in re.iter_mut().chain(im.iter_mut()) {
                *v *= scale;
            }
        }
        let resonator = ResonatorNeuron::new(
            &ResonatorConfig::new(config.radius_init).with_theta_init(config.theta_init),
            k,
            device,
        );
        ResonatorReservoir {
            resonator,
            mix_re: Param::from_tensor(
                Tensor::<1>::from_floats(re.as_slice(), device).reshape([n, n, k]),
            ),
            mix_im: Param::from_tensor(
                Tensor::<1>::from_floats(im.as_slice(), device).reshape([n, n, k]),
            ),
            input_scale: config.input_scale,
            units: n,
            bins: k,
        }
    }

    /// Units.
    pub fn units(&self) -> usize {
        self.units
    }
    /// Bins.
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// One step: `z' = resonator(spectral_mix(z, H) + input_scale * x)`.
    /// Input units must equal the reservoir units (documented design:
    /// the reservoir is driven in its own unit space).
    pub fn try_step(
        &self,
        x: &SpectralTensor,
        state: &ResonatorState,
    ) -> Result<(SpectralTensor, ResonatorState)> {
        if x.units() != self.units || x.bins() != self.bins {
            return Err(BbaError::shape_msg(
                "ResonatorReservoir::step",
                format!("[batch, {}, {}]", self.units, self.bins),
                x.dims(),
            ));
        }
        let (m_re, m_im) = neo_synk::bba::spectral_mix_forward(
            state.z.re.clone(),
            state.z.im.clone(),
            self.mix_re.val(),
            self.mix_im.val(),
        );
        let driven = SpectralTensor {
            re: m_re.add(x.re.clone().mul_scalar(self.input_scale)),
            im: m_im.add(x.im.clone().mul_scalar(self.input_scale)),
        };
        self.resonator.try_step(&driven, state)
    }

    /// [`try_step`](Self::try_step) with panic on error.
    pub fn step(
        &self,
        x: &SpectralTensor,
        state: &ResonatorState,
    ) -> (SpectralTensor, ResonatorState) {
        crate::error::or_panic(self.try_step(x, state))
    }

    /// Run a sequence, returning all states (outputs) and the final state.
    pub fn forward_seq(
        &self,
        x_seq: Vec<SpectralTensor>,
        state: &ResonatorState,
    ) -> (Vec<SpectralTensor>, ResonatorState) {
        let mut state = state.clone();
        let mut out = Vec::with_capacity(x_seq.len());
        for x in &x_seq {
            let (y, next) = self.step(x, &state);
            state = next;
            out.push(y);
        }
        (out, state)
    }

    /// Pooled features for the readout: mean magnitude and mean power
    /// over time and bins, concatenated -> `[batch, 2*units]`.
    pub fn features(&self, outputs: &[SpectralTensor]) -> Result<Tensor<2>> {
        if outputs.is_empty() {
            return Err(BbaError::EmptySequence {
                op: "ResonatorReservoir::features",
            });
        }
        let [batch, units, _] = outputs[0].dims();
        let device = outputs[0].device();
        let mut mag_sum = Tensor::<2>::zeros([batch, units], &device);
        let mut pow_sum = Tensor::<2>::zeros([batch, units], &device);
        for z in outputs {
            mag_sum = mag_sum.add(z.magnitude().mean_dim(2).reshape([batch, units]));
            pow_sum = pow_sum.add(z.power().mean_dim(2).reshape([batch, units]));
        }
        let t = outputs.len() as f32;
        Ok(Tensor::cat(
            vec![
                mag_sum.div_scalar(t).reshape([batch, units]),
                pow_sum.div_scalar(t).reshape([batch, units]),
            ],
            1,
        ))
    }
}

#[cfg(feature = "snn")]
/// Fit a `neo-snn` ridge readout on reservoir features.
pub fn fit_readout(features: Tensor<2>, targets: Tensor<2>, lambda: f32) -> Result<RidgeReadout> {
    RidgeReadout::fit_tensor(features, targets, lambda).map_err(|e| BbaError::Record {
        what: "ResonatorReservoir::fit_readout",
        reason: e.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn dev() -> Device {
        Device::flex()
    }

    #[test]
    fn reservoir_steps_and_pools_features() {
        let device = dev();
        let res = ResonatorReservoirConfig::new(4, 3).init(&device);
        let mut state = ResonatorState::zeros(2, 4, 3, &device);
        let xs: Vec<SpectralTensor> = (0..5)
            .map(|_| SpectralTensor::from_host(2, 4, 3, vec![0.3; 24], vec![0.0; 24], &device))
            .collect();
        let mut outs = Vec::new();
        for x in &xs {
            let (y, next) = res.step(x, &state);
            assert_eq!(y.dims(), [2, 4, 3]);
            state = next;
            outs.push(y);
        }
        let feats = res.features(&outs).unwrap();
        assert_eq!(feats.dims(), [2, 8]);
        // deterministic: same seed -> same first step
        let res2 = ResonatorReservoirConfig::new(4, 3).init(&device);
        let st0 = ResonatorState::zeros(2, 4, 3, &device);
        let (y1, _) = res.step(&xs[0], &st0);
        let (y2, _) = res2.step(&xs[0], &st0);
        assert_eq!(
            y1.re.into_data().try_to_vec::<f32>().unwrap(),
            y2.re.into_data().try_to_vec::<f32>().unwrap()
        );
    }
}
