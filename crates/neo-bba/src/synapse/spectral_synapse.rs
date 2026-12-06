//! [`SpectralSynapse`]: per-bin complex gains, frequency-multiplexed MAC.

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor};

use crate::error::{BbaError, Result, or_panic};
use crate::noise::LcgRng;
use crate::spectrum::SpectralTensor;

/// How a per-bin complex gain is parameterized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum GainParam {
    /// Store `(re, im)` directly.
    #[default]
    Cartesian,
    /// Store `(log|H|, phase)`; `|H| = exp(log_gain)`.
    Polar,
}

/// Configuration of a [`SpectralSynapse`].
#[derive(Debug, Clone, Copy)]
pub struct SpectralSynapseConfig {
    /// Input units.
    pub in_units: usize,
    /// Output units.
    pub out_units: usize,
    /// Frequency bins `K`.
    pub bins: usize,
    /// Gain parameterization.
    pub gain_param: GainParam,
    /// Passivity constraint `|H| <= 1` (magnitude squashed by `tanh`).
    pub passive: bool,
    /// Scale of the random initialization.
    pub init_scale: f32,
    /// Initialization seed (deterministic LCG).
    pub seed: u64,
}

impl Default for SpectralSynapseConfig {
    fn default() -> Self {
        Self {
            in_units: 1,
            out_units: 1,
            bins: 1,
            gain_param: GainParam::Cartesian,
            passive: false,
            init_scale: 0.5,
            seed: 42,
        }
    }
}

impl SpectralSynapseConfig {
    /// New configuration.
    pub fn new(in_units: usize, out_units: usize, bins: usize) -> Self {
        Self {
            in_units,
            out_units,
            bins,
            ..Default::default()
        }
    }
    /// Set the gain parameterization.
    pub fn with_gain_param(mut self, gain_param: GainParam) -> Self {
        self.gain_param = gain_param;
        self
    }
    /// Enable/disable the passivity constraint `|H| <= 1`.
    pub fn with_passive(mut self, passive: bool) -> Self {
        self.passive = passive;
        self
    }
    /// Set the initialization scale.
    pub fn with_init_scale(mut self, init_scale: f32) -> Self {
        self.init_scale = init_scale;
        self
    }
    /// Set the initialization seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    /// Create the layer.
    pub fn init(&self, device: &Device) -> SpectralSynapse {
        SpectralSynapse::new(self, device)
    }
}

/// Frequency-multiplexed complex linear layer:
/// `Y[b,o,k] = sum_i H[o,i,k] * X[b,i,k]` for every bin `k`.
#[derive(Module, Debug)]
pub struct SpectralSynapse {
    /// Stored gains, first component `[out, in, bins]`
    /// (re for Cartesian, log-gain for Polar).
    pub gain_re: Param<Tensor<3>>,
    /// Stored gains, second component `[out, in, bins]`
    /// (im for Cartesian, phase for Polar).
    pub gain_im: Param<Tensor<3>>,
    /// Gain parameterization (not trained).
    #[module(skip)]
    pub gain_param: GainParam,
    /// Passivity constraint (not trained).
    #[module(skip)]
    pub passive: bool,
    /// Input units.
    #[module(skip)]
    in_units: usize,
    /// Output units.
    #[module(skip)]
    out_units: usize,
    /// Bins `K`.
    #[module(skip)]
    bins: usize,
}

impl SpectralSynapse {
    /// Create from configuration (deterministic LCG init scaled by
    /// `init_scale`; for Polar, log-gain starts at `ln(init_scale)`).
    pub fn new(config: &SpectralSynapseConfig, device: &Device) -> SpectralSynapse {
        let n = config.out_units * config.in_units * config.bins;
        let mut rng = LcgRng::new(config.seed);
        let shape = [config.out_units, config.in_units, config.bins];
        let (re_data, im_data) = match config.gain_param {
            GainParam::Cartesian => {
                let re: Vec<f32> = (0..n).map(|_| rng.gaussian() * config.init_scale).collect();
                let im: Vec<f32> = (0..n).map(|_| rng.gaussian() * config.init_scale).collect();
                (re, im)
            }
            GainParam::Polar => {
                let lg = config.init_scale.max(1e-6).ln();
                let re: Vec<f32> = (0..n).map(|_| lg + rng.gaussian() * 0.1).collect();
                let im: Vec<f32> = (0..n)
                    .map(|_| rng.next_f32_range(-std::f32::consts::PI, std::f32::consts::PI))
                    .collect();
                (re, im)
            }
        };
        Self {
            gain_re: Param::from_tensor(
                Tensor::<1>::from_floats(re_data.as_slice(), device).reshape(shape),
            ),
            gain_im: Param::from_tensor(
                Tensor::<1>::from_floats(im_data.as_slice(), device).reshape(shape),
            ),
            gain_param: config.gain_param,
            passive: config.passive,
            in_units: config.in_units,
            out_units: config.out_units,
            bins: config.bins,
        }
    }

    /// Build from explicit stored-gain tensors `[out, in, bins]`
    /// (the same layout that would be stored in the parameters).
    pub fn with_tensors(
        re: Tensor<3>,
        im: Tensor<3>,
        gain_param: GainParam,
        passive: bool,
    ) -> Self {
        let [out_units, in_units, bins] = re.dims();
        assert_eq!(
            re.dims(),
            im.dims(),
            "SpectralSynapse::with_tensors: re/im shapes differ"
        );
        Self {
            gain_re: Param::from_tensor(re),
            gain_im: Param::from_tensor(im),
            gain_param,
            passive,
            in_units,
            out_units,
            bins,
        }
    }

    /// Input units.
    pub fn in_units(&self) -> usize {
        self.in_units
    }
    /// Output units.
    pub fn out_units(&self) -> usize {
        self.out_units
    }
    /// Bins `K`.
    pub fn bins(&self) -> usize {
        self.bins
    }
    /// Number of PHYSICAL connections: `out * in` (each carries `K` bins).
    pub fn physical_connections(&self) -> usize {
        self.out_units * self.in_units
    }
    /// Number of complex parameters: `out * in * K`.
    pub fn complex_parameters(&self) -> usize {
        self.out_units * self.in_units * self.bins
    }
    /// Number of real scalar parameters: `2 * out * in * K`.
    pub fn scalar_parameters(&self) -> usize {
        2 * self.complex_parameters()
    }

    /// Effective complex gains `H[out,in,bins]` after parameterization
    /// (Polar decoding and the optional passivity squash).
    pub fn effective_gains(&self) -> (Tensor<3>, Tensor<3>) {
        match self.gain_param {
            GainParam::Cartesian => {
                let (re, im) = (self.gain_re.val(), self.gain_im.val());
                if self.passive {
                    // |H'| = tanh(|H|): scale by tanh(|H|)/|H| (eps-guarded).
                    let mag = re
                        .clone()
                        .mul(re.clone())
                        .add(im.clone().mul(im.clone()))
                        .add_scalar(crate::spectrum::MAG_EPS * crate::spectrum::MAG_EPS)
                        .sqrt();
                    let scale = mag.clone().tanh().div(mag);
                    (re.mul(scale.clone()), im.mul(scale))
                } else {
                    (re, im)
                }
            }
            GainParam::Polar => {
                let mag_raw = self.gain_re.val().exp();
                let mag = if self.passive {
                    mag_raw.tanh()
                } else {
                    mag_raw
                };
                let phase = self.gain_im.val();
                (mag.clone().mul(phase.clone().cos()), mag.mul(phase.sin()))
            }
        }
    }

    /// Forward with shape checks (units and bins must match the config).
    pub fn try_forward(&self, x: &SpectralTensor) -> Result<SpectralTensor> {
        let [batch, units, bins] = x.dims();
        if units != self.in_units {
            return Err(BbaError::shape_msg(
                "SpectralSynapse::forward",
                format!("[batch, {}, {}]", self.in_units, self.bins),
                [batch, units, bins],
            ));
        }
        if bins != self.bins {
            return Err(BbaError::Bins {
                op: "SpectralSynapse::forward",
                expected: self.bins,
                actual: bins,
            });
        }
        let (h_re, h_im) = self.effective_gains();
        let (y_re, y_im) =
            neo_synk::bba::spectral_mix_forward(x.re.clone(), x.im.clone(), h_re, h_im);
        Ok(SpectralTensor { re: y_re, im: y_im })
    }

    /// [`try_forward`](Self::try_forward) with panic on error.
    pub fn forward(&self, x: &SpectralTensor) -> SpectralTensor {
        or_panic(self.try_forward(x))
    }
}
