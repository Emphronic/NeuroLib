//! [`DelaySynapse`]: a pure, trainable delay per physical connection.
//! In the frequency domain a delay is a *linear phase slope* across
//! bins: `H_k = g * e^{-2πi f_k τ}` (cf. `reference::delay_spectrum`).

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor};

use crate::error::{BbaError, Result, or_panic};
use crate::grid::FrequencyGrid;
use crate::spectrum::SpectralTensor;

/// Configuration of a [`DelaySynapse`].
#[derive(Debug, Clone)]
pub struct DelaySynapseConfig {
    /// Input units.
    pub in_units: usize,
    /// Output units.
    pub out_units: usize,
    /// Frequency bins `K`.
    pub bins: usize,
    /// Initial delay, in signaling intervals.
    pub delay_init: f32,
    /// Grid giving bin frequencies and the interval `T`; when `None`,
    /// bin `k` is taken at `k+1` cycles per interval and `T = 1` (i.e.
    /// phase slope `-2π (k+1) τ`).
    pub grid: Option<FrequencyGrid>,
    /// Initialization seed.
    pub seed: u64,
}

impl Default for DelaySynapseConfig {
    fn default() -> Self {
        Self {
            in_units: 1,
            out_units: 1,
            bins: 1,
            delay_init: 0.0,
            grid: None,
            seed: 42,
        }
    }
}

impl DelaySynapseConfig {
    /// New configuration.
    pub fn new(in_units: usize, out_units: usize, bins: usize) -> Self {
        Self {
            in_units,
            out_units,
            bins,
            ..Default::default()
        }
    }
    /// Set the initial delay (intervals).
    pub fn with_delay_init(mut self, delay_init: f32) -> Self {
        self.delay_init = delay_init;
        self
    }
    /// Attach a frequency grid.
    pub fn with_grid(mut self, grid: FrequencyGrid) -> Self {
        self.grid = Some(grid);
        self
    }
    /// Set the initialization seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    /// Create the layer.
    pub fn init(&self, device: &Device) -> DelaySynapse {
        DelaySynapse::new(self, device)
    }
}

/// Trainable per-connection delay with unit complex gain per connection
/// (gain parameters default to `1 + 0i` and are trainable).
#[derive(Module, Debug)]
pub struct DelaySynapse {
    /// Delay per connection `[out, in]`, in signaling intervals.
    pub delay_steps: Param<Tensor<2>>,
    /// Real part of the per-connection gain `[out, in]` (init 1).
    pub gain_re: Param<Tensor<2>>,
    /// Imaginary part of the per-connection gain `[out, in]` (init 0).
    pub gain_im: Param<Tensor<2>>,
    /// Bin frequencies (Hz) times interval `T`: cycles per interval.
    #[module(skip)]
    cycles_per_interval: Vec<f32>,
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

impl DelaySynapse {
    /// Create from configuration.
    ///
    /// # Panics
    /// If a grid is given whose bin count differs from `bins`.
    pub fn new(config: &DelaySynapseConfig, device: &Device) -> DelaySynapse {
        let cycles_per_interval: Vec<f32> = match &config.grid {
            Some(g) => {
                assert_eq!(
                    g.bins(),
                    config.bins,
                    "DelaySynapse: grid has {} bins, config says {}",
                    g.bins(),
                    config.bins
                );
                g.frequencies_hz()
                    .iter()
                    .map(|f| (f * g.interval_secs()) as f32)
                    .collect()
            }
            None => (1..=config.bins).map(|k| k as f32).collect(),
        };
        let shape = [config.out_units, config.in_units];
        let n = config.out_units * config.in_units;
        let delay_data = vec![config.delay_init; n];
        Self {
            delay_steps: Param::from_tensor(
                Tensor::<1>::from_floats(delay_data.as_slice(), device).reshape(shape),
            ),
            gain_re: Param::from_tensor(Tensor::<2>::ones(shape, device)),
            gain_im: Param::from_tensor(Tensor::<2>::zeros(shape, device)),
            cycles_per_interval,
            in_units: config.in_units,
            out_units: config.out_units,
            bins: config.bins,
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
    /// Delays `[out, in]` (intervals) as a tensor.
    pub fn delays(&self) -> Tensor<2> {
        self.delay_steps.val()
    }

    /// Effective gains `H[o,i,k] = g[o,i] * e^{-2πi (k cycles) τ[o,i]}`.
    pub fn effective_gains(&self) -> (Tensor<3>, Tensor<3>) {
        let device = self.delay_steps.val().device();
        let freq = Tensor::<1>::from_floats(self.cycles_per_interval.as_slice(), &device);
        // phase[o,i,k] = -2π * tau[o,i] * cycles[k]
        let tau = self
            .delay_steps
            .val()
            .reshape([self.out_units, self.in_units, 1]);
        let phase = tau
            .mul(freq.reshape([1, 1, self.bins]))
            .mul_scalar(-std::f32::consts::TAU);
        let (cos, sin) = (phase.clone().cos(), phase.sin());
        let g_re = self
            .gain_re
            .val()
            .reshape([self.out_units, self.in_units, 1]);
        let g_im = self
            .gain_im
            .val()
            .reshape([self.out_units, self.in_units, 1]);
        (
            g_re.clone()
                .mul(cos.clone())
                .sub(g_im.clone().mul(sin.clone())),
            g_re.mul(sin).add(g_im.mul(cos)),
        )
    }

    /// Forward with shape checks.
    pub fn try_forward(&self, x: &SpectralTensor) -> Result<SpectralTensor> {
        let [batch, units, bins] = x.dims();
        if units != self.in_units {
            return Err(BbaError::shape_msg(
                "DelaySynapse::forward",
                format!("[batch, {}, {}]", self.in_units, self.bins),
                [batch, units, bins],
            ));
        }
        if bins != self.bins {
            return Err(BbaError::Bins {
                op: "DelaySynapse::forward",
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
