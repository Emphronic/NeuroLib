//! [`RLCNeuron`]: a band-pass resonator expressed as a pole placement.
//!
//! An analog band-pass with center `f0` and quality factor `Q` has
//! bandwidth `BW = f0/Q` Hz and peaks at `f0`. In the envelope domain
//! (one step = one interval `T`) bin `k` sees the pole
//! `a_k = r * e^{i theta_k}` with
//!
//! * `theta_k = 2π (f_k − f0) T` — the bin's offset from the center,
//!   so the response peaks exactly at the bin nearest `f0`;
//! * `r` from the exact discrete `-3 dB` placement
//!   (see [`rlc_radius`]): half-power width equals `BW`.
//!
//! Aliasing limit (see `DESIGN.md`): at one step per interval, detunings
//! that are integer multiples of `1/T` give `theta_k ≡ 0 (mod 2π)` and
//! are indistinguishable in the envelope — selectivity is measured
//! against envelope rotation rate, which is how the tests phrase it.
//!
//! [`RLCPreset`] mirrors `neo_snn`'s `AdExPreset` pattern.

use burn::module::Module;
use burn::tensor::{Device, Tensor};

use crate::grid::FrequencyGrid;
use crate::neuron::{ResonatorConfig, ResonatorNeuron, ResonatorState};
use crate::spectrum::SpectralTensor;

/// Preset quality factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RLCPreset {
    /// `Q = 50` (narrow band).
    HighQ,
    /// `Q = 10`.
    StandardQ,
    /// `Q = 2` (broadband).
    LowQ,
}

impl RLCPreset {
    /// Quality factor of the preset.
    pub fn q(&self) -> f64 {
        match self {
            RLCPreset::HighQ => 50.0,
            RLCPreset::StandardQ => 10.0,
            RLCPreset::LowQ => 2.0,
        }
    }
}

/// Radius for band-pass `f0`/`Q` over interval `T`.
///
/// Exact `-3 dB` placement: the half-power half-width `φ_h = π·BW·T`
/// (radians/step) of `|1/(1 − r e^{−iφ})|` solves
/// `cos φ_h = (1 + r² − 2(1−r)²) / (2r)`, i.e.
/// `r² − (4 − 2cos φ_h) r + 1 = 0`; the root below 1 is used
/// (clamped to `[0, 0.999]` for very wide bands).
pub fn rlc_radius(f0_hz: f64, q: f64, interval_secs: f64) -> f32 {
    let bw = f0_hz / q.max(1e-9);
    let phi_h = std::f64::consts::PI * bw * interval_secs;
    let c = phi_h.cos();
    let b = 4.0 - 2.0 * c;
    let disc = (b * b - 4.0).max(0.0).sqrt();
    let r = (b - disc) / 2.0;
    r.clamp(0.0, 0.999) as f32
}

/// Per-bin pole angles for center `f0`: `2π (f_k − f0) T` wrapped to `(-π, π]`.
pub fn rlc_theta(freqs_hz: &[f64], f0_hz: f64, interval_secs: f64) -> Vec<f32> {
    freqs_hz
        .iter()
        .map(|&f| {
            let p = std::f64::consts::TAU * (f - f0_hz) * interval_secs;
            let mut p = p % std::f64::consts::TAU;
            if p > std::f64::consts::PI {
                p -= std::f64::consts::TAU;
            } else if p < -std::f64::consts::PI {
                p += std::f64::consts::TAU;
            }
            p as f32
        })
        .collect()
}

/// Configuration of an [`RLCNeuron`].
#[derive(Debug, Clone)]
pub struct RLCConfig {
    /// Center frequency `f0`, Hz.
    pub f0_hz: f64,
    /// Quality factor.
    pub q: f64,
    /// Number of bins.
    pub bins: usize,
    /// Interval `T`, seconds (when no grid is given).
    pub interval_secs: f64,
    /// Optional grid supplying bin frequencies (wins over `interval_secs`).
    pub grid: Option<FrequencyGrid>,
}

impl RLCConfig {
    /// New from `f0`/`Q` with a grid.
    pub fn with_grid(f0_hz: f64, q: f64, grid: FrequencyGrid) -> Self {
        Self {
            f0_hz,
            q,
            bins: grid.bins(),
            interval_secs: grid.interval_secs(),
            grid: Some(grid),
        }
    }
    /// New from preset quality.
    pub fn preset(preset: RLCPreset, f0_hz: f64, grid: FrequencyGrid) -> Self {
        Self::with_grid(f0_hz, preset.q(), grid)
    }
    /// Bandwidth `f0/Q`, Hz.
    pub fn bandwidth_hz(&self) -> f64 {
        self.f0_hz / self.q
    }
    /// Create the neuron.
    pub fn init(&self, device: &Device) -> RLCNeuron {
        RLCNeuron::new(self, device)
    }
}

impl Default for RLCConfig {
    fn default() -> Self {
        Self {
            f0_hz: 1000.0,
            q: 10.0,
            bins: 8,
            interval_secs: 1e-3,
            grid: None,
        }
    }
}

/// Band-pass resonator neuron (a [`ResonatorNeuron`] with RLC poles).
#[derive(Module, Debug)]
pub struct RLCNeuron {
    /// Wrapped resonator with the RLC pole placement.
    pub resonator: ResonatorNeuron,
    /// Center frequency, Hz.
    #[module(skip)]
    f0_hz: f64,
    /// Quality factor.
    #[module(skip)]
    q: f64,
}

impl RLCNeuron {
    /// Create from configuration.
    ///
    /// # Panics
    /// If a grid is given with a bin count different from `bins`.
    pub fn new(config: &RLCConfig, device: &Device) -> Self {
        let (freqs, t) = match &config.grid {
            Some(g) => {
                assert_eq!(
                    g.bins(),
                    config.bins,
                    "RLCNeuron: grid/config bins mismatch"
                );
                (g.frequencies_hz(), g.interval_secs())
            }
            None => {
                let base = 1.0 / config.interval_secs;
                (
                    (1..=config.bins)
                        .map(|k| k as f64 * base)
                        .collect::<Vec<_>>(),
                    config.interval_secs,
                )
            }
        };
        let radius = rlc_radius(config.f0_hz, config.q, t);
        let theta = rlc_theta(&freqs, config.f0_hz, t);
        let cfg = ResonatorConfig::default();
        let mut neuron = ResonatorNeuron::new(&cfg, config.bins, device);
        // Overwrite with the RLC placement (raw radius via logit).
        let r_raw = crate::neuron::resonator::logit(radius.clamp(0.001, 0.999));
        neuron.radius_raw = burn::module::Param::from_tensor(Tensor::from_floats(
            vec![r_raw; config.bins].as_slice(),
            device,
        ));
        neuron.theta =
            burn::module::Param::from_tensor(Tensor::<1>::from_floats(theta.as_slice(), device));
        Self {
            resonator: neuron,
            f0_hz: config.f0_hz,
            q: config.q,
        }
    }

    /// Center frequency, Hz.
    pub fn f0_hz(&self) -> f64 {
        self.f0_hz
    }
    /// Quality factor.
    pub fn q(&self) -> f64 {
        self.q
    }
    /// Bandwidth `f0/Q`, Hz.
    pub fn bandwidth_hz(&self) -> f64 {
        self.f0_hz / self.q
    }
    /// Bins.
    pub fn bins(&self) -> usize {
        self.resonator.bins()
    }
    /// One step (delegates to the wrapped resonator).
    pub fn try_step(
        &self,
        x: &SpectralTensor,
        state: &ResonatorState,
    ) -> crate::error::Result<(SpectralTensor, ResonatorState)> {
        self.resonator.try_step(x, state)
    }
    /// [`try_step`](Self::try_step) with panic on error.
    pub fn step(
        &self,
        x: &SpectralTensor,
        state: &ResonatorState,
    ) -> (SpectralTensor, ResonatorState) {
        self.resonator.step(x, state)
    }
}
