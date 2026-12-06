//! Spectral neurons: resonators, mixers, saturations, oscillators.
//!
//! The BBA analogue of `neo_snn::neuron::Leaky` is [`ResonatorNeuron`]:
//! a per-bin complex pole `a_k = r_k e^{i theta_k}` — with `theta = 0`
//! and unit input gain it reduces exactly to Leaky's membrane recurrence
//! (no spike/reset: the envelope is the whole state).

mod mixer;
mod nonlinear;
mod oscillator;
mod resonator;
mod rlc;

pub use mixer::MixerNeuron;
pub use nonlinear::{
    AmplitudeSaturation, CombGenerator, KerrLikeCubic, PhasePreservingNonlinearity, SaturationKind,
    SquareLawDetector,
};
pub use oscillator::{
    OscillatorConfig, OscillatorNeuron, OscillatorState, kuramoto_pair_step, oscillator_spectrum,
};
pub use resonator::{ResonatorConfig, ResonatorNeuron, ResonatorState};
pub use rlc::{RLCConfig, RLCNeuron, RLCPreset, rlc_radius, rlc_theta};
