//! Creating your own **broadband-analog (spectral)** neuron:
//! implement [`CustomSpectralNeuron`] for arbitrary per-bin complex
//! dynamics and wrap it in [`CustomSpectralLayer`] — the BBA
//! counterpart of the SNN custom-neuron levels in [`crate::snn`].
//!
//! * [`CustomSpectralNeuron`] — the user-model trait (state, step,
//!   definitions), analogue of `neo_snn`'s `DynamicNeuronModel`.
//! * [`CustomSpectralLayer`] — adapter to `neo_bba::layer::SpectralLayer`
//!   (deferred state, `Session`, `forward_seq`), analogue of how the
//!   builtin `ResonatorNeuron` plugs in.
//! * [`SpectralNeuronDefinition`] — unified description (id, schema
//!   version, bins, parameters), analogue of `NeuronDefinition`.
//! * [`SaturatingResonator`] — a ready-made user-style model
//!   (per-bin pole + phase-preserving soft saturation) showing the
//!   shape of the API.

mod custom;

pub use custom::{
    CustomSpectralLayer, CustomSpectralNeuron, SaturatingResonator, SaturatingResonatorConfig,
    SaturatingResonatorState, SpectralModelLevel, SpectralNeuronDefinition,
};
