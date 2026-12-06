//! Prelude: all public crate types and functions needed in everyday work.
//!
//! ```ignore
//! use neo_bba::prelude::*;
//! ```
//!
//! The completeness of the prelude is checked by the `tests/prelude.rs`
//! test: it reads `pub use` from root modules and requires each name to
//! be re-exported here (or explicitly added to the test exception list).
//!
//! `Result` is deliberately NOT re-exported: glob-import would obscure
//! `std::result::Result` from the user. Use [`crate::Result`].
//! `telemetry` is deliberately not in the prelude (its `snapshot` name is
//! too generic); import `neo_bba::telemetry::...` explicitly.

#[cfg(feature = "signal")]
pub use crate::bridge::signal::{Waveform, signal_chunk_to_spectrum};
#[cfg(feature = "snn")]
pub use crate::bridge::snn::{SpikeSpectrumConfig, spectrum_to_spikes_lif, spikes_to_spectrum};
pub use crate::bridge::spectrum_to_envelope_spikes;
pub use crate::encoding::{
    amplitude_encode, complex_encode, image_encode, magnitude_decode, matched_filter_decode,
    phase_decode, phase_encode, power_decode, stft_encode, try_amplitude_encode,
    try_complex_encode, try_image_encode, try_matched_filter_decode, try_phase_encode,
    try_stft_encode,
};
pub use crate::error::BbaError;
pub use crate::functional::{
    CapacityReport, capacity, capacity_table, crosstalk_from_grid, crosstalk_matrix,
    effective_capacity, energy_proxy, lateral_inhibition, magnitude_ce, mean_crosstalk,
    per_bin_snr, phase_loss, power_ce, spectral_mse, try_magnitude_ce, try_phase_loss,
    try_power_ce, try_spectral_mse,
};
pub use crate::grid::{FrequencyGrid, GridSpacing};
pub use crate::layer::{
    Deferred, Detach, Session, SpectralLayer, SpectralLayerExt, SpectralLinear, SpectralStack,
    StackState, StepInput,
};
pub use crate::neuron::{
    AmplitudeSaturation, CombGenerator, KerrLikeCubic, MixerNeuron, OscillatorConfig,
    OscillatorNeuron, OscillatorState, PhasePreservingNonlinearity, RLCConfig, RLCNeuron,
    RLCPreset, ResonatorConfig, ResonatorNeuron, ResonatorState, SaturationKind, SquareLawDetector,
    kuramoto_pair_step, oscillator_spectrum, rlc_radius, rlc_theta,
};
pub use crate::noise::{LcgRng, NoiseConfig, apply_noise, finite_bandwidth, quantize_tensor};
pub use crate::reference::Cplx;
pub use crate::reservoir::{ResonatorReservoir, ResonatorReservoirConfig};
#[cfg(feature = "snn")]
pub use crate::reservoir::{RidgeReadout, accuracy, fit_readout, nmse, one_hot, pool_time};
pub use crate::scalar::Scalar;
pub use crate::spectrum::{
    MAG_EPS, SpectralShape, SpectralState, SpectralTensor, split_spectral_time,
};
pub use crate::synapse::{
    DelaySynapse, DelaySynapseConfig, GainParam, MaskedSpectralSynapse, ScalarSynapse,
    ScalarSynapseConfig, SpectralSynapse, SpectralSynapseConfig,
};
