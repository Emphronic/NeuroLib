//! Spectral connections: a physical connection carries one complex gain
//! per frequency bin, so a layer has `out*in*K` complex parameters but
//! only `out*in` physical connections (see [`functional::capacity`](crate::functional::capacity)).
//!
//! * [`SpectralSynapse`] — per-bin complex gain `H[out,in,K]`; forward is
//!   the frequency-multiplexed MAC (K batched real matmuls via
//!   `neo_synk::bba::spectral_mix_forward`).
//! * [`ScalarSynapse`] — the same (complex) gain for every bin: exactly a
//!   dense ANN layer per bin, the compatibility baseline.
//! * [`DelaySynapse`] — pure delay: a linear phase slope across bins,
//!   with a trainable per-connection delay (cf. `neo_snn`'s `SynapticDelay`).
//! * [`MaskedSpectralSynapse`] — [`SpectralSynapse`] with a binary
//!   `[out,in]` mask (sparse physical connectivity).

mod delay_synapse;
mod masked_synapse;
mod scalar_synapse;
mod spectral_synapse;

pub use delay_synapse::{DelaySynapse, DelaySynapseConfig};
pub use masked_synapse::MaskedSpectralSynapse;
pub use scalar_synapse::{ScalarSynapse, ScalarSynapseConfig};
pub use spectral_synapse::{GainParam, SpectralSynapse, SpectralSynapseConfig};
