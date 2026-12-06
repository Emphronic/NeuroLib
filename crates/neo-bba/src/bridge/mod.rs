//! Bridges to the neighbouring crates (feature-gated):
//!
//! * [`snn`] (feature `snn`) — spike trains <-> spectra;
//! * [`signal`] (feature `signal`) — `neo_core::SignalChunk` <->
//!   `Waveform` <-> spectrum.
//!
//! Feature-independent helpers live here too: envelope thresholding.

use burn::tensor::Tensor;

use crate::spectrum::SpectralTensor;

#[cfg(feature = "signal")]
pub mod signal;
#[cfg(feature = "snn")]
pub mod snn;

/// Envelope spikes: `1` where the mean bin magnitude of a unit exceeds
/// `threshold`, else `0` — output `[batch, units]`.
pub fn spectrum_to_envelope_spikes(z: &SpectralTensor, threshold: f32) -> Tensor<2> {
    crate::encoding::magnitude_decode(z)
        .greater_elem(threshold)
        .float()
}
