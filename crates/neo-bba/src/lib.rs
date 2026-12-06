//! # neo-bba
//!
//! Broadband-analog (function-valued) neural networks for NeuroLib on
//! top of [Burn]: a connection carries a *waveform*, represented as a
//! spectrum of `K` frequency channels, each a complex coefficient
//! (amplitude + phase) — not a scalar (ANN) and not a spike event (SNN).
//! The mapping is waveform -> waveform.
//!
//! Capacity model (see [`functional::capacity`]): with 1000 neurons and
//! fan-out 100 there are 100,000 physical connections; an ANN carries
//! 100k scalars per interval, `K=10` frequencies 1M, `K=100` 10M, and
//! `K=100` with phase up to 20M — realized only while channels stay
//! separable, which [`functional::crosstalk_matrix`] and
//! [`functional::effective_capacity`] measure.
//!
//! Errors are typed: [`BbaError`] (see [`error`]); operations with a
//! `try_*` variant return [`Result`] instead of panicking.
//!
//! All stateful layers follow one contract —
//! [`layer::SpectralLayer`] (`init_state` / `step` / `forward_seq`) —
//! with the state either threaded by the caller or held in
//! [`layer::Session`].
//!
//! One step = one signaling interval; between steps the state is the
//! complex envelope per bin (rotating frame). See [`grid`] and
//! `DESIGN.md` for the model and its limits.
//!
//! ```ignore
//! use neo_bba::prelude::*;
//! ```
//!
//! [Burn]: https://github.com/tracel-ai/burn

/// Bridges to `neo-snn` (feature `snn`) and `neo-core` (feature `signal`).
pub mod bridge;
/// Scalar/image/time-series <-> spectrum coding.
pub mod encoding;
/// Typed crate errors.
pub mod error;
/// Losses on spectra, the capacity model, crosstalk metrics.
pub mod functional;
/// Frequency grid: bin frequencies and interval orthogonality.
pub mod grid;
/// The `SpectralLayer` contract, `Deferred` state and `Session` wrapper,
/// composite `SpectralLinear` / `SpectralStack`.
pub mod layer;
/// Spectral neurons: resonators, mixers, saturations, oscillators, RLC.
pub mod neuron;
/// Analog impairments: thermal/phase noise, quantization, mismatch.
pub mod noise;
/// The most commonly used types.
pub mod prelude;
/// Pure-Rust f64 CPU oracle for every operator (tests + kernel ground truth).
pub mod reference;
/// Resonator reservoir + ridge readout features.
pub mod reservoir;
/// Scalar type for CPU computations (`f32`/`f64`).
pub mod scalar;
/// [`SpectralTensor`]: a spectrum as paired real tensors `[batch, units, bins]`.
pub mod spectrum;
/// Spectral connections: per-bin gains, scalar gains, delays, masks.
pub mod synapse;
/// Telemetry snapshots (per-bin energy, phase coherence) for later GUI rendering.
pub mod telemetry;

pub use error::{BbaError, Result};

// The `neo-synk` kernels are available straight from `neo-bba`
// (and therefore as `neurolib::bba::...`): users do not need to know
// which crate holds the implementation.
pub use neo_synk::bba::{
    complex_scan_forward, complex_scan_reference, spectral_mix_forward, spectral_mix_reference,
};

/// The other `neo-synk::bba` kernels: `neo_bba::kernels::...`.
pub use neo_synk::bba as kernels;

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
