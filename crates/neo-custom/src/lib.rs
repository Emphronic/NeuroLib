//! # neo-custom
//!
//! **User-defined neurons** for NeuroLib, in one place, for both
//! network kinds:
//!
//! * [`snn`] — creating your own spiking neuron: declarative equation
//!   models ([`snn::neuron_program::NeuronProgram`]), the computational
//!   IR ([`snn::neuron_ir::NeuronIR`]) and its CPU executor, lowering to
//!   Burn tensors / CubeCL source ([`snn::burn_lowering`],
//!   [`snn::cubecl_lowering`]), code-first neurons at several levels
//!   ([`snn::simple_neuron::SimpleNeuron`],
//!   [`snn::advanced::AdvancedNeuronModel`],
//!   [`snn::tensor_neuron::TensorNeuron`],
//!   [`snn::kernel_neuron`]), multi-port I/O, event routing, monitoring
//!   and evolution of user models.
//! * [`bba`] — creating your own broadband-analog (spectral) neuron:
//!   implement [`bba::CustomSpectralNeuron`] for arbitrary per-bin
//!   complex dynamics, wrap it in [`bba::CustomSpectralLayer`] and run
//!   it through the usual `SpectralLayer`/`Session` contract.
//!
//! The built-in layers and the runtime stay where they belong:
//! `neo-snn` (spiking layers, structural plasticity, executors) and
//! `neo-bba` (spectral layers/synapses). The foundational definition
//! types the structural runtime itself depends on — the expression
//! tree ([`snn::expr`]), multi-port I/O types ([`snn::neuron_io`]) and
//! the unified [`snn::neuron_def::NeuronDefinition`] schema — also
//! remain defined in `neo-snn` and are re-exported here, so user code
//! has a single entry point: **`neo_custom`**, not the framework
//! crates.

pub mod bba;
pub mod snn;
pub mod prelude;

pub use neo_bba as bba_crate;
pub use neo_snn as snn_crate;

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
