//! Creating your own **spiking** neuron.
//!
//! The construction cluster lives here (moved out of `neo-snn`):
//!
//! * **Level 1 — code**: [`simple_neuron::SimpleNeuron`] (user dynamics +
//!   standard fire/reset) and [`advanced::AdvancedNeuronModel`] (full
//!   control: multi-port, custom events, hooks).
//! * **Level 2 — declarative equations**: [`neuron_program::NeuronProgram`]
//!   builder (`dv/dt = ...`) compiled to [`neuron_ir::NeuronIR`], with
//!   the CPU executor [`neuron_ir::step_ir`].
//! * **Level 4 — tensor**: [`tensor_neuron::TensorNeuron`] unifies
//!   `SpikingLayer` with `NeuronDefinition`.
//! * **Level 5 — kernels**: [`kernel_neuron`] (manual + IR lowering).
//! * **Lowering**: [`burn_lowering`] (IR → Burn tensors on the runtime
//!   `Device`, no silent CPU fallback) and [`cubecl_lowering`]
//!   (IR → CubeCL kernel source + honest compatibility checks).
//! * **Around the neuron**: multi-port I/O and event routing
//!   ([`event_engine`]), monitoring ([`monitor`]) and evolution of
//!   user models ([`neuron_evolution`]).
//!
//! The foundational types the `neo-snn` structural runtime itself is
//! built on stay defined in `neo-snn` and are re-exported below:
//! the expression tree ([`expr`], [`expr_parse`]), the multi-port
//! I/O types ([`neuron_io`]), the unified definition schema
//! ([`neuron_def`]) and the dynamic custom-model trait
//! ([`DynamicNeuronModel`]).

/// Level 3: full-control multi-port neuron model and hooks.
pub mod advanced;
/// **P6**: lower `NeuronIR` to Burn tensors (runtime `Device`, no silent CPU fallback).
pub mod burn_lowering;
/// **P6/P7 GPU**: `NeuronIR -> CubeCL` kernel source generation + honest checks.
pub mod cubecl_lowering;
/// Ordered event delivery: queue, routing, synapse adapters.
pub mod event_engine;
/// **KernelNeuron** (level 5): custom optimized kernels; manual + IR lowering.
pub mod kernel_neuron;
/// Monitoring & debugging of user models; debug mode, not in hot executors.
pub mod monitor;
/// **P15**: evolution of user models (parameter / structural / model modes).
pub mod neuron_evolution;
/// **NeuronIR**: computational IR, validation, optimization, CPU executor.
pub mod neuron_ir;
/// **EquationNeuron / NeuronProgram** (level 2): declarative neuron model.
pub mod neuron_program;
/// **SimpleNeuron** (level 1): user dynamics + standard Fire/Reset.
pub mod simple_neuron;
/// **TensorNeuron** (level 4): unify `SpikingLayer` with `NeuronDefinition`.
pub mod tensor_neuron;

// ── Foundational types defined in `neo-snn` (its structural runtime
//    depends on them, so they cannot move down into this crate
//    without a dependency cycle); re-exported as the public entry
//    point for creating user neurons. ─────────────────────────────

/// Declarative mathematical expression tree (`Expr`) — the language
/// `NeuronProgram` equations are written in. Defined in `neo-snn`.
pub use neo_snn::expr;
/// Safe textual parser (`&str -> Expr`, Brian2/GeNN-style). Defined in `neo-snn`.
pub use neo_snn::expr_parse;
/// Multi-port neuron I/O (`NeuronInput`, `NeuronOutput`, discrete events). Defined in `neo-snn`.
pub use neo_snn::neuron_io;
/// Unified `NeuronDefinition` schema shared by all construction
/// levels (ports, parameters, capabilities, backend checks).
/// Defined in `neo-snn::structural::neuron_def`.
pub use neo_snn::structural::neuron_def;
/// The scalar dynamic-model trait for the event-driven
/// `DynamicNetwork` (`step` / `init_state` / migration / codec /
/// evolution hooks), plus its type-erased instance and registry.
pub use neo_snn::structural::custom::{
    CustomNeuronInstance, CustomNeuronRegistry, CustomParameter, CustomStateEntry,
    DynamicNeuronModel, NeuronObservation, NeuronStepContext,
};
