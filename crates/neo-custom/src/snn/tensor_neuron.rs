//! **TensorNeuron** (level 4): unify user tensor models with the common
//! `NeuronDefinition`, on top of the existing [`SpikingLayer`].
//!
//! [`SpikingLayer`] is **not** rewritten. `TensorNeuron<L>` wraps any
//! `SpikingLayer` and adds a shared model descriptor + tensor backend
//! capabilities + surrogate/gradient policy. `SpikingLayer` already provides:
//! arbitrary `Input`/`Output`/`State`, tensor state, `Detach` (TBPTT),
//! `Surrogate`, custom tensor ops, `forward_seq`, batch. The `custom_tensor_neuron`
//! example (FitzHugh–Nagumo, two tensor variables, Burn autodiff + Adam) keeps
//! working unchanged.
//!
//! Honesty (§13): **arbitrary Rust callbacks cannot be auto-ported to GPU**;
//! autodiff is available only for ops supported by the chosen Burn backend or a
//! provided backend-specific implementation. This wrapper does not claim GPU.

use neo_snn::spiking_layer::SpikingLayer;
use neo_snn::structural::neuron_def::{
    BackendKind, ModelLevel, NeuronCapabilities, NeuronDefinition, NeuronMetadata,
    SerializationCapabilities, TrainingCapabilities,
};
use neo_snn::surrogate::Surrogate;

/// Gradient policy for spike reset (§10.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResetGradientPolicy {
    /// Keep gradient through reset.
    Keep,
    /// Detach state at reset (no gradient crossing spike reset).
    #[default]
    DetachAtReset,
    /// Straight-through (reset value constant; gradient through pre-reset value).
    StraightThrough,
}

/// Surrogate-gradient configuration. `hard forward` + `surrogate backward`,
/// separate from `detach/reset` and ordinary differentiable dynamics.
#[derive(Debug, Clone, Default)]
pub struct SurrogateGradientConfig {
    /// Reset-gradient policy.
    pub reset_policy: ResetGradientPolicy,
    /// Per-variable gradient retention (names match state fields).
    pub state_gradient: Vec<(String, neo_snn::structural::neuron_def::GradientPolicy)>,
    /// Custom surrogate provided by user (already a `Surrogate`).
    pub custom_surrogate: bool,
}

/// **TensorNeuron**: wrap a `SpikingLayer` with a common `NeuronDefinition`.
pub struct TensorNeuron<L: SpikingLayer> {
    /// The underlying `SpikingLayer`.
    pub layer: L,
    /// Model id.
    pub model_id: String,
    /// Schema version.
    pub schema_version: u32,
    /// Surrogate/gradient policy.
    pub gradient: SurrogateGradientConfig,
    /// Learnable-parameter names (Burn `Param`, separate from state).
    pub learnable_parameters: Vec<String>,
    /// Batch support flag.
    pub supports_batching: bool,
}

impl<L: SpikingLayer> TensorNeuron<L> {
    /// Wrap.
    pub fn new(layer: L, model_id: impl Into<String>) -> Self {
        Self {
            layer,
            model_id: model_id.into(),
            schema_version: 1,
            gradient: SurrogateGradientConfig::default(),
            learnable_parameters: Vec::new(),
            supports_batching: true,
        }
    }
    /// Set gradient policy.
    pub fn gradient(mut self, g: SurrogateGradientConfig) -> Self { self.gradient = g; self }
    /// Set learnable params.
    pub fn learnable(mut self, names: Vec<String>) -> Self { self.learnable_parameters = names; self }
    /// Delegate `init_state`.
    pub fn init_state(&self, batch: usize, device: &burn::tensor::Device) -> L::State { self.layer.init_state(batch, device) }
    /// Delegate `step`. Pass any `Surrogate` (built-in or custom).
    pub fn step<S: Surrogate + ?Sized>(&self, x: L::Input, state: L::State, surrogate: &S) -> (L::Output, L::State) {
        self.layer.step(x, state, surrogate)
    }

    /// Unified `NeuronDefinition`. `level=Tensor`. Honest tensor capabilities.
    pub fn definition(&self) -> NeuronDefinition<f32> {
        NeuronDefinition {
            metadata: NeuronMetadata::new(self.model_id.clone(), self.model_id.clone())
                .schema_version(self.schema_version)
                .level(ModelLevel::Tensor),
            // tensor state: arbitrary Rust struct; schema is informational
            state_schema: neo_snn::structural::neuron_def::StateSchema::arbitrary(),
            parameters: neo_snn::structural::neuron_def::ParameterSchema::default(),
            inputs: neo_snn::structural::neuron_def::InputSchema::legacy_scalar_current(),
            outputs: neo_snn::structural::neuron_def::OutputSchema::default(),
            spike_rule: neo_snn::structural::neuron_def::SpikeRule::Custom,
            reset_rule: neo_snn::structural::neuron_def::ResetRule::Custom,
            capabilities: NeuronCapabilities {
                custom_events: false,
                batching: self.supports_batching,
                sparse_execution: false,
                autodiff: true, // Burn; only for supported ops / provided backend impls
                custom_reset: true,
                custom_fire: true,
                full_control: true,
                arbitrary_rust_state: true,
                arbitrary_rust_callbacks: true, // not auto-ported to GPU
                stochastic: false,
                internal_timers: true,
                // honestly: BurnTensor where implemented; NOT auto GPU from arbitrary Rust
                supported_backends: vec![BackendKind::BurnTensor],
                serialization: SerializationCapabilities::default(),
                training: TrainingCapabilities {
                    autodiff: true,
                    learnable_parameters: !self.learnable_parameters.is_empty(),
                    per_variable_gradient: !self.gradient.state_gradient.is_empty(),
                    surrogate_gradients: true,
                    custom_surrogate: self.gradient.custom_surrogate,
                    detach_reset_policy: true,
                    bptt: true,
                    tbptt: true,
                },
                evolution: neo_snn::structural::neuron_def::EvolutionCapabilities::default(),
            },
        }
    }
}
