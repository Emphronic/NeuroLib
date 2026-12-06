//! **AdvancedNeuron** (level 3): full control, BaseNode-style.
//!
//! No fixed Charge→Fire→Reset pipeline, no fixed state layout, no single input,
//! no `bool`-only output. Arbitrary user Rust state; multiple input ports;
//! multiple output ports; custom events; conditional transitions; optional
//! lifecycle hooks. Integrates with the existing type-erasure
//! ([`CustomNeuronInstance`]) and the dynamic network via [`AdvancedToDynamic`],
//! and with `NeuronDefinition`.
//!
//! Plasticity, synapse handling and structural evolution are **not** part of
//! this trait (they are separate systems); see [`crate::snn::event_engine`] and the
//! structural `plasticity` module.

use std::collections::BTreeMap;
use std::fmt::Debug;

use neo_snn::scalar::Scalar;
use neo_snn::structural::custom::{CustomStateEntry, DynamicNeuronModel, NeuronObservation, NeuronStepContext};
use neo_snn::structural::error::StructuralResult;
use neo_snn::structural::neuron_def::{NeuronCapabilities, NeuronDefinition, NeuronMetadata, ModelLevel};
use neo_snn::structural::topology::ParamLimits;
use neo_snn::neuron_io::{NeuronInput, NeuronOutput, OutputEvent};

/// Limits passed to `validate`.
pub type NeuronLimits<T> = ParamLimits<T>;

/// Context for `init_state`.
#[derive(Debug, Clone, Copy)]
pub struct NeuronInitContext<T = f32> {
    /// Neuron id.
    pub neuron_id: u64,
    /// Global sample/episode counter.
    pub sample: u64,
    /// `dt`.
    pub dt: T,
}

impl<T: Scalar> NeuronInitContext<T> {
    /// Manual context.
    pub fn manual(neuron_id: u64) -> Self {
        Self { neuron_id, sample: 0, dt: T::ONE }
    }
}

/// **AdvancedNeuronModel** (level 3).
pub trait AdvancedNeuronModel<T: Scalar>: Clone + Send + Sync + 'static {
    /// Arbitrary user state.
    type State: Clone + Debug + Send + Sync + 'static;

    /// Stable model id.
    fn model_id(&self) -> &'static str;
    /// Schema version.
    fn schema_version(&self) -> u32 {
        1
    }

    /// `init_state`.
    fn init_state(&self, context: &NeuronInitContext<T>) -> StructuralResult<Self::State>;

    /// Full step control. Returns full multi-output [`NeuronOutput`].
    fn step(
        &self,
        input: &NeuronInput<T>,
        state: &mut Self::State,
        context: &NeuronStepContext<T>,
    ) -> StructuralResult<NeuronOutput<T>>;

    /// Validate.
    fn validate(&self, limits: &NeuronLimits<T>) -> StructuralResult<()> {
        let _ = limits;
        Ok(())
    }

    /// Observation (membrane etc.); see also `observe_all`.
    fn observe(&self, state: &Self::State) -> NeuronObservation<T> {
        let _ = state;
        NeuronObservation::default()
    }

    /// All named variables (matches `StateSchema`); for monitoring.
    fn observe_all(&self, state: &Self::State) -> BTreeMap<String, T> {
        let _ = state;
        BTreeMap::new()
    }

    /// Reset state.
    fn reset_state(&self, state: &mut Self::State, context: &NeuronStepContext<T>) -> StructuralResult<()> {
        let _ = (state, context);
        Ok(())
    }

    // -----------------------------------------------------------------
    // Optional lifecycle hooks (none mandatory)
    // -----------------------------------------------------------------

    /// Called once after `init_state`.
    fn on_initialize(&self, _state: &mut Self::State, _context: &NeuronInitContext<T>) -> StructuralResult<()> { Ok(()) }
    /// Called before `step`.
    fn on_pre_step(&self, _input: &NeuronInput<T>, _state: &mut Self::State, _context: &NeuronStepContext<T>) -> StructuralResult<()> { Ok(()) }
    /// Called after `step`.
    fn on_post_step(&self, _input: &NeuronInput<T>, _state: &mut Self::State, _output: &NeuronOutput<T>, _context: &NeuronStepContext<T>) -> StructuralResult<()> { Ok(()) }
    /// Called when a spike is emitted.
    fn on_spike(&self, _state: &mut Self::State, _output: &NeuronOutput<T>, _context: &NeuronStepContext<T>) -> StructuralResult<()> { Ok(()) }
    /// Called when an incoming event is received.
    fn on_received_event(&self, _event: &neo_snn::neuron_io::InputEvent, _state: &mut Self::State, _context: &NeuronStepContext<T>) -> StructuralResult<()> { Ok(()) }
    /// Called after a parameter update.
    fn on_parameter_update(&self, _name: &str, _state: &mut Self::State) -> StructuralResult<()> { Ok(()) }
    /// Called after `reset_state`.
    fn on_reset(&self, _state: &mut Self::State, _context: &NeuronStepContext<T>) -> StructuralResult<()> { Ok(()) }
    /// Called when migrating state between versions/models.
    fn on_migration(&self, _from_version: u32, _state: &mut Self::State) -> StructuralResult<()> { Ok(()) }
    /// Called before checkpoint save (mutable hook to canonicalize).
    fn on_checkpoint_save(&self, _state: &Self::State) -> StructuralResult<()> { Ok(()) }
    /// Called after checkpoint load.
    fn on_checkpoint_load(&self, _state: &mut Self::State) -> StructuralResult<()> { Ok(()) }
    /// Evolution: custom mutation.
    fn on_evolution_mutation(&self, _rng_seed: u64, _params: &mut BTreeMap<String, f64>) -> StructuralResult<()> { Ok(()) }
    /// Evolution: custom crossover.
    fn on_evolution_crossover(&self, _other: &Self, _params: &mut BTreeMap<String, f64>) -> StructuralResult<()> { Ok(()) }

    /// Unified `NeuronDefinition`. Default honest capabilities.
    fn definition(&self) -> NeuronDefinition<T> {
        NeuronDefinition {
            metadata: NeuronMetadata::new(self.model_id(), self.model_id())
                .schema_version(self.schema_version())
                .level(ModelLevel::Advanced),
            state_schema: neo_snn::structural::neuron_def::StateSchema::arbitrary(),
            parameters: neo_snn::structural::neuron_def::ParameterSchema::default(),
            inputs: neo_snn::structural::neuron_def::InputSchema::legacy_scalar_current(),
            outputs: neo_snn::structural::neuron_def::OutputSchema::default(),
            spike_rule: neo_snn::structural::neuron_def::SpikeRule::Custom,
            reset_rule: neo_snn::structural::neuron_def::ResetRule::Custom,
            capabilities: NeuronCapabilities::default(),
        }
    }
}

/// Helper: full step driving hooks (`on_pre_step`, `on_received_event`,
/// `step`, `on_spike`, `on_post_step`).
pub fn advanced_step_with_hooks<T, M>(
    model: &M,
    input: &NeuronInput<T>,
    state: &mut M::State,
    context: &NeuronStepContext<T>,
) -> StructuralResult<NeuronOutput<T>>
where
    T: Scalar,
    M: AdvancedNeuronModel<T>,
{
    model.on_pre_step(input, state, context)?;
    for ev in &input.events {
        model.on_received_event(ev, state, context)?;
    }
    let output = model.step(input, state, context)?;
    if output.spiked || !output.spikes.is_empty() {
        model.on_spike(state, &output, context)?;
    }
    model.on_post_step(input, state, &output, context)?;
    Ok(output)
}

// ---------------------------------------------------------------------
// Type-erased instance
// ---------------------------------------------------------------------

/// Type-erased advanced model instance.
pub struct AdvancedNeuronInstance<T: Scalar = f32> {
    adapter: Box<dyn AdvancedAdapter<T>>,
}

#[allow(dead_code)]
trait AdvancedAdapter<T: Scalar>: Send + Sync {
    fn clone_box(&self) -> Box<dyn AdvancedAdapter<T>>;
    fn model_id(&self) -> &'static str;
    fn schema_version(&self) -> u32;
    fn step(&self, input: &NeuronInput<T>, state: &mut dyn std::any::Any, ctx: &NeuronStepContext<T>) -> StructuralResult<NeuronOutput<T>>;
    fn init_state(&self, ctx: &NeuronInitContext<T>) -> StructuralResult<Box<dyn std::any::Any + Send + Sync>>;
    fn observe_all(&self, state: &dyn std::any::Any) -> BTreeMap<String, T>;
    fn definition(&self) -> NeuronDefinition<T>;
}

struct AdapterImpl<M> { model: M }

impl<T: Scalar, M: AdvancedNeuronModel<T>> AdvancedAdapter<T> for AdapterImpl<M> {
    fn clone_box(&self) -> Box<dyn AdvancedAdapter<T>> { Box::new(AdapterImpl { model: self.model.clone() }) }
    fn model_id(&self) -> &'static str { self.model.model_id() }
    fn schema_version(&self) -> u32 { self.model.schema_version() }
    fn step(&self, input: &NeuronInput<T>, state: &mut dyn std::any::Any, ctx: &NeuronStepContext<T>) -> StructuralResult<NeuronOutput<T>> {
        let st = state.downcast_mut::<M::State>().ok_or_else(|| neo_snn::structural::StructuralError::IncompatibleCustomState(self.model.model_id().into()))?;
        advanced_step_with_hooks(&self.model, input, st, ctx)
    }
    fn init_state(&self, ctx: &NeuronInitContext<T>) -> StructuralResult<Box<dyn std::any::Any + Send + Sync>> {
        Ok(Box::new(self.model.init_state(ctx)?))
    }
    fn observe_all(&self, state: &dyn std::any::Any) -> BTreeMap<String, T> {
        state.downcast_ref::<M::State>().map(|s| self.model.observe_all(s)).unwrap_or_default()
    }
    fn definition(&self) -> NeuronDefinition<T> { self.model.definition() }
}

impl<T: Scalar> Clone for AdvancedNeuronInstance<T> {
    fn clone(&self) -> Self { Self { adapter: self.adapter.clone_box() } }
}

impl<T: Scalar> AdvancedNeuronInstance<T> {
    /// Wrap.
    pub fn new<M: AdvancedNeuronModel<T>>(model: M) -> Self { Self { adapter: Box::new(AdapterImpl { model }) } }
    /// model id.
    pub fn model_id(&self) -> &'static str { self.adapter.model_id() }
    /// schema version.
    pub fn schema_version(&self) -> u32 { self.adapter.schema_version() }
    /// definition.
    pub fn definition(&self) -> NeuronDefinition<T> { self.adapter.definition() }
}

// ---------------------------------------------------------------------
// Bridge: AdvancedNeuronModel -> legacy DynamicNeuronModel (network integration)
// ---------------------------------------------------------------------

/// Adapt an `AdvancedNeuronModel` to the legacy `DynamicNeuronModel` scalar/binary
/// contract so it runs in the existing dynamic network. Multi-port input is
/// adapted (scalar->current); output is reduced to binary spike for the legacy
/// engine; full `NeuronOutput` is available via `step_advanced`.
///
/// Full multi-port routing through synapses uses [`crate::snn::event_engine`]; the
/// network executor's binary reduction does not silently drop that — it is
/// exposed separately. Nothing is auto-ported to GPU.
#[derive(Debug, Clone)]
pub struct AdvancedToDynamic<M> {
    /// Inner advanced model.
    pub model: M,
}

/// State wrapper implementing `CustomStateEntry`.
#[derive(Debug, Clone)]
pub struct AdvancedStateEntry<S> {
    /// Inner.
    pub inner: S,
    model_id: &'static str,
    schema_version: u32,
}

impl<S, T> CustomStateEntry<T> for AdvancedStateEntry<S>
where
    S: Clone + Debug + Send + Sync + 'static,
    T: Scalar,
{
    fn as_any(&self) -> &dyn std::any::Any { self }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any { self }
    fn model_id(&self) -> &'static str { self.model_id }
    fn schema_version(&self) -> u32 { self.schema_version }
    fn is_finite(&self) -> bool { true }
    fn membrane(&self) -> Option<T> { None }
    fn set_membrane(&mut self, _value: T) {}
    fn cloned_box(&self) -> Box<dyn CustomStateEntry<T>> { Box::new(self.clone()) }
    fn state_eq_box(&self, _other: &dyn CustomStateEntry<T>) -> bool { false }
}

impl<M> AdvancedToDynamic<M> {
    /// Full multi-output step (not reduced to `bool`).
    pub fn step_advanced<T: Scalar>(
        &self,
        input: &NeuronInput<T>,
        state: &mut M::State,
        context: &NeuronStepContext<T>,
    ) -> StructuralResult<NeuronOutput<T>>
    where
        M: AdvancedNeuronModel<T>,
    {
        advanced_step_with_hooks(&self.model, input, state, context)
    }
}

impl<T: Scalar, M: AdvancedNeuronModel<T>> DynamicNeuronModel<T> for AdvancedToDynamic<M> {
    type State = AdvancedStateEntry<M::State>;
    fn model_id(&self) -> &'static str { self.model.model_id() }
    fn schema_version(&self) -> u32 { self.model.schema_version() }
    fn init_state(&self) -> Self::State {
        let ctx = NeuronInitContext::manual(0);
        let inner = self.model.init_state(&ctx).unwrap_or_else(|_| {
            // init_state is fallible; legacy can't propagate here, retry with default ctx
            self.model.init_state(&NeuronInitContext::manual(0)).expect("init_state")
        });
        AdvancedStateEntry { inner, model_id: self.model.model_id(), schema_version: self.model.schema_version() }
    }
    fn step(&self, input: T, state: &mut Self::State, context: &NeuronStepContext<T>) -> StructuralResult<bool> {
        let ninput = NeuronInput::from_scalar(input, T::ZERO);
        let out = advanced_step_with_hooks(&self.model, &ninput, &mut state.inner, context)?;
        Ok(out.spiked || !out.spikes.is_empty())
    }
    fn validate(&self, limits: &NeuronLimits<T>) -> StructuralResult<()> { self.model.validate(limits) }
    fn observe(&self, state: &Self::State) -> NeuronObservation<T> { self.model.observe(&state.inner) }
    fn membrane(&self, _state: &Self::State) -> Option<T> { None }
    fn step_multi(&self, input: T, state: &mut Self::State, context: &NeuronStepContext<T>) -> StructuralResult<NeuronOutput<T>> {
        let ninput = NeuronInput::from_scalar(input, T::ZERO);
        advanced_step_with_hooks(&self.model, &ninput, &mut state.inner, context)
    }
}

/// Re-emitted ordered events helper.
pub fn ordered_outputs(out: &NeuronOutput<f32>) -> Vec<OutputEvent> {
    out.ordered_events()
}
