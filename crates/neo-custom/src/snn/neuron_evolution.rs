//! **P15**: evolution of user models. Built on existing `DynamicNeuronModel::mutate`/
//! `crossover`, `CustomParamMutation`, `NeuronProgram` structure, and custom hooks.
//!
//! Three modes. Arbitrary Rust code is **not** mutated; manual models evolve
//! through explicitly provided hooks (`DynamicNeuronModel::mutate`/`crossover`,
//! `AdvancedNeuronModel::on_evolution_*`).

use neo_snn::structural::neuron_def::EvolutionCapabilities;

/// Evolution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvolutionMode {
    /// Change parameters only.
    Parameter,
    /// Change structure of a `NeuronProgram` (equations, thresholds, reset, events, integrator...).
    Structural,
    /// Change model family/type.
    Model,
}

/// What can be mutated in a `NeuronProgram`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StructuralMutation {
    /// Parameter value.
    Parameter,
    /// Internal variable initial value (if permitted).
    InitialState,
    /// Equation structure.
    Equation,
    /// Integrator choice.
    Integrator,
    /// Spike threshold.
    Threshold,
    /// Reset rule.
    Reset,
    /// Event rule.
    Event,
    /// Neuron model family.
    NeuronModel,
}

/// Capability set for a model.
pub fn capabilities_for(modes: &[EvolutionMode], custom_ops: bool, mutable_params: bool) -> EvolutionCapabilities {
    EvolutionCapabilities {
        parameter_evolution: modes.contains(&EvolutionMode::Parameter),
        structural_evolution: modes.contains(&EvolutionMode::Structural),
        model_evolution: modes.contains(&EvolutionMode::Model),
        custom_genetic_operators: custom_ops,
        mutable_parameters: mutable_params,
    }
}

/// Apply parameter evolution to a named param in a parameter map, respecting
/// `min`/`max` bounds and `mutable`. Returns `false` if not mutable/unknown.
pub fn mutate_parameter(
    params: &mut std::collections::BTreeMap<String, f64>,
    name: &str,
    delta: f64,
    min: Option<f64>,
    max: Option<f64>,
    mutable: bool,
) -> bool {
    if !mutable {
        return false;
    }
    let cur = match params.get(name) { Some(v) => *v, None => return false };
    let mut new = cur + delta;
    if let Some(lo) = min { new = new.max(lo); }
    if let Some(hi) = max { new = new.min(hi); }
    params.insert(name.to_string(), new);
    true
}

/// Structural crossover of two `NeuronProgram`s (same-id): merge; caller validates.
pub fn structural_crossover_hint(a: &crate::snn::neuron_program::NeuronProgram, b: &crate::snn::neuron_program::NeuronProgram) -> crate::snn::neuron_program::NeuronProgram {
    // simple honest default: keep `a`, inherit `b`'s integrator + on_spike if a has none
    let mut child = a.clone();
    child.integrator = b.integrator;
    if child.on_spike.is_empty() { child.on_spike = b.on_spike.clone(); }
    child
}
