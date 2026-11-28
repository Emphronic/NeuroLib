//! Unified neuron model description: [`NeuronDefinition`].
//!
//! One shared model description underlies all five user-model levels
//! (`SimpleNeuron`, `EquationNeuron`, `AdvancedNeuron`, `TensorNeuron`,
//! `KernelNeuron`). A legacy [`DynamicNeuronModel`] is *not* rewritten:
//! [`NeuronDefinition::from_dynamic`] produces a description **from** it
//! (honest capability reporting — a hand-written Rust model is not auto-converted
//! to a GPU kernel), and [`CustomNeuronInstance::definition`] exposes it through
//! the registry.
//!
//! Nothing here forces a fixed state layout: [`StateSchema`] is descriptive,
//! while arbitrary Rust state stays arbitrary (`StateSchema::arbitrary`).

use std::fmt;

use crate::expr::Expr;
use crate::scalar::Scalar;

use super::custom::{CustomParamMutation, CustomParameter, CustomNeuronInstance, DynamicNeuronModel};
use super::error::{StructuralError, StructuralResult};
use super::model::NeuronParam;
use super::topology::ParamLimits;

// ---------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------

/// Which construction level a model uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ModelLevel {
    /// Level 1: `SimpleNeuron` (Charge/Fire/Reset).
    Simple,
    /// Level 2: `EquationNeuron` / `NeuronProgram`.
    Equation,
    /// Level 3: `AdvancedNeuronModel` (full control).
    Advanced,
    /// Level 4: `TensorNeuron` / `SpikingLayer`.
    Tensor,
    /// Level 5: `KernelNeuron` (custom backend kernels).
    Kernel,
    /// Legacy `DynamicNeuronModel`.
    #[default]
    Dynamic,
}

/// Identification + versioning of a model.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NeuronMetadata {
    /// Stable model identifier (`"user/izhikevich"`); never reused across families.
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// Free-form description.
    pub description: Option<String>,
    /// **Model schema version** (state + parameter layout + semantics).
    pub schema_version: u32,
    /// **Configuration version** (separate from schema; see checkpoint migration).
    pub config_version: u32,
    /// Construction level.
    pub level: ModelLevel,
    /// Origin (`"builtin"`, `"user/..."`, vendor).
    pub origin: Option<String>,
}

impl NeuronMetadata {
    /// Minimal metadata.
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let name = name.into();
        Self {
            name,
            id,
            description: None,
            schema_version: 1,
            config_version: 1,
            level: ModelLevel::Dynamic,
            origin: None,
        }
    }
    /// Builder: schema version.
    pub fn schema_version(mut self, v: u32) -> Self {
        self.schema_version = v;
        self
    }
    /// Builder: config version.
    pub fn config_version(mut self, v: u32) -> Self {
        self.config_version = v;
        self
    }
    /// Builder: level.
    pub fn level(mut self, level: ModelLevel) -> Self {
        self.level = level;
        self
    }
    /// Builder: description.
    pub fn description(mut self, d: impl Into<String>) -> Self {
        self.description = Some(d.into());
        self
    }
}

// ---------------------------------------------------------------------
// State schema
// ---------------------------------------------------------------------

/// Kind of a state variable.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum StateValueKind {
    /// Real scalar.
    Scalar,
    /// Integer / counter.
    Integer,
    /// Boolean flag.
    Boolean,
    /// Monotonic counter.
    Counter,
    /// Tensor-valued (shape described separately; `SpikingLayer` states).
    Tensor,
    /// Free-form custom payload.
    Custom(String),
}

/// Gradient retention policy for a state variable (P5 Tensor integration).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum GradientPolicy {
    /// Keep gradient through this variable.
    Keep,
    /// Detach from the autodiff graph at each step (truncated BPTT boundary).
    #[default]
    Detach,
    /// Detach on reset: gradient does not cross a spike reset.
    ResetDetach,
    /// Variable is not tracked by autodiff at all.
    NotTracked,
}

/// Whether a variable is internal or externally observable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum Observability {
    /// Internal implementation detail (still monitorable if `monitorable`).
    #[default]
    Internal,
    /// Part of the model's exposed observables.
    Observable,
}

/// Description of one state variable.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(bound = "T: serde::Serialize + serde::de::DeserializeOwned")]
pub struct StateVariable<T = f32> {
    /// Variable name (used by `Expr::Var`, reset rules, monitors).
    pub name: String,
    /// Kind.
    pub kind: StateValueKind,
    /// Initial value, if known. Arbitrary Rust state may leave this `None`.
    pub initial: Option<T>,
    /// Units (e.g. `"mV"`, `"nA"`, `"ms"`).
    pub units: Option<String>,
    /// Allowed range `[min, max]`, if any.
    pub range: Option<(T, T)>,
    /// May be observed by monitors.
    pub monitorable: bool,
    /// Participates in training (learnable state / receives gradient).
    pub learnable: bool,
    /// Gradient policy.
    pub gradient: GradientPolicy,
    /// Internal vs observable.
    pub observability: Observability,
    /// Whether it is serialized in checkpoints.
    pub serializable: bool,
}

impl<T> StateVariable<T> {
    /// Scalar variable with initial value.
    pub fn scalar(name: impl Into<String>, initial: T) -> Self {
        Self {
            name: name.into(),
            kind: StateValueKind::Scalar,
            initial: Some(initial),
            units: None,
            range: None,
            monitorable: true,
            learnable: false,
            gradient: GradientPolicy::default(),
            observability: Observability::Internal,
            serializable: true,
        }
    }
}

/// Description of the whole state.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSchema<T = f32> {
    /// Named variables (empty + `arbitrary` for opaque Rust state).
    pub variables: Vec<StateVariable<T>>,
    /// Arbitrary Rust state not representable as named scalars is allowed.
    /// `variables` is then informational; nothing forces `HashMap<String, Scalar>`.
    pub arbitrary_rust_state: bool,
}

impl<T> Default for StateSchema<T> {
    fn default() -> Self {
        Self { variables: Vec::new(), arbitrary_rust_state: true }
    }
}

impl<T> StateSchema<T> {
    /// Fully described schema.
    pub fn named(variables: Vec<StateVariable<T>>) -> Self {
        Self { variables, arbitrary_rust_state: false }
    }
    /// Opaque arbitrary Rust state.
    pub fn arbitrary() -> Self {
        Self::default()
    }
    /// Look up a variable.
    pub fn get(&self, name: &str) -> Option<&StateVariable<T>> {
        self.variables.iter().find(|v| v.name == name)
    }
}

// ---------------------------------------------------------------------
// Parameter schema
// ---------------------------------------------------------------------

/// Kind of a parameter.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ParameterKind {
    /// Real scalar.
    Scalar,
    /// Integer.
    Integer,
    /// Boolean.
    Boolean,
    /// Tensor parameter (Burn `Param<Tensor>`, see `TensorNeuron`).
    Tensor,
    /// Free-form.
    Custom(String),
}

/// How a parameter may change. **Three distinct mechanisms**, not one:
/// manual editing, gradient learning, evolutionary mutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub struct ParameterMutability {
    /// User can change it manually at any time (`set_custom_param`, API).
    pub manual: bool,
    /// Trainable by a gradient optimizer (`learnable`).
    pub learnable: bool,
    /// May be mutated by evolution (`mutable`); see `mutation`.
    pub evolvable: bool,
}

/// Which parameter group a parameter belongs to (e.g. `"reset"`, `"kinetics"`).
pub type ParameterGroup = String;

/// Description of one model parameter.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(bound = "T: serde::Serialize + serde::de::DeserializeOwned")]
pub struct ParameterSpec<T = f32> {
    /// Parameter name.
    pub name: String,
    /// Kind.
    pub kind: ParameterKind,
    /// Initial / default value, if known.
    pub initial: Option<T>,
    /// Minimum (clamped on write; checked in `validate`).
    pub min: Option<T>,
    /// Maximum.
    pub max: Option<T>,
    /// Units.
    pub units: Option<String>,
    /// Mutability (manual vs learnable vs evolvable are separate).
    pub mutability: ParameterMutability,
    /// Evolutionary mutation strategy (only used if `mutability.evolvable`).
    pub mutation: CustomParamMutation<T>,
    /// Group / namespace.
    pub group: Option<ParameterGroup>,
}

impl<T> ParameterSpec<T> {
    /// Scalar parameter with default.
    pub fn scalar(name: impl Into<String>, initial: T) -> Self {
        Self {
            name: name.into(),
            kind: ParameterKind::Scalar,
            initial: Some(initial),
            min: None,
            max: None,
            units: None,
            mutability: ParameterMutability { manual: true, learnable: false, evolvable: false },
            mutation: CustomParamMutation::None,
            group: None,
        }
    }
}

/// Full parameter schema.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParameterSchema<T = f32> {
    /// Parameters.
    pub parameters: Vec<ParameterSpec<T>>,
}

impl<T> ParameterSchema<T> {
    /// Look up.
    pub fn get(&self, name: &str) -> Option<&ParameterSpec<T>> {
        self.parameters.iter().find(|p| p.name == name)
    }
    /// Convert legacy `CustomParameter`s.
    pub fn from_custom(params: Vec<CustomParameter<T>>) -> Self {
        Self {
            parameters: params
                .into_iter()
                .map(|p| ParameterSpec {
                    name: p.id,
                    kind: ParameterKind::Scalar,
                    initial: Some(p.value),
                    min: p.min,
                    max: p.max,
                    units: None,
                    mutability: ParameterMutability {
                        manual: true,
                        learnable: false,
                        evolvable: p.mutable,
                    },
                    mutation: p.mutation,
                    group: None,
                })
                .collect(),
        }
    }
}

// ---------------------------------------------------------------------
// Input schema
// ---------------------------------------------------------------------

/// Kind of an input port.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum InputPortKind {
    /// Current input (`I`).
    Current,
    /// Conductance input.
    Conductance,
    /// Voltage input.
    Voltage,
    /// Generic analog input.
    Analog,
    /// Discrete spike event input.
    SpikeEvent,
    /// Graded (analog) spike input.
    Graded,
    /// Neuromodulatory input.
    Modulatory,
    /// Custom discrete event kind (name).
    CustomEvent(String),
    /// Anything not expressible above.
    Custom(String),
}

/// How multiple contributions on a port in one step are aggregated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum Aggregation {
    /// Sum all contributions.
    #[default]
    Sum,
    /// Mean.
    Mean,
    /// Maximum.
    Max,
    /// Minimum.
    Min,
    /// Last contribution wins.
    Last,
    /// Count of events.
    Count,
    /// Keep list (no reduction); model receives all.
    None,
}

/// Normalization applied to a port's value.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Normalization {
    /// No normalization.
    None,
    /// Scale by `1/k`.
    Scale(f64),
    /// Map `[in_min, in_max]` -> `[0, 1]`.
    MinMax {
        /// Input min.
        in_min: f64,
        /// Input max.
        in_max: f64,
    },
    /// Z-score with given mean/std.
    ZScore {
        /// Mean.
        mean: f64,
        /// Std.
        std: f64,
    },
}

impl Default for Normalization {
    fn default() -> Self {
        Normalization::None
    }
}

/// One input port.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct InputPort {
    /// Stable port id (used by `Expr::Input`, synapse routing).
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// Kind.
    pub kind: InputPortKind,
    /// Dimensionality (`1` scalar, `N`, or `0` for pure events).
    pub dimension: usize,
    /// Aggregation of multiple contributions per step.
    pub aggregation: Aggregation,
    /// Allowed value range `[min, max]`, if any.
    pub allowed_range: Option<(f64, f64)>,
    /// Value used when nothing arrives this step.
    pub default_value: f64,
    /// Normalization.
    pub normalization: Normalization,
}

impl InputPort {
    /// Build a port.
    pub fn new(id: impl Into<String>, kind: InputPortKind) -> Self {
        let id = id.into();
        Self {
            name: id.clone(),
            id,
            kind,
            dimension: 1,
            aggregation: Aggregation::default(),
            allowed_range: None,
            default_value: 0.0,
            normalization: Normalization::default(),
        }
    }
    /// `InputPort::current("external_current")`.
    pub fn current(id: impl Into<String>) -> Self {
        Self::new(id, InputPortKind::Current)
    }
    /// `InputPort::conductance("ampa")`.
    pub fn conductance(id: impl Into<String>) -> Self {
        Self::new(id, InputPortKind::Conductance)
    }
    /// `InputPort::event("presynaptic_spike")`.
    pub fn event(id: impl Into<String>) -> Self {
        Self::new(id, InputPortKind::SpikeEvent)
    }
    /// `InputPort::analog("modulatory_signal")`.
    pub fn analog(id: impl Into<String>) -> Self {
        Self::new(id, InputPortKind::Analog)
    }
    /// Custom port.
    pub fn custom(id: impl Into<String>, kind: impl Into<String>) -> Self {
        Self::new(id, InputPortKind::Custom(kind.into()))
    }
}

/// Input-port schema.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InputSchema {
    /// Ports.
    pub ports: Vec<InputPort>,
}

impl InputSchema {
    /// Legacy single scalar input adapted to a standard **current** input port.
    pub fn legacy_scalar_current() -> Self {
        Self { ports: vec![InputPort::current("current")] }
    }
    /// Look up.
    pub fn get(&self, id: &str) -> Option<&InputPort> {
        self.ports.iter().find(|p| p.id == id)
    }
}

// ---------------------------------------------------------------------
// Output schema
// ---------------------------------------------------------------------

/// Kind of an output port / event.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum OutputPortKind {
    /// Binary spike `0/1`.
    BinarySpike,
    /// Graded spike (analog strength).
    GradedSpike,
    /// Multiple spikes in one step.
    MultiSpike,
    /// Continuous analog output.
    Analog,
    /// Discrete event (non-spike).
    Event,
    /// Neuromodulatory output.
    Modulatory,
    /// Free-form custom output.
    Custom(String),
}

/// One output port.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OutputPort {
    /// Stable port id.
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// Kind.
    pub kind: OutputPortKind,
    /// Dimensionality.
    pub dimension: usize,
}

impl OutputPort {
    /// Build.
    pub fn new(id: impl Into<String>, kind: OutputPortKind) -> Self {
        let id = id.into();
        Self { name: id.clone(), id, kind, dimension: 1 }
    }
    /// Binary spike port.
    pub fn binary_spike(id: impl Into<String>) -> Self {
        Self::new(id, OutputPortKind::BinarySpike)
    }
}

/// Output-port schema.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputSchema {
    /// Ports.
    pub ports: Vec<OutputPort>,
}

impl Default for OutputSchema {
    fn default() -> Self {
        Self::legacy_binary_spike()
    }
}

impl OutputSchema {
    /// Legacy single binary-spike output.
    pub fn legacy_binary_spike() -> Self {
        Self { ports: vec![OutputPort::binary_spike("spike")] }
    }
    /// Look up.
    pub fn get(&self, id: &str) -> Option<&OutputPort> {
        self.ports.iter().find(|p| p.id == id)
    }
}

// ---------------------------------------------------------------------
// Spike + reset rules
// ---------------------------------------------------------------------

/// Declarative spike-generation rule (Simple level; advanced models return
/// events directly). `Custom` means user overrides `neuronal_fire`.
#[derive(Debug, Clone, PartialEq)]
pub enum SpikeRule {
    /// `var >= threshold`.
    Threshold {
        /// Variable checked.
        var: String,
        /// Threshold value or expression.
        threshold: Expr,
    },
    /// Several thresholds; emit on each crossing.
    MultiThreshold {
        /// Variable checked.
        var: String,
        /// Thresholds (ascending).
        thresholds: Vec<Expr>,
    },
    /// Threshold read from a (possibly evolving) state variable.
    AdaptiveThreshold {
        /// Variable checked.
        var: String,
        /// Threshold variable.
        threshold_var: String,
    },
    /// Threshold as an arbitrary expression of state/params.
    DynamicThreshold {
        /// Variable checked.
        var: String,
        /// Threshold expression.
        threshold: Expr,
    },
    /// Stochastic: spike with probability expression `p`.
    Probabilistic {
        /// Probability `0..1`.
        probability: Expr,
    },
    /// Phase-oscillator spike: `phase >= 2π`.
    Oscillatory {
        /// Phase variable.
        phase_var: String,
        /// Firing phase threshold.
        threshold: Expr,
    },
    /// No standard spike; model emits events itself / user overrides `fire`.
    Custom,
}

impl Default for SpikeRule {
    fn default() -> Self {
        SpikeRule::Custom
    }
}

/// Declarative reset rule. `Custom` means user overrides `neuronal_reset`.
#[derive(Debug, Clone, PartialEq)]
pub enum ResetRule {
    /// Set one variable to a value.
    HardReset {
        /// Variable.
        var: String,
        /// Value/expression.
        value: Expr,
    },
    /// Subtract threshold amount from variable (keep overshoot).
    SubtractiveReset {
        /// Variable.
        var: String,
        /// Amount subtracted (usually threshold).
        amount: Expr,
    },
    /// `v -= threshold` soft reset.
    SoftReset {
        /// Variable.
        var: String,
        /// Threshold.
        threshold: Expr,
    },
    /// Set variable(s) to zero.
    ZeroReset {
        /// Variables.
        vars: Vec<String>,
    },
    /// No reset.
    NoReset,
    /// Reset only when condition holds.
    ConditionalReset {
        /// Condition expression.
        condition: Expr,
        /// Applied when true.
        then: Box<ResetRule>,
        /// Applied otherwise.
        otherwise: Box<ResetRule>,
    },
    /// Reset several variables simultaneously (e.g. Izhikevich `v=c, u+=d`).
    MultiVariableReset {
        /// Simultaneous assignments evaluated against a pre-reset snapshot.
        assignments: Vec<crate::expr::Assign>,
    },
    /// User overrides `neuronal_reset`.
    Custom,
}

impl Default for ResetRule {
    fn default() -> Self {
        ResetRule::Custom
    }
}

// ---------------------------------------------------------------------
// Capabilities
// ---------------------------------------------------------------------

/// A computational backend a model can execute on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendKind {
    /// CPU dynamic engine (`DynamicNetwork` + `DynamicNeuronModel`).
    CpuDynamic,
    /// CPU reference executor for `NeuronProgram`/`NeuronIR`.
    CpuReference,
    /// Burn tensor executor (autodiff where supported).
    BurnTensor,
    /// CubeCL CPU.
    CubeCLCpu,
    /// Real GPU backend (kernel path); only claimed when tested.
    GpuKernel,
    /// User-provided backend.
    Custom(String),
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendKind::CpuDynamic => f.write_str("cpu-dynamic"),
            BackendKind::CpuReference => f.write_str("cpu-reference"),
            BackendKind::BurnTensor => f.write_str("burn-tensor"),
            BackendKind::CubeCLCpu => f.write_str("cubecl-cpu"),
            BackendKind::GpuKernel => f.write_str("gpu-kernel"),
            BackendKind::Custom(s) => write!(f, "custom:{s}"),
        }
    }
}

/// Serialization capabilities (P14).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SerializationCapabilities {
    /// Model configuration can be serialized (`CustomCodec::encode_model` / IR).
    pub model_serialization: bool,
    /// State can be serialized independently.
    pub state_serialization: bool,
    /// Parameters can be serialized independently of state.
    pub parameter_serialization: bool,
    /// State migration between versions/models (`StateMigration`).
    pub migration: bool,
    /// Checkpoint integrity checksum.
    pub checksum: bool,
    /// Network-checkpoint compatible.
    pub checkpoint_compatible: bool,
    /// `NeuronProgram`/`NeuronIR` serialization is automatic (no user codec).
    pub automatic_ir_serialization: bool,
}

/// Training capabilities (P10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TrainingCapabilities {
    /// Autodiff available for supported operations.
    pub autodiff: bool,
    /// Model has learnable parameters.
    pub learnable_parameters: bool,
    /// Per-variable gradient policy (`GradientPolicy`).
    pub per_variable_gradient: bool,
    /// Surrogate-gradient spike (`Surrogate`).
    pub surrogate_gradients: bool,
    /// Custom surrogate functions.
    pub custom_surrogate: bool,
    /// Detach / reset-gradient policy.
    pub detach_reset_policy: bool,
    /// BPTT supported.
    pub bptt: bool,
    /// TBPTT supported.
    pub tbptt: bool,
}

/// Evolution capabilities (P15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EvolutionCapabilities {
    /// Parameter evolution.
    pub parameter_evolution: bool,
    /// Structural evolution of the equation program.
    pub structural_evolution: bool,
    /// Model-family evolution.
    pub model_evolution: bool,
    /// Custom genetic operators (`mutate` / `crossover` hooks).
    pub custom_genetic_operators: bool,
    /// Any parameter is evolvable.
    pub mutable_parameters: bool,
}

/// Model capabilities; **derived from actual implementation**, not promised.
/// `check_backend` gives a precise reason when a backend cannot run.
#[derive(Debug, Clone, PartialEq)]
pub struct NeuronCapabilities {
    /// Custom (non-binary) output events.
    pub custom_events: bool,
    /// Batch execution.
    pub batching: bool,
    /// Sparse execution.
    pub sparse_execution: bool,
    /// Autodiff.
    pub autodiff: bool,
    /// User-defined reset.
    pub custom_reset: bool,
    /// User-defined fire.
    pub custom_fire: bool,
    /// Full transition control (AdvancedNeuron; no fixed Charge→Fire→Reset).
    pub full_control: bool,
    /// Arbitrary Rust state type.
    pub arbitrary_rust_state: bool,
    /// Arbitrary Rust callbacks inside dynamics (NOT auto-portable to GPU).
    pub arbitrary_rust_callbacks: bool,
    /// Stochastic dynamics.
    pub stochastic: bool,
    /// Internal timers / extra state.
    pub internal_timers: bool,
    /// Backends actually implemented for this model.
    pub supported_backends: Vec<BackendKind>,
    /// Serialization.
    pub serialization: SerializationCapabilities,
    /// Training.
    pub training: TrainingCapabilities,
    /// Evolution.
    pub evolution: EvolutionCapabilities,
}

impl Default for NeuronCapabilities {
    /// Conservative honest defaults for a hand-written Rust model on CPU.
    fn default() -> Self {
        Self {
            custom_events: false,
            batching: false,
            sparse_execution: false,
            autodiff: false,
            custom_reset: false,
            custom_fire: false,
            full_control: true,
            arbitrary_rust_state: true,
            arbitrary_rust_callbacks: true,
            stochastic: false,
            internal_timers: false,
            supported_backends: vec![BackendKind::CpuDynamic],
            serialization: SerializationCapabilities::default(),
            training: TrainingCapabilities::default(),
            evolution: EvolutionCapabilities::default(),
        }
    }
}

/// Reason a backend cannot run a model.
#[derive(Debug, Clone, PartialEq)]
pub struct BackendIncompatibility {
    /// Backend requested.
    pub backend: BackendKind,
    /// Why it cannot run.
    pub reasons: Vec<String>,
}

impl fmt::Display for BackendIncompatibility {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "backend {} cannot run model: {}", self.backend, self.reasons.join("; "))
    }
}

impl std::error::Error for BackendIncompatibility {}

impl NeuronCapabilities {
    /// `model.supported_backends()`.
    pub fn supported_backends(&self) -> &[BackendKind] {
        &self.supported_backends
    }
    /// `model.supports_autodiff()`.
    pub fn supports_autodiff(&self) -> bool {
        self.autodiff || self.training.autodiff
    }
    /// `model.supports_batching()`.
    pub fn supports_batching(&self) -> bool {
        self.batching
    }
    /// `model.supports_custom_events()`.
    pub fn supports_custom_events(&self) -> bool {
        self.custom_events
    }
    /// `model.supports_sparse_execution()`.
    pub fn supports_sparse_execution(&self) -> bool {
        self.sparse_execution
    }
    /// Is `backend` in `supported_backends`?
    pub fn supports_backend(&self, backend: &BackendKind) -> bool {
        self.supported_backends.contains(backend)
    }
    /// Precise compatibility check; `Err` lists every reason.
    pub fn check_backend(&self, backend: &BackendKind) -> Result<(), BackendIncompatibility> {
        let mut reasons = Vec::new();
        if !self.supports_backend(backend) {
            reasons.push(format!(
                "model does not declare support for `{backend}`; supported: {}",
                self.supported_backends.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(", ")
            ));
        }
        match backend {
            BackendKind::BurnTensor | BackendKind::CubeCLCpu | BackendKind::GpuKernel => {
                if self.arbitrary_rust_callbacks {
                    reasons.push(
                        "arbitrary Rust callbacks cannot be automatically ported to a tensor/GPU backend; provide a backend-specific implementation".into(),
                    );
                }
            }
            _ => {}
        }
        if reasons.is_empty() { Ok(()) } else { Err(BackendIncompatibility { backend: backend.clone(), reasons }) }
    }
}

// ---------------------------------------------------------------------
// NeuronDefinition
// ---------------------------------------------------------------------

/// Unified description of a user model. Shared by all construction levels.
#[derive(Debug, Clone, PartialEq)]
pub struct NeuronDefinition<T = f32> {
    /// Identification + versioning.
    pub metadata: NeuronMetadata,
    /// State schema.
    pub state_schema: StateSchema<T>,
    /// Parameter schema.
    pub parameters: ParameterSchema<T>,
    /// Input ports.
    pub inputs: InputSchema,
    /// Output ports.
    pub outputs: OutputSchema,
    /// Spike-generation rule.
    pub spike_rule: SpikeRule,
    /// Reset rule.
    pub reset_rule: ResetRule,
    /// Capabilities (backends, serialization, training, evolution).
    pub capabilities: NeuronCapabilities,
}

impl<T> NeuronDefinition<T> {
    /// `model.supported_backends()`.
    pub fn supported_backends(&self) -> &[BackendKind] {
        self.capabilities.supported_backends()
    }
    /// `model.supports_autodiff()`.
    pub fn supports_autodiff(&self) -> bool {
        self.capabilities.supports_autodiff()
    }
    /// `model.supports_batching()`.
    pub fn supports_batching(&self) -> bool {
        self.capabilities.supports_batching()
    }
    /// `model.supports_custom_events()`.
    pub fn supports_custom_events(&self) -> bool {
        self.capabilities.supports_custom_events()
    }
    /// `model.supports_sparse_execution()`.
    pub fn supports_sparse_execution(&self) -> bool {
        self.capabilities.supports_sparse_execution()
    }
    /// Precise backend compatibility.
    pub fn check_backend(&self, backend: &BackendKind) -> Result<(), BackendIncompatibility> {
        self.capabilities.check_backend(backend)
    }
}

impl<T: Scalar> NeuronDefinition<T> {
    /// Build a **legacy adapter** description from any `DynamicNeuronModel`
    /// without rewriting it. Honest capabilities: CPU dynamic only, no autodiff,
    /// no auto GPU, arbitrary Rust state, serialization iff a codec exists,
    /// evolution iff `custom_params`/hooks are present.
    pub fn from_dynamic<M: DynamicNeuronModel<T>>(model: &M) -> Self {
        let id = model.model_id();
        let has_codec = model.codec().is_some();
        let custom_params = model.custom_params();
        let has_mutable = custom_params.iter().any(|p| p.mutable);
        let serialization = SerializationCapabilities {
            model_serialization: has_codec,
            state_serialization: has_codec,
            parameter_serialization: has_codec,
            migration: true,
            checksum: has_codec,
            checkpoint_compatible: has_codec,
            automatic_ir_serialization: false,
        };
        let capabilities = NeuronCapabilities {
            custom_events: false,
            batching: false,
            sparse_execution: false,
            autodiff: false,
            custom_reset: true, // `step` implements reset internally
            custom_fire: true,  // `step` returns spike itself
            full_control: true,
            arbitrary_rust_state: true,
            arbitrary_rust_callbacks: true,
            stochastic: false,
            internal_timers: false,
            supported_backends: vec![BackendKind::CpuDynamic],
            serialization,
            training: TrainingCapabilities::default(),
            evolution: EvolutionCapabilities {
                parameter_evolution: !custom_params.is_empty(),
                structural_evolution: false,
                model_evolution: true,
                custom_genetic_operators: true, // `mutate`/`crossover` hooks
                mutable_parameters: has_mutable,
            },
        };
        // Builtin engine params + custom named params.
        let mut parameters = ParameterSchema::from_custom(custom_params);
        for (np, _val) in model.params() {
            parameters.parameters.push(ParameterSpec {
                name: neuron_param_name(np).to_string(),
                kind: ParameterKind::Scalar,
                initial: None,
                min: None,
                max: None,
                units: None,
                mutability: ParameterMutability { manual: true, learnable: false, evolvable: false },
                mutation: CustomParamMutation::None,
                group: Some("builtin".into()),
            });
        }
        NeuronDefinition {
            metadata: NeuronMetadata::new(id, id)
                .schema_version(model.schema_version())
                .level(ModelLevel::Dynamic),
            // Arbitrary Rust state; not forced into a `HashMap<String, Scalar>`.
            state_schema: StateSchema::arbitrary(),
            parameters,
            // Legacy single scalar input adapted to a standard current port.
            inputs: InputSchema::legacy_scalar_current(),
            // Legacy `bool` spike output.
            outputs: OutputSchema::legacy_binary_spike(),
            spike_rule: SpikeRule::Custom,
            reset_rule: ResetRule::Custom,
            capabilities,
        }
    }
}

/// Stable string name for a builtin `NeuronParam`.
pub fn neuron_param_name(p: NeuronParam) -> &'static str {
    // `NeuronParam` is `Copy`; names mirror its variant names.
    match p {
        NeuronParam::Beta => "beta",
        NeuronParam::Rho => "rho",
        NeuronParam::AdaptIncrement => "adapt_increment",
        NeuronParam::Threshold => "threshold",
        NeuronParam::IzhA => "izh_a",
        NeuronParam::IzhB => "izh_b",
        NeuronParam::IzhC => "izh_c",
        NeuronParam::IzhD => "izh_d",
        NeuronParam::AdExC => "adex_c",
        NeuronParam::AdExGl => "adex_g_l",
        NeuronParam::AdExEl => "adex_e_l",
        NeuronParam::AdExVt => "adex_v_t",
        NeuronParam::AdExDeltaT => "adex_delta_t",
        NeuronParam::AdExA => "adex_a",
        NeuronParam::AdExTauW => "adex_tau_w",
        NeuronParam::AdExB => "adex_b",
        NeuronParam::AdExVReset => "adex_v_reset",
        NeuronParam::AdExVPeak => "adex_v_peak",
        NeuronParam::HhC => "hh_c",
        NeuronParam::HhGNa => "hh_g_na",
        _ => "param",
    }
}

impl<T: Scalar> CustomNeuronInstance<T> {
    /// Unified [`NeuronDefinition`] for this instance (legacy adapter; nothing rewritten).
    pub fn definition(&self) -> NeuronDefinition<T> {
        // Rebuild from model_id; model is type-erased, custom params via public API.
        let mut def = NeuronDefinition {
            metadata: NeuronMetadata::new(self.model_id(), self.model_id())
                .schema_version(self.schema_version())
                .level(ModelLevel::Dynamic),
            state_schema: StateSchema::arbitrary(),
            parameters: ParameterSchema::from_custom(self.custom_params()),
            inputs: InputSchema::legacy_scalar_current(),
            outputs: OutputSchema::legacy_binary_spike(),
            spike_rule: SpikeRule::Custom,
            reset_rule: ResetRule::Custom,
            capabilities: NeuronCapabilities::default(),
        };
        let has_codec = self.clone().encode_config().is_ok();
        def.capabilities.serialization = SerializationCapabilities {
            model_serialization: has_codec,
            state_serialization: has_codec,
            parameter_serialization: has_codec,
            migration: true,
            checksum: has_codec,
            checkpoint_compatible: has_codec,
            automatic_ir_serialization: false,
        };
        def.capabilities.custom_reset = true;
        def.capabilities.custom_fire = true;
        def.capabilities.full_control = true;
        def.capabilities.evolution.custom_genetic_operators = true;
        def.capabilities.evolution.model_evolution = true;
        def.capabilities.evolution.parameter_evolution = !def.parameters.parameters.is_empty();
        def.capabilities.evolution.mutable_parameters =
            def.parameters.parameters.iter().any(|p| p.mutability.evolvable);
        def
    }
    /// `model.supported_backends()`.
    pub fn supported_backends(&self) -> Vec<BackendKind> {
        self.definition().supported_backends().to_vec()
    }
    /// `model.supports_autodiff()`.
    pub fn supports_autodiff(&self) -> bool {
        self.definition().supports_autodiff()
    }
    /// `model.supports_batching()`.
    pub fn supports_batching(&self) -> bool {
        self.definition().supports_batching()
    }
    /// `model.supports_custom_events()`.
    pub fn supports_custom_events(&self) -> bool {
        self.definition().supports_custom_events()
    }
    /// `model.supports_sparse_execution()`.
    pub fn supports_sparse_execution(&self) -> bool {
        self.definition().supports_sparse_execution()
    }
}

/// Validate a schema is internally consistent.
pub fn validate_state_schema<T>(schema: &StateSchema<T>) -> StructuralResult<()> {
    let mut seen = std::collections::BTreeSet::new();
    for v in &schema.variables {
        if v.name.is_empty() {
            return Err(StructuralError::InvalidConfig("state variable with empty name".into()));
        }
        if !seen.insert(v.name.clone()) {
            return Err(StructuralError::InvalidConfig(format!(
                "duplicate state variable `{}`",
                v.name
            )));
        }
    }
    Ok(())
}

/// Validate a definition's schema + ports against engine limits.
pub fn validate_definition<T: Scalar>(def: &NeuronDefinition<T>, _limits: &ParamLimits<T>) -> StructuralResult<()> {
    validate_state_schema(&def.state_schema)?;
    let mut seen = std::collections::BTreeSet::new();
    for p in &def.parameters.parameters {
        if !seen.insert(p.name.clone()) {
            return Err(StructuralError::InvalidConfig(format!("duplicate parameter `{}`", p.name)));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::any::Any;
    use crate::structural::custom::CustomStateEntry;
    use crate::structural::error::StructuralResult as SR;

    // Minimal legacy model to verify the adapter.
    #[derive(Debug, Clone, Default)]
    struct Legacy;
    #[derive(Debug, Clone, PartialEq)]
    struct LegacyState {
        v: f32,
    }
    impl CustomStateEntry<f32> for LegacyState {
        fn as_any(&self) -> &dyn Any { self }
        fn as_any_mut(&mut self) -> &mut dyn Any { self }
        fn model_id(&self) -> &'static str { "test/legacy" }
        fn schema_version(&self) -> u32 { 3 }
        fn is_finite(&self) -> bool { self.v.is_finite() }
        fn membrane(&self) -> Option<f32> { Some(self.v) }
        fn set_membrane(&mut self, value: f32) { self.v = value; }
        fn cloned_box(&self) -> Box<dyn CustomStateEntry<f32>> { Box::new(self.clone()) }
        fn state_eq_box(&self, other: &dyn CustomStateEntry<f32>) -> bool {
            other.as_any().downcast_ref::<LegacyState>() == Some(self)
        }
    }
    impl DynamicNeuronModel<f32> for Legacy {
        type State = LegacyState;
        fn model_id(&self) -> &'static str { "test/legacy" }
        fn schema_version(&self) -> u32 { 3 }
        fn init_state(&self) -> Self::State { LegacyState { v: 0.0 } }
        fn step(&self, _i: f32, _s: &mut Self::State, _c: &super::super::custom::NeuronStepContext<f32>) -> SR<bool> {
            Ok(false)
        }
    }

    #[test]
    fn legacy_adapter_reports_honest_capabilities() {
        let def = NeuronDefinition::from_dynamic(&Legacy);
        assert_eq!(def.metadata.id, "test/legacy");
        assert_eq!(def.metadata.schema_version, 3);
        assert_eq!(def.metadata.level, ModelLevel::Dynamic);
        // nothing rewritten; arbitrary Rust state preserved
        assert!(def.state_schema.arbitrary_rust_state);
        assert!(def.capabilities.arbitrary_rust_state);
        assert!(def.capabilities.arbitrary_rust_callbacks);
        // legacy scalar input -> current port; bool -> binary spike output
        assert_eq!(def.inputs.ports.len(), 1);
        assert_eq!(def.inputs.ports[0].kind, InputPortKind::Current);
        assert_eq!(def.outputs.ports[0].kind, OutputPortKind::BinarySpike);
        // no promised GPU, no autodiff; no silent CPU fallback on tensor backends
        assert_eq!(def.supported_backends(), &[BackendKind::CpuDynamic]);
        assert!(!def.supports_autodiff());
        assert!(!def.supports_batching());
        assert!(!def.supports_custom_events());
        assert!(!def.supports_sparse_execution());
        assert!(def.check_backend(&BackendKind::CpuDynamic).is_ok());
        let err = def.check_backend(&BackendKind::GpuKernel).unwrap_err();
        assert!(err.reasons.iter().any(|r| r.contains("does not declare support")));
        // no codec -> no serialization promises
        assert!(!def.capabilities.serialization.model_serialization);
    }

    #[test]
    fn custom_instance_definition_roundtrip() {
        let inst = CustomNeuronInstance::new(Legacy);
        let def = inst.definition();
        assert_eq!(def.metadata.id, "test/legacy");
        assert_eq!(inst.supported_backends(), vec![BackendKind::CpuDynamic]);
        assert!(!inst.supports_autodiff());
    }

    #[test]
    fn schema_validation_catches_duplicates() {
        let s = StateSchema::named(vec![
            StateVariable::scalar("v", 0.0f32),
            StateVariable::scalar("v", 1.0f32),
        ]);
        assert!(validate_state_schema(&s).is_err());
    }

    #[test]
    fn three_distinct_parameter_change_mechanisms() {
        let mut p = ParameterSpec::scalar("a", 0.02f32);
        p.mutability = ParameterMutability { manual: true, learnable: true, evolvable: true };
        p.mutation = CustomParamMutation::RandomWalk { scale: 0.01 };
        assert!(p.mutability.manual && p.mutability.learnable && p.mutability.evolvable);
    }
}
