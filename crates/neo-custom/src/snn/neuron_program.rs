//! **EquationNeuron / NeuronProgram** (level 2): build a neuron declaratively.
//!
//! Arbitrary number of state variables + parameters + inputs; differential,
//! discrete, algebraic, conditional, event-driven and stochastic updates;
//! standard integrators; an event/reset DSL; no hand-written `State` struct and
//! no hand-written `step`. A validated, serializable [`NeuronIR`] is produced
//! ([`NeuronProgram::build`]) and run by a CPU reference executor
//! ([`EquationNeuron`]).
//!
//! Nothing executes arbitrary Rust strings; expressions are [`Expr`] data.
//! Custom math operators are registered explicitly ([`OperatorRegistry`]).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use neo_snn::expr::{Assign, Expr, OperatorRegistry};
use neo_snn::neuron_io::OutputEvent;
use neo_snn::structural::neuron_def::{
    GradientPolicy, InputPort, NeuronDefinition, NeuronMetadata, Observability,
    OutputPort, ParameterKind, ParameterMutability, ParameterSpec, StateSchema,
    StateValueKind, StateVariable,
};
use crate::snn::neuron_ir::{NeuronIR, ProgramError};

/// Numerical integrator for `Differential` updates. **Not all models use Euler,
/// not all models share `dt`.**
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum Integrator {
    /// Forward Euler.
    #[default]
    Euler,
    /// Midpoint / RK2.
    Midpoint,
    /// Classic 4th-order Runge–Kutta.
    Rk4,
    /// Exponential Euler (semi-linear; diagonal Jacobian estimated numerically).
    ExponentialEuler,
    /// Adaptive step-size solver — **separate later phase**; `build` rejects it.
    Adaptive,
}

/// Alias matching the plan naming.
pub type IntegratorKind = Integrator;

/// How a state variable is updated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum UpdateKind {
    /// `dx/dt = expr`; integrated by `integrator`.
    Differential(Expr),
    /// `x_next = expr` (no integration).
    Discrete(Expr),
    /// `x = expr` recomputed each step (computed variable).
    Algebraic(Expr),
    /// `x_next = if condition then then else otherwise`.
    Conditional {
        /// Condition.
        condition: Expr,
        /// Value when true.
        then: Expr,
        /// Value when false.
        otherwise: Expr,
    },
    /// Discrete update applied **when a named event fires**.
    EventDriven {
        /// Event name to react to.
        event: String,
        /// Update expression (`x_next`); otherwise unchanged.
        update: Expr,
    },
    /// Stochastic update: `x_next = then` with prob `p`, else `otherwise`.
    Stochastic {
        /// Probability `0..1`.
        probability: Expr,
        /// Value when random `< p`.
        then: Expr,
        /// Value otherwise.
        otherwise: Expr,
    },
    /// No automatic update; model leaves variable unchanged (events may still set it).
    Keep,
}

/// What triggers an event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EventTrigger {
    /// Arbitrary boolean condition on state/params/inputs/time.
    Condition(Expr),
    /// A spike is emitted this step.
    OnSpike,
    /// An incoming event of this kind is received.
    OnReceivedEvent(String),
    /// `t >= expr` (time-based action).
    AtTime(Expr),
    /// Reached a particular state condition (alias of `Condition`, named).
    OnState(Expr),
}

/// Action performed when an event fires.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EventAction {
    /// Emit a discrete output event.
    Emit {
        /// Event kind.
        kind: String,
        /// Output port.
        port: String,
        /// Optional value expression.
        value: Option<Expr>,
    },
    /// `var := expr`.
    SetVar {
        /// Variable.
        var: String,
        /// Value.
        value: Expr,
    },
    /// `var += expr`.
    AddVar {
        /// Variable.
        var: String,
        /// Delta.
        delta: Expr,
    },
    /// Emit a modulator on a channel.
    ReleaseModulator {
        /// Channel.
        channel: String,
        /// Value.
        value: Expr,
    },
}

/// One event rule in the Event/Reset DSL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventRule {
    /// Event name.
    pub name: String,
    /// Trigger.
    pub trigger: EventTrigger,
    /// Priority (lower first).
    pub priority: i32,
    /// One-shot (`true`) vs repeating (`false`).
    pub once: bool,
    /// Actions in order.
    pub actions: Vec<EventAction>,
}

impl EventRule {
    /// Repeating condition event.
    pub fn when(name: impl Into<String>, condition: Expr, actions: Vec<EventAction>) -> Self {
        Self { name: name.into(), trigger: EventTrigger::Condition(condition), priority: 0, once: false, actions }
    }
}

/// A state variable declaration in a `NeuronProgram`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateDecl {
    /// Name.
    pub name: String,
    /// Initial value.
    pub initial: f64,
    /// Kind.
    pub kind: StateValueKind,
    /// Units.
    pub units: Option<String>,
    /// Allowed range.
    pub range: Option<(f64, f64)>,
    /// Monitorable.
    pub monitorable: bool,
    /// Learnable.
    pub learnable: bool,
    /// Gradient policy.
    pub gradient: GradientPolicy,
    /// Internal vs observable.
    pub observability: Observability,
}

impl StateDecl {
    /// Scalar state.
    pub fn new(name: impl Into<String>, initial: f64) -> Self {
        Self {
            name: name.into(),
            initial,
            kind: StateValueKind::Scalar,
            units: None,
            range: None,
            monitorable: true,
            learnable: false,
            gradient: GradientPolicy::default(),
            observability: Observability::Internal,
        }
    }
}

/// A parameter declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamDecl {
    /// Name.
    pub name: String,
    /// Default.
    pub default: f64,
    /// Min.
    pub min: Option<f64>,
    /// Max.
    pub max: Option<f64>,
    /// Kind.
    pub kind: ParameterKind,
    /// Units.
    pub units: Option<String>,
    /// Mutability (manual/learnable/evolvable distinct).
    pub mutability: ParameterMutability,
    /// Group.
    pub group: Option<String>,
}

impl ParamDecl {
    /// Scalar parameter.
    pub fn new(name: impl Into<String>, default: f64) -> Self {
        Self {
            name: name.into(),
            default,
            min: None,
            max: None,
            kind: ParameterKind::Scalar,
            units: None,
            mutability: ParameterMutability { manual: true, learnable: false, evolvable: false },
            group: None,
        }
    }
}

/// **NeuronProgram**: declarative neuron model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuronProgram {
    /// Stable id (`"user/izhikevich"`).
    pub id: String,
    /// Name.
    pub name: String,
    /// Description.
    pub description: Option<String>,
    /// Schema version.
    pub schema_version: u32,
    /// State declarations.
    pub states: Vec<StateDecl>,
    /// Parameter declarations.
    pub parameters: Vec<ParamDecl>,
    /// Input ports.
    pub inputs: Vec<InputPort>,
    /// Output ports.
    pub outputs: Vec<OutputPort>,
    /// Local temporaries `name = expr`, evaluated in order, in scope for updates.
    pub locals: Vec<(String, Expr)>,
    /// Per-variable update rules (`states` not listed are `Keep`).
    pub updates: Vec<(String, UpdateKind)>,
    /// Spike condition; `None` = never spikes.
    pub spike_when: Option<Expr>,
    /// Actions when a spike fires (`on_spike`).
    pub on_spike: Vec<EventAction>,
    /// Additional event rules.
    pub events: Vec<EventRule>,
    /// Integrator for `Differential` updates.
    pub integrator: Integrator,
    /// Default time step (`dt`); **not assumed identical across models**.
    pub dt: f64,
}

/// Builder for [`NeuronProgram`]. Mirrors the plan example API.
pub struct NeuronProgramBuilder {
    prog: NeuronProgram,
}

impl NeuronProgram {
    /// `NeuronProgram::builder("user/izhikevich")`.
    pub fn builder(id: impl Into<String>) -> NeuronProgramBuilder {
        NeuronProgramBuilder {
            prog: NeuronProgram {
                id: id.into(),
                name: String::new(),
                description: None,
                schema_version: 1,
                states: Vec::new(),
                parameters: Vec::new(),
                inputs: vec![InputPort::current("current")],
                outputs: vec![OutputPort::binary_spike("spike")],
                locals: Vec::new(),
                updates: Vec::new(),
                spike_when: None,
                on_spike: Vec::new(),
                events: Vec::new(),
                integrator: Integrator::Euler,
                dt: 1.0,
            },
        }
    }
}

impl NeuronProgramBuilder {
    /// `.state("v", -65.0)`.
    pub fn state(mut self, name: impl Into<String>, initial: f64) -> Self {
        self.prog.states.push(StateDecl::new(name, initial));
        self
    }
    /// `.parameter("a", 0.02)`.
    pub fn parameter(mut self, name: impl Into<String>, default: f64) -> Self {
        self.prog.parameters.push(ParamDecl::new(name, default));
        self
    }
    /// `.input("current")` — **adds** an input port (default `current` exists).
    pub fn input(mut self, id: impl Into<String>) -> Self {
        let id = id.into();
        if !self.prog.inputs.iter().any(|p| p.id == id) {
            self.prog.inputs.push(InputPort::current(id));
        }
        self
    }
    /// Add an input port with kind.
    pub fn input_port(mut self, port: InputPort) -> Self {
        self.prog.inputs.push(port);
        self
    }
    /// Replace inputs entirely (empty then add).
    pub fn clear_inputs(mut self) -> Self {
        self.prog.inputs.clear();
        self
    }
    /// `.output(...)`.
    pub fn output(mut self, port: OutputPort) -> Self {
        self.prog.outputs.push(port);
        self
    }
    /// `.local("x", expr)`.
    pub fn local(mut self, name: impl Into<String>, expr: Expr) -> Self {
        self.prog.locals.push((name.into(), expr));
        self
    }
    /// `.derivative("v", expr)` — `dx/dt = expr`.
    pub fn derivative(mut self, var: impl Into<String>, expr: Expr) -> Self {
        self.set_update(var.into(), UpdateKind::Differential(expr));
        self
    }
    /// `.discrete("x", expr)` — `x_next = expr`.
    pub fn discrete(mut self, var: impl Into<String>, expr: Expr) -> Self {
        self.set_update(var.into(), UpdateKind::Discrete(expr));
        self
    }
    /// `.algebraic("x", expr)`.
    pub fn algebraic(mut self, var: impl Into<String>, expr: Expr) -> Self {
        self.set_update(var.into(), UpdateKind::Algebraic(expr));
        self
    }
    /// `.conditional(var, cond, then, otherwise)`.
    pub fn conditional(mut self, var: impl Into<String>, condition: Expr, then: Expr, otherwise: Expr) -> Self {
        self.set_update(var.into(), UpdateKind::Conditional { condition, then, otherwise });
        self
    }
    /// `.event_driven(var, event, update)`.
    pub fn event_driven(mut self, var: impl Into<String>, event: impl Into<String>, update: Expr) -> Self {
        self.set_update(var.into(), UpdateKind::EventDriven { event: event.into(), update });
        self
    }
    /// `.stochastic(var, p, then, otherwise)`.
    pub fn stochastic(mut self, var: impl Into<String>, probability: Expr, then: Expr, otherwise: Expr) -> Self {
        self.set_update(var.into(), UpdateKind::Stochastic { probability, then, otherwise });
        self
    }
    /// `.integrator(Integrator::Rk4)`.
    pub fn integrator(mut self, integrator: Integrator) -> Self {
        self.prog.integrator = integrator;
        self
    }
    /// `.dt(0.01)`.
    pub fn dt(mut self, dt: f64) -> Self {
        self.prog.dt = dt;
        self
    }
    /// `.spike_when(v.ge(threshold))`.
    pub fn spike_when(mut self, condition: Expr) -> Self {
        self.prog.spike_when = Some(condition);
        self
    }
    /// `.on_spike(vec![set(v,c), add(u,d)])`.
    pub fn on_spike(mut self, actions: Vec<EventAction>) -> Self {
        self.prog.on_spike = actions;
        self
    }
    /// Convenience: on-spike reset assignments (`set(v,c).and(add(u,d))`).
    pub fn on_spike_reset(mut self, assignments: Vec<Assign>) -> Self {
        self.prog.on_spike = assignments
            .into_iter()
            .map(|a| EventAction::SetVar { var: a.var, value: a.value })
            .collect();
        self
    }
    /// `.event(EventRule::...)`.
    pub fn event(mut self, rule: EventRule) -> Self {
        self.prog.events.push(rule);
        self
    }
    /// Set name.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.prog.name = name.into();
        self
    }
    /// Set schema version.
    pub fn schema_version(mut self, v: u32) -> Self {
        self.prog.schema_version = v;
        self
    }
    /// Finish + validate -> runnable [`EquationNeuron`].
    pub fn build(self) -> Result<EquationNeuron, ProgramError> {
        EquationNeuron::from_program(self.prog)
    }
    /// Finish without building IR (caller validates).
    pub fn build_program(self) -> NeuronProgram {
        self.prog
    }

    fn set_update(&mut self, var: String, kind: UpdateKind) {
        self.prog.updates.retain(|(v, _)| v != &var);
        self.prog.updates.push((var, kind));
    }
}

/// Event-action helper `set(v, expr)` -> `EventAction::SetVar`.
pub fn set_action(var: impl Into<String>, value: Expr) -> EventAction {
    EventAction::SetVar { var: var.into(), value }
}
/// Event-action helper `add(v, expr)`.
pub fn add_action(var: impl Into<String>, delta: Expr) -> EventAction {
    let var = var.into();
    EventAction::SetVar { var: var.clone(), value: Expr::var(var).add(delta) }
}

/// **EquationNeuron** (level 2): a validated declarative neuron. CPU reference.
#[derive(Debug, Clone)]
pub struct EquationNeuron {
    /// Computational IR.
    pub ir: NeuronIR,
    /// Custom-operator registry.
    pub operators: OperatorRegistry,
}

impl EquationNeuron {
    /// Validate a `NeuronProgram` and lower to [`NeuronIR`].
    pub fn from_program(program: NeuronProgram) -> Result<Self, ProgramError> {
        let ir = NeuronIR::lower(program)?;
        Ok(Self { ir, operators: OperatorRegistry::new() })
    }
    /// Register a custom operator.
    pub fn with_operator(mut self, op: neo_snn::expr::NeuronOperator) -> Self {
        self.operators.register(op);
        self
    }

    /// One step. `inputs` maps port id -> scalar; `events` maps port -> count/strength.
    /// `dt` overrides program dt. Returns `(next_state, outputs)`.
    pub fn step(
        &self,
        state: &ProgramState,
        inputs: &BTreeMap<String, f64>,
        events: &BTreeMap<String, f64>,
        received_events: &[String],
        dt: Option<f64>,
    ) -> Result<(ProgramState, Vec<OutputEvent>), ProgramError> {
        crate::snn::neuron_ir::step_ir(&self.ir, state, inputs, events, received_events, dt, &self.operators)
    }

    /// Run a sequence; per-step `inputs[step]`. Returns final state + per-step outputs.
    pub fn run_sequence(
        &self,
        initial: &ProgramState,
        inputs: &[BTreeMap<String, f64>],
        dt: Option<f64>,
    ) -> Result<(ProgramState, Vec<Vec<OutputEvent>>), ProgramError> {
        let mut state = initial.clone();
        let mut all = Vec::with_capacity(inputs.len());
        let empty_events = BTreeMap::new();
        for (i, inp) in inputs.iter().enumerate() {
            let _ = i;
            let (next, outs) = self.step(&state, inp, &empty_events, &[], dt)?;
            state = next;
            all.push(outs);
        }
        Ok((state, all))
    }

    /// Initial program state.
    pub fn initial_state(&self) -> ProgramState {
        self.ir.initial_state()
    }

    /// Unified [`NeuronDefinition`].
    pub fn definition(&self) -> NeuronDefinition<f32> {
        self.ir.definition()
    }
}

/// Runtime state of a `NeuronProgram`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ProgramState {
    /// Variable values.
    pub vars: BTreeMap<String, f64>,
    /// Current time `t`.
    pub time: f64,
    /// Step index.
    pub step: u64,
    /// Persistent one-shot event flags (events already fired).
    pub fired_once: BTreeMap<String, bool>,
    /// Internal extra state (timers etc.) — arbitrary key/value.
    pub internal: BTreeMap<String, f64>,
}

impl ProgramState {
    /// Read a variable.
    pub fn get(&self, name: &str) -> Option<f64> {
        self.vars.get(name).copied()
    }
    /// All finite?
    pub fn is_finite(&self) -> bool {
        self.vars.values().all(|v| v.is_finite()) && self.internal.values().all(|v| v.is_finite())
    }
}

/// Convenience re-export for callers building programs.
pub fn metadata_of(program: &NeuronProgram) -> NeuronMetadata {
    NeuronMetadata::new(program.id.clone(), if program.name.is_empty() { program.id.clone() } else { program.name.clone() })
        .schema_version(program.schema_version)
        .level(neo_snn::structural::neuron_def::ModelLevel::Equation)
}

/// Convert state schema kind string.
pub fn state_schema_of(program: &NeuronProgram) -> StateSchema<f64> {
    StateSchema::named(
        program.states.iter().map(|s| StateVariable {
            name: s.name.clone(),
            kind: s.kind.clone(),
            initial: Some(s.initial),
            units: s.units.clone(),
            range: s.range,
            monitorable: s.monitorable,
            learnable: s.learnable,
            gradient: s.gradient,
            observability: s.observability,
            serializable: true,
        }).collect(),
    )
}

/// Parameter schema conversion.
pub fn param_schema_of(program: &NeuronProgram) -> Vec<ParameterSpec<f64>> {
    program.parameters.iter().map(|p| ParameterSpec {
        name: p.name.clone(),
        kind: p.kind.clone(),
        initial: Some(p.default),
        min: p.min,
        max: p.max,
        units: p.units.clone(),
        mutability: p.mutability,
        mutation: neo_snn::structural::CustomParamMutation::None,
        group: p.group.clone(),
    }).collect()
}

/// Re-export `InputPortKind` for users building ports.
pub use neo_snn::structural::neuron_def::InputPortKind as PortKind;
