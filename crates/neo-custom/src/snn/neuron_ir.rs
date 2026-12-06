//! **NeuronIR**: computational intermediate representation of a `NeuronProgram`.
//!
//! `NeuronProgram -> NeuronIR -> Backend Executor`. Contains variables,
//! parameters, operations, dependencies, conditions, events, reset, integrator,
//! inputs/outputs, gradient info, type info. Fully **validated** before execution
//! and **optimizable** ([`optimize`]). Serializable (serde).
//!
//! CPU reference executor: [`step_ir`]. Backend capability checking:
//! [`NeuronIR::supported_operations`], [`NeuronIR::check_backend`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};

use neo_snn::expr::{EvalContext, EvalError, Expr, ExprError, OperatorRegistry, Scope, ValueType, eval, truthy};
use neo_snn::neuron_io::OutputEvent;
use crate::snn::neuron_program::{
    EventAction, EventRule, EventTrigger, Integrator, NeuronProgram, ProgramState,
    UpdateKind, metadata_of, param_schema_of, state_schema_of,
};
use neo_snn::structural::neuron_def::{
    BackendKind, InputPort, InputPortKind, NeuronDefinition, NeuronMetadata, Observability,
    OutputPort, OutputPortKind, ParameterSpec, StateSchema, StateVariable,
};

/// Lowering/validation/execution error. Names the variable + expression.
#[derive(Debug, Clone, PartialEq)]
pub enum ProgramError {
    /// Undeclared state variable.
    UnknownVariable { /// Variable.
        var: String, /// Expression.
        expr: String },
    /// Undeclared parameter.
    UnknownParameter { /// Parameter.
        param: String, /// Expression.
        expr: String },
    /// Undeclared input port.
    UnknownInput { /// Port.
        port: String, /// Expression.
        expr: String },
    /// Undeclared event.
    UnknownEvent { /// Event.
        event: String, /// Context.
        context: String },
    /// Type error.
    TypeMismatch { /// Where.
        at: String, /// Detail.
        detail: String },
    /// Invalid condition (non-boolean).
    InvalidCondition { /// Variable/event.
        at: String, /// Expression.
        expr: String },
    /// Cyclic dependency among algebraic variables.
    CyclicDependency(Vec<String>),
    /// Missing parameter (referenced but not declared, no default).
    MissingParameter(String),
    /// Unknown custom operator.
    UnknownOperator(String),
    /// Operation not supported on target backend.
    UnsupportedOperation { /// Backend.
        backend: String, /// Operation.
        op: String, /// Reason.
        reason: String },
    /// Integrator not supported.
    UnsupportedIntegrator(String),
    /// Unknown output port.
    UnknownOutputPort(String),
    /// Runtime evaluation error.
    Eval(String),
    /// Non-finite (NaN/Inf) result.
    NonFinite { /// Variable.
        var: String, /// Step.
        step: u64 },
    /// Internal.
    Internal(String),
}

impl fmt::Display for ProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProgramError::UnknownVariable { var, expr } => write!(f, "unknown state variable `{var}` in `{expr}`"),
            ProgramError::UnknownParameter { param, expr } => write!(f, "unknown parameter `{param}` in `{expr}`"),
            ProgramError::UnknownInput { port, expr } => write!(f, "unknown input port `{port}` in `{expr}`"),
            ProgramError::UnknownEvent { event, context } => write!(f, "unknown event `{event}` in `{context}`"),
            ProgramError::TypeMismatch { at, detail } => write!(f, "type mismatch at `{at}`: {detail}"),
            ProgramError::InvalidCondition { at, expr } => write!(f, "invalid condition at `{at}`: `{expr}`"),
            ProgramError::CyclicDependency(c) => write!(f, "cyclic dependency: {}", c.join(" -> ")),
            ProgramError::MissingParameter(p) => write!(f, "missing parameter `{p}`"),
            ProgramError::UnknownOperator(op) => write!(f, "unknown custom operator `{op}`"),
            ProgramError::UnsupportedOperation { backend, op, reason } => write!(f, "backend `{backend}` does not support `{op}`: {reason}"),
            ProgramError::UnsupportedIntegrator(i) => write!(f, "unsupported integrator `{i}`"),
            ProgramError::UnknownOutputPort(p) => write!(f, "unknown output port `{p}`"),
            ProgramError::Eval(m) => write!(f, "evaluation error: {m}"),
            ProgramError::NonFinite { var, step } => write!(f, "non-finite value in `{var}` at step {step}"),
            ProgramError::Internal(m) => write!(f, "internal error: {m}"),
        }
    }
}

impl std::error::Error for ProgramError {}

impl From<EvalError> for ProgramError {
    fn from(e: EvalError) -> Self {
        ProgramError::Eval(e.to_string())
    }
}

impl From<ExprError> for ProgramError {
    fn from(e: ExprError) -> Self {
        match e {
            ExprError::UnknownVariable(v) => ProgramError::UnknownVariable { var: v, expr: String::new() },
            ExprError::UnknownParameter(p) => ProgramError::UnknownParameter { param: p, expr: String::new() },
            ExprError::UnknownInput(i) => ProgramError::UnknownInput { port: i, expr: String::new() },
            ExprError::UnknownEvent(e) => ProgramError::UnknownEvent { event: e, context: String::new() },
            ExprError::UnknownOperator(op) => ProgramError::UnknownOperator(op),
            ExprError::CyclicDependency(c) => ProgramError::CyclicDependency(c),
            ExprError::TypeMismatch { at, .. } => ProgramError::TypeMismatch { at, detail: "type".into() },
            ExprError::InvalidCondition(at) => ProgramError::InvalidCondition { at, expr: String::new() },
            other => ProgramError::Internal(other.to_string()),
        }
    }
}

/// **NeuronIR**. `ProgramState` initial values live in `variables`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeuronIR {
    /// Metadata.
    pub metadata: NeuronMetadata,
    /// State variables.
    pub variables: Vec<StateVariable<f64>>,
    /// Parameters.
    pub parameters: Vec<ParameterSpec<f64>>,
    /// Inputs.
    pub inputs: Vec<InputPort>,
    /// Outputs.
    pub outputs: Vec<OutputPort>,
    /// Locals.
    pub locals: Vec<(String, Expr)>,
    /// Updates.
    pub updates: Vec<(String, UpdateKind)>,
    /// Spike condition.
    pub spike_when: Option<Expr>,
    /// On-spike actions.
    pub on_spike: Vec<EventAction>,
    /// Events.
    pub events: Vec<EventRule>,
    /// Integrator.
    pub integrator: Integrator,
    /// Default dt.
    pub dt: f64,
    /// Custom operators referenced (names); must be registered at runtime.
    pub custom_operators: Vec<String>,
    /// Type info summary.
    pub types: BTreeMap<String, String>,
}

impl NeuronIR {
    /// Lower a validated `NeuronProgram`.
    pub fn lower(program: NeuronProgram) -> Result<Self, ProgramError> {
        if matches!(program.integrator, Integrator::Adaptive) {
            return Err(ProgramError::UnsupportedIntegrator("adaptive".into()));
        }
        // metadata re-use
        let metadata = metadata_of(&program);
        let state_schema = state_schema_of(&program);
        let parameters = param_schema_of(&program);
        let variables = state_schema.variables.clone();

        let states: Vec<String> = variables.iter().map(|v| v.name.clone()).collect();
        let params: Vec<String> = parameters.iter().map(|p| p.name.clone()).collect();
        let inputs: Vec<String> = program.inputs.iter().map(|p| p.id.clone()).collect();
        let event_inputs: Vec<String> = program
            .inputs
            .iter()
            .filter(|p| matches!(p.kind, InputPortKind::SpikeEvent | InputPortKind::CustomEvent(_)))
            .map(|p| p.id.clone())
            .collect();
        let output_ports: BTreeSet<String> = program.outputs.iter().map(|p| p.id.clone()).collect();
        let known_events = collect_event_names(&program);

        // First pass: gather locals names in order for scope.
        let mut local_names: Vec<String> = Vec::new();
        for (name, expr) in &program.locals {
            let scope = Scope {
                states: &states,
                params: &params,
                inputs: &inputs,
                event_inputs: &event_inputs,
                locals: &local_names,
                operators: None,
            };
            check_expr(expr, &scope, &format!("local `{name}`"))?;
            local_names.push(name.clone());
        }

        macro_rules! full_scope {
            ($extra_locals:expr) => {
                Scope {
                    states: &states,
                    params: &params,
                    inputs: &inputs,
                    event_inputs: &event_inputs,
                    locals: $extra_locals,
                    operators: None,
                }
            };
        }

        // Locals
        let mut locals: Vec<(String, Expr)> = Vec::new();
        for (name, expr) in &program.locals {
            locals.push((name.clone(), expr.simplify()));
        }

        // Updates: validate; `Algebraic` topological ordering; cycle detection.
        let mut updates: Vec<(String, UpdateKind)> = Vec::new();
        for (var, kind) in &program.updates {
            if !states.iter().any(|s| s == var) {
                return Err(ProgramError::UnknownVariable { var: var.clone(), expr: "update".into() });
            }
            let kind = validate_update(var, kind, &full_scope!(&local_names), &known_events)?;
            updates.push((var.clone(), kind));
        }
        let updates = order_algebraic(updates, &states)?;

        // Spike condition must be boolean.
        let spike_when = match &program.spike_when {
            None => None,
            Some(cond) => {
                let scope = full_scope!(&local_names);
                let ty = check_expr(cond, &scope, "spike_when")?;
                if ty != ValueType::Bool {
                    return Err(ProgramError::InvalidCondition { at: "spike_when".into(), expr: cond.render() });
                }
                Some(cond.simplify())
            }
        };

        // On-spike actions.
        let on_spike = validate_actions(&program.on_spike, &full_scope!(&local_names), &output_ports, "on_spike")?;

        // Events.
        let mut events: Vec<EventRule> = Vec::new();
        for rule in &program.events {
            let scope = full_scope!(&local_names);
            match &rule.trigger {
                EventTrigger::Condition(c) | EventTrigger::OnState(c) => {
                    let ty = check_expr(c, &scope, &format!("event `{}`", rule.name))?;
                    if ty != ValueType::Bool {
                        return Err(ProgramError::InvalidCondition { at: rule.name.clone(), expr: c.render() });
                    }
                }
                EventTrigger::AtTime(e) => {
                    check_expr(e, &scope, &format!("event `{}` time", rule.name))?;
                }
                EventTrigger::OnReceivedEvent(kind) => {
                    // incoming event kinds are user-defined; nothing to check against outputs
                    let _ = kind;
                }
                EventTrigger::OnSpike => {}
            }
            let actions = validate_actions(&rule.actions, &scope, &output_ports, &rule.name)?;
            events.push(EventRule { actions, ..rule.clone() });
        }

        // custom operators referenced
        let mut custom_operators = BTreeSet::new();
        collect_operators(&spike_when, &mut custom_operators);
        for (_, e) in &locals {
            collect_operators(&Some(e.clone()), &mut custom_operators);
        }
        for (_, k) in &updates {
            collect_operators_kind(k, &mut custom_operators);
        }

        // type info summary
        let mut types = BTreeMap::new();
        for v in &variables {
            types.insert(v.name.clone(), format!("{:?}", v.kind));
        }
        for p in &parameters {
            types.insert(format!("param:{}", p.name), format!("{:?}", p.kind));
        }

        let ir = NeuronIR {
            metadata,
            variables,
            parameters,
            inputs: program.inputs.clone(),
            outputs: program.outputs.clone(),
            locals,
            updates,
            spike_when,
            on_spike,
            events,
            integrator: program.integrator,
            dt: program.dt,
            custom_operators: custom_operators.into_iter().collect(),
            types,
        };
        // Missing-parameter check against references.
        ir.validate(&OperatorRegistry::new())?;
        Ok(ir)
    }

    /// Re-validate (optionally checking custom operators are registered).
    pub fn validate(&self, operators: &OperatorRegistry) -> Result<(), ProgramError> {
        let states: Vec<String> = self.variables.iter().map(|v| v.name.clone()).collect();
        let params: Vec<String> = self.parameters.iter().map(|p| p.name.clone()).collect();
        let inputs: Vec<String> = self.inputs.iter().map(|p| p.id.clone()).collect();
        let event_inputs: Vec<String> = self
            .inputs
            .iter()
            .filter(|p| matches!(p.kind, InputPortKind::SpikeEvent | InputPortKind::CustomEvent(_)))
            .map(|p| p.id.clone())
            .collect();
        let locals: Vec<String> = self.locals.iter().map(|(n, _)| n.clone()).collect();
        let scope = Scope { states: &states, params: &params, inputs: &inputs, event_inputs: &event_inputs, locals: &locals, operators: None };

        // referenced params exist
        let mut referenced = BTreeSet::new();
        if let Some(c) = &self.spike_when {
            referenced.extend(c.references().params);
        }
        for (_, k) in &self.updates {
            collect_params_kind(k, &mut referenced);
        }
        for p in referenced {
            if !params.contains(&p) {
                return Err(ProgramError::MissingParameter(p));
            }
        }
        // custom operators registered?
        let arities = operators.arities();
        let _ = &arities;
        for op in &self.custom_operators {
            if operators.get(op).is_none() {
                // allowed at `lower`, but `validate(operators)` with a real registry checks
                if !operators.arities().is_empty() || self.custom_operators.iter().any(|_| true) {
                    // honest: if a registry was provided and op missing -> error
                    if operators.get(op).is_none() && !operators.arities().is_empty() {
                        return Err(ProgramError::UnknownOperator(op.clone()));
                    }
                }
            }
        }
        let _ = scope;
        Ok(())
    }

    /// Operations used (for backend capability checks).
    pub fn supported_operations(&self) -> Vec<String> {
        let mut ops = BTreeSet::new();
        let add = |e: &Expr, ops: &mut BTreeSet<String>| {
            collect_ops(e, ops);
        };
        for (_, e) in &self.locals {
            add(e, &mut ops);
        }
        if let Some(c) = &self.spike_when {
            add(c, &mut ops);
        }
        for (_, k) in &self.updates {
            match k {
                UpdateKind::Differential(e) | UpdateKind::Discrete(e) | UpdateKind::Algebraic(e) => add(e, &mut ops),
                UpdateKind::Conditional { condition, then, otherwise } => {
                    add(condition, &mut ops); add(then, &mut ops); add(otherwise, &mut ops);
                }
                UpdateKind::EventDriven { update, .. } => add(update, &mut ops),
                UpdateKind::Stochastic { probability, then, otherwise } => {
                    add(probability, &mut ops); add(then, &mut ops); add(otherwise, &mut ops); ops.insert("stochastic".into());
                }
                UpdateKind::Keep => {}
            }
        }
        match self.integrator {
            Integrator::Euler => { ops.insert("integrator:euler".into()); }
            Integrator::Midpoint => { ops.insert("integrator:midpoint".into()); }
            Integrator::Rk4 => { ops.insert("integrator:rk4".into()); }
            Integrator::ExponentialEuler => { ops.insert("integrator:exponential_euler".into()); }
            Integrator::Adaptive => { ops.insert("integrator:adaptive".into()); }
        }
        ops.into_iter().collect()
    }

    /// Backend capability check. CPU reference always supported (minus adaptive).
    pub fn check_backend(&self, backend: &BackendKind) -> Result<(), ProgramError> {
        // every used op must be supported; CPU supports all standard ops.
        match backend {
            BackendKind::CpuDynamic | BackendKind::CpuReference => {
                if matches!(self.integrator, Integrator::Adaptive) {
                    return Err(ProgramError::UnsupportedIntegrator("adaptive".into()));
                }
                Ok(())
            }
            BackendKind::BurnTensor => {
                // real Burn tensor lowering (`crate::snn::burn_lowering`), no silent CPU fallback
                crate::snn::burn_lowering::check_tensor_lowering(self).map_err(|e| ProgramError::UnsupportedOperation {
                    backend: backend.to_string(), op: "tensor-lowering".into(), reason: e.to_string(),
                })
            }
            other => Err(ProgramError::UnsupportedOperation {
                backend: other.to_string(),
                op: "lowering".into(),
                reason: "CubeCL/GPU lowering not implemented/executed for this backend in this build; no silent CPU fallback".into(),
            }),
        }
    }

    /// Initial `ProgramState`.
    pub fn initial_state(&self) -> ProgramState {
        ProgramState {
            vars: self.variables.iter().filter_map(|v| v.initial.map(|i| (v.name.clone(), i))).collect(),
            time: 0.0,
            step: 0,
            fired_once: BTreeMap::new(),
            internal: BTreeMap::new(),
        }
    }

    /// Params map (name -> value). Values are model defaults; runtime may override.
    pub fn params_map(&self) -> BTreeMap<String, f64> {
        self.parameters.iter().filter_map(|p| p.initial.map(|i| (p.name.clone(), i))).collect()
    }

    /// Unified `NeuronDefinition`.
    pub fn definition(&self) -> NeuronDefinition<f32> {
        NeuronDefinition {
            metadata: self.metadata.clone(),
            state_schema: StateSchema::named(
                self.variables.iter().map(|v| StateVariable {
                    name: v.name.clone(),
                    kind: v.kind.clone(),
                    initial: v.initial.map(|x| x as f32),
                    units: v.units.clone(),
                    range: v.range.map(|(a, b)| (a as f32, b as f32)),
                    monitorable: v.monitorable,
                    learnable: v.learnable,
                    gradient: v.gradient,
                    observability: v.observability,
                    serializable: v.serializable,
                }).collect(),
            ),
            parameters: neo_snn::structural::neuron_def::ParameterSchema {
                parameters: self.parameters.iter().map(|p| ParameterSpec {
                    name: p.name.clone(),
                    kind: p.kind.clone(),
                    initial: p.initial.map(|x| x as f32),
                    min: p.min.map(|x| x as f32),
                    max: p.max.map(|x| x as f32),
                    units: p.units.clone(),
                    mutability: p.mutability,
                    mutation: convert_mutation_f64_to_f32(p.mutation),
                    group: p.group.clone(),
                }).collect(),
            },
            inputs: neo_snn::structural::neuron_def::InputSchema { ports: self.inputs.clone() },
            outputs: neo_snn::structural::neuron_def::OutputSchema { ports: self.outputs.clone() },
            spike_rule: neo_snn::structural::neuron_def::SpikeRule::Custom,
            reset_rule: neo_snn::structural::neuron_def::ResetRule::Custom,
            capabilities: neo_snn::structural::neuron_def::NeuronCapabilities {
                full_control: true,
                custom_events: !self.events.is_empty(),
                arbitrary_rust_state: false,
                arbitrary_rust_callbacks: !self.custom_operators.is_empty(),
                supported_backends: {
                    let mut b = vec![BackendKind::CpuDynamic, BackendKind::CpuReference];
                    if crate::snn::burn_lowering::check_tensor_lowering(self).is_ok() { b.push(BackendKind::BurnTensor); }
                    b
                },
                ..Default::default()
            },
        }
    }

    /// Automatic serialization (no user codec needed).
    pub fn to_json(&self) -> Result<String, ProgramError> {
        serde_json::to_string(self).map_err(|e| ProgramError::Internal(e.to_string()))
    }
    /// Deserialize + re-validate.
    pub fn from_json(s: &str) -> Result<Self, ProgramError> {
        let ir: NeuronIR = serde_json::from_str(s).map_err(|e| ProgramError::Internal(e.to_string()))?;
        ir.validate(&OperatorRegistry::new())?;
        Ok(ir)
    }
}

// ---------------------------------------------------------------------
// validation helpers
// ---------------------------------------------------------------------

fn check_expr(expr: &Expr, scope: &Scope, where_: &str) -> Result<ValueType, ProgramError> {
    expr.infer_type(scope).map_err(|e| match e {
        ExprError::UnknownVariable(v) => ProgramError::UnknownVariable { var: v, expr: expr.render() },
        ExprError::UnknownParameter(p) => ProgramError::UnknownParameter { param: p, expr: expr.render() },
        ExprError::UnknownInput(i) => ProgramError::UnknownInput { port: i, expr: expr.render() },
        ExprError::UnknownEvent(e) => ProgramError::UnknownEvent { event: e, context: where_.into() },
        ExprError::UnknownOperator(op) => ProgramError::UnknownOperator(op),
        ExprError::CyclicDependency(c) => ProgramError::CyclicDependency(c),
        ExprError::TypeMismatch { at, .. } => ProgramError::TypeMismatch { at, detail: format!("in {where_}") },
        ExprError::InvalidCondition(at) => ProgramError::InvalidCondition { at, expr: expr.render() },
        ExprError::InvalidPrev(v) => ProgramError::UnknownVariable { var: v, expr: expr.render() },
        other => ProgramError::Internal(format!("{where_}: {other}")),
    })
}

fn validate_update(var: &str, kind: &UpdateKind, scope: &Scope, known_events: &BTreeSet<String>) -> Result<UpdateKind, ProgramError> {
    let scalar = |e: &Expr, tag: &str| -> Result<(), ProgramError> {
        let ty = check_expr(e, scope, &format!("update `{var}` {tag}"))?;
        if ty != ValueType::Scalar {
            return Err(ProgramError::TypeMismatch { at: var.into(), detail: format!("{tag} must be scalar") });
        }
        Ok(())
    };
    let boolean = |e: &Expr, tag: &str| -> Result<(), ProgramError> {
        let ty = check_expr(e, scope, &format!("update `{var}` {tag}"))?;
        if ty != ValueType::Bool {
            return Err(ProgramError::InvalidCondition { at: var.into(), expr: e.render() });
        }
        Ok(())
    };
    let kind = match kind {
        UpdateKind::Differential(e) => { scalar(e, "derivative")?; UpdateKind::Differential(e.simplify()) }
        UpdateKind::Discrete(e) => { scalar(e, "discrete")?; UpdateKind::Discrete(e.simplify()) }
        UpdateKind::Algebraic(e) => { scalar(e, "algebraic")?; UpdateKind::Algebraic(e.simplify()) }
        UpdateKind::Conditional { condition, then, otherwise } => {
            boolean(condition, "condition")?; scalar(then, "then")?; scalar(otherwise, "otherwise")?;
            UpdateKind::Conditional { condition: condition.simplify(), then: then.simplify(), otherwise: otherwise.simplify() }
        }
        UpdateKind::EventDriven { event, update } => {
            scalar(update, "event update")?;
            // event kind may be a user-defined incoming event; not required to be a declared output
            let _ = known_events;
            UpdateKind::EventDriven { event: event.clone(), update: update.simplify() }
        }
        UpdateKind::Stochastic { probability, then, otherwise } => {
            scalar(probability, "probability")?; scalar(then, "then")?; scalar(otherwise, "otherwise")?;
            UpdateKind::Stochastic { probability: probability.simplify(), then: then.simplify(), otherwise: otherwise.simplify() }
        }
        UpdateKind::Keep => UpdateKind::Keep,
    };
    Ok(kind)
}

fn validate_actions(actions: &[EventAction], scope: &Scope, output_ports: &BTreeSet<String>, ctx: &str) -> Result<Vec<EventAction>, ProgramError> {
    let mut out = Vec::with_capacity(actions.len());
    for a in actions {
        match a {
            EventAction::Emit { kind, port, value } => {
                if !output_ports.contains(port) && !output_ports.is_empty() {
                    return Err(ProgramError::UnknownOutputPort(port.clone()));
                }
                if let Some(v) = value {
                    check_expr(v, scope, &format!("{ctx} emit"))?;
                }
                out.push(EventAction::Emit { kind: kind.clone(), port: port.clone(), value: value.clone() });
            }
            EventAction::SetVar { var, value } => {
                if !scope.states.iter().any(|s| s == var) {
                    return Err(ProgramError::UnknownVariable { var: var.clone(), expr: ctx.into() });
                }
                check_expr(value, scope, ctx)?;
                out.push(EventAction::SetVar { var: var.clone(), value: value.simplify() });
            }
            EventAction::AddVar { var, delta } => {
                if !scope.states.iter().any(|s| s == var) {
                    return Err(ProgramError::UnknownVariable { var: var.clone(), expr: ctx.into() });
                }
                check_expr(delta, scope, ctx)?;
                out.push(EventAction::AddVar { var: var.clone(), delta: delta.simplify() });
            }
            EventAction::ReleaseModulator { channel, value } => {
                check_expr(value, scope, ctx)?;
                out.push(EventAction::ReleaseModulator { channel: channel.clone(), value: value.simplify() });
            }
        }
    }
    Ok(out)
}

fn collect_event_names(program: &NeuronProgram) -> BTreeSet<String> {
    let mut s = BTreeSet::new();
    s.insert("spike".into());
    for e in &program.events {
        s.insert(e.name.clone());
    }
    s
}

fn order_algebraic(updates: Vec<(String, UpdateKind)>, _states: &[String]) -> Result<Vec<(String, UpdateKind)>, ProgramError> {
    // Only `Algebraic` vars need ordering; cycle detection among them.
    let algebraic: BTreeSet<String> = updates.iter().filter(|(_, k)| matches!(k, UpdateKind::Algebraic(_))).map(|(v, _)| v.clone()).collect();
    // build graph among algebraic vars
    let mut graph: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (v, k) in &updates {
        if let UpdateKind::Algebraic(e) = k {
            let deps: BTreeSet<String> = e.references().states.intersection(&algebraic).cloned().collect();
            graph.insert(v.clone(), deps);
        }
    }
    // topological order + cycle detection
    let mut order: Vec<String> = Vec::new();
    let mut temp = BTreeSet::new();
    let mut perm = BTreeSet::new();
    for v in &algebraic {
        visit(v, &graph, &mut temp, &mut perm, &mut order, &mut Vec::new())?;
    }
    // Reorder: algebraic first in topo order, then non-algebraic preserving order.
    let mut result: Vec<(String, UpdateKind)> = Vec::new();
    let non_alg: Vec<(String, UpdateKind)> = updates.iter().filter(|(_, k)| !matches!(k, UpdateKind::Algebraic(_))).cloned().collect();
    let map: BTreeMap<String, UpdateKind> = updates.into_iter().collect();
    for v in order {
        if let Some(k) = map.get(&v) {
            result.push((v, k.clone()));
        }
    }
    result.extend(non_alg);
    Ok(result)
}

fn visit(
    v: &str,
    graph: &BTreeMap<String, BTreeSet<String>>,
    temp: &mut BTreeSet<String>,
    perm: &mut BTreeSet<String>,
    order: &mut Vec<String>,
    stack: &mut Vec<String>,
) -> Result<(), ProgramError> {
    if perm.contains(v) {
        return Ok(());
    }
    if temp.contains(v) {
        let mut cycle = stack.clone();
        cycle.push(v.to_string());
        return Err(ProgramError::CyclicDependency(cycle));
    }
    temp.insert(v.to_string());
    stack.push(v.to_string());
    if let Some(deps) = graph.get(v) {
        for d in deps {
            visit(d, graph, temp, perm, order, stack)?;
        }
    }
    stack.pop();
    temp.remove(v);
    perm.insert(v.to_string());
    order.push(v.to_string());
    Ok(())
}

fn collect_operators(e: &Option<Expr>, out: &mut BTreeSet<String>) {
    if let Some(e) = e {
        collect_ops(e, out);
    }
}

fn collect_ops(e: &Expr, out: &mut BTreeSet<String>) {
    for r in &e.references().operators {
        out.insert(r.clone());
    }
}

fn collect_operators_kind(k: &UpdateKind, out: &mut BTreeSet<String>) {
    match k {
        UpdateKind::Differential(e) | UpdateKind::Discrete(e) | UpdateKind::Algebraic(e) => collect_ops(e, out),
        UpdateKind::Conditional { condition, then, otherwise } => { collect_ops(condition, out); collect_ops(then, out); collect_ops(otherwise, out); }
        UpdateKind::EventDriven { update, .. } => collect_ops(update, out),
        UpdateKind::Stochastic { probability, then, otherwise } => { collect_ops(probability, out); collect_ops(then, out); collect_ops(otherwise, out); }
        UpdateKind::Keep => {}
    }
}

fn collect_params_kind(k: &UpdateKind, out: &mut BTreeSet<String>) {
    match k {
        UpdateKind::Differential(e) | UpdateKind::Discrete(e) | UpdateKind::Algebraic(e) => out.extend(e.references().params),
        UpdateKind::Conditional { condition, then, otherwise } => { out.extend(condition.references().params); out.extend(then.references().params); out.extend(otherwise.references().params); }
        UpdateKind::EventDriven { update, .. } => out.extend(update.references().params),
        UpdateKind::Stochastic { probability, then, otherwise } => { out.extend(probability.references().params); out.extend(then.references().params); out.extend(otherwise.references().params); }
        UpdateKind::Keep => {}
    }
}

// ---------------------------------------------------------------------
// CPU reference executor
// ---------------------------------------------------------------------

fn counter_random(neuron: u64, step: u64, salt: u64) -> f64 {
    let mut z = neuron.wrapping_mul(0x9E3779B97F4A7C15) ^ step.wrapping_mul(0xBF58476D1CE4E5B9) ^ salt.wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 30; z = z.wrapping_mul(0xBF58476D1CE4E5B9); z ^= z >> 27; z = z.wrapping_mul(0x94D049BB133111EB); z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn eval_ctx<'a>(
    states: &'a BTreeMap<String, f64>,
    prev: &'a BTreeMap<String, f64>,
    params: &'a BTreeMap<String, f64>,
    inputs: &'a BTreeMap<String, f64>,
    events: &'a BTreeMap<String, f64>,
    locals: &'a BTreeMap<String, f64>,
    time: f64,
    dt: f64,
    step: u64,
    spike: f64,
    operators: &'a OperatorRegistry,
) -> EvalContext<'a> {
    EvalContext {
        states,
        prev_states: Some(prev),
        params,
        inputs,
        events,
        locals,
        time,
        dt,
        step,
        spike,
        operators: Some(operators),
    }
}

/// Evaluate locals in order.
fn eval_locals(
    ir: &NeuronIR,
    states: &BTreeMap<String, f64>,
    prev: &BTreeMap<String, f64>,
    params: &BTreeMap<String, f64>,
    inputs: &BTreeMap<String, f64>,
    events: &BTreeMap<String, f64>,
    time: f64,
    dt: f64,
    step: u64,
    operators: &OperatorRegistry,
) -> Result<BTreeMap<String, f64>, ProgramError> {
    let mut locals = BTreeMap::new();
    for (name, expr) in &ir.locals {
        let ctx = eval_ctx(states, prev, params, inputs, events, &locals, time, dt, step, 0.0, operators);
        let v = eval(expr, &ctx)?;
        locals.insert(name.clone(), v);
    }
    Ok(locals)
}

/// Derivative map for `Differential` variables against `working`.
fn derivative_map(
    ir: &NeuronIR,
    working: &BTreeMap<String, f64>,
    prev: &BTreeMap<String, f64>,
    params: &BTreeMap<String, f64>,
    inputs: &BTreeMap<String, f64>,
    events: &BTreeMap<String, f64>,
    time: f64,
    dt: f64,
    step: u64,
    operators: &OperatorRegistry,
) -> Result<BTreeMap<String, f64>, ProgramError> {
    let locals = eval_locals(ir, working, prev, params, inputs, events, time, dt, step, operators)?;
    let mut out = BTreeMap::new();
    for (var, kind) in &ir.updates {
        if let UpdateKind::Differential(expr) = kind {
            let ctx = eval_ctx(working, prev, params, inputs, events, &locals, time, dt, step, 0.0, operators);
            out.insert(var.clone(), eval(expr, &ctx)?);
        }
    }
    Ok(out)
}

fn add_scaled(base: &BTreeMap<String, f64>, k: &BTreeMap<String, f64>, scale: f64, diff_vars: &BTreeSet<String>) -> BTreeMap<String, f64> {
    let mut out = base.clone();
    for v in diff_vars {
        let b = base.get(v).copied().unwrap_or(0.0);
        let kv = k.get(v).copied().unwrap_or(0.0);
        out.insert(v.clone(), b + scale * kv);
    }
    out
}

/// **CPU reference executor**: one `NeuronIR` step. Returns next state + ordered outputs.
pub fn step_ir(
    ir: &NeuronIR,
    state: &ProgramState,
    inputs: &BTreeMap<String, f64>,
    events_in: &BTreeMap<String, f64>,
    received_events: &[String],
    dt_override: Option<f64>,
    operators: &OperatorRegistry,
) -> Result<(ProgramState, Vec<OutputEvent>), ProgramError> {
    let dt = dt_override.unwrap_or(ir.dt);
    let prev = state.vars.clone();
    let params = ir.params_map();
    let time = state.time;
    let step = state.step;
    let mut working = prev.clone();

    let diff_vars: BTreeSet<String> = ir.updates.iter().filter(|(_, k)| matches!(k, UpdateKind::Differential(_))).map(|(v, _)| v.clone()).collect();

    // ---- Differential integration (joint system) ----
    if !diff_vars.is_empty() {
        let f = |w: &BTreeMap<String, f64>, t: f64| derivative_map(ir, w, &prev, &params, inputs, events_in, t, dt, step, operators);
        match ir.integrator {
            Integrator::Euler => {
                let k1 = f(&working, time)?;
                working = add_scaled(&working, &k1, dt, &diff_vars);
            }
            Integrator::Midpoint => {
                let k1 = f(&working, time)?;
                let mid = add_scaled(&working, &k1, dt / 2.0, &diff_vars);
                let k2 = f(&mid, time + dt / 2.0)?;
                working = add_scaled(&working, &k2, dt, &diff_vars);
            }
            Integrator::Rk4 => {
                let k1 = f(&working, time)?;
                let k2 = f(&add_scaled(&working, &k1, dt / 2.0, &diff_vars), time + dt / 2.0)?;
                let k3 = f(&add_scaled(&working, &k2, dt / 2.0, &diff_vars), time + dt / 2.0)?;
                let k4 = f(&add_scaled(&working, &k3, dt, &diff_vars), time + dt)?;
                let mut next = working.clone();
                for v in &diff_vars {
                    let b = working.get(v).copied().unwrap_or(0.0);
                    let k1v = k1.get(v).copied().unwrap_or(0.0);
                    let k2v = k2.get(v).copied().unwrap_or(0.0);
                    let k3v = k3.get(v).copied().unwrap_or(0.0);
                    let k4v = k4.get(v).copied().unwrap_or(0.0);
                    next.insert(v.clone(), b + dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v));
                }
                working = next;
            }
            Integrator::ExponentialEuler => {
                let f0 = f(&working, time)?;
                let h = 1e-5;
                let mut next = working.clone();
                for v in &diff_vars {
                    let x = working.get(v).copied().unwrap_or(0.0);
                    let fx = f0.get(v).copied().unwrap_or(0.0);
                    // diagonal Jacobian a = df/dx at current point (numerical)
                    let mut pert = working.clone();
                    pert.insert(v.clone(), x + h);
                    let f1 = f(&pert, time)?.get(v).copied().unwrap_or(0.0);
                    let a = (f1 - fx) / h;
                    let factor = if a.abs() < 1e-12 { dt } else { (a * dt).exp_m1() / a };
                    next.insert(v.clone(), x + factor * fx);
                }
                working = next;
            }
            Integrator::Adaptive => {
                return Err(ProgramError::UnsupportedIntegrator("adaptive".into()));
            }
        }
    }

    // ---- Re-evaluate algebraic after differential, in topo order ----
    let locals = eval_locals(ir, &working, &prev, &params, inputs, events_in, time, dt, step, operators)?;
    // conditional / event-driven / stochastic + non-algebraic discrete
    let cond_events = std::cell::RefCell::new(Vec::<OutputEvent>::new());
    let mut fired_events: Vec<String> = Vec::new();

    // Snapshot for simultaneous reset/update semantics on discrete block.
    let snapshot_for_discrete = working.clone();

    // apply in stored order; algebraic already first
    for (var, kind) in &ir.updates {
        match kind {
            UpdateKind::Algebraic(expr) => {
                let ctx = eval_ctx(&working, &prev, &params, inputs, events_in, &locals, time, dt, step, 0.0, operators);
                let v = eval(expr, &ctx)?;
                working.insert(var.clone(), v);
            }
            UpdateKind::Discrete(expr) => {
                let ctx = eval_ctx(&snapshot_for_discrete, &prev, &params, inputs, events_in, &locals, time, dt, step, 0.0, operators);
                let v = eval(expr, &ctx)?;
                working.insert(var.clone(), v);
            }
            UpdateKind::Conditional { condition, then, otherwise } => {
                let ctx = eval_ctx(&snapshot_for_discrete, &prev, &params, inputs, events_in, &locals, time, dt, step, 0.0, operators);
                let take_then = truthy(eval(condition, &ctx)?);
                let src = if take_then { then } else { otherwise };
                let v = eval(src, &ctx)?;
                working.insert(var.clone(), v);
            }
            UpdateKind::EventDriven { event, update } => {
                let on = received_events.iter().any(|e| e == event) || events_in.get(event).copied().unwrap_or(0.0) != 0.0;
                if on {
                    let ctx = eval_ctx(&snapshot_for_discrete, &prev, &params, inputs, events_in, &locals, time, dt, step, 0.0, operators);
                    let v = eval(update, &ctx)?;
                    working.insert(var.clone(), v);
                    fired_events.push(event.clone());
                }
            }
            UpdateKind::Stochastic { probability, then, otherwise } => {
                let ctx = eval_ctx(&snapshot_for_discrete, &prev, &params, inputs, events_in, &locals, time, dt, step, 0.0, operators);
                let p = eval(probability, &ctx)?.clamp(0.0, 1.0);
                let r = counter_random(0, step, stable_salt(var));
                let src = if r < p { then } else { otherwise };
                let v = eval(src, &ctx)?;
                working.insert(var.clone(), v);
            }
            UpdateKind::Differential(_) | UpdateKind::Keep => {}
        }
    }

    // ---- Spike detection (incl. crossing inside interval) ----
    let mut outputs: Vec<OutputEvent> = Vec::new();
    let prev_spike = eval_spike_condition(ir, &prev, &prev, &params, inputs, events_in, &locals, time, dt, step, operators)?;
    let cur_spike = eval_spike_condition(ir, &working, &prev, &params, inputs, events_in, &locals, time + dt, dt, step, operators)?;
    // crossing: not true before, true now; OR already true after; detect inside-interval crossing
    let crossing = !prev_spike && cur_spike;
    let spiked = cur_spike || crossing;

    if spiked {
        let mut spike = OutputEvent::new("spike", spike_port(ir));
        // refine crossing time inside interval via bisection on a scalar probe when possible
        spike.time_offset = if crossing { crossing_time(ir, &prev, &working, &prev, &params, inputs, events_in, time, dt, step, operators).unwrap_or(dt) } else { dt };
        let spike_offset = spike.time_offset;
        outputs.push(spike);
        fired_events.push("spike".into());
        // on_spike actions (simultaneous snapshot)
        let spike_snap = working.clone();
        apply_actions(&ir.on_spike, &mut working, &spike_snap, &params, inputs, events_in, &locals, time + spike_offset, dt, step, spiked, operators, &mut outputs)?;
    }

    // ---- Event rules ----
    let mut event_queue: Vec<OutputEvent> = outputs.clone();
    event_queue.append(&mut cond_events.borrow_mut());
    let mut fired_once = state.fired_once.clone();
    let mut event_rules: Vec<&EventRule> = ir.events.iter().collect();
    event_rules.sort_by_key(|r| r.priority);
    let extra_outputs = std::cell::RefCell::new(Vec::<OutputEvent>::new());
    for rule in event_rules {
        if rule.once && fired_once.get(&rule.name).copied().unwrap_or(false) {
            continue;
        }
        let triggered = match &rule.trigger {
            EventTrigger::Condition(c) | EventTrigger::OnState(c) => {
                let before = eval_condition(c, &prev, &prev, &params, inputs, events_in, &locals, time, dt, step, operators)?;
                let after = eval_condition(c, &working, &prev, &params, inputs, events_in, &locals, time + dt, dt, step, operators)?;
                (!before && after) || after
            }
            EventTrigger::OnSpike => spiked,
            EventTrigger::OnReceivedEvent(kind) => received_events.iter().any(|e| e == kind) || events_in.get(kind).copied().unwrap_or(0.0) != 0.0,
            EventTrigger::AtTime(t) => {
                let ctx = eval_ctx(&working, &prev, &params, inputs, events_in, &locals, time + dt, dt, step, spiked as u8 as f64, operators);
                let target = eval(t, &ctx)?;
                time + dt >= target && time < target
            }
        };
        if triggered {
            let snap = working.clone();
            let ev_len_before = extra_outputs.borrow().len();
            let _ = ev_len_before;
            let mut local_out = Vec::new();
            apply_actions(&rule.actions, &mut working, &snap, &params, inputs, events_in, &locals, time + dt, dt, step, spiked, operators, &mut local_out)?;
            extra_outputs.borrow_mut().append(&mut local_out);
            if rule.once {
                fired_once.insert(rule.name.clone(), true);
            }
        }
    }
    event_queue.append(&mut extra_outputs.borrow_mut());
    // ordered delivery: time, then priority, then kind
    event_queue.sort_by(|a, b| a.time_offset.partial_cmp(&b.time_offset).unwrap_or(std::cmp::Ordering::Equal).then(a.priority.cmp(&b.priority)).then(a.kind.cmp(&b.kind)).then(a.port.cmp(&b.port)));

    // ---- Finiteness ----
    for (k, v) in &working {
        if !v.is_finite() {
            return Err(ProgramError::NonFinite { var: k.clone(), step });
        }
    }

    let next = ProgramState {
        vars: working,
        time: time + dt,
        step: step + 1,
        fired_once,
        internal: state.internal.clone(),
    };
    Ok((next, event_queue))
}

// (removed unused helper)

fn spike_port(ir: &NeuronIR) -> String {
    ir.outputs.iter().find(|p| matches!(p.kind, OutputPortKind::BinarySpike | OutputPortKind::GradedSpike)).map(|p| p.id.clone()).unwrap_or_else(|| "spike".into())
}

fn stable_salt(s: &str) -> u64 {
    let mut h = 1469598103934665603u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn eval_spike_condition(
    ir: &NeuronIR,
    states: &BTreeMap<String, f64>,
    prev: &BTreeMap<String, f64>,
    params: &BTreeMap<String, f64>,
    inputs: &BTreeMap<String, f64>,
    events: &BTreeMap<String, f64>,
    locals: &BTreeMap<String, f64>,
    time: f64,
    dt: f64,
    step: u64,
    operators: &OperatorRegistry,
) -> Result<bool, ProgramError> {
    match &ir.spike_when {
        None => Ok(false),
        Some(cond) => eval_condition(cond, states, prev, params, inputs, events, locals, time, dt, step, operators),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_condition(
    cond: &Expr,
    states: &BTreeMap<String, f64>,
    prev: &BTreeMap<String, f64>,
    params: &BTreeMap<String, f64>,
    inputs: &BTreeMap<String, f64>,
    events: &BTreeMap<String, f64>,
    locals: &BTreeMap<String, f64>,
    time: f64,
    dt: f64,
    step: u64,
    operators: &OperatorRegistry,
) -> Result<bool, ProgramError> {
    let ctx = eval_ctx(states, prev, params, inputs, events, locals, time, dt, step, 0.0, operators);
    Ok(truthy(eval(cond, &ctx)?))
}

/// Bisection to find crossing time within `[0, dt]` for a scalar condition probe.
#[allow(clippy::too_many_arguments)]
fn crossing_time(
    ir: &NeuronIR,
    start: &BTreeMap<String, f64>,
    end: &BTreeMap<String, f64>,
    prev: &BTreeMap<String, f64>,
    params: &BTreeMap<String, f64>,
    inputs: &BTreeMap<String, f64>,
    events: &BTreeMap<String, f64>,
    time: f64,
    dt: f64,
    step: u64,
    operators: &OperatorRegistry,
) -> Option<f64> {
    let cond = ir.spike_when.as_ref()?;
    let mut lo = 0.0f64;
    let mut hi = dt;
    for _ in 0..24 {
        let mid = (lo + hi) / 2.0;
        let t = (mid / dt).clamp(0.0, 1.0);
        let mut interp = start.clone();
        for (k, v_end) in end {
            let v_start = start.get(k).copied().unwrap_or(*v_end);
            interp.insert(k.clone(), v_start + t * (v_end - v_start));
        }
        let empty_locals: BTreeMap<String, f64> = BTreeMap::new();
        let ctx = eval_ctx(&interp, prev, params, inputs, events, &empty_locals, time + mid, dt, step, 0.0, operators);
        let on = eval(cond, &ctx).ok().map(truthy).unwrap_or(false);
        if on { hi = mid; } else { lo = mid; }
    }
    Some(hi)
}

#[allow(clippy::too_many_arguments)]
fn apply_actions(
    actions: &[EventAction],
    working: &mut BTreeMap<String, f64>,
    snapshot: &BTreeMap<String, f64>,
    params: &BTreeMap<String, f64>,
    inputs: &BTreeMap<String, f64>,
    events: &BTreeMap<String, f64>,
    locals: &BTreeMap<String, f64>,
    time: f64,
    dt: f64,
    step: u64,
    spiked: bool,
    operators: &OperatorRegistry,
    outputs: &mut Vec<OutputEvent>,
) -> Result<(), ProgramError> {
    let prev = snapshot.clone();
    // simultaneous: evaluate against `snapshot`, collect, then apply
    let mut pending: Vec<(String, f64, bool)> = Vec::new(); // (var, value, is_add)
    for a in actions {
        let ctx = eval_ctx(snapshot, &prev, params, inputs, events, locals, time, dt, step, spiked as u8 as f64, operators);
        match a {
            EventAction::SetVar { var, value } => {
                let v = eval(value, &ctx)?;
                pending.push((var.clone(), v, false));
            }
            EventAction::AddVar { var, delta } => {
                let d = eval(delta, &ctx)?;
                let cur = snapshot.get(var).copied().unwrap_or(0.0);
                pending.push((var.clone(), cur + d, false));
            }
            EventAction::Emit { kind, port, value } => {
                let v = match value { Some(e) => Some(eval(e, &ctx)?), None => None };
                let mut ev = OutputEvent::new(kind.clone(), port.clone());
                ev.value = v;
                outputs.push(ev);
            }
            EventAction::ReleaseModulator { channel, value } => {
                let v = eval(value, &ctx)?;
                let mut ev = OutputEvent::new("modulator", channel.clone());
                ev.value = Some(v);
                outputs.push(ev);
            }
        }
    }
    for (var, v, _add) in pending {
        working.insert(var, v);
    }
    Ok(())
}

// ---------------------------------------------------------------------
// IR optimization
// ---------------------------------------------------------------------

/// Optimize an IR in place-style (returns new). Constant folding, simplification,
/// common-subexpression elimination (hoist into locals), dead-variable elimination.
pub fn optimize(ir: &NeuronIR) -> NeuronIR {
    let mut out = ir.clone();
    // 1. simplify + constant fold every expression
    for (_, e) in out.locals.iter_mut() {
        *e = e.simplify();
    }
    for (_, k) in out.updates.iter_mut() {
        simplify_kind(k);
    }
    if let Some(c) = out.spike_when.take() {
        out.spike_when = Some(c.simplify());
    }
    for a in out.on_spike.iter_mut() {
        simplify_action(a);
    }
    for r in out.events.iter_mut() {
        simplify_trigger(&mut r.trigger);
        for a in r.actions.iter_mut() {
            simplify_action(a);
        }
    }

    // 2. common subexpression elimination: find repeated subtrees, hoist to locals
    let mut counts: BTreeMap<String, (Expr, usize)> = BTreeMap::new();
    for (_, k) in &out.updates {
        count_kind(k, &mut counts);
    }
    let mut hoisted: Vec<(String, Expr)> = Vec::new();
    let mut rename: BTreeMap<String, String> = BTreeMap::new();
    let mut idx = 0;
    let existing_locals: BTreeSet<String> = out.locals.iter().map(|(n, _)| n.clone()).collect();
    for (key, (expr, n)) in &counts {
        if *n >= 2 && is_hoistable(expr) && !existing_locals.contains(key) {
            let name = format!("__cse{idx}");
            idx += 1;
            hoisted.push((name.clone(), expr.clone()));
            rename.insert(key.clone(), name);
        }
    }
    if !hoisted.is_empty() {
        let mut new_locals = out.locals.clone();
        new_locals.extend(hoisted.iter().cloned());
        out.locals = new_locals;
        for (_, k) in out.updates.iter_mut() {
            rewrite_kind_cse(k, &rename);
        }
    }

    // 3. dead variable elimination: variables never read & never observable & no rule side effects
    let mut read: BTreeSet<String> = BTreeSet::new();
    for (_, e) in &out.locals { read.extend(e.references().states); }
    if let Some(c) = &out.spike_when { read.extend(c.references().states); }
    for (_, k) in &out.updates { read_kind(k, &mut read); }
    for a in &out.on_spike { read_action(a, &mut read); }
    for r in &out.events {
        match &r.trigger { EventTrigger::Condition(c) | EventTrigger::OnState(c) => { read.extend(c.references().states); } EventTrigger::AtTime(e) => { read.extend(e.references().states); } _ => {} }
        for a in &r.actions { read_action(a, &mut read); }
    }
    // a variable that is written by events must be kept
    for r in &out.events {
        for a in &r.actions {
            match a { EventAction::SetVar { var, .. } | EventAction::AddVar { var, .. } => { read.insert(var.clone()); } _ => {} }
        }
    }
    for a in &out.on_spike {
        match a { EventAction::SetVar { var, .. } | EventAction::AddVar { var, .. } => { read.insert(var.clone()); } _ => {} }
    }
    // remove `Keep`-only variables that are never read, never written, not observable, not serialized... keep observable
    out.variables.retain(|v| {
        v.observability == Observability::Observable
            || v.monitorable
            || read.contains(&v.name)
            || out.updates.iter().any(|(uv, _)| uv == &v.name)
            || v.learnable
    });
    out
}

fn is_hoistable(e: &Expr) -> bool {
    match e {
        Expr::Const(_) | Expr::Var(_) | Expr::Param(_) | Expr::Input(_) | Expr::Local(_) | Expr::Time | Expr::Dt | Expr::Step | Expr::Spike | Expr::PrevVar(_) | Expr::EventInput(_) => false,
        _ => true,
    }
}

fn count_kind(k: &UpdateKind, counts: &mut BTreeMap<String, (Expr, usize)>) {
    match k {
        UpdateKind::Differential(e) | UpdateKind::Discrete(e) | UpdateKind::Algebraic(e) => count_expr(e, counts),
        UpdateKind::Conditional { condition, then, otherwise } => { count_expr(condition, counts); count_expr(then, counts); count_expr(otherwise, counts); }
        UpdateKind::EventDriven { update, .. } => count_expr(update, counts),
        UpdateKind::Stochastic { probability, then, otherwise } => { count_expr(probability, counts); count_expr(then, counts); count_expr(otherwise, counts); }
        UpdateKind::Keep => {}
    }
}

fn count_expr(e: &Expr, counts: &mut BTreeMap<String, (Expr, usize)>) {
    let key = e.render();
    if is_hoistable(e) {
        counts.entry(key).and_modify(|c| c.1 += 1).or_insert_with(|| (e.clone(), 1));
    }
    match e {
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) | Expr::Pow(a, b) | Expr::Rem(a, b) | Expr::Min(a, b) | Expr::Max(a, b) | Expr::And(a, b) | Expr::Or(a, b) | Expr::Cmp(_, a, b) => { count_expr(a, counts); count_expr(b, counts); }
        Expr::Neg(a) | Expr::Exp(a) | Expr::Ln(a) | Expr::Sin(a) | Expr::Cos(a) | Expr::Tanh(a) | Expr::Sigmoid(a) | Expr::Sqrt(a) | Expr::Abs(a) | Expr::Not(a) => count_expr(a, counts),
        Expr::Log { base, arg } => { count_expr(base, counts); count_expr(arg, counts); }
        Expr::Clamp(a, b, c) | Expr::If(a, b, c) => { count_expr(a, counts); count_expr(b, counts); count_expr(c, counts); }
        Expr::Custom { args, .. } => { for a in args { count_expr(a, counts); } }
        _ => {}
    }
}

fn rewrite_kind_cse(k: &mut UpdateKind, rename: &BTreeMap<String, String>) {
    match k {
        UpdateKind::Differential(e) | UpdateKind::Discrete(e) | UpdateKind::Algebraic(e) => rewrite_cse(e, rename),
        UpdateKind::Conditional { condition, then, otherwise } => { rewrite_cse(condition, rename); rewrite_cse(then, rename); rewrite_cse(otherwise, rename); }
        UpdateKind::EventDriven { update, .. } => rewrite_cse(update, rename),
        UpdateKind::Stochastic { probability, then, otherwise } => { rewrite_cse(probability, rename); rewrite_cse(then, rename); rewrite_cse(otherwise, rename); }
        UpdateKind::Keep => {}
    }
}

fn rewrite_cse(e: &mut Expr, rename: &BTreeMap<String, String>) {
    let key = e.render();
    if let Some(name) = rename.get(&key) {
        // don't rewrite the hoisted copy itself
        *e = Expr::Local(name.clone());
        return;
    }
    match e {
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) | Expr::Pow(a, b) | Expr::Rem(a, b) | Expr::Min(a, b) | Expr::Max(a, b) | Expr::And(a, b) | Expr::Or(a, b) | Expr::Cmp(_, a, b) => { rewrite_cse(a, rename); rewrite_cse(b, rename); }
        Expr::Neg(a) | Expr::Exp(a) | Expr::Ln(a) | Expr::Sin(a) | Expr::Cos(a) | Expr::Tanh(a) | Expr::Sigmoid(a) | Expr::Sqrt(a) | Expr::Abs(a) | Expr::Not(a) => rewrite_cse(a, rename),
        Expr::Log { base, arg } => { rewrite_cse(base, rename); rewrite_cse(arg, rename); }
        Expr::Clamp(a, b, c) | Expr::If(a, b, c) => { rewrite_cse(a, rename); rewrite_cse(b, rename); rewrite_cse(c, rename); }
        Expr::Custom { args, .. } => { for a in args.iter_mut() { rewrite_cse(a, rename); } }
        _ => {}
    }
}

fn read_kind(k: &UpdateKind, read: &mut BTreeSet<String>) {
    match k {
        UpdateKind::Differential(e) | UpdateKind::Discrete(e) | UpdateKind::Algebraic(e) => { read.extend(e.references().states); }
        UpdateKind::Conditional { condition, then, otherwise } => { read.extend(condition.references().states); read.extend(then.references().states); read.extend(otherwise.references().states); }
        UpdateKind::EventDriven { update, .. } => read.extend(update.references().states),
        UpdateKind::Stochastic { probability, then, otherwise } => { read.extend(probability.references().states); read.extend(then.references().states); read.extend(otherwise.references().states); }
        UpdateKind::Keep => {}
    }
}

fn read_action(a: &EventAction, read: &mut BTreeSet<String>) {
    match a {
        EventAction::SetVar { value, .. } => read.extend(value.references().states),
        EventAction::AddVar { delta, .. } => read.extend(delta.references().states),
        EventAction::Emit { value: Some(v), .. } => read.extend(v.references().states),
        EventAction::ReleaseModulator { value, .. } => read.extend(value.references().states),
        _ => {}
    }
}

fn simplify_kind(k: &mut UpdateKind) {
    match k {
        UpdateKind::Differential(e) | UpdateKind::Discrete(e) | UpdateKind::Algebraic(e) => *e = e.simplify(),
        UpdateKind::Conditional { condition, then, otherwise } => { *condition = condition.simplify(); *then = then.simplify(); *otherwise = otherwise.simplify(); }
        UpdateKind::EventDriven { update, .. } => *update = update.simplify(),
        UpdateKind::Stochastic { probability, then, otherwise } => { *probability = probability.simplify(); *then = then.simplify(); *otherwise = otherwise.simplify(); }
        UpdateKind::Keep => {}
    }
}

fn simplify_trigger(t: &mut EventTrigger) {
    match t {
        EventTrigger::Condition(e) | EventTrigger::OnState(e) | EventTrigger::AtTime(e) => *e = e.simplify(),
        _ => {}
    }
}

fn simplify_action(a: &mut EventAction) {
    match a {
        EventAction::SetVar { value, .. } => *value = value.simplify(),
        EventAction::AddVar { delta, .. } => *delta = delta.simplify(),
        EventAction::Emit { value: Some(v), .. } => *v = v.simplify(),
        EventAction::ReleaseModulator { value, .. } => *value = value.simplify(),
        _ => {}
    }
}

// re-export convenience
pub use neo_snn::expr::Assign;
pub use neo_snn::structural::CustomParamMutation;

fn convert_mutation_f64_to_f32(
    m: neo_snn::structural::CustomParamMutation<f64>,
) -> neo_snn::structural::CustomParamMutation<f32> {
    use neo_snn::structural::CustomParamMutation as C;
    match m {
        C::None => C::None,
        C::RandomWalk { scale } => C::RandomWalk { scale: scale as f32 },
        C::Factor { factor } => C::Factor { factor: factor as f32 },
    }
}
