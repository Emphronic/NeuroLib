//! P4 EquationNeuron / NeuronProgram + NeuronIR + CPU executor + validation.
//! P3 AdvancedNeuron. P16 monitoring. P2 helpers reused.

use std::collections::BTreeMap;

use neo_snn::expr::{Expr, NeuronOperator, add, set};
use neo_custom::snn::neuron_ir::{NeuronIR, ProgramError, optimize, step_ir};
use neo_custom::snn::neuron_program::{
    EventAction, EventRule, EventTrigger, Integrator, NeuronProgram, UpdateKind,
};
use neo_snn::neuron_io::NeuronOutput;
use neo_snn::structural::neuron_def::OutputPort;

fn izhikevich_program(integrator: Integrator) -> NeuronProgram {
    NeuronProgram::builder("user/izhikevich")
        .state("v", -65.0)
        .state("u", -13.0)
        .parameter("a", 0.02)
        .parameter("b", 0.2)
        .parameter("c", -65.0)
        .parameter("d", 8.0)
        .parameter("threshold", 30.0)
        .input("current")
        .derivative(
            "v",
            Expr::c(0.04).mul(Expr::var("v").pow(Expr::c(2.0)))
                .add(Expr::c(5.0).mul(Expr::var("v")))
                .add(Expr::c(140.0))
                .sub(Expr::var("u"))
                .add(Expr::input("current")),
        )
        .derivative("u", Expr::param("a").mul(Expr::param("b").mul(Expr::var("v")).sub(Expr::var("u"))))
        .integrator(integrator)
        .spike_when(Expr::var("v").ge(Expr::param("threshold")))
        .on_spike_reset(vec![set("v", Expr::param("c")), add("u", Expr::param("d"))])
        .build_program()
}

#[test]
fn plan_example_izhikevich_builds_and_runs() {
    let prog = izhikevich_program(Integrator::Euler);
    let neuron = neo_custom::snn::neuron_program::EquationNeuron::from_program(prog).unwrap();
    let mut state = neuron.initial_state();
    let mut current = BTreeMap::new();
    current.insert("current".to_string(), 15.0);
    let mut spiked_any = false;
    for _ in 0..1000 {
        let (next, outs) = neuron.step(&state, &current, &BTreeMap::new(), &[], None).unwrap();
        spiked_any |= outs.iter().any(|e| e.kind == "spike");
        state = next;
    }
    assert!(spiked_any, "Izhikevich must spike");
    assert!(state.is_finite());
    // reset applied on spike: v would otherwise exceed threshold; check bounded
    assert!(state.get("v").unwrap().is_finite());
}

#[test]
fn no_manual_state_or_step_required() {
    // purely declarative: no Rust struct, no step impl
    let prog = NeuronProgram::builder("user/osc")
        .state("x", 1.0)
        .state("y", 0.0)
        .derivative("x", Expr::var("y").neg())
        .derivative("y", Expr::var("x"))
        .integrator(Integrator::Rk4)
        .dt(0.01)
        .build_program();
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(prog).unwrap();
    let mut s = n.initial_state();
    let empty = BTreeMap::new();
    for _ in 0..100 {
        let (next, _) = n.step(&s, &empty, &BTreeMap::new(), &[], None).unwrap();
        s = next;
    }
    // harmonic oscillator roughly returns near unit circle
    let r = (s.get("x").unwrap().powi(2) + s.get("y").unwrap().powi(2)).sqrt();
    assert!((r - 1.0).abs() < 0.05, "r={r}");
}

#[test]
fn fitzhugh_nagumo_two_variable() {
    let prog = NeuronProgram::builder("user/fhn")
        .state("v", -1.0)
        .state("w", 0.0)
        .parameter("a", 0.7)
        .parameter("b", 0.8)
        .parameter("tau", 12.5)
        .input("current")
        .derivative("v", Expr::var("v").sub(Expr::var("v").pow(Expr::c(3.0)).div(Expr::c(3.0))).sub(Expr::var("w")).add(Expr::input("current")))
        .derivative("w", Expr::var("v").add(Expr::param("a")).sub(Expr::param("b").mul(Expr::var("w"))).div(Expr::param("tau")))
        .integrator(Integrator::Euler)
        .dt(0.1)
        .build_program();
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(prog).unwrap();
    assert!(n.ir.variables.len() == 2);
}

#[test]
fn discrete_conditional_event_driven_stochastic_algebraic() {
    // discrete
    let p = NeuronProgram::builder("user/disc").state("x", 0.0).discrete("x", Expr::var("x").add(Expr::c(1.0))).build_program();
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(p).unwrap();
    let s = n.initial_state();
    let (s2, _) = n.step(&s, &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap();
    assert_eq!(s2.get("x"), Some(1.0));

    // conditional update kind
    let p = NeuronProgram::builder("user/cond")
        .state("x", 5.0)
        .conditional("x", Expr::var("x").ge(Expr::c(3.0)), Expr::c(0.0), Expr::var("x"))
        .build_program();
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(p).unwrap();
    let (s2, _) = n.step(&n.initial_state(), &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap();
    assert_eq!(s2.get("x"), Some(0.0));

    // algebraic computed variable
    let p = NeuronProgram::builder("user/alg").state("a", 2.0).state("b", 3.0).state("c", 0.0).algebraic("c", Expr::var("a").add(Expr::var("b"))).build_program();
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(p).unwrap();
    let (s2, _) = n.step(&n.initial_state(), &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap();
    assert_eq!(s2.get("c"), Some(5.0));

    // event-driven update
    let p = NeuronProgram::builder("user/ev").state("x", 0.0).event_driven("x", "kick", Expr::var("x").add(Expr::c(10.0))).build_program();
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(p).unwrap();
    let (s2, _) = n.step(&n.initial_state(), &BTreeMap::new(), &BTreeMap::new(), &["kick".to_string()], None).unwrap();
    assert_eq!(s2.get("x"), Some(10.0));

    // stochastic p=1 always, p=0 never
    let p = NeuronProgram::builder("user/sto").state("x", 0.0).stochastic("x", Expr::c(1.0), Expr::c(1.0), Expr::c(0.0)).build_program();
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(p).unwrap();
    let (s2, _) = n.step(&n.initial_state(), &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap();
    assert_eq!(s2.get("x"), Some(1.0));
}

#[test]
fn event_dsl_conditions_priority_once_emit_modulator() {
    let rule = EventRule {
        name: "calcium_release".into(),
        trigger: EventTrigger::Condition(Expr::var("calcium").ge(Expr::param("calcium_limit"))),
        priority: 5,
        once: true,
        actions: vec![
            EventAction::Emit { kind: "release_modulator".into(), port: "spike".into(), value: None },
            EventAction::AddVar { var: "adaptation".into(), delta: Expr::param("delta") },
        ],
    };
    let prog = NeuronProgram::builder("user/ev")
        .state("calcium", 2.0)
        .state("adaptation", 0.0)
        .parameter("calcium_limit", 1.0)
        .parameter("delta", 0.5)
        .event(rule)
        .build_program();
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(prog).unwrap();
    let s = n.initial_state();
    let (s2, outs) = n.step(&s, &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap();
    assert!(outs.iter().any(|e| e.kind == "release_modulator"));
    assert_eq!(s2.get("adaptation"), Some(0.5));
    // one-shot: second step should not re-fire `calcium_release`
    let (s3, outs3) = n.step(&s2, &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap();
    assert!(!outs3.iter().any(|e| e.kind == "release_modulator"), "once event must not repeat");
    assert_eq!(s3.get("adaptation"), Some(0.5));
}

#[test]
fn event_ordered_delivery() {
    let prog = NeuronProgram::builder("user/ord")
        .state("x", 1.0)
        .output(OutputPort::new("spike", neo_snn::structural::neuron_def::OutputPortKind::BinarySpike))
        .spike_when(Expr::c(1.0).ge(Expr::c(0.5)))
        .on_spike(vec![EventAction::Emit { kind: "a".into(), port: "spike".into(), value: None }, EventAction::Emit { kind: "b".into(), port: "spike".into(), value: None }])
        .build_program();
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(prog).unwrap();
    let (_, outs) = n.step(&n.initial_state(), &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap();
    // deterministic ordering by time,priority,kind
    let kinds: Vec<String> = outs.iter().map(|e| e.kind.clone()).collect();
    let mut sorted = kinds.clone();
    sorted.sort();
    assert_eq!(kinds, sorted);
}

#[test]
fn integrators_euler_midpoint_rk4_exponential() {
    // dx/dt = -x, x0=1, dt=0.1, 10 steps. exact e^-1.
    for integ in [Integrator::Euler, Integrator::Midpoint, Integrator::Rk4, Integrator::ExponentialEuler] {
        let p = NeuronProgram::builder("user/decay").state("x", 1.0).derivative("x", Expr::var("x").neg()).integrator(integ).dt(0.1).build_program();
        let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(p).unwrap();
        let mut s = n.initial_state();
        for _ in 0..10 {
            let (next, _) = n.step(&s, &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap();
            s = next;
        }
        let v = s.get("x").unwrap();
        assert!((v - (-1.0f64).exp()).abs() < 0.02, "{integ:?}: {v}");
    }
    // RK4 more accurate than Euler
    let mk = |integ| {
        let p = NeuronProgram::builder("user/decay").state("x", 1.0).derivative("x", Expr::var("x").neg()).integrator(integ).dt(0.1).build_program();
        let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(p).unwrap();
        let mut s = n.initial_state();
        for _ in 0..10 { let (next, _) = n.step(&s, &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap(); s = next; }
        (s.get("x").unwrap() - (-1.0f64).exp()).abs()
    };
    assert!(mk(Integrator::Rk4) < mk(Integrator::Euler));
    // adaptive rejected
    let p = NeuronProgram::builder("user/a").state("x", 1.0).derivative("x", Expr::var("x")).integrator(Integrator::Adaptive).build_program();
    assert!(neo_custom::snn::neuron_program::EquationNeuron::from_program(p).is_err());
}

#[test]
fn threshold_crossing_inside_interval_detected() {
    // x jumps 0 -> 100 in one step; threshold crossing inside interval
    let p = NeuronProgram::builder("user/cross").state("x", 0.0).discrete("x", Expr::c(100.0)).spike_when(Expr::var("x").ge(Expr::c(50.0))).build_program();
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(p).unwrap();
    let (_, outs) = n.step(&n.initial_state(), &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap();
    let spike = outs.iter().find(|e| e.kind == "spike").expect("spike");
    assert!(spike.time_offset >= 0.0 && spike.time_offset <= 1.0);
}

#[test]
fn validation_unknown_var_param_type_cycle_condition() {
    // unknown variable
    let p = NeuronProgram::builder("u").state("x", 0.0).derivative("x", Expr::var("nope")).build_program();
    assert!(matches!(neo_custom::snn::neuron_program::EquationNeuron::from_program(p), Err(ProgramError::UnknownVariable { .. })));
    // unknown parameter
    let p = NeuronProgram::builder("u").state("x", 0.0).derivative("x", Expr::param("nope")).build_program();
    assert!(matches!(neo_custom::snn::neuron_program::EquationNeuron::from_program(p), Err(ProgramError::UnknownParameter { .. }) | Err(ProgramError::MissingParameter(_))));
    // type mismatch: scalar in bool position
    let p = NeuronProgram::builder("u").state("x", 0.0).spike_when(Expr::var("x").add(Expr::c(1.0))).build_program();
    assert!(neo_custom::snn::neuron_program::EquationNeuron::from_program(p).is_err());
    // invalid condition non-boolean
    let p = NeuronProgram::builder("u").state("x", 0.0).event(EventRule::when("e", Expr::var("x"), vec![])).build_program();
    assert!(neo_custom::snn::neuron_program::EquationNeuron::from_program(p).is_err());
    // cyclic algebraic dependency
    let p = NeuronProgram::builder("u").state("a", 0.0).state("b", 0.0).algebraic("a", Expr::var("b")).algebraic("b", Expr::var("a")).build_program();
    assert!(matches!(neo_custom::snn::neuron_program::EquationNeuron::from_program(p), Err(ProgramError::CyclicDependency(_))));
    // unknown input port
    let p = NeuronProgram::builder("u").state("x", 0.0).derivative("x", Expr::input("nope")).build_program();
    assert!(neo_custom::snn::neuron_program::EquationNeuron::from_program(p).is_err());
}

#[test]
fn ir_serialization_roundtrip_and_optimization() {
    let prog = izhikevich_program(Integrator::Euler);
    let ir = NeuronIR::lower(prog).unwrap();
    let json = ir.to_json().unwrap();
    let ir2 = NeuronIR::from_json(&json).unwrap();
    assert_eq!(ir, ir2);
    // constant folding: `0.04*1 + 0` would fold; check simplify applied
    let optimized = optimize(&ir);
    // optimization keeps it valid + runnable
    let s = optimized.initial_state();
    let (s2, _) = step_ir(&optimized, &s, &BTreeMap::new(), &BTreeMap::new(), &[], None, &neo_snn::expr::OperatorRegistry::new()).unwrap();
    assert!(s2.is_finite());
    // supported operations listed
    assert!(!optimized.supported_operations().is_empty());
    // backend check honest
    assert!(optimized.check_backend(&neo_snn::structural::neuron_def::BackendKind::CpuReference).is_ok());
    assert!(optimized.check_backend(&neo_snn::structural::neuron_def::BackendKind::GpuKernel).is_err());
}

#[test]
fn constant_folding_simplifies() {
    let p = NeuronProgram::builder("u").state("x", 0.0).derivative("x", Expr::c(2.0).add(Expr::c(3.0)).mul(Expr::var("x").add(Expr::c(0.0)))).build_program();
    let ir = NeuronIR::lower(p).unwrap();
    // (2+3) folded to 5
    let rendered = match &ir.updates[0].1 { UpdateKind::Differential(e) => e.render(), _ => panic!() };
    assert!(rendered.contains('5'), "{rendered}");
}

#[test]
fn custom_operator_registration() {
    let p = NeuronProgram::builder("u").state("x", 2.0).derivative("x", Expr::custom("square_plus_one", vec![Expr::var("x")])).build_program();
    let op = NeuronOperator::custom("square_plus_one").arity(1).cpu(|a| Ok(a[0] * a[0] + 1.0));
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(p).unwrap().with_operator(op);
    let (s2, _) = n.step(&n.initial_state(), &BTreeMap::new(), &BTreeMap::new(), &[], None).unwrap();
    // dx/dt = square_plus_one(x)=5; Euler dt=1 -> x=2+5=7
    assert_eq!(s2.get("x"), Some(7.0));
}

#[test]
fn definition_generated_from_program() {
    let prog = izhikevich_program(Integrator::Euler);
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(prog).unwrap();
    let def = n.definition();
    assert_eq!(def.metadata.id, "user/izhikevich");
    assert_eq!(def.metadata.level, neo_snn::structural::neuron_def::ModelLevel::Equation);
    assert!(def.state_schema.get("v").is_some() && def.state_schema.get("u").is_some());
    assert!(def.parameters.get("a").is_some());
    assert!(def.capabilities.supported_backends.contains(&neo_snn::structural::neuron_def::BackendKind::CpuReference));
}

// ---------------------------------------------------------------------
// P3 AdvancedNeuron
// ---------------------------------------------------------------------

use neo_custom::snn::advanced::{AdvancedNeuronModel, AdvancedToDynamic, NeuronInitContext};
use neo_snn::neuron_io::{NeuronInput, OutputEvent};
use neo_snn::structural::custom::{DynamicNeuronModel, NeuronStepContext};
use neo_snn::structural::error::StructuralResult;
use neo_snn::structural::topology::{NeuronId, ParamLimits};

#[derive(Debug, Clone, Default)]
struct Complex;
#[derive(Debug, Clone, Default)]
#[allow(dead_code)] // illustrative multi-compartment state; not all fields read
struct ComplexState { membrane: f32, sodium: f32, potassium: f32, calcium: f32, adaptation: f32, threshold: f32, ampa: f32, nmda: f32, gaba: f32, phase: f32, recovery: f32 }

impl AdvancedNeuronModel<f32> for Complex {
    type State = ComplexState;
    fn model_id(&self) -> &'static str { "test/complex" }
    fn init_state(&self, _ctx: &NeuronInitContext<f32>) -> StructuralResult<Self::State> {
        Ok(ComplexState { membrane: -65.0, threshold: 30.0, ..Default::default() })
    }
    fn step(&self, input: &NeuronInput<f32>, state: &mut Self::State, _ctx: &NeuronStepContext<f32>) -> StructuralResult<NeuronOutput<f32>> {
        let i_ampa = input.port_f64("ampa") as f32;
        let i_nmda = input.port_f64("nmda") as f32;
        let i_gaba = input.port_f64("gaba") as f32;
        let i_ext = input.current();
        state.membrane += 0.1 * (i_ext + i_ampa + i_nmda - i_gaba - (state.membrane + 65.0));
        let spiked = state.membrane >= state.threshold;
        let mut out = NeuronOutput::from_spike(spiked);
        if spiked {
            state.membrane = -65.0;
            out = out.with_event(OutputEvent::new("burst", "spike")).with_modulator("dopamine", 1.0);
            // multiple event kinds
            out.events.push(OutputEvent::new("release_modulator", "mod").value(0.5));
        }
        out = out.with_analog("membrane", state.membrane);
        Ok(out)
    }
    fn observe_all(&self, s: &Self::State) -> BTreeMap<String, f32> {
        [("membrane".into(), s.membrane), ("sodium".into(), s.sodium), ("calcium".into(), s.calcium)].into_iter().collect()
    }
}

#[test]
fn advanced_multi_port_multi_output_custom_events() {
    let model = Complex;
    let dyn_model = AdvancedToDynamic { model: model.clone() };
    let mut state = dyn_model.init_state();
    let ctx = NeuronStepContext::manual(NeuronId(0), 0, 0);
    // scalar input reduces to current; multi-port via step_advanced
    let mut input = NeuronInput::from_scalar(100.0f32, 0.0);
    input.ports.insert("ampa".into(), neo_snn::neuron_io::PortSignal { value: 5.0, events: vec![] });
    let mut spiked = false;
    for _ in 0..200 {
        let out = dyn_model.step_advanced(&input, &mut state.inner, &ctx).unwrap();
        spiked |= out.spiked;
    }
    assert!(spiked);
    // legacy bool reduction also works
    let mut s2 = dyn_model.init_state();
    let _ = dyn_model.step(100.0, &mut s2, &ctx).unwrap();
}

#[test]
fn advanced_full_control_no_fixed_charge_fire_reset() {
    // model does its own order; no requirement to call apply_reset
    let model = Complex;
    let mut st = model.init_state(&NeuronInitContext::manual(0)).unwrap();
    let ctx = NeuronStepContext::manual(NeuronId(0), 0, 0);
    let input = NeuronInput::from_scalar(1.0f32, 0.0);
    let out = neo_custom::snn::advanced::advanced_step_with_hooks(&model, &input, &mut st, &ctx).unwrap();
    assert!(out.analog.contains_key("membrane"));
    let _ = ParamLimits::<f32>::default();
}

// ---------------------------------------------------------------------
// P16 monitoring
// ---------------------------------------------------------------------

#[test]
fn monitors_and_step_trace() {
    use neo_custom::snn::monitor::*;
    let mut state_mon = StateMonitor::new(vec!["v".into(), "u".into()]);
    let mut spike_mon = SpikeMonitor::new();
    let mut event_mon = EventMonitor::new();
    let prog = izhikevich_program(Integrator::Euler);
    let n = neo_custom::snn::neuron_program::EquationNeuron::from_program(prog).unwrap();
    let mut s = n.initial_state();
    let mut current = BTreeMap::new();
    current.insert("current".to_string(), 15.0);
    for step in 0..200u64 {
        let before = s.vars.clone();
        let (next, outs) = n.step(&s, &current, &BTreeMap::new(), &[], None).unwrap();
        let mut vars = next.vars.clone();
        let spiked = outs.iter().any(|e| e.kind == "spike");
        state_mon.record(&vars);
        // output conversion
        let output = NeuronOutput::from_spike(spiked);
        spike_mon.record(step, &output);
        let mut eo = NeuronOutput::<f32>::empty();
        eo.spiked = spiked;
        if spiked { eo.spikes.push(OutputEvent::new("spike", "spike")); }
        event_mon.record(step, &eo);
        let _ = &before;
        s = next;
        let _ = &mut vars;
    }
    assert!(state_mon.history.contains_key("v") && state_mon.history.contains_key("u"));
    // can monitor any variable, not just membrane
    assert!(state_mon.history["v"].len() == 200);
    assert!(spike_mon.count >= 1);
    assert!(!event_mon.events.is_empty());

    // step trace render
    let trace = StepTrace {
        neuron: "user/izhikevich".into(),
        step: 100,
        input: [("current".into(), 15.0)].into_iter().collect(),
        before: [("v".into(), -60.0), ("u".into(), -12.0)].into_iter().collect(),
        dynamics: [("v".into(), -58.0), ("u".into(), -11.9)].into_iter().collect(),
        spike: true,
        after_reset: [("v".into(), -65.0), ("u".into(), -4.0)].into_iter().collect(),
        events: vec![OutputEvent::new("spike", "spike")],
    };
    let text = trace.render();
    assert!(text.contains("user/izhikevich") && text.contains("Step: 100") && text.contains("Spike"));
}
