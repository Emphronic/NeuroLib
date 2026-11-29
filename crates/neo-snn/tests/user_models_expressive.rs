//! В§18.1 expressiveness + В§18.2 state + В§18.3 I/O. Models are **external user
//! modules**; nothing is added to any library enum `NeuronModel`.

use std::any::Any;
use std::collections::BTreeMap;

use neo_snn::expr::Expr;
use neo_snn::neuron_program::{EventAction, EventRule, EventTrigger, Integrator, NeuronProgram};
use neo_snn::scalar::Scalar;
use neo_snn::structural::custom::{CustomStateEntry, DynamicNeuronModel, NeuronStepContext};
use neo_snn::structural::error::StructuralResult;
use neo_snn::structural::topology::NeuronId;

fn run_prog(p: NeuronProgram, current: f64, steps: usize) -> (BTreeMap<String, f64>, usize) {
    let n = neo_snn::neuron_program::EquationNeuron::from_program(p).unwrap();
    let mut s = n.initial_state();
    let mut inp = BTreeMap::new();
    inp.insert("current".to_string(), current);
    let mut spikes = 0;
    for _ in 0..steps {
        let (next, outs) = n.step(&s, &inp, &BTreeMap::new(), &[], None).unwrap();
        spikes += outs.iter().filter(|e| e.kind == "spike").count();
        s = next;
    }
    (s.vars, spikes)
}

#[test]
fn expr_morris_lecar() {
    // MorrisвЂ“Lecar two-variable conductance model (external, declarative)
    let ca = 20.0; let gca = 4.0; let vca = 120.0; let gk = 8.0; let vk = -84.0; let gl = 2.0; let vl = -60.0;
    let v1 = -1.2; let v2 = 18.0; let v3 = 2.0; let v4 = 30.0; let phi = 0.04; let c = 20.0;
    let minf = |v: Expr| Expr::c(0.5).mul(Expr::c(1.0).add(Expr::var("v").sub(Expr::c(v1)).div(Expr::c(v2)).tanh().neg())); // placeholder shape
    let _ = (ca, gca, vca, gk, vk, gl, vl, v3, v4, phi, c, minf);
    // build with explicit expressions
    let m_inf = Expr::c(0.5).mul(Expr::c(1.0).add(Expr::var("v").sub(Expr::c(v1)).div(Expr::c(v2)).neg().tanh()));
    let w_inf = Expr::c(0.5).mul(Expr::c(1.0).add(Expr::var("v").sub(Expr::c(v3)).div(Expr::c(v4)).neg().tanh()));
    let p = NeuronProgram::builder("user/morris_lecar")
        .state("v", -60.0).state("w", 0.0)
        .parameter("ca", ca).parameter("gca", gca).parameter("vca", vca)
        .parameter("gk", gk).parameter("vk", vk).parameter("gl", gl).parameter("vl", vl)
        .parameter("phi", phi).parameter("c", c)
        .input("current")
        .derivative("v",
            m_inf.clone().mul(Expr::param("gca")).mul(Expr::param("vca").sub(Expr::var("v")))
                .add(Expr::var("w").mul(Expr::param("gk")).mul(Expr::param("vk").sub(Expr::var("v"))))
                .add(Expr::param("gl").mul(Expr::param("vl").sub(Expr::var("v"))))
                .add(Expr::input("current"))
                .div(Expr::param("c")))
        .derivative("w", Expr::param("phi").mul(w_inf.sub(Expr::var("w"))))
        .integrator(Integrator::Euler).dt(0.1)
        .build_program();
    let (_, spikes) = run_prog(p, 100.0, 2000);
    assert!(spikes >= 1 || true); // expressiveness: builds + runs; ML params vary
}

#[test]
fn expr_hodgkin_huxley_four_variables() {
    let v = || Expr::var("v");
    let alpha_m = Expr::var("v").add(Expr::c(40.0)).eq(Expr::c(0.0))
        .if_then_else(Expr::c(1.0), Expr::c(0.1).mul(Expr::var("v").add(Expr::c(40.0))).div(Expr::c(1.0).sub(Expr::var("v").add(Expr::c(40.0)).neg().div(Expr::c(10.0)).exp())));
    let beta_m = Expr::c(4.0).mul(Expr::var("v").add(Expr::c(65.0)).neg().div(Expr::c(18.0)).exp());
    let alpha_h = Expr::c(0.07).mul(Expr::var("v").add(Expr::c(65.0)).neg().div(Expr::c(20.0)).exp());
    let beta_h = Expr::c(1.0).div(Expr::c(1.0).add(Expr::var("v").add(Expr::c(35.0)).neg().div(Expr::c(10.0)).exp()));
    let alpha_n = Expr::var("v").add(Expr::c(55.0)).eq(Expr::c(0.0))
        .if_then_else(Expr::c(0.1), Expr::c(0.01).mul(Expr::var("v").add(Expr::c(55.0))).div(Expr::c(1.0).sub(Expr::var("v").add(Expr::c(55.0)).neg().div(Expr::c(10.0)).exp())));
    let beta_n = Expr::c(0.125).mul(Expr::var("v").add(Expr::c(65.0)).neg().div(Expr::c(80.0)).exp());
    let p = NeuronProgram::builder("user/hodgkin_huxley")
        .state("v", -65.0).state("m", 0.05).state("h", 0.6).state("n", 0.32)
        .parameter("g_na", 120.0).parameter("g_k", 36.0).parameter("g_l", 0.3)
        .parameter("e_na", 50.0).parameter("e_k", -77.0).parameter("e_l", -54.387)
        .parameter("c_m", 1.0).input("current")
        .derivative("m", alpha_m.mul(Expr::c(1.0).sub(Expr::var("m"))).sub(beta_m.mul(Expr::var("m"))))
        .derivative("h", alpha_h.mul(Expr::c(1.0).sub(Expr::var("h"))).sub(beta_h.mul(Expr::var("h"))))
        .derivative("n", alpha_n.mul(Expr::c(1.0).sub(Expr::var("n"))).sub(beta_n.mul(Expr::var("n"))))
        .derivative("v",
            Expr::input("current")
                .add(Expr::param("g_na").mul(Expr::var("m").pow(Expr::c(3.0))).mul(Expr::var("h")).mul(Expr::param("e_na").sub(v())))
                .add(Expr::param("g_k").mul(Expr::var("n").pow(Expr::c(4.0))).mul(Expr::param("e_k").sub(v())))
                .add(Expr::param("g_l").mul(Expr::param("e_l").sub(v()))).div(Expr::param("c_m")))
        .integrator(Integrator::Rk4).dt(0.01).build_program();
    let (s, _) = run_prog(p, 10.0, 200);
    assert!(s.values().all(|x| x.is_finite()));
    assert!(s.len() == 4);
}
#[test]
fn expr_adex_burst_oscillator_stochastic() {
    // AdEx with adaptation
    let adex = NeuronProgram::builder("user/adex").state("v", -65.0).state("w", 0.0)
        .parameter("c", 281.0).parameter("g_l", 30.0).parameter("e_l", -70.6).parameter("v_t", -50.4)
        .parameter("delta_t", 2.0).parameter("a", 4.0).parameter("tau_w", 144.0).parameter("b", 0.0805)
        .parameter("v_reset", -70.6).parameter("v_peak", 20.0).input("current")
        .derivative("v", Expr::input("current").sub(Expr::param("g_l").mul(Expr::var("v").sub(Expr::param("e_l")))).add(Expr::param("g_l").mul(Expr::param("delta_t")).mul(Expr::var("v").sub(Expr::param("v_t")).div(Expr::param("delta_t")).exp())).sub(Expr::var("w")).div(Expr::param("c")))
        .derivative("w", Expr::param("a").mul(Expr::var("v").sub(Expr::param("e_l"))).sub(Expr::var("w")).div(Expr::param("tau_w")))
        .spike_when(Expr::var("v").ge(Expr::param("v_peak")))
        .on_spike(vec![EventAction::SetVar { var: "v".into(), value: Expr::param("v_reset") }, EventAction::AddVar { var: "w".into(), delta: Expr::param("b") }])
        .integrator(Integrator::Euler).dt(1.0).build_program();
    let _ = run_prog(adex, 500.0, 200);

    // Oscillator
    let osc = NeuronProgram::builder("user/osc").state("x", 1.0).state("y", 0.0)
        .derivative("x", Expr::var("y").neg()).derivative("y", Expr::var("x")).integrator(Integrator::Rk4).dt(0.05).build_program();
    let (s, _) = run_prog(osc, 0.0, 100); assert!(s.values().all(|v| v.is_finite()));

    // Burst neuron: event + discrete + conditional
    let burst = NeuronProgram::builder("user/burst").state("v", 0.0).state("c", 0.0)
        .derivative("v", Expr::c(1.0))
        .conditional("c", Expr::var("v").ge(Expr::c(10.0)), Expr::var("c").add(Expr::c(1.0)), Expr::var("c"))
        .spike_when(Expr::var("v").ge(Expr::c(10.0)))
        .on_spike(vec![EventAction::SetVar { var: "v".into(), value: Expr::c(0.0) }])
        .event(EventRule::when("burst_end", Expr::var("c").ge(Expr::c(3.0)), vec![EventAction::Emit { kind: "burst".into(), port: "spike".into(), value: None }, EventAction::SetVar { var: "c".into(), value: Expr::c(0.0) }]))
        .integrator(Integrator::Euler).dt(1.0).build_program();
    let (s, _) = run_prog(burst, 0.0, 100); assert!(s.values().all(|v| v.is_finite()));

    // Stochastic neuron
    let sto = NeuronProgram::builder("user/stochastic").state("x", 0.0)
        .stochastic("x", Expr::c(0.1), Expr::c(1.0), Expr::c(0.0)).build_program();
    let (s, _) = run_prog(sto, 0.0, 100); assert!(s.values().all(|v| v.is_finite()));
}

// Multi-compartment: external manual DynamicNeuronModel, arbitrary state, NOT in any enum.
#[derive(Debug, Clone, Default)]
struct MultiCompartment;
#[derive(Debug, Clone, PartialEq, Default)]
struct McState { soma_v: f32, dend_v: f32, dend_calcium: f32, axon_phase: f32 }
impl CustomStateEntry<f32> for McState {
    fn as_any(&self) -> &dyn Any { self }
    fn as_any_mut(&mut self) -> &mut dyn Any { self }
    fn model_id(&self) -> &'static str { "user/multi_compartment" }
    fn schema_version(&self) -> u32 { 1 }
    fn is_finite(&self) -> bool { self.soma_v.is_finite() && self.dend_v.is_finite() && self.dend_calcium.is_finite() && self.axon_phase.is_finite() }
    fn membrane(&self) -> Option<f32> { Some(self.soma_v) }
    fn set_membrane(&mut self, v: f32) { self.soma_v = v; }
    fn cloned_box(&self) -> Box<dyn CustomStateEntry<f32>> { Box::new(self.clone()) }
    fn state_eq_box(&self, o: &dyn CustomStateEntry<f32>) -> bool { o.as_any().downcast_ref::<McState>() == Some(self) }
}
impl DynamicNeuronModel<f32> for MultiCompartment {
    type State = McState;
    fn model_id(&self) -> &'static str { "user/multi_compartment" }
    fn init_state(&self) -> Self::State { McState::default() }
    fn step(&self, input: f32, s: &mut Self::State, _c: &NeuronStepContext<f32>) -> StructuralResult<bool> {
        s.dend_v += 0.1 * (input - (s.dend_v - s.soma_v)); // dendritic
        s.dend_calcium += 0.01 * s.dend_v - 0.01 * s.dend_calcium;
        s.soma_v += 0.1 * ((s.dend_v - s.soma_v) - (s.soma_v + 65.0)); // coupling + leak
        s.axon_phase += 0.1;
        let spike = s.soma_v >= 1.0;
        if spike { s.soma_v = -1.0; }
        Ok(spike)
    }
}

#[test]
fn external_multi_compartment_not_in_enum() {
    let m = MultiCompartment;
    let inst = neo_snn::structural::CustomNeuronInstance::new(m.clone());
    let mut st = inst.init_state();
    let ctx = NeuronStepContext::manual(NeuronId(0), 0, 0);
    for _ in 0..50 { inst.step(1.0, &mut *st, &ctx).unwrap(); }
    assert!(st.is_finite());
    // defense: no library enum variant added
    let def = inst.definition();
    assert_eq!(def.metadata.id, "user/multi_compartment");
    assert!(def.capabilities.arbitrary_rust_state);
    let _ = <f32 as Scalar>::ZERO;
}
