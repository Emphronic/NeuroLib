//! P2 SimpleNeuron examples: IF, LIF, ALIF, Izhikevich, AdEx.
//!
//! Each model implements **only `neuronal_charge`**; Fire/Reset are chosen from
//! ready-made `SpikeRule`/`ResetRule`. Nothing is added to any library enum;
//! these are external user modules.
//!
//! Run: `cargo run -p neo-snn --example simple_neuron_levels`

use neo_snn::expr::{Expr, add, set};
use neo_snn::neuron_io::NeuronInput;
use neo_snn::scalar::Scalar;
use neo_snn::simple_neuron::{SimpleNeuron, SimpleNeuronModel, VariableState};
use neo_snn::structural::custom::{DynamicNeuronModel, NeuronStepContext};
use neo_snn::structural::error::StructuralResult;
use neo_snn::structural::neuron_def::{ResetRule, SpikeRule};
use neo_snn::structural::topology::NeuronId;
use neo_snn::structural::StatsScalar;

// ---------- shared two-variable state ----------
#[derive(Debug, Clone, PartialEq, Default)]
struct S { v: f32, u: f32 }
impl VariableState<f32> for S {
    fn get_var(&self, name: &str) -> Option<f32> { match name { "v" => Some(self.v), "mem" => Some(self.v), "u" => Some(self.u), _ => None } }
    fn set_var(&mut self, name: &str, value: f32) { match name { "v" | "mem" => self.v = value, "u" => self.u = value, _ => {} } }
    fn var_names(&self) -> Vec<String> { vec!["v".into(), "u".into()] }
}

fn ctx() -> NeuronStepContext<f32> { NeuronStepContext::manual(NeuronId(0), 0, 0) }

// ---------- 1. IF ----------
#[derive(Debug, Clone)] struct If { threshold: f64 }
impl SimpleNeuronModel<f32> for If {
    type State = S;
    fn model_id(&self) -> &'static str { "example/if" }
    fn membrane_var(&self) -> &str { "v" }
    fn init_state(&self) -> Self::State { S::default() }
    fn neuronal_charge(&self, input: &NeuronInput<f32>, state: &mut Self::State, _c: &NeuronStepContext<f32>) -> StructuralResult<()> {
        state.v += input.current(); Ok(())
    }
    fn fire_policy(&self) -> SpikeRule { SpikeRule::Threshold { var: "v".into(), threshold: Expr::c(self.threshold) } }
    fn reset_policy(&self) -> ResetRule { ResetRule::ZeroReset { vars: vec!["v".into()] } }
}

// ---------- 2. LIF ----------
#[derive(Debug, Clone)] struct Lif { beta: f64, threshold: f64 }
impl SimpleNeuronModel<f32> for Lif {
    type State = S;
    fn model_id(&self) -> &'static str { "example/lif" }
    fn membrane_var(&self) -> &str { "v" }
    fn init_state(&self) -> Self::State { S::default() }
    fn neuronal_charge(&self, input: &NeuronInput<f32>, state: &mut Self::State, _c: &NeuronStepContext<f32>) -> StructuralResult<()> {
        state.v = (state.v as f64 * self.beta + input.current().to_f64()) as f32; Ok(())
    }
    fn fire_policy(&self) -> SpikeRule { SpikeRule::Threshold { var: "v".into(), threshold: Expr::c(self.threshold) } }
    fn reset_policy(&self) -> ResetRule { ResetRule::HardReset { var: "v".into(), value: Expr::c(0.0) } }
}

// ---------- 3. ALIF (adaptive LIF) ----------
#[derive(Debug, Clone)] struct Alif { beta: f64, threshold: f64, adapt_inc: f64, rho: f64 }
impl SimpleNeuronModel<f32> for Alif {
    type State = S;
    fn model_id(&self) -> &'static str { "example/alif" }
    fn membrane_var(&self) -> &str { "v" }
    fn init_state(&self) -> Self::State { S::default() }
    fn neuronal_charge(&self, input: &NeuronInput<f32>, state: &mut Self::State, _c: &NeuronStepContext<f32>) -> StructuralResult<()> {
        let v = state.v as f64 * self.beta + input.current().to_f64() - state.u as f64;
        state.v = v as f32; Ok(())
    }
    fn neuronal_reset(&self, state: &mut Self::State, spike: &neo_snn::neuron_io::SpikeOutput<f32>, _c: &NeuronStepContext<f32>) -> StructuralResult<()> {
        if spike.spiked { state.v = 0.0; state.u = (state.u as f64 * self.rho + self.adapt_inc) as f32; } Ok(())
    }
    fn fire_policy(&self) -> SpikeRule { SpikeRule::DynamicThreshold { var: "v".into(), threshold: Expr::c(self.threshold).add(Expr::var("u")) } }
}

// ---------- 4. Izhikevich ----------
#[derive(Debug, Clone)] struct Izh { a: f64, b: f64, c: f64, d: f64, threshold: f64 }
impl SimpleNeuronModel<f32> for Izh {
    type State = S;
    fn model_id(&self) -> &'static str { "example/izhikevich" }
    fn membrane_var(&self) -> &str { "v" }
    fn init_state(&self) -> Self::State { S { v: -65.0, u: -13.0 } }
    fn neuronal_charge(&self, input: &NeuronInput<f32>, state: &mut Self::State, _c: &NeuronStepContext<f32>) -> StructuralResult<()> {
        let v = state.v as f64; let u = state.u as f64; let i = input.current().to_f64();
        let v_next = v + 0.04 * v * v + 5.0 * v + 140.0 - u + i;
        let u_next = u + self.a * (self.b * v - u);
        state.v = v_next as f32; state.u = u_next as f32; Ok(())
    }
    fn fire_policy(&self) -> SpikeRule { SpikeRule::Threshold { var: "v".into(), threshold: Expr::c(self.threshold) } }
    // standard example: if spike { v = c; u += d }
    fn reset_policy(&self) -> ResetRule { ResetRule::MultiVariableReset { assignments: vec![set("v", Expr::c(self.c)), add("u", Expr::c(self.d))] } }
}

// ---------- 5. AdEx ----------
#[derive(Debug, Clone)] struct AdEx { c: f64, g_l: f64, e_l: f64, v_t: f64, delta_t: f64, a: f64, tau_w: f64, b: f64, v_reset: f64, v_peak: f64, dt: f64 }
impl SimpleNeuronModel<f32> for AdEx {
    type State = S;
    fn model_id(&self) -> &'static str { "example/adex" }
    fn membrane_var(&self) -> &str { "v" }
    fn init_state(&self) -> Self::State { S { v: -65.0, u: 0.0 } }
    fn neuronal_charge(&self, input: &NeuronInput<f32>, state: &mut Self::State, _c: &NeuronStepContext<f32>) -> StructuralResult<()> {
        let v = state.v as f64; let w = state.u as f64; let i = input.current().to_f64();
        let dv = (-self.g_l * (v - self.e_l) + self.g_l * self.delta_t * ((v - self.v_t) / self.delta_t).exp() - w + i) / self.c;
        let dw = (self.a * (v - self.e_l) - w) / self.tau_w;
        state.v = (v + self.dt * dv) as f32; state.u = (w + self.dt * dw) as f32; Ok(())
    }
    fn fire_policy(&self) -> SpikeRule { SpikeRule::Threshold { var: "v".into(), threshold: Expr::c(self.v_peak) } }
    fn reset_policy(&self) -> ResetRule { ResetRule::MultiVariableReset { assignments: vec![set("v", Expr::c(self.v_reset)), add("u", Expr::c(self.b))] } }
}

fn run(m: &impl DynamicNeuronModel<f32>, input: f32, steps: usize) -> usize {
    let mut st = m.init_state();
    let c = ctx();
    let mut spikes = 0;
    for _ in 0..steps { spikes += m.step(input, &mut st, &c).unwrap() as usize; }
    spikes
}

fn main() {
    let if_n = SimpleNeuron::new(If { threshold: 1.0 });
    let lif = SimpleNeuron::new(Lif { beta: 0.9, threshold: 1.0 });
    let alif = SimpleNeuron::new(Alif { beta: 0.9, threshold: 1.0, adapt_inc: 0.1, rho: 0.95 });
    let izh = SimpleNeuron::new(Izh { a: 0.02, b: 0.2, c: -65.0, d: 8.0, threshold: 30.0 });
    let adex = SimpleNeuron::new(AdEx { c: 281.0, g_l: 30.0, e_l: -70.6, v_t: -50.4, delta_t: 2.0, a: 4.0, tau_w: 144.0, b: 0.0805, v_reset: -70.6, v_peak: 20.0, dt: 1.0 });

    println!("IF    spikes(100): {}", run(&if_n, 1.0, 100));
    println!("LIF   spikes(100): {}", run(&lif, 1.0, 100));
    println!("ALIF  spikes(100): {}", run(&alif, 1.0, 100));
    println!("Izh   spikes(100): {}", run(&izh, 15.0, 100));
    println!("AdEx  spikes(100): {}", run(&adex, 500.0, 100));

}
