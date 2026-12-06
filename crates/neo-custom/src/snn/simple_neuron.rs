//! **SimpleNeuron** (level 1): user writes only dynamics; standard Fire/Reset.
//!
//! SpikingJelly-style separation of one step into three stages:
//!
//! 1. **Charge** — [`SimpleNeuronModel::neuronal_charge`] updates internal variables;
//! 2. **Fire** — [`SimpleNeuronModel::neuronal_fire`], default applies a
//!    [`SpikeRule`]; user may override;
//! 3. **Reset** — [`SimpleNeuronModel::neuronal_reset`], default applies a
//!    [`ResetRule`]; user may override.
//!
//! Arbitrary number of state variables; arbitrary user parameters. A
//! `SimpleNeuronModel` can be wrapped in [`SimpleNeuron`] to run inside the
//! dynamic network as a legacy [`DynamicNeuronModel`] (nothing is auto-ported
//! to a GPU; see [`NeuronCapabilities`](neo_snn::structural::NeuronCapabilities)).
//!
//! ```no_run
//! # use neo_custom::snn::simple_neuron::*;
//! # use neo_snn::structural::*;
//! # use neo_snn::neuron_io::NeuronInput;
//! // ... user implements `neuronal_charge` only; picks `SpikeRule::Threshold`
//! // and `ResetRule::MultiVariableReset` (e.g. Izhikevich `v=c, u+=d`).
//! ```

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;

use neo_snn::expr::{Assign, EvalContext, Expr, eval, truthy};
use neo_snn::scalar::Scalar;
use neo_snn::structural::custom::{CustomStateEntry, DynamicNeuronModel, NeuronStepContext};
use neo_snn::structural::error::StructuralResult;
use neo_snn::structural::neuron_def::{ResetRule, SpikeRule};
use neo_snn::structural::topology::ParamLimits;
use neo_snn::neuron_io::{NeuronInput, SpikeOutput};

/// A state that can address named scalar variables (for standard Fire/Reset).
/// Arbitrary extra Rust fields are untouched.
pub trait VariableState<T> {
    /// Read a named variable (`None` if unknown).
    fn get_var(&self, name: &str) -> Option<T>;
    /// Write a named variable (no-op if unknown).
    fn set_var(&mut self, name: &str, value: T);
    /// Names of addressable variables.
    fn var_names(&self) -> Vec<String>;
}

/// Convenient map-backed state. Not required — any user struct may implement
/// [`VariableState`].
pub type SimpleNeuronState<T = f32> = BTreeMap<String, T>;

impl<T: Clone> VariableState<T> for BTreeMap<String, T> {
    fn get_var(&self, name: &str) -> Option<T> {
        self.get(name).cloned()
    }
    fn set_var(&mut self, name: &str, value: T) {
        self.insert(name.to_string(), value);
    }
    fn var_names(&self) -> Vec<String> {
        self.keys().cloned().collect()
    }
}

/// **SimpleNeuronModel** (level 1).
pub trait SimpleNeuronModel<T: Scalar>: Clone + Send + Sync + 'static {
    /// User state (any struct; `VariableState` enables standard Fire/Reset).
    type State: VariableState<T> + Clone + Debug + PartialEq + Send + Sync + 'static;

    /// Stable model id.
    fn model_id(&self) -> &'static str;

    /// Initial state.
    fn init_state(&self) -> Self::State;

    /// Which variable is checked for firing / reset (default `"mem"`; e.g. `"v"`).
    fn membrane_var(&self) -> &str {
        "mem"
    }

    /// **Charge**: update internal variables from input. Only this is required.
    fn neuronal_charge(
        &self,
        input: &NeuronInput<T>,
        state: &mut Self::State,
        context: &NeuronStepContext<T>,
    ) -> StructuralResult<()>;

    /// Spike rule (default `SpikeRule::Threshold` on `membrane_var`, threshold `1`).
    fn fire_policy(&self) -> SpikeRule {
        SpikeRule::Threshold { var: self.membrane_var().to_string(), threshold: Expr::c(1.0) }
    }

    /// Reset rule (default `ResetRule::NoReset`).
    fn reset_policy(&self) -> ResetRule {
        ResetRule::NoReset
    }

    /// **Fire**: default applies [`fire_policy`](Self::fire_policy); override for full control.
    fn neuronal_fire(
        &self,
        state: &Self::State,
        context: &NeuronStepContext<T>,
    ) -> StructuralResult<SpikeOutput<T>> {
        fire_with_policy(state, &self.fire_policy(), &self.params_map(), context)
    }

    /// **Reset**: default applies [`reset_policy`](Self::reset_policy); override for full control.
    fn neuronal_reset(
        &self,
        state: &mut Self::State,
        spike: &SpikeOutput<T>,
        context: &NeuronStepContext<T>,
    ) -> StructuralResult<()> {
        // Reset applies **only when a spike occurred** (e.g. Izhikevich `if spike`).
        // Use `ResetRule::ConditionalReset`/`Custom` for other semantics.
        if spike.spiked {
            apply_reset(state, &self.reset_policy(), &self.params_map(), context)
        } else {
            Ok(())
        }
    }

    /// Named parameters exposed to expressions (`Expr::Param`).
    fn params_map(&self) -> BTreeMap<String, f64> {
        BTreeMap::new()
    }

    /// Schema version.
    fn schema_version(&self) -> u32 {
        1
    }
}

// ---------------------------------------------------------------------
// Standard Fire
// ---------------------------------------------------------------------

/// Apply a [`SpikeRule`] to read-only state. `params` feeds `Expr::Param`.
pub fn fire_with_policy<T: Scalar, S: VariableState<T>>(
    state: &S,
    rule: &SpikeRule,
    params: &BTreeMap<String, f64>,
    context: &NeuronStepContext<T>,
) -> StructuralResult<SpikeOutput<T>> {
    let states = state_snapshot_f64::<T, S>(state);
    let empty = BTreeMap::new();
    let ctx = EvalContext::new(&states, params, &empty, &empty, &empty);
    let ctx = EvalContext { dt: context.dt.to_f64(), step: context.step, ..ctx };
    let out = match rule {
        SpikeRule::Custom => SpikeOutput::none(),
        SpikeRule::Threshold { var, threshold } => {
            let v = states.get(var).copied().unwrap_or(f64::NAN);
            let thr = eval(threshold, &ctx).unwrap_or(f64::NAN);
            SpikeOutput { spiked: v >= thr, count: u32::from(v >= thr), ..Default::default() }
        }
        SpikeRule::MultiThreshold { var, thresholds } => {
            let v = states.get(var).copied().unwrap_or(f64::NAN);
            let crossed = thresholds.iter().filter(|t| v >= eval(t, &ctx).unwrap_or(f64::NAN)).count();
            SpikeOutput { spiked: crossed > 0, count: crossed as u32, ..Default::default() }
        }
        SpikeRule::AdaptiveThreshold { var, threshold_var } => {
            let v = states.get(var).copied().unwrap_or(f64::NAN);
            let thr = states.get(threshold_var).copied().unwrap_or(f64::NAN);
            SpikeOutput { spiked: v >= thr, count: u32::from(v >= thr), ..Default::default() }
        }
        SpikeRule::DynamicThreshold { var, threshold } => {
            let v = states.get(var).copied().unwrap_or(f64::NAN);
            let thr = eval(threshold, &ctx).unwrap_or(f64::NAN);
            SpikeOutput { spiked: v >= thr, count: u32::from(v >= thr), ..Default::default() }
        }
        SpikeRule::Probabilistic { probability } => {
            let p = eval(probability, &ctx).unwrap_or(0.0).clamp(0.0, 1.0);
            let r = counter_random(context.neuron_id.0, context.step, context.sample);
            let spiked = r < p;
            SpikeOutput { spiked, count: u32::from(spiked), ..Default::default() }
        }
        SpikeRule::Oscillatory { phase_var, threshold } => {
            let phase = states.get(phase_var).copied().unwrap_or(f64::NAN);
            let thr = eval(threshold, &ctx).unwrap_or(f64::NAN);
            SpikeOutput { spiked: phase >= thr, count: u32::from(phase >= thr), ..Default::default() }
        }
    };
    Ok(out)
}

// ---------------------------------------------------------------------
// Standard Reset
// ---------------------------------------------------------------------

/// Apply a [`ResetRule`]; **simultaneous** semantics: all expressions read the
/// pre-reset snapshot.
pub fn apply_reset<T: Scalar, S: VariableState<T>>(
    state: &mut S,
    rule: &ResetRule,
    params: &BTreeMap<String, f64>,
    context: &NeuronStepContext<T>,
) -> StructuralResult<()> {
    match rule {
        ResetRule::Custom | ResetRule::NoReset => Ok(()),
        ResetRule::HardReset { var, value } => {
            let v = eval_in_state(state, value, params, context);
            state.set_var(var, T::from_f64(v));
            Ok(())
        }
        ResetRule::SubtractiveReset { var, amount } => {
            let cur = state.get_var(var).map(|x| x.to_f64()).unwrap_or(0.0);
            let a = eval_in_state(state, amount, params, context);
            state.set_var(var, T::from_f64(cur - a));
            Ok(())
        }
        ResetRule::SoftReset { var, threshold } => {
            let cur = state.get_var(var).map(|x| x.to_f64()).unwrap_or(0.0);
            let thr = eval_in_state(state, threshold, params, context);
            state.set_var(var, T::from_f64(cur - thr));
            Ok(())
        }
        ResetRule::ZeroReset { vars } => {
            for v in vars {
                state.set_var(v, T::ZERO);
            }
            Ok(())
        }
        ResetRule::ConditionalReset { condition, then, otherwise } => {
            let cond = truthy(eval_in_state(state, condition, params, context));
            apply_reset(state, if cond { then } else { otherwise }, params, context)
        }
        ResetRule::MultiVariableReset { assignments } => {
            // Snapshot first: simultaneous (e.g. Izhikevich v=c, u+=d reads old u).
            let snapshot = state_snapshot_f64::<T, S>(state);
            let empty = BTreeMap::new();
            let ctx = EvalContext::new(&snapshot, params, &empty, &empty, &empty);
            let ctx = EvalContext { dt: context.dt.to_f64(), step: context.step, ..ctx };
            let mut results: Vec<(String, f64)> = Vec::with_capacity(assignments.len());
            for Assign { var, value } in assignments {
                let v = eval(value, &ctx).unwrap_or(f64::NAN);
                results.push((var.clone(), v));
            }
            for (var, v) in results {
                state.set_var(&var, T::from_f64(v));
            }
            Ok(())
        }
    }
}

fn eval_in_state<T: Scalar, S: VariableState<T>>(
    state: &S,
    expr: &Expr,
    params: &BTreeMap<String, f64>,
    context: &NeuronStepContext<T>,
) -> f64 {
    let states = state_snapshot_f64::<T, S>(state);
    let empty = BTreeMap::new();
    let ctx = EvalContext::new(&states, params, &empty, &empty, &empty);
    let ctx = EvalContext { dt: context.dt.to_f64(), step: context.step, ..ctx };
    eval(expr, &ctx).unwrap_or(f64::NAN)
}

fn state_snapshot_f64<T: Scalar, S: VariableState<T>>(state: &S) -> BTreeMap<String, f64> {
    state.var_names().into_iter().filter_map(|n| state.get_var(&n).map(|v| (n, v.to_f64()))).collect()
}

/// Deterministic counter-based PRNG in `[0,1)` (reproducible `ProbabilisticFire`).
fn counter_random(neuron: u64, step: u64, sample: u64) -> f64 {
    let mut z = neuron
        .wrapping_mul(0x9E3779B97F4A7C15)
        ^ step.wrapping_mul(0xBF58476D1CE4E5B9)
        ^ sample.wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 30;
    z = z.wrapping_mul(0xBF58476D1CE4E5B9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

// ---------------------------------------------------------------------
// Bridge: SimpleNeuronModel -> DynamicNeuronModel (legacy network integration)
// ---------------------------------------------------------------------

/// Type-erased `CustomStateEntry` wrapping a `SimpleNeuronModel::State`.
#[derive(Debug, Clone)]
pub struct SimpleStateEntry<S> {
    /// Inner user state.
    pub inner: S,
    model_id: &'static str,
    schema_version: u32,
    membrane_var: String,
}

impl<S, T> CustomStateEntry<T> for SimpleStateEntry<S>
where
    S: VariableState<T> + Clone + Debug + Send + Sync + 'static + PartialEq,
    T: Scalar,
{
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn model_id(&self) -> &'static str {
        self.model_id
    }
    fn schema_version(&self) -> u32 {
        self.schema_version
    }
    fn is_finite(&self) -> bool {
        self.inner.var_names().iter().all(|n| self.inner.get_var(n).is_some_and(|v| v.is_finite()))
    }
    fn membrane(&self) -> Option<T> {
        self.inner.get_var(&self.membrane_var)
    }
    fn set_membrane(&mut self, value: T) {
        self.inner.set_var(&self.membrane_var, value);
    }
    fn cloned_box(&self) -> Box<dyn CustomStateEntry<T>> {
        Box::new(self.clone())
    }
    fn state_eq_box(&self, other: &dyn CustomStateEntry<T>) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|o| self.inner == o.inner)
    }
}

impl<S: PartialEq> PartialEq for SimpleStateEntry<S> {
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

/// Wrap a `SimpleNeuronModel` as a legacy [`DynamicNeuronModel`].
///
/// Scalar legacy input is adapted to a standard **current** input port;
/// Charge→Fire→Reset runs in order; `bool` spike reduction preserved.
/// Nothing is auto-ported to GPU.
#[derive(Debug, Clone)]
pub struct SimpleNeuron<M> {
    /// The user model.
    pub model: M,
}

impl<M> SimpleNeuron<M> {
    /// Wrap.
    pub fn new(model: M) -> Self {
        Self { model }
    }
}

impl<T: Scalar, M: SimpleNeuronModel<T>> DynamicNeuronModel<T> for SimpleNeuron<M> {
    type State = SimpleStateEntry<M::State>;

    fn model_id(&self) -> &'static str {
        self.model.model_id()
    }
    fn schema_version(&self) -> u32 {
        self.model.schema_version()
    }
    fn init_state(&self) -> Self::State {
        SimpleStateEntry {
            inner: self.model.init_state(),
            model_id: self.model.model_id(),
            schema_version: self.model.schema_version(),
            membrane_var: self.model.membrane_var().to_string(),
        }
    }
    fn step(&self, input: T, state: &mut Self::State, context: &NeuronStepContext<T>) -> StructuralResult<bool> {
        let neuron_input = NeuronInput::from_scalar(input, T::ZERO);
        self.model.neuronal_charge(&neuron_input, &mut state.inner, context)?;
        let spike = self.model.neuronal_fire(&state.inner, context)?;
        let spiked = spike.spiked;
        self.model.neuronal_reset(&mut state.inner, &spike, context)?;
        Ok(spiked)
    }
    fn validate(&self, _limits: &ParamLimits<T>) -> StructuralResult<()> {
        Ok(())
    }
    fn membrane(&self, state: &Self::State) -> Option<T> {
        state.inner.get_var(&self.model.membrane_var())
    }
    fn state_set_mem(&self, state: &mut Self::State, value: T) {
        state.inner.set_var(&self.model.membrane_var(), value);
    }
    fn state_is_finite(state: &Self::State) -> bool {
        <Self::State as CustomStateEntry<T>>::is_finite(state)
    }
    fn custom_params(&self) -> Vec<neo_snn::structural::CustomParameter<T>> {
        Vec::new()
    }
}

/// Unused marker to silence unused import in docs.
#[allow(dead_code)]
fn _marker(_: BTreeSet<String>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use neo_snn::expr::{add, set};
    use neo_snn::structural::StatsScalar;
    use neo_snn::structural::topology::NeuronId;

    // Izhikevich as SimpleNeuronModel.
    #[derive(Debug, Clone)]
    struct Izh {
        a: f64, b: f64, c: f64, d: f64, threshold: f64, dt: f64,
    }
    impl Default for Izh {
        fn default() -> Self {
            Self { a: 0.02, b: 0.2, c: -65.0, d: 8.0, threshold: 30.0, dt: 1.0 }
        }
    }
    #[derive(Debug, Clone, PartialEq, Default)]
    struct IzhState { v: f32, u: f32 }
    impl VariableState<f32> for IzhState {
        fn get_var(&self, name: &str) -> Option<f32> {
            match name { "v" => Some(self.v), "u" => Some(self.u), _ => None }
        }
        fn set_var(&mut self, name: &str, value: f32) {
            match name { "v" => self.v = value, "u" => self.u = value, _ => {} }
        }
        fn var_names(&self) -> Vec<String> { vec!["v".into(), "u".into()] }
    }
    impl SimpleNeuronModel<f32> for Izh {
        type State = IzhState;
        fn model_id(&self) -> &'static str { "test/izhikevich" }
        fn membrane_var(&self) -> &str { "v" }
        fn init_state(&self) -> Self::State { IzhState { v: -65.0, u: -13.0 } }
        fn neuronal_charge(&self, input: &NeuronInput<f32>, state: &mut Self::State, _ctx: &NeuronStepContext<f32>) -> StructuralResult<()> {
            let i = input.current().to_f64();
            let v = state.v as f64;
            let u = state.u as f64;
            let v_next = v + self.dt * (0.04 * v * v + 5.0 * v + 140.0 - u + i);
            let u_next = u + self.dt * (self.a * (self.b * v - u));
            state.v = v_next as f32;
            state.u = u_next as f32;
            Ok(())
        }
        fn fire_policy(&self) -> SpikeRule {
            SpikeRule::Threshold { var: "v".into(), threshold: Expr::c(self.threshold) }
        }
        fn reset_policy(&self) -> ResetRule {
            // standard example: `if spike: v = c; u += d`
            ResetRule::MultiVariableReset {
                assignments: vec![
                    set("v", Expr::c(self.c as f64)),
                    add("u", Expr::c(self.d as f64)),
                ],
            }
        }
        fn params_map(&self) -> BTreeMap<String, f64> {
            [("a".into(), self.a), ("b".into(), self.b), ("c".into(), self.c), ("d".into(), self.d)].into_iter().collect()
        }
    }

    fn ctx() -> NeuronStepContext<f32> { NeuronStepContext::manual(NeuronId(0), 0, 0) }

    #[test]
    fn izhikevich_charge_fire_reset_only_charge_required() {
        let m = SimpleNeuron::new(Izh::default());
        let mut st = m.init_state();
        let mut spiked = false;
        for _ in 0..1000 {
            let s = m.step(15.0, &mut st, &ctx()).unwrap();
            spiked |= s;
        }
        assert!(spiked, "Izhikevich must fire with constant input");
        assert!(st.inner.v.is_finite() && st.inner.u.is_finite());
    }

    #[test]
    fn multi_variable_reset_is_simultaneous() {
        // snapshot: u before reset; v=c, u+=d reads old u
        let mut st = IzhState { v: 31.0, u: -12.0 };
        let rule = ResetRule::MultiVariableReset {
            assignments: vec![set("v", Expr::c(-65.0)), add("u", Expr::c(8.0))],
        };
        let empty = BTreeMap::new();
        apply_reset(&mut st, &rule, &empty, &ctx()).unwrap();
        assert_eq!(st.v, -65.0);
        assert_eq!(st.u, -4.0); // -12 + 8, not (-12+8) reading updated v
    }

    #[test]
    fn hard_soft_subtractive_zero_no_conditional_resets() {
        let empty = BTreeMap::new();
        let c = ctx();
        let mut s = IzhState { v: 2.0, u: 5.0 };
        apply_reset(&mut s, &ResetRule::HardReset { var: "v".into(), value: Expr::c(0.0) }, &empty, &c).unwrap();
        assert_eq!(s.v, 0.0);
        s.v = 2.0;
        apply_reset(&mut s, &ResetRule::SubtractiveReset { var: "v".into(), amount: Expr::c(1.0) }, &empty, &c).unwrap();
        assert_eq!(s.v, 1.0);
        s.v = 2.0;
        apply_reset(&mut s, &ResetRule::SoftReset { var: "v".into(), threshold: Expr::c(1.0) }, &empty, &c).unwrap();
        assert_eq!(s.v, 1.0);
        s.u = 9.0;
        apply_reset(&mut s, &ResetRule::ZeroReset { vars: vec!["v".into(), "u".into()] }, &empty, &c).unwrap();
        assert_eq!((s.v, s.u), (0.0, 0.0));
        s.v = 5.0;
        apply_reset(&mut s, &ResetRule::NoReset, &empty, &c).unwrap();
        assert_eq!(s.v, 5.0);
        // conditional
        let cond = ResetRule::ConditionalReset {
            condition: Expr::var("v").ge(Expr::c(3.0)),
            then: Box::new(ResetRule::ZeroReset { vars: vec!["v".into()] }),
            otherwise: Box::new(ResetRule::NoReset),
        };
        apply_reset(&mut s, &cond, &empty, &c).unwrap();
        assert_eq!(s.v, 0.0);
    }

    #[test]
    fn fire_policies_threshold_multi_adaptive_dynamic_probabilistic_oscillatory() {
        let empty = BTreeMap::new();
        let c = ctx();
        let mut s = IzhState { v: 2.0, u: 1.5 };
        // threshold
        let r = fire_with_policy(&s, &SpikeRule::Threshold { var: "v".into(), threshold: Expr::c(1.0) }, &empty, &c).unwrap();
        assert!(r.spiked);
        // multi-threshold
        let r = fire_with_policy(&s, &SpikeRule::MultiThreshold { var: "v".into(), thresholds: vec![Expr::c(1.0), Expr::c(1.5), Expr::c(3.0)] }, &empty, &c).unwrap();
        assert_eq!(r.count, 2);
        // adaptive threshold: threshold_var `u`=1.5, v=2 -> spike
        let r = fire_with_policy(&s, &SpikeRule::AdaptiveThreshold { var: "v".into(), threshold_var: "u".into() }, &empty, &c).unwrap();
        assert!(r.spiked);
        // dynamic threshold expression
        let r = fire_with_policy(&s, &SpikeRule::DynamicThreshold { var: "v".into(), threshold: Expr::var("u").add(Expr::c(1.0)) }, &empty, &c).unwrap();
        assert!(!r.spiked); // 2 < 1.5+1
        // probabilistic p=1 always, p=0 never (deterministic counter RNG)
        let r = fire_with_policy(&s, &SpikeRule::Probabilistic { probability: Expr::c(1.0) }, &empty, &c).unwrap();
        assert!(r.spiked);
        let r = fire_with_policy(&s, &SpikeRule::Probabilistic { probability: Expr::c(0.0) }, &empty, &c).unwrap();
        assert!(!r.spiked);
        // oscillatory phase
        s.set_var("v", 7.0);
        let r = fire_with_policy(&s, &SpikeRule::Oscillatory { phase_var: "v".into(), threshold: Expr::c(6.28) }, &empty, &c).unwrap();
        assert!(r.spiked);
        // custom -> nothing emitted by policy; user overrides
        let r = fire_with_policy(&s, &SpikeRule::Custom, &empty, &c).unwrap();
        assert!(!r.spiked);
    }
}
