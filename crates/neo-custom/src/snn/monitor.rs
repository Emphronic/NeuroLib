//! Monitoring & debugging (§16).
//!
//! `StateMonitor`, `ParameterMonitor`, `SpikeMonitor`, `EventMonitor`,
//! `InputMonitor`, `OutputMonitor`, `GradientMonitor`, `SolverMonitor`, plus a
//! single-step **trace** ([`StepTrace`]). Monitoring reads anything in
//! `StateSchema`/`observe`, not just membrane. **Debug mode, not enabled in
//! high-performance executors.**

use std::collections::BTreeMap;

use neo_snn::neuron_io::{NeuronInput, NeuronOutput, OutputEvent};

/// Records named-variable history.
#[derive(Debug, Clone, Default)]
pub struct StateMonitor {
    /// variable -> history.
    pub history: BTreeMap<String, Vec<f64>>,
    /// which variables to record (empty = all).
    pub watch: Vec<String>,
}

impl StateMonitor {
    /// New.
    pub fn new(watch: Vec<String>) -> Self { Self { history: BTreeMap::new(), watch } }
    /// Record a snapshot.
    pub fn record(&mut self, vars: &BTreeMap<String, f64>) {
        for (k, v) in vars {
            if self.watch.is_empty() || self.watch.iter().any(|w| w == k) {
                self.history.entry(k.clone()).or_default().push(*v);
            }
        }
    }
}

/// Records parameter values over time.
#[derive(Debug, Clone, Default)]
pub struct ParameterMonitor {
    /// param -> history.
    pub history: BTreeMap<String, Vec<f64>>,
}
impl ParameterMonitor {
    /// New.
    pub fn new() -> Self { Self::default() }
    /// Record.
    pub fn record(&mut self, params: &BTreeMap<String, f64>) {
        for (k, v) in params { self.history.entry(k.clone()).or_default().push(*v); }
    }
}

/// Records spike steps per port.
#[derive(Debug, Clone, Default)]
pub struct SpikeMonitor {
    /// port -> spike steps.
    pub spikes: BTreeMap<String, Vec<u64>>,
    /// total count.
    pub count: u64,
}
impl SpikeMonitor {
    /// New.
    pub fn new() -> Self { Self::default() }
    /// Record output at `step`.
    pub fn record(&mut self, step: u64, output: &NeuronOutput<f32>) {
        for e in output.ordered_events().iter().filter(|e| e.kind == "spike") {
            self.spikes.entry(e.port.clone()).or_default().push(step);
            self.count += 1;
        }
    }
}

/// Records discrete events.
#[derive(Debug, Clone, Default)]
pub struct EventMonitor {
    /// all events.
    pub events: Vec<(u64, OutputEvent)>,
}
impl EventMonitor {
    /// New.
    pub fn new() -> Self { Self::default() }
    /// Record at `step`.
    pub fn record(&mut self, step: u64, output: &NeuronOutput<f32>) {
        for e in output.ordered_events() {
            self.events.push((step, e));
        }
    }
}

/// Records inputs.
#[derive(Debug, Clone, Default)]
pub struct InputMonitor {
    /// port -> history of scalar.
    pub history: BTreeMap<String, Vec<f64>>,
    /// events seen.
    pub event_counts: BTreeMap<String, u64>,
}
impl InputMonitor {
    /// New.
    pub fn new() -> Self { Self::default() }
    /// Record.
    pub fn record(&mut self, input: &NeuronInput<f32>) {
        for (k, p) in &input.ports {
            self.history.entry(k.clone()).or_default().push(p.value);
            *self.event_counts.entry(k.clone()).or_default() += p.events.len() as u64;
        }
    }
}

/// Records outputs.
#[derive(Debug, Clone, Default)]
pub struct OutputMonitor {
    /// analog history per port.
    pub analog: BTreeMap<String, Vec<f64>>,
    /// spike count.
    pub spikes: u64,
    /// event count.
    pub events: u64,
}
impl OutputMonitor {
    /// New.
    pub fn new() -> Self { Self::default() }
    /// Record.
    pub fn record(&mut self, output: &NeuronOutput<f32>) {
        for (k, v) in &output.analog { self.analog.entry(k.clone()).or_default().push(*v as f64); }
        self.spikes += output.ordered_events().iter().filter(|e| e.kind == "spike").count() as u64;
        self.events += output.events.len() as u64;
    }
}

/// Records gradients (named tensors/vars).
#[derive(Debug, Clone, Default)]
pub struct GradientMonitor {
    /// name -> history.
    pub history: BTreeMap<String, Vec<f64>>,
    /// non-finite count.
    pub nonfinite: u64,
}
impl GradientMonitor {
    /// New.
    pub fn new() -> Self { Self::default() }
    /// Record a gradient snapshot; flags NaN/Inf.
    pub fn record(&mut self, grads: &BTreeMap<String, f64>) {
        for (k, v) in grads {
            if !v.is_finite() { self.nonfinite += 1; }
            self.history.entry(k.clone()).or_default().push(*v);
        }
    }
}

/// Records solver behavior (steps, rejected steps, dt).
#[derive(Debug, Clone, Default)]
pub struct SolverMonitor {
    /// accepted steps.
    pub accepted: u64,
    /// rejected steps (adaptive).
    pub rejected: u64,
    /// dt history.
    pub dt_history: Vec<f64>,
    /// events detected inside intervals.
    pub crossings_detected: u64,
}
impl SolverMonitor {
    /// New.
    pub fn new() -> Self { Self::default() }
    /// Record an accepted step.
    pub fn record_accepted(&mut self, dt: f64) { self.accepted += 1; self.dt_history.push(dt); }
    /// Record a rejected step.
    pub fn record_rejected(&mut self) { self.rejected += 1; }
    /// Record a threshold crossing inside an interval.
    pub fn record_crossing(&mut self) { self.crossings_detected += 1; }
}

/// Single-step trace (debug). Rendered as the §16 text block.
#[derive(Debug, Clone, PartialEq)]
pub struct StepTrace {
    /// Neuron id.
    pub neuron: String,
    /// Step.
    pub step: u64,
    /// Inputs (port -> value).
    pub input: BTreeMap<String, f64>,
    /// State before.
    pub before: BTreeMap<String, f64>,
    /// Dynamics: `var -> next` (pre-reset).
    pub dynamics: BTreeMap<String, f64>,
    /// Spike.
    pub spike: bool,
    /// State after reset.
    pub after_reset: BTreeMap<String, f64>,
    /// Emitted events.
    pub events: Vec<OutputEvent>,
}

impl StepTrace {
    /// Render the §16 debug block.
    pub fn render(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("Neuron: {}\nStep: {}\n", self.neuron, self.step));
        for (k, v) in &self.input { s.push_str(&format!("Input: {k} = {v}\n")); }
        s.push_str("\nBefore:\n");
        for (k, v) in &self.before { s.push_str(&format!("  {k} = {v}\n")); }
        s.push_str("\nDynamics:\n");
        for (k, v) in &self.dynamics { s.push_str(&format!("  {k}_next = {v}\n")); }
        s.push_str(&format!("\nSpike:\n  {}\n", self.spike));
        s.push_str("\nReset:\n");
        for (k, v) in &self.after_reset { s.push_str(&format!("  {k} = {v}\n")); }
        s
    }
}
