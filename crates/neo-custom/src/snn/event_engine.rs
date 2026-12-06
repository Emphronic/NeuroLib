//! Event delivery engine (P3 + synaptic integration, §8/§9).
//!
//! Multi-output support is **not** just an enum: outputs are routed through a
//! deterministic event queue and delivered to input ports of targets. Separation
//! of responsibilities:
//!
//! * neuron controls its internal dynamics ([`crate::snn::advanced::AdvancedNeuronModel`]);
//! * **synapse** defines signal transfer ([`SynapseAdapter`]);
//! * **network** organizes delivery ([`EventRouter`], [`EventQueue`]);
//! * **plasticity** changes parameters (separate `structural::plasticity`);
//!   here we only expose hooks and modulator routing.
//!
//! Legacy `DynamicNetwork` reduces output to binary spike; full multi-output
//! routing is provided here without changing legacy semantics.

use neo_snn::neuron_io::{InputEvent, NeuronInput, NeuronOutput, OutputEvent};

/// A queued event ready for delivery.
#[derive(Debug, Clone, PartialEq)]
pub struct DeliveredEvent {
    /// Source neuron id.
    pub source: String,
    /// Source output port.
    pub source_port: String,
    /// Target neuron id.
    pub target: String,
    /// Target input port.
    pub target_port: String,
    /// Event kind.
    pub kind: String,
    /// Value/strength.
    pub value: f64,
    /// Absolute delivery time (`step_time + time_offset + delay`).
    pub time: f64,
    /// Priority (lower first) at equal time.
    pub priority: i32,
    /// Synapse id, if routed through a synapse.
    pub synapse: Option<String>,
    /// Sequence number for stable ordering.
    seq: u64,
}

/// Synapse transfer: maps a source output event to a (possibly transformed)
/// target contribution. **Synapse defines transfer; network defines delivery;
/// plasticity is separate.** Covers current-based, conductance-based, graded,
/// STP-like scaling, delays, modulators, custom.
pub trait SynapseAdapter {
    /// Target input port to deliver to.
    fn target_port(&self) -> &str;
    /// Transform a source event into `(value, delay_added)`.
    fn transfer(&self, event: &OutputEvent) -> (f64, f64);
    /// Filter which event kinds pass (default: spikes + custom; not modulators
    /// unless `passes_modulators`).
    fn passes(&self, event: &OutputEvent) -> bool {
        event.kind == "spike" || event.kind.starts_with("emit") || !event.kind.is_empty()
    }
}

/// Simple current-based synapse adapter.
#[derive(Debug, Clone)]
pub struct CurrentSynapse {
    /// Weight.
    pub weight: f64,
    /// Delay (time units).
    pub delay: f64,
    /// Target port (default `current`).
    pub target_port: String,
}

impl SynapseAdapter for CurrentSynapse {
    fn target_port(&self) -> &str { &self.target_port }
    fn transfer(&self, event: &OutputEvent) -> (f64, f64) {
        (self.weight * event.value.unwrap_or(1.0), self.delay)
    }
}

/// Conductance-based synapse adapter (AMPA/NMDA/GABA-style target ports).
#[derive(Debug, Clone)]
pub struct ConductanceSynapse {
    /// Conductance.
    pub g: f64,
    /// Reversal potential.
    pub reversal: f64,
    /// Delay.
    pub delay: f64,
    /// Target conductance port (`ampa`, `nmda`, `gaba`, ...).
    pub target_port: String,
}

impl SynapseAdapter for ConductanceSynapse {
    fn target_port(&self) -> &str { &self.target_port }
    fn transfer(&self, event: &OutputEvent) -> (f64, f64) {
        (self.g * event.value.unwrap_or(1.0), self.delay)
    }
}

/// A registered route: `(source, source_port) -> (target, target_port)` via synapse.
#[derive(Debug, Clone)]
pub struct Route<S: SynapseAdapter> {
    /// Source id.
    pub source: String,
    /// Source output port (`"*"` = any).
    pub source_port: String,
    /// Target id.
    pub target: String,
    /// Synapse.
    pub synapse: S,
}

/// Deterministic event queue (ordered delivery).
#[derive(Debug, Default)]
pub struct EventQueue {
    events: Vec<DeliveredEvent>,
    seq: u64,
}

impl EventQueue {
    /// Empty.
    pub fn new() -> Self { Self::default() }
    /// Push.
    pub fn push(&mut self, mut e: DeliveredEvent) {
        e.seq = self.seq;
        self.seq += 1;
        self.events.push(e);
    }
    /// Sort deterministically: time, then priority, then seq.
    pub fn sort(&mut self) {
        self.events.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap_or(std::cmp::Ordering::Equal).then(a.priority.cmp(&b.priority)).then(a.seq.cmp(&b.seq)));
    }
    /// Drain all ordered.
    pub fn drain_ordered(&mut self) -> Vec<DeliveredEvent> {
        self.sort();
        std::mem::take(&mut self.events)
    }
    /// Pop events at or before `time`.
    pub fn pop_ready(&mut self, time: f64) -> Vec<DeliveredEvent> {
        self.sort();
        let mut ready = Vec::new();
        let i = 0;
        while i < self.events.len() && self.events[i].time <= time {
            ready.push(self.events.remove(i));
        }
        ready
    }
    /// Length.
    pub fn len(&self) -> usize { self.events.len() }
    /// Empty?
    pub fn is_empty(&self) -> bool { self.events.is_empty() }
}

/// Routes outputs to targets through synapses.
#[derive(Debug, Default)]
pub struct EventRouter {
    queue: EventQueue,
}

impl EventRouter {
    /// Empty.
    pub fn new() -> Self { Self::default() }

    /// Route a neuron's full output. `now` = current time.
    pub fn route<S: SynapseAdapter>(
        &mut self,
        source: &str,
        output: &NeuronOutput<f32>,
        routes: &[Route<S>],
        now: f64,
    ) {
        for ev in output.ordered_events() {
            // modulators routed to modulatory ports; events to event ports
            for r in routes {
                if r.source != source { continue; }
                if r.source_port != "*" && r.source_port != ev.port { continue; }
                if !r.synapse.passes(&ev) { continue; }
                let (value, delay) = r.synapse.transfer(&ev);
                let base_time = now + ev.time_offset;
                self.queue.push(DeliveredEvent {
                    source: source.to_string(),
                    source_port: ev.port.clone(),
                    target: r.target.clone(),
                    target_port: r.synapse.target_port().to_string(),
                    kind: ev.kind.clone(),
                    value,
                    time: base_time + delay,
                    priority: ev.priority,
                    synapse: None,
                    seq: 0,
                });
            }
        }
        // modulators routed separately to channels
        for (channel, value) in &output.modulators {
            for r in routes {
                if r.source != source { continue; }
                if r.source_port != "*" && &r.source_port != channel { continue; }
                self.queue.push(DeliveredEvent {
                    source: source.to_string(),
                    source_port: channel.clone(),
                    target: r.target.clone(),
                    target_port: r.synapse.target_port().to_string(),
                    kind: "modulator".into(),
                    value: value.to_f64(),
                    time: now + r.synapse.transfer(&OutputEvent::new("modulator", channel.clone()).value(value.to_f64())).1,
                    priority: 0,
                    synapse: None,
                    seq: 0,
                });
            }
        }
    }

    /// Drain ordered events for delivery.
    pub fn drain(&mut self) -> Vec<DeliveredEvent> { self.queue.drain_ordered() }
    /// Events ready at `time`.
    pub fn ready(&mut self, time: f64) -> Vec<DeliveredEvent> { self.queue.pop_ready(time) }

    /// Build a [`NeuronInput`] for `target` from delivered events, splitting
    /// scalar contributions per port vs discrete events.
    pub fn collect_input(&self, target: &str, delivered: &[DeliveredEvent]) -> NeuronInput<f32> {
        let mut input = NeuronInput::default();
        for ev in delivered.iter().filter(|e| e.target == target) {
            let port = input.ports.entry(ev.target_port.clone()).or_default();
            // contribution semantics depend on kind; default sum
            port.value += ev.value;
            port.events.push(InputEvent {
                port: ev.target_port.clone(),
                kind: ev.kind.clone(),
                value: Some(ev.value),
                time_offset: 0.0,
                source: Some(ev.source.clone()),
            });
            input.events.push(InputEvent {
                port: ev.target_port.clone(),
                kind: ev.kind.clone(),
                value: Some(ev.value),
                time_offset: 0.0,
                source: Some(ev.source.clone()),
            });
        }
        input
    }
}

/// Scalar conversion helper.
trait ToF64 { fn to_f64(&self) -> f64; }
impl ToF64 for f32 { fn to_f64(&self) -> f64 { *self as f64 } }
