//! Multi-port neuron I/O: [`NeuronInput`], [`NeuronOutput`], [`SpikeOutput`],
//! discrete event types.
//!
//! Replaces the legacy single-scalar-input / single-`bool`-output contract
//! *alongside* it: a scalar `T` is adapted to a standard **current** input port
//! ([`NeuronInput::from_scalar`]) and a `bool` spike to a binary output
//! ([`NeuronOutput::from_spike`]), so existing `DynamicNeuronModel`s keep working.

use std::collections::BTreeMap;

/// A discrete event received on an input port.
#[derive(Debug, Clone, PartialEq)]
pub struct InputEvent {
    /// Input port id.
    pub port: String,
    /// Event kind name (e.g. `"spike"`, `"modulator_release"`, custom).
    pub kind: String,
    /// Optional scalar payload / strength (graded spike).
    pub value: Option<f64>,
    /// Event time within the step (`0..=dt`) for ordered delivery.
    pub time_offset: f64,
    /// Source id (neuron/synapse), if known.
    pub source: Option<String>,
}

/// What arrives on one input port this step.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PortSignal {
    /// Aggregated scalar contribution this step.
    pub value: f64,
    /// Discrete events on this port this step (ordered).
    pub events: Vec<InputEvent>,
}

/// Inputs to one neuron step. Arbitrary number of named ports.
///
/// Legacy scalar input is available as [`NeuronInput::scalar`] /
/// `ports["current"]`.
#[derive(Debug, Clone, PartialEq)]
pub struct NeuronInput<T = f32> {
    /// Legacy scalar input (kept for compatibility); equals current-port value.
    pub scalar: T,
    /// Named port signals.
    pub ports: BTreeMap<String, PortSignal>,
    /// Flattened ordered list of all input events this step.
    pub events: Vec<InputEvent>,
}

impl<T> Default for NeuronInput<T>
where
    T: Default,
{
    fn default() -> Self {
        Self { scalar: T::default(), ports: BTreeMap::new(), events: Vec::new() }
    }
}

impl<T> NeuronInput<T> {
    /// Build from a single scalar; adapted to a standard **current** input port.
    pub fn from_scalar(scalar: T, zero: T) -> Self
    where
        T: crate::structural::StatsScalar,
    {
        let _ = zero;
        let current_value = scalar.to_f64();
        let mut ports = BTreeMap::new();
        // legacy scalar input adapted to a standard **current** input port
        ports.insert("current".to_string(), PortSignal { value: current_value, events: Vec::new() });
        Self { scalar, ports, events: Vec::new() }
    }

    /// Current-port scalar (`ports["current"]`), falling back to `scalar`.
    pub fn current(&self) -> T
    where
        T: Copy,
    {
        self.scalar
    }

    /// Value on a named port this step (`0` if absent). Requires `f64`-convertible;
    /// provided as `f64` since port signals are scalar-exact.
    pub fn port_f64(&self, port: &str) -> f64 {
        self.ports.get(port).map(|p| p.value).unwrap_or(0.0)
    }

    /// Ordered events on a named port this step.
    pub fn port_events(&self, port: &str) -> &[InputEvent] {
        self.ports.get(port).map(|p| p.events.as_slice()).unwrap_or(&[])
    }

    /// Number of discrete events on a port this step.
    pub fn event_count(&self, port: &str) -> usize {
        self.port_events(port).len() + self.events.iter().filter(|e| e.port == port).count()
    }
}

impl NeuronInput<f32> {
    /// Legacy scalar input -> standard current port.
    pub fn from_scalar_f32(scalar: f32) -> Self {
        Self::from_scalar(scalar, 0.0)
    }
}

/// One discrete output event.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputEvent {
    /// Event kind name (`"spike"`, `"burst"`, `"release_modulator"`, custom).
    pub kind: String,
    /// Output port id it is emitted on.
    pub port: String,
    /// Optional scalar value / strength.
    pub value: Option<f64>,
    /// Extra named payloads.
    pub payload: BTreeMap<String, f64>,
    /// Time within the step (`0..=dt`) for ordered delivery.
    pub time_offset: f64,
    /// Delivery priority (lower first).
    pub priority: i32,
}

impl OutputEvent {
    /// Simple event.
    pub fn new(kind: impl Into<String>, port: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            port: port.into(),
            value: None,
            payload: BTreeMap::new(),
            time_offset: 0.0,
            priority: 0,
        }
    }
    /// With scalar value.
    pub fn value(mut self, v: f64) -> Self {
        self.value = Some(v);
        self
    }
    /// With priority.
    pub fn priority(mut self, p: i32) -> Self {
        self.priority = p;
        self
    }
    /// With time offset.
    pub fn time_offset(mut self, t: f64) -> Self {
        self.time_offset = t;
        self
    }
}

/// Spike-generation result for `SimpleNeuron` (`neuronal_fire`).
#[derive(Debug, Clone, PartialEq)]
pub struct SpikeOutput<T = f32> {
    /// Binary spike.
    pub spiked: bool,
    /// Graded spike strength, if any.
    pub graded: Option<T>,
    /// Number of spikes this step (multi-spike).
    pub count: u32,
    /// Output port this spike is emitted on.
    pub output_port: String,
    /// Additional discrete events.
    pub events: Vec<OutputEvent>,
}

impl<T> Default for SpikeOutput<T> {
    fn default() -> Self {
        Self {
            spiked: false,
            graded: None,
            count: 0,
            output_port: "spike".to_string(),
            events: Vec::new(),
        }
    }
}

impl<T> SpikeOutput<T> {
    /// No spike.
    pub fn none() -> Self {
        Self::default()
    }
    /// Binary spike on `spike`.
    pub fn spike() -> Self {
        Self { spiked: true, count: 1, ..Default::default() }
    }
    /// Graded spike.
    pub fn graded(strength: T) -> Self {
        Self { spiked: true, graded: Some(strength), count: 1, ..Default::default() }
    }
}

/// Full output of a neuron step (multi-output).
#[derive(Debug, Clone, PartialEq)]
pub struct NeuronOutput<T = f32> {
    /// Binary + graded + multi spikes, keyed per port in `events`.
    pub spikes: Vec<OutputEvent>,
    /// Whether any binary spike occurred (legacy `bool` reduction).
    pub spiked: bool,
    /// Continuous analog outputs keyed by port.
    pub analog: BTreeMap<String, T>,
    /// Non-spike discrete events.
    pub events: Vec<OutputEvent>,
    /// Neuromodulatory outputs keyed by channel.
    pub modulators: BTreeMap<String, T>,
}

impl<T> Default for NeuronOutput<T> {
    fn default() -> Self {
        Self {
            spikes: Vec::new(),
            spiked: false,
            analog: BTreeMap::new(),
            events: Vec::new(),
            modulators: BTreeMap::new(),
        }
    }
}

impl<T> NeuronOutput<T> {
    /// No output.
    pub fn empty() -> Self {
        Self::default()
    }
    /// Legacy `bool` spike reduction.
    pub fn from_spike(spiked: bool) -> Self {
        let mut o = Self::default();
        o.spiked = spiked;
        if spiked {
            o.spikes.push(OutputEvent::new("spike", "spike"));
        }
        o
    }
    /// Add an analog output.
    pub fn with_analog(mut self, port: impl Into<String>, v: T) -> Self {
        self.analog.insert(port.into(), v);
        self
    }
    /// Add a discrete event.
    pub fn with_event(mut self, e: OutputEvent) -> Self {
        self.events.push(e);
        self
    }
    /// Add a modulator.
    pub fn with_modulator(mut self, channel: impl Into<String>, v: T) -> Self {
        self.modulators.insert(channel.into(), v);
        self
    }
    /// All events (spikes + non-spike) in deterministic order: by time, then priority, then kind.
    pub fn ordered_events(&self) -> Vec<OutputEvent> {
        let mut all: Vec<OutputEvent> = self.spikes.iter().chain(self.events.iter()).cloned().collect();
        all.sort_by(|a, b| {
            a.time_offset
                .partial_cmp(&b.time_offset)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.priority.cmp(&b.priority))
                .then(a.kind.cmp(&b.kind))
                .then(a.port.cmp(&b.port))
        });
        all
    }
}

impl<T> From<SpikeOutput<T>> for NeuronOutput<T> {
    fn from(s: SpikeOutput<T>) -> Self {
        let mut o = NeuronOutput::default();
        o.spiked = s.spiked;
        let mut spikes: Vec<OutputEvent> = s.events.iter().filter(|e| e.kind == "spike").cloned().collect();
        if s.spiked {
            let mut e = OutputEvent::new("spike", s.output_port.clone());
            e.value = Some(s.count as f64);
            spikes.push(e);
        }
        // graded value as analog on the same port
        if let Some(g) = s.graded {
            o.analog.insert(s.output_port.clone(), g);
        }
        o.spikes = spikes;
        // non-spike events
        o.events = s.events.into_iter().filter(|e| e.kind != "spike").collect();
        o
    }
}
