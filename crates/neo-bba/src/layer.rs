//! Single trace contract for spectral layers: [`SpectralLayer`], the
//! broadband-analog analogue of `neo_snn::spiking_layer::SpikingLayer`.
//!
//! ```text
//! init_state(batch, device) -> State
//! step(x, State)            -> (y, State)
//! forward_seq(x_seq)        -> Vec<y>
//! ```
//!
//! * mode 1 is the trait itself (state passed by value);
//! * mode 2 is [`Session`], the `init_hidden` wrapper;
//! * width-unknown neurons (per-bin parameters only) return
//!   [`Deferred::Pending`] and materialize state at the first `step`.
//!
//! Differences from `SpikingLayer`: no surrogate (there is no spike
//! nonlinearity to differentiate through), and input/output are
//! [`SpectralTensor`]s.

use std::cell::RefCell;

use burn::module::Module;
use burn::tensor::Device;

use crate::error::{BbaError, Result};
use crate::neuron::{ResonatorConfig, ResonatorNeuron, ResonatorState};
use crate::spectrum::{SpectralTensor, split_spectral_time};
use crate::synapse::{SpectralSynapse, SpectralSynapseConfig};

// ---------------------------------------------------------------------
// Detach (reuse neo-snn's under feature `snn`, identical own trait else)
// ---------------------------------------------------------------------

#[cfg(feature = "snn")]
pub use neo_snn::stateful::Detach;
#[cfg(not(feature = "snn"))]
pub trait Detach {
    /// Detach from the autodiff graph.
    fn detach(self) -> Self;
}

impl Detach for ResonatorState {
    fn detach(self) -> Self {
        ResonatorState::detach(self)
    }
}
impl Detach for crate::spectrum::SpectralState {
    fn detach(self) -> Self {
        crate::spectrum::SpectralState::detach(self)
    }
}
impl Detach for crate::neuron::OscillatorState {
    fn detach(self) -> Self {
        crate::neuron::OscillatorState::detach(self)
    }
}
// ---------------------------------------------------------------------
// Step input
// ---------------------------------------------------------------------

/// What a step needs to know about its input: batch and device.
pub trait StepInput {
    /// Batch size.
    fn batch_size(&self) -> usize;
    /// Device.
    fn input_device(&self) -> Device;
}

impl StepInput for SpectralTensor {
    fn batch_size(&self) -> usize {
        self.batch()
    }
    fn input_device(&self) -> Device {
        self.device()
    }
}

// ---------------------------------------------------------------------
// Trait
// ---------------------------------------------------------------------

/// Single layer contract with state. See module documentation.
pub trait SpectralLayer {
    /// What the layer receives at each step.
    type Input: StepInput;
    /// What the layer reveals at each step.
    type Output;
    /// Everything carried between steps (envelope state).
    type State: Clone + Detach;

    /// Initial state for `batch` (may be [`Deferred::Pending`]).
    fn init_state(&self, batch: usize, device: &Device) -> Self::State;

    /// One step: `(x, state) -> (y, state')`.
    fn step(&self, x: Self::Input, state: Self::State) -> (Self::Output, Self::State);

    /// Run the whole sequence from the zero state.
    ///
    /// # Panics
    /// If `x_seq` is empty (use the `try_` inherent APIs where that matters).
    fn forward_seq(&self, x_seq: Vec<Self::Input>) -> Vec<Self::Output> {
        match self.try_forward_seq(x_seq) {
            Ok((ys, _)) => ys,
            Err(e) => panic!("{e}"),
        }
    }

    /// Fallible sequence run; default rejects empty sequences.
    fn try_forward_seq(&self, x_seq: Vec<Self::Input>) -> Result<(Vec<Self::Output>, Self::State)> {
        if x_seq.is_empty() {
            return Err(BbaError::EmptySequence {
                op: "SpectralLayer::forward_seq",
            });
        }
        let state = self.init_state(x_seq[0].batch_size(), &x_seq[0].input_device());
        Ok(self.forward_seq_from(x_seq, state))
    }

    /// Run a sequence from a given state (TBPTT: detach between chunks).
    fn forward_seq_from(
        &self,
        x_seq: Vec<Self::Input>,
        state: Self::State,
    ) -> (Vec<Self::Output>, Self::State) {
        let mut state = state;
        let mut out = Vec::with_capacity(x_seq.len());
        for x in x_seq {
            let (y, next) = self.step(x, state);
            out.push(y);
            state = next;
        }
        (out, state)
    }
}

/// Tensor-sequence convenience: `[batch, steps, units, bins]` re/im pairs.
pub trait SpectralLayerExt: SpectralLayer<Input = SpectralTensor, Output = SpectralTensor> {
    /// Run a `[batch, steps, units, bins]` sequence given as (re, im).
    fn forward_seq_tensor(
        &self,
        re: burn::tensor::Tensor<4>,
        im: burn::tensor::Tensor<4>,
    ) -> (burn::tensor::Tensor<4>, burn::tensor::Tensor<4>) {
        let xs = split_spectral_time(re, im);
        assert!(
            !xs.is_empty(),
            "SpectralLayerExt::forward_seq_tensor: empty sequence"
        );
        let state = self.init_state(xs[0].batch_size(), &xs[0].input_device());
        let (ys, _final_state) = self.forward_seq_from(xs, state);
        let re_out = burn::tensor::Tensor::stack::<4>(
            ys.iter()
                .map(|y| y.re.clone().reshape([y.batch(), 1, y.units(), y.bins()]))
                .collect(),
            1,
        );
        let im_out = burn::tensor::Tensor::stack::<4>(
            ys.iter()
                .map(|y| y.im.clone().reshape([y.batch(), 1, y.units(), y.bins()]))
                .collect(),
            1,
        );
        (re_out, im_out)
        // Note: final state is dropped; use forward_seq_from for TBPTT.
        // (kept signature simple like SpikingLayerExt's non-`_from` twin)
    }
}

impl<L> SpectralLayerExt for L where
    L: SpectralLayer<Input = SpectralTensor, Output = SpectralTensor>
{
}

// ---------------------------------------------------------------------
// Deferred
// ---------------------------------------------------------------------

/// A state whose tensors have not yet been created (width unknown until
/// the first input arrives).
#[derive(Debug, Clone)]
pub enum Deferred<S> {
    /// Tensors not yet created; only the batch size is known.
    Pending {
        /// Batch size the state was created for.
        batch: usize,
    },
    /// Ready state.
    Ready(S),
}

impl<S> Deferred<S> {
    /// Deferred state for `batch`.
    pub fn pending(batch: usize) -> Self {
        Deferred::Pending { batch }
    }
    /// Already-ready state.
    pub fn ready(state: S) -> Self {
        Deferred::Ready(state)
    }
    /// `true` if tensors not yet created.
    pub fn is_pending(&self) -> bool {
        matches!(self, Deferred::Pending { .. })
    }
    /// Access to the finished state.
    pub fn get(&self) -> Option<&S> {
        match self {
            Deferred::Ready(s) => Some(s),
            Deferred::Pending { .. } => None,
        }
    }
    /// Take the finished state.
    pub fn into_ready(self) -> Option<S> {
        match self {
            Deferred::Ready(s) => Some(s),
            Deferred::Pending { .. } => None,
        }
    }
    /// Resolve: build from `batch` if pending, else return as-is.
    pub fn resolve(self, build: impl FnOnce(usize) -> S) -> S {
        match self {
            Deferred::Ready(s) => s,
            Deferred::Pending { batch } => build(batch),
        }
    }
}

impl<S: Detach> Detach for Deferred<S> {
    fn detach(self) -> Self {
        match self {
            Deferred::Ready(s) => Deferred::Ready(s.detach()),
            pending => pending,
        }
    }
}

// ---------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------

/// `init_hidden`-mode wrapper for ANY [`SpectralLayer`] (cf. `neo_snn`'s
/// `Session`). Not `Sync`: one live layer instance, `RefCell` inside.
pub struct Session<L: SpectralLayer> {
    /// Wrapped layer.
    pub layer: L,
    state: RefCell<L::State>,
}

impl<L: SpectralLayer> Session<L> {
    /// Wrap with `layer.init_state(batch, device)`.
    pub fn new(layer: L, batch: usize, device: &Device) -> Self {
        let state = layer.init_state(batch, device);
        Self::from_parts(layer, state)
    }
    /// Wrap with a given state.
    pub fn from_parts(layer: L, state: L::State) -> Self {
        Self {
            layer,
            state: RefCell::new(state),
        }
    }
    /// One step; state updated internally.
    pub fn step(&self, x: L::Input) -> L::Output {
        let current = self.state.borrow().clone();
        let (y, next) = self.layer.step(x, current);
        *self.state.borrow_mut() = next;
        y
    }
    /// Run a sequence continuing from the internal state.
    pub fn forward_seq(&self, x_seq: Vec<L::Input>) -> Vec<L::Output> {
        let current = self.state.borrow().clone();
        let (ys, next) = self.layer.forward_seq_from(x_seq, current);
        *self.state.borrow_mut() = next;
        ys
    }
    /// Recreate the state (`init_hidden()` between episodes).
    pub fn reset(&self, batch: usize, device: &Device) {
        *self.state.borrow_mut() = self.layer.init_state(batch, device);
    }
    /// Detach state from the autodiff graph (truncated BPTT).
    pub fn detach_hidden(&self) {
        let detached = self.state.borrow().clone().detach();
        *self.state.borrow_mut() = detached;
    }
    /// Snapshot of the current state.
    pub fn state(&self) -> L::State {
        self.state.borrow().clone()
    }
    /// Replace the state (e.g. restore a checkpoint).
    pub fn set_state(&self, state: L::State) {
        *self.state.borrow_mut() = state;
    }
    /// Unpack into `(layer, state)`.
    pub fn into_parts(self) -> (L, L::State) {
        (self.layer, self.state.into_inner())
    }
}

// ---------------------------------------------------------------------
// Implementations: ResonatorNeuron, SpectralLinear, SpectralStack
// ---------------------------------------------------------------------

impl SpectralLayer for ResonatorNeuron {
    type Input = SpectralTensor;
    type Output = SpectralTensor;
    type State = Deferred<ResonatorState>;

    fn init_state(&self, batch: usize, _device: &Device) -> Self::State {
        Deferred::pending(batch)
    }

    fn step(&self, x: SpectralTensor, state: Self::State) -> (SpectralTensor, Self::State) {
        let [batch, units, bins] = x.dims();
        let device = x.device();
        let state = state.resolve(|b| {
            assert_eq!(
                b, batch,
                "ResonatorNeuron: input batch ({batch}) did not match the init_state batch ({b})"
            );
            ResonatorState::zeros(batch, units, bins, &device)
        });
        let (y, next) = self.step_inherent(&x, &state);
        (y, Deferred::Ready(next))
    }
}

impl ResonatorNeuron {
    fn step_inherent(
        &self,
        x: &SpectralTensor,
        state: &ResonatorState,
    ) -> (SpectralTensor, ResonatorState) {
        ResonatorNeuron::step(self, x, state)
    }
}

/// Composite layer: [`SpectralSynapse`] followed by [`ResonatorNeuron`]
/// — the spectral analogue of `Linear + LIF`.
#[derive(Module, Debug)]
pub struct SpectralLinear {
    /// Frequency-multiplexed mixing.
    pub synapse: SpectralSynapse,
    /// Per-bin resonator dynamics.
    pub neuron: ResonatorNeuron,
}

impl SpectralLinear {
    /// New from synapse config + resonator config.
    pub fn new(
        synapse_config: &SpectralSynapseConfig,
        resonator_config: &ResonatorConfig,
        device: &Device,
    ) -> Self {
        Self {
            synapse: SpectralSynapse::new(synapse_config, device),
            neuron: ResonatorNeuron::new(resonator_config, synapse_config.bins, device),
        }
    }
    /// New from parts.
    pub fn from_parts(synapse: SpectralSynapse, neuron: ResonatorNeuron) -> Self {
        assert_eq!(
            synapse.bins(),
            neuron.bins(),
            "SpectralLinear: synapse/neuron bins differ"
        );
        Self { synapse, neuron }
    }
    /// Physical connections of the synapse (`out * in`).
    pub fn physical_connections(&self) -> usize {
        self.synapse.physical_connections()
    }
    /// Complex parameters (`out * in * K`).
    pub fn complex_parameters(&self) -> usize {
        self.synapse.complex_parameters()
    }

    /// One step with an explicit (non-deferred) resonator state.
    pub fn try_step(
        &self,
        x: &SpectralTensor,
        state: &ResonatorState,
    ) -> Result<(SpectralTensor, ResonatorState)> {
        let mixed = self.synapse.try_forward(x)?;
        self.neuron.try_step(&mixed, state)
    }
    /// [`try_step`](Self::try_step) with panic on error.
    pub fn step_explicit(
        &self,
        x: &SpectralTensor,
        state: &ResonatorState,
    ) -> (SpectralTensor, ResonatorState) {
        crate::error::or_panic(self.try_step(x, state))
    }
}

impl SpectralLayer for SpectralLinear {
    type Input = SpectralTensor;
    type Output = SpectralTensor;
    type State = Deferred<ResonatorState>;

    fn init_state(&self, batch: usize, _device: &Device) -> Self::State {
        Deferred::pending(batch)
    }

    fn step(&self, x: SpectralTensor, state: Self::State) -> (SpectralTensor, Self::State) {
        let [batch, _, bins] = x.dims();
        let device = x.device();
        let out_units = self.synapse.out_units();
        let state = state.resolve(|b| {
            assert_eq!(
                b, batch,
                "SpectralLinear: input batch ({batch}) did not match the init_state batch ({b})"
            );
            ResonatorState::zeros(batch, out_units, bins, &device)
        });
        let (y, next) = self.step_explicit(&x, &state);
        (y, Deferred::Ready(next))
    }
}

/// A stack of [`SpectralLinear`] layers (each layer's output width is
/// the next layer's input width).
#[derive(Module, Debug)]
pub struct SpectralStack {
    /// Layers, input to output.
    pub layers: Vec<SpectralLinear>,
    /// Bins `K` shared by the stack.
    #[module(skip)]
    bins: usize,
}

impl SpectralStack {
    /// New stack (all layers must share the bin count).
    pub fn new(layers: Vec<SpectralLinear>) -> Self {
        assert!(!layers.is_empty(), "SpectralStack: empty stack");
        let bins = layers[0].synapse.bins();
        for (i, l) in layers.iter().enumerate() {
            assert_eq!(
                l.synapse.bins(),
                bins,
                "SpectralStack: layer {i} has different bins"
            );
            if i > 0 {
                assert_eq!(
                    l.synapse.in_units(),
                    layers[i - 1].synapse.out_units(),
                    "SpectralStack: layer {i} width mismatch"
                );
            }
        }
        Self { layers, bins }
    }
    /// Bins `K`.
    pub fn bins(&self) -> usize {
        self.bins
    }
    /// Number of layers.
    pub fn len(&self) -> usize {
        self.layers.len()
    }
    /// `true` if empty (never for a constructed stack; kept for API parity).
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// State of a [`SpectralStack`]: one deferred resonator state per layer
/// (newtype so `Detach` can be implemented under both trait variants —
/// own trait and re-exported `neo_snn::stateful::Detach`).
#[derive(Debug, Clone)]
pub struct StackState(pub Vec<Deferred<ResonatorState>>);

impl Detach for StackState {
    fn detach(self) -> Self {
        StackState(self.0.into_iter().map(Detach::detach).collect())
    }
}

impl SpectralLayer for SpectralStack {
    type Input = SpectralTensor;
    type Output = SpectralTensor;
    type State = StackState;

    fn init_state(&self, batch: usize, device: &Device) -> Self::State {
        // Widths are known from the synapses: materialize immediately.
        StackState(
            self.layers
                .iter()
                .map(|layer| {
                    Deferred::Ready(ResonatorState::zeros(
                        batch,
                        layer.synapse.out_units(),
                        layer.synapse.bins(),
                        device,
                    ))
                })
                .collect(),
        )
    }

    fn step(&self, x: SpectralTensor, state: Self::State) -> (SpectralTensor, Self::State) {
        let mut cur = x;
        let mut states = state.0;
        for layer in self.layers.iter() {
            let st = states.remove(0);
            let (y, next) = SpectralLayer::step(layer, cur, st);
            states.push(next);
            cur = y;
        }
        (cur, StackState(states))
    }
}
