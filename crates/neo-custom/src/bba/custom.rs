//! Creating your own **broadband-analog (spectral)** neuron.
//!
//! `neo-bba` ships builtin neurons (`ResonatorNeuron`, mixers,
//! oscillators, stateless nonlinearities) and the [`SpectralLayer`]
//! contract. To add *your own* dynamics there was previously no
//! extension point: you had to fork a builtin. This module is that
//! extension point, the BBA analogue of `neo-snn`'s
//! `DynamicNeuronModel` / `SimpleNeuron`:
//!
//! * implement [`CustomSpectralNeuron`] — arbitrary state, arbitrary
//!   per-bin complex dynamics, written with ordinary Burn tensor ops
//!   on the paired real tensors of a [`SpectralTensor`];
//! * wrap it in [`CustomSpectralLayer`], which adapts it to the
//!   `SpectralLayer` contract (`init_state`/`step`/`forward_seq`,
//!   `Session`, deferred width materialization) exactly like the
//!   builtin `ResonatorNeuron`;
//! * [`CustomSpectralNeuron::definition`] yields a
//!   [`SpectralNeuronDefinition`] — the BBA counterpart of
//!   `neo_snn`'s unified `NeuronDefinition` (id, schema version, bin
//!   count, parameter names), for telemetry/registries/GUI.
//!
//! There is no spike and no surrogate here: the complex envelope is
//! the whole state (see `neo_bba::layer` docs), so `step` returns the
//! next spectrum directly and autodiff flows through your tensor ops.

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor, activation::sigmoid};

use neo_bba::error::{BbaError, Result};
use neo_bba::layer::{Deferred, Detach, SpectralLayer};
use neo_bba::spectrum::SpectralTensor;

// ---------------------------------------------------------------------
// Definition
// ---------------------------------------------------------------------

/// How a spectral neuron was constructed (mirrors the SNN levels in
/// `neo_snn::structural::neuron_def::ModelLevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpectralModelLevel {
    /// User model implemented through [`CustomSpectralNeuron`].
    #[default]
    Custom,
}

/// Unified description of a user spectral neuron: the BBA analogue
/// of `NeuronDefinition`. Honest by construction — it only reports
/// what the model itself declares.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralNeuronDefinition {
    /// Stable model identifier (the model's `model_id`).
    pub id: String,
    /// Schema version of the model's state/config format.
    pub schema_version: u32,
    /// Number of frequency bins `K`, if the model fixes it.
    pub bins: Option<usize>,
    /// Named parameters (per-bin tensors, scalars, ...), as declared
    /// by [`CustomSpectralNeuron::parameter_names`].
    pub parameters: Vec<String>,
    /// Construction level.
    pub level: SpectralModelLevel,
}

// ---------------------------------------------------------------------
// Trait
// ---------------------------------------------------------------------

/// A user-defined spectral neuron: arbitrary dynamics on the complex
/// envelope, one step per signaling interval.
///
/// # Contract
///
/// `step` receives the input spectrum `[batch, units, bins]` and the
/// carried state, updates the state in place and returns the output
/// spectrum (same shape). The wrapper ([`CustomSpectralLayer`])
/// handles shape/bin checks against [`bins`](Self::bins), deferred
/// state creation and the `SpectralLayer` plumbing — your model only
/// integrates its own variables.
pub trait CustomSpectralNeuron {
    /// State carried between steps: any struct with its own
    /// [`Detach`] implementation (e.g. wrapping a `SpectralTensor`).
    type State: Clone + Detach;

    /// Stable model identifier (`"user/my_resonator"`, ...). Must be
    /// unique within a registry/telemetry namespace.
    fn model_id(&self) -> &'static str;

    /// Schema version of the model state/config format.
    fn schema_version(&self) -> u32 {
        1
    }

    /// Number of frequency bins `K` this model was built for, if it
    /// fixes one (its parameters are per-bin). `None` = works for any
    /// bin count (width materializes from the first input).
    fn bins(&self) -> Option<usize> {
        None
    }

    /// Initial state for a `[batch, units, bins]` spectrum.
    fn init_state(
        &self,
        batch: usize,
        units: usize,
        bins: usize,
        device: &Device,
    ) -> Self::State;

    /// Validate configuration for `bins` channels (called by the
    /// wrapper before the first step on that bin count).
    fn validate(&self, bins: usize) -> Result<()> {
        if let Some(expected) = self.bins()
            && expected != bins
        {
            return Err(BbaError::Bins {
                op: "CustomSpectralNeuron::validate",
                expected,
                actual: bins,
            });
        }
        Ok(())
    }

    /// One dynamics step: `x[t]`, state → output spectrum, state'.
    /// The output shape must equal the input shape; the wrapper
    /// checks the bin count, the model checks anything else.
    fn step(&self, x: &SpectralTensor, state: &mut Self::State) -> Result<SpectralTensor>;

    /// Names of the model's parameters, for
    /// [`SpectralNeuronDefinition`]/telemetry. Empty by default.
    fn parameter_names(&self) -> Vec<&'static str> {
        Vec::new()
    }

    /// Unified description of this model (nothing invented:
    /// capabilities are exactly what the model declares).
    fn definition(&self) -> SpectralNeuronDefinition {
        SpectralNeuronDefinition {
            id: self.model_id().to_string(),
            schema_version: self.schema_version(),
            bins: self.bins(),
            parameters: self.parameter_names().iter().map(|s| s.to_string()).collect(),
            level: SpectralModelLevel::Custom,
        }
    }
}

// ---------------------------------------------------------------------
// Wrapper: CustomSpectralLayer<M>
// ---------------------------------------------------------------------

/// Adapter from any [`CustomSpectralNeuron`] to the
/// [`SpectralLayer`] contract — the analogue of how
/// `ResonatorNeuron` plugs into `neo_bba::layer`. Width-unknown
/// models materialize their state at the first step
/// ([`Deferred::Pending`]), exactly like the builtin neurons.
pub struct CustomSpectralLayer<M> {
    /// The user model.
    pub model: M,
}

impl<M> CustomSpectralLayer<M> {
    /// Wrap a user model.
    pub fn new(model: M) -> Self {
        Self { model }
    }

    /// The wrapped model.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Unpack the model.
    pub fn into_model(self) -> M {
        self.model
    }
}

impl<M: CustomSpectralNeuron> CustomSpectralLayer<M> {
    /// Fallible one step with an explicit (possibly pending) state.
    pub fn try_step(
        &self,
        x: &SpectralTensor,
        state: Deferred<M::State>,
    ) -> Result<(SpectralTensor, Deferred<M::State>)> {
        let [batch, units, bins] = x.dims();
        self.model.validate(bins)?;
        let mut state = match state {
            Deferred::Pending { batch: b } => {
                if b != batch {
                    return Err(BbaError::shape(
                        "CustomSpectralLayer::step",
                        format!("[batch={b}, units, bins]"),
                        format!("[batch={batch}, units={units}, bins={bins}]"),
                    ));
                }
                self.model.init_state(batch, units, bins, &x.device())
            }
            Deferred::Ready(s) => s,
        };
        let y = self.model.step(x, &mut state)?;
        Ok((y, Deferred::Ready(state)))
    }

    /// [`try_step`](Self::try_step) with panic on error.
    pub fn step_explicit(
        &self,
        x: &SpectralTensor,
        state: Deferred<M::State>,
    ) -> (SpectralTensor, Deferred<M::State>) {
        match self.try_step(x, state) {
            Ok(v) => v,
            Err(e) => panic!("{e}"),
        }
    }
}

impl<M: CustomSpectralNeuron> SpectralLayer for CustomSpectralLayer<M> {
    type Input = SpectralTensor;
    type Output = SpectralTensor;
    type State = Deferred<M::State>;

    fn init_state(&self, batch: usize, _device: &Device) -> Self::State {
        Deferred::pending(batch)
    }

    fn step(&self, x: SpectralTensor, state: Self::State) -> (SpectralTensor, Self::State) {
        self.step_explicit(&x, state)
    }
}

// ---------------------------------------------------------------------
// A ready-made custom model: SaturatingResonator
// ---------------------------------------------------------------------

/// Configuration of a [`SaturatingResonator`].
#[derive(Debug, Clone, Copy)]
pub struct SaturatingResonatorConfig {
    /// Initial pole radius `r ∈ (0,1)` (all bins).
    pub radius_init: f32,
    /// Initial pole angle `theta` (radians/step, all bins).
    pub theta_init: f32,
    /// Initial input gain `b` (all bins).
    pub input_gain_init: f32,
    /// Soft saturation ceiling for `|z|` (phase preserved):
    /// `|z| -> cap * tanh(|z| / cap)`.
    pub cap: f32,
}

impl Default for SaturatingResonatorConfig {
    fn default() -> Self {
        Self {
            radius_init: 0.9,
            theta_init: 0.0,
            input_gain_init: 1.0,
            cap: 2.0,
        }
    }
}

/// Edge-protected logit (same helper as `neo_bba`'s resonator).
fn logit(p: f32) -> f32 {
    const EPS: f32 = 1e-4;
    let p = p.clamp(EPS, 1.0 - EPS);
    (p / (1.0 - p)).ln()
}

/// A ready-made *user-style* spectral neuron, defined through
/// [`CustomSpectralNeuron`] rather than living in `neo-bba`:
///
/// ```text
/// z[t] = a_k z[t-1] + b_k x[t],   a_k = r_k e^{iθ_k}   (per bin)
/// y[t] = z[t] * cap·tanh(|z[t]|/cap) / |z[t]|          (phase preserved)
/// ```
///
/// The builtin analogue would be `Linear + ResonatorNeuron +
/// AmplitudeSaturation`; here the pole, the state transition and the
/// saturation are one user model — the shape of dynamics a user
/// writes when the builtin composition is not enough.
#[derive(Module, Debug)]
pub struct SaturatingResonator {
    /// Raw radius: `sigmoid(radius_raw) = r_k`, shape `[bins]`.
    pub radius_raw: Param<Tensor<1>>,
    /// Pole angle `theta_k` (radians/step), shape `[bins]`.
    pub theta: Param<Tensor<1>>,
    /// Input gain `b_k`, shape `[bins]`.
    pub input_gain: Param<Tensor<1>>,
    /// Soft saturation ceiling.
    #[module(skip)]
    pub cap: f32,
    /// Bins `K`.
    #[module(skip)]
    bins: usize,
}

/// Envelope state of a [`SaturatingResonator`].
#[derive(Debug, Clone)]
pub struct SaturatingResonatorState {
    /// Complex envelope per bin, `[batch, units, bins]`.
    pub z: SpectralTensor,
}

impl Detach for SaturatingResonatorState {
    fn detach(self) -> Self {
        Self { z: self.z.detach() }
    }
}

impl SaturatingResonator {
    /// Create from configuration for `bins` channels.
    pub fn new(config: &SaturatingResonatorConfig, bins: usize, device: &Device) -> Self {
        let r_raw = logit(config.radius_init.clamp(0.001, 0.999));
        Self {
            radius_raw: Param::from_tensor(Tensor::from_floats(vec![r_raw; bins].as_slice(), device)),
            theta: Param::from_tensor(Tensor::from_floats(vec![config.theta_init; bins].as_slice(), device)),
            input_gain: Param::from_tensor(Tensor::from_floats(
                vec![config.input_gain_init; bins].as_slice(),
                device,
            )),
            cap: config.cap,
            bins,
        }
    }

    /// Complex poles `a_k`, as `(a_re, a_im)`, each `[1, 1, bins]`.
    fn pole(&self) -> (Tensor<3>, Tensor<3>) {
        let r = sigmoid(self.radius_raw.val()).reshape([1, 1, self.bins]);
        let th = self.theta.val().reshape([1, 1, self.bins]);
        (r.clone().mul(th.clone().cos()), r.mul(th.sin()))
    }
}

impl CustomSpectralNeuron for SaturatingResonator {
    type State = SaturatingResonatorState;

    fn model_id(&self) -> &'static str {
        "user/saturating_resonator"
    }

    fn bins(&self) -> Option<usize> {
        Some(self.bins)
    }

    fn init_state(
        &self,
        batch: usize,
        units: usize,
        bins: usize,
        device: &Device,
    ) -> Self::State {
        SaturatingResonatorState {
            z: SpectralTensor::zeros(batch, units, bins, device),
        }
    }

    fn step(&self, x: &SpectralTensor, state: &mut Self::State) -> Result<SpectralTensor> {
        let [batch, units, bins] = x.dims();
        if bins != self.bins {
            return Err(BbaError::Bins {
                op: "SaturatingResonator::step",
                expected: self.bins,
                actual: bins,
            });
        }
        if state.z.dims() != x.dims() {
            return Err(BbaError::shape(
                "SaturatingResonator::step",
                [batch, units, bins],
                state.z.dims(),
            ));
        }
        // z' = a*z + b*x (per-bin complex pole, real arithmetic)
        let (a_re, a_im) = self.pole();
        let b = self.input_gain.val().reshape([1, 1, self.bins]);
        let z = &state.z;
        let next = SpectralTensor {
            re: a_re
                .clone()
                .mul(z.re.clone())
                .sub(a_im.clone().mul(z.im.clone()))
                .add(x.re.clone().mul(b.clone())),
            im: a_re
                .mul(z.im.clone())
                .add(a_im.mul(z.re.clone()))
                .add(x.im.clone().mul(b)),
        };
        // Phase-preserving soft saturation: |z| -> cap*tanh(|z|/cap)
        let mag = next.magnitude();
        let shaped = mag.clone().mul_scalar(1.0 / self.cap).tanh().mul_scalar(self.cap);
        let scale = shaped.div(mag);
        let y = SpectralTensor {
            re: next.re.clone().mul(scale.clone()),
            im: next.im.clone().mul(scale),
        };
        state.z = y.clone();
        Ok(y)
    }

    fn parameter_names(&self) -> Vec<&'static str> {
        vec!["radius_raw", "theta", "input_gain", "cap"]
    }
}
