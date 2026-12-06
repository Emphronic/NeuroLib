//! [`ResonatorNeuron`]: per-bin complex pole `a_k = r_k e^{i theta_k}`,
//! state `z[t] = a_k z[t-1] + b_k x[t]` (envelope domain, one step = one
//! signaling interval). Trainable `r` via sigmoid (like `beta` in
//! `neo_snn::Leaky`), trainable `theta` and input gain `b`.

use burn::module::{Module, Param};
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Tensor};

use crate::error::{BbaError, Result, or_panic};
use crate::spectrum::SpectralTensor;

/// Configuration of a [`ResonatorNeuron`].
#[derive(Debug, Clone, Copy)]
pub struct ResonatorConfig {
    /// Initial pole radius `r ∈ (0,1)` (all bins).
    pub radius_init: f32,
    /// Initial pole angle `theta` (radians per step, all bins).
    pub theta_init: f32,
    /// Initial input gain `b` (all bins).
    pub input_gain_init: f32,
}

impl Default for ResonatorConfig {
    fn default() -> Self {
        Self {
            radius_init: 0.9,
            theta_init: 0.0,
            input_gain_init: 1.0,
        }
    }
}

impl ResonatorConfig {
    /// New configuration with given radius.
    pub fn new(radius_init: f32) -> Self {
        Self {
            radius_init,
            ..Default::default()
        }
    }
    /// Set initial radius (clamped into `(0,1)` at init).
    pub fn with_radius_init(mut self, radius_init: f32) -> Self {
        self.radius_init = radius_init;
        self
    }
    /// Set initial pole angle (radians/step).
    pub fn with_theta_init(mut self, theta_init: f32) -> Self {
        self.theta_init = theta_init;
        self
    }
    /// Set initial input gain.
    pub fn with_input_gain_init(mut self, input_gain_init: f32) -> Self {
        self.input_gain_init = input_gain_init;
        self
    }
    /// Create the neuron for `bins` frequency channels.
    pub fn init(&self, bins: usize, device: &Device) -> ResonatorNeuron {
        ResonatorNeuron::new(self, bins, device)
    }
}

/// Edge-protected logit (same helper as `neo_snn::neuron`).
pub(crate) fn logit(p: f32) -> f32 {
    const EPS: f32 = 1e-4;
    let p = p.clamp(EPS, 1.0 - EPS);
    (p / (1.0 - p)).ln()
}

/// Resonator bank neuron: one independent complex pole per bin, applied
/// to every unit. Parameters are per-bin (`[bins]`), like Leaky's `beta`
/// is per-layer; the unit/batch shape is taken from the input/state.
#[derive(Module, Debug)]
pub struct ResonatorNeuron {
    /// Raw radius: `sigmoid(radius_raw) = r_k`, shape `[bins]`.
    pub radius_raw: Param<Tensor<1>>,
    /// Pole angle `theta_k` (radians/step), shape `[bins]`.
    pub theta: Param<Tensor<1>>,
    /// Input gain `b_k`, shape `[bins]`.
    pub input_gain: Param<Tensor<1>>,
    /// Bins `K`.
    #[module(skip)]
    bins: usize,
}

impl ResonatorNeuron {
    /// Create from configuration for `bins` channels.
    pub fn new(config: &ResonatorConfig, bins: usize, device: &Device) -> Self {
        let r_raw = logit(config.radius_init.clamp(0.001, 0.999));
        Self {
            radius_raw: Param::from_tensor(Tensor::from_floats(
                vec![r_raw; bins].as_slice(),
                device,
            )),
            theta: Param::from_tensor(Tensor::from_floats(
                vec![config.theta_init; bins].as_slice(),
                device,
            )),
            input_gain: Param::from_tensor(Tensor::from_floats(
                vec![config.input_gain_init; bins].as_slice(),
                device,
            )),
            bins,
        }
    }

    /// Build from explicit per-bin tensors (each `[bins]`):
    /// radius is given as the *raw* (pre-sigmoid) parameter.
    pub fn with_tensors(radius_raw: Tensor<1>, theta: Tensor<1>, input_gain: Tensor<1>) -> Self {
        let bins = radius_raw.dims()[0];
        assert_eq!(
            theta.dims(),
            [bins],
            "ResonatorNeuron::with_tensors: theta shape"
        );
        assert_eq!(
            input_gain.dims(),
            [bins],
            "ResonatorNeuron::with_tensors: input_gain shape"
        );
        Self {
            radius_raw: Param::from_tensor(radius_raw),
            theta: Param::from_tensor(theta),
            input_gain: Param::from_tensor(input_gain),
            bins,
        }
    }

    /// Number of bins `K`.
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Radii `r_k = sigmoid(radius_raw)`, shape `[1, 1, bins]` (broadcast-ready).
    pub fn radii(&self) -> Tensor<3> {
        sigmoid(self.radius_raw.val()).reshape([1, 1, self.bins])
    }

    /// Complex poles `a_k`, as `(a_re, a_im)`, each `[1, 1, bins]`.
    pub fn pole(&self) -> (Tensor<3>, Tensor<3>) {
        let r = self.radii();
        let th = self.theta.val().reshape([1, 1, self.bins]);
        (r.clone().mul(th.clone().cos()), r.mul(th.sin()))
    }

    /// One step `z' = a*z + b*x` with shape checks.
    pub fn try_step(
        &self,
        x: &SpectralTensor,
        state: &ResonatorState,
    ) -> Result<(SpectralTensor, ResonatorState)> {
        let [batch, units, bins] = x.dims();
        if bins != self.bins {
            return Err(BbaError::Bins {
                op: "ResonatorNeuron::step",
                expected: self.bins,
                actual: bins,
            });
        }
        if state.z.dims() != x.dims() {
            return Err(BbaError::shape(
                "ResonatorNeuron::step",
                [batch, units, bins],
                state.z.dims(),
            ));
        }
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
        Ok((next.clone(), ResonatorState { z: next }))
    }

    /// [`try_step`](Self::try_step) with panic on error.
    pub fn step(
        &self,
        x: &SpectralTensor,
        state: &ResonatorState,
    ) -> (SpectralTensor, ResonatorState) {
        or_panic(self.try_step(x, state))
    }
}

/// Envelope state of a [`ResonatorNeuron`]: `z[batch, units, bins]`.
#[derive(Debug, Clone)]
pub struct ResonatorState {
    /// Complex envelope per bin.
    pub z: SpectralTensor,
}

impl ResonatorState {
    /// Zero state.
    pub fn zeros(batch: usize, units: usize, bins: usize, device: &Device) -> Self {
        Self {
            z: SpectralTensor::zeros(batch, units, bins, device),
        }
    }
    /// Wrap an existing spectrum.
    pub fn new(z: SpectralTensor) -> Self {
        Self { z }
    }
    /// Detach from the autodiff graph.
    pub fn detach(self) -> Self {
        Self { z: self.z.detach() }
    }
    /// Shape `[batch, units, bins]`.
    pub fn dims(&self) -> [usize; 3] {
        self.z.dims()
    }
}
