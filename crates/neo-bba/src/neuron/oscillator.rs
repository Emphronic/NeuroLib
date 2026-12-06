//! [`OscillatorNeuron`]: Stuart–Landau amplitude relaxation + Kuramoto
//! phase dynamics. Phase differences between oscillators encode
//! relations; coupled oscillators phase-lock (see `phase_locking` example).

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor};

use crate::spectrum::SpectralTensor;

/// Configuration of an [`OscillatorNeuron`].
#[derive(Debug, Clone, Copy)]
pub struct OscillatorConfig {
    /// Natural frequency `omega` (radians per step).
    pub omega_init: f32,
    /// Coupling gain `K` to a drive phase.
    pub coupling: f32,
    /// Integration step `dt`.
    pub dt: f32,
    /// Stuart–Landau amplitude relaxation rate `mu` (0 = fixed amplitude).
    pub mu: f32,
}

impl Default for OscillatorConfig {
    fn default() -> Self {
        Self {
            omega_init: 0.1,
            coupling: 0.0,
            dt: 1.0,
            mu: 0.0,
        }
    }
}

impl OscillatorConfig {
    /// New with natural frequency.
    pub fn new(omega_init: f32) -> Self {
        Self {
            omega_init,
            ..Default::default()
        }
    }
    /// Set coupling gain.
    pub fn with_coupling(mut self, coupling: f32) -> Self {
        self.coupling = coupling;
        self
    }
    /// Set integration step.
    pub fn with_dt(mut self, dt: f32) -> Self {
        self.dt = dt;
        self
    }
    /// Set Stuart–Landau relaxation rate.
    pub fn with_mu(mut self, mu: f32) -> Self {
        self.mu = mu;
        self
    }
    /// Create the neuron for `units` oscillators.
    pub fn init(&self, units: usize, device: &Device) -> OscillatorNeuron {
        OscillatorNeuron::new(self, units, device)
    }
}

/// Phase/amplitude oscillator bank. `omega` is trainable per unit;
/// coupling operates against an external drive phase (mean-field
/// Kuramoto), or pairwise via [`kuramoto_pair_step`].
#[derive(Module, Debug)]
pub struct OscillatorNeuron {
    /// Natural frequencies, shape `[units]`.
    pub omega: Param<Tensor<1>>,
    /// Coupling gain (not trained).
    #[module(skip)]
    pub coupling: f32,
    /// Integration step.
    #[module(skip)]
    pub dt: f32,
    /// Stuart–Landau rate.
    #[module(skip)]
    pub mu: f32,
    /// Units.
    #[module(skip)]
    units: usize,
}

impl OscillatorNeuron {
    /// Create from configuration.
    pub fn new(config: &OscillatorConfig, units: usize, device: &Device) -> Self {
        Self {
            omega: Param::from_tensor(Tensor::from_floats(
                vec![config.omega_init; units].as_slice(),
                device,
            )),
            coupling: config.coupling,
            dt: config.dt,
            mu: config.mu,
            units,
        }
    }

    /// Number of oscillators.
    pub fn units(&self) -> usize {
        self.units
    }

    /// One Kuramoto/Stuart–Landau step:
    /// `θ += dt*(ω + K*sin(φ_drive − θ))` (drive term absent without a
    /// drive), `r += dt*mu*r*(1 − r²)`.
    pub fn step(
        &self,
        state: &OscillatorState,
        drive_phase: Option<&Tensor<2>>,
    ) -> OscillatorState {
        let omega = self.omega.val().reshape([1, self.units]);
        let mut dphi = omega.expand(state.phase.dims());
        if let Some(drive) = drive_phase {
            let term = drive
                .clone()
                .sub(state.phase.clone())
                .sin()
                .mul_scalar(self.coupling);
            dphi = dphi.add(term);
        }
        let phase = state.phase.clone().add(dphi.mul_scalar(self.dt));
        let amplitude = if self.mu != 0.0 {
            let r = &state.amplitude;
            r.clone().add(
                r.clone()
                    .mul(
                        Tensor::ones(state.amplitude.dims(), &state.amplitude.device())
                            .sub(r.clone().mul(r.clone())),
                    )
                    .mul_scalar(self.dt * self.mu),
            )
        } else {
            state.amplitude.clone()
        };
        OscillatorState { phase, amplitude }
    }

    /// This bank as a spectrum: bin 0 carries `r*e^{iθ}` per unit.
    pub fn spectrum(&self, state: &OscillatorState, bins: usize) -> SpectralTensor {
        oscillator_spectrum(state, bins)
    }
}

/// Oscillator state: phase and amplitude, each `[batch, units]`.
#[derive(Debug, Clone)]
pub struct OscillatorState {
    /// Phase `θ` (radians).
    pub phase: Tensor<2>,
    /// Amplitude `r`.
    pub amplitude: Tensor<2>,
}

impl OscillatorState {
    /// State on the limit cycle: `θ = 0`, `r = 1`.
    pub fn zeros(batch: usize, units: usize, device: &Device) -> Self {
        Self {
            phase: Tensor::zeros([batch, units], device),
            amplitude: Tensor::ones([batch, units], device),
        }
    }
    /// Explicit state.
    pub fn new(phase: Tensor<2>, amplitude: Tensor<2>) -> Self {
        Self { phase, amplitude }
    }
    /// Detach from the autodiff graph.
    pub fn detach(self) -> Self {
        Self {
            phase: self.phase.detach(),
            amplitude: self.amplitude.detach(),
        }
    }
}

/// Spectrum of an oscillator bank: bin 0 = `r*e^{iθ}`, other bins zero.
pub fn oscillator_spectrum(state: &OscillatorState, bins: usize) -> SpectralTensor {
    let [batch, units] = state.phase.dims();
    let device = state.phase.device();
    let mut re = vec![0.0f32; batch * units * bins];
    let mut im = vec![0.0f32; batch * units * bins];
    let cos = state.phase.clone().cos().mul(state.amplitude.clone());
    let sin = state.phase.clone().sin().mul(state.amplitude.clone());
    let cos_v = cos.into_data().try_to_vec::<f32>().unwrap_or_default();
    let sin_v = sin.into_data().try_to_vec::<f32>().unwrap_or_default();
    for i in 0..batch * units {
        re[i * bins] = cos_v.get(i).copied().unwrap_or(0.0);
        im[i * bins] = sin_v.get(i).copied().unwrap_or(0.0);
    }
    SpectralTensor::from_host(batch, units, bins, re, im, &device)
}

/// One mutually-coupled Kuramoto pair step (free function for phase
/// locking experiments):
/// `θ1 += dt*(ω1 + K sin(θ2−θ1))`, `θ2 += dt*(ω2 + K sin(θ1−θ2))`.
pub fn kuramoto_pair_step(
    theta1: Tensor<2>,
    theta2: Tensor<2>,
    omega1: f32,
    omega2: f32,
    coupling: f32,
    dt: f32,
) -> (Tensor<2>, Tensor<2>) {
    let n1 = theta1.clone().add(
        theta2
            .clone()
            .sub(theta1.clone())
            .sin()
            .mul_scalar(coupling)
            .add_scalar(omega1)
            .mul_scalar(dt),
    );
    let n2 = theta2.clone().add(
        theta1
            .clone()
            .sub(theta2.clone())
            .sin()
            .mul_scalar(coupling)
            .add_scalar(omega2)
            .mul_scalar(dt),
    );
    (n1, n2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn dev() -> Device {
        Device::flex()
    }
    fn v(t: Tensor<2>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn free_oscillator_advances_and_spectrum_has_unit_bin0() {
        let device = dev();
        let osc = OscillatorConfig::new(0.5).init(2, &device);
        let st = OscillatorState::zeros(1, 2, &device);
        let st2 = osc.step(&st, None);
        let ph = v(st2.phase.clone());
        assert!(ph.iter().all(|p| (*p - 0.5).abs() < 1e-6), "{ph:?}");
        let spec = osc.spectrum(&st2, 3);
        let mags: Vec<f32> = spec.magnitude().into_data().try_to_vec::<f32>().unwrap();
        assert!((mags[0] - 1.0).abs() < 1e-5 && mags[1] < 1e-5, "{mags:?}");
    }

    #[test]
    fn coupled_pair_phase_locks() {
        let device = dev();
        // omega mismatch 0.1, coupling 0.5 > mismatch/2: must lock.
        let mut t1 = Tensor::<1>::from_floats([0.0f32], &device).reshape([1, 1]);
        let mut t2 = Tensor::<1>::from_floats([1.0f32], &device).reshape([1, 1]);
        for _ in 0..300 {
            let (a, b) = kuramoto_pair_step(t1, t2, 1.0, 1.1, 0.5, 0.05);
            t1 = a;
            t2 = b;
        }
        let d0 = (v(t1.clone())[0] - v(t2.clone())[0]) as f64;
        let (t1n, t2n) = kuramoto_pair_step(t1.clone(), t2.clone(), 1.0, 1.1, 0.5, 0.05);
        let d1 = (v(t1n)[0] - v(t2n)[0]) as f64;
        // locked: phase difference stops drifting (omega1-omega2 would add -0.005/step)
        assert!((d1 - d0).abs() < 0.004, "diff drifted: {d0} -> {d1}");
    }
}
