//! Stateless (or single-parameter) spectral nonlinearities.
//!
//! All of them act per bin on the complex envelope; the phase-preserving
//! ones only reshape `|z|`:
//!
//! | Type | Map | Phase |
//! |---|---|---|
//! | [`AmplitudeSaturation`] | `|z| -> tanh|z|` or `|z|/(1+|z|)` | kept |
//! | [`SquareLawDetector`] | `z -> |z|^2` (real envelope/power) | dropped (detector) |
//! | [`KerrLikeCubic`] | `z -> z(1 + κ|z|^2)` | kept, amplitude-dependent phase via κ<0 too |
//! | [`CombGenerator`] | `z_k -> z_k + ½ z_{k-1}` | spawns adjacent harmonics |

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor};

use crate::spectrum::SpectralTensor;

/// Saturation curve for [`AmplitudeSaturation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaturationKind {
    /// `m -> tanh(m)`.
    #[default]
    Tanh,
    /// `m -> m / (1 + m)` (softsign).
    Softsign,
}

/// Monotone amplitude saturation with phase preserved:
/// `z -> z * g(|z|)/|z|`.
#[derive(Module, Debug, Default)]
pub struct AmplitudeSaturation {
    /// Saturation curve.
    #[module(skip)]
    pub kind: SaturationKind,
}

impl AmplitudeSaturation {
    /// New with the given curve.
    pub fn new(kind: SaturationKind) -> Self {
        Self { kind }
    }
    /// Apply (phase preserved; `|z|` mapped by the saturation curve).
    pub fn forward(&self, z: &SpectralTensor) -> SpectralTensor {
        let mag = z.magnitude();
        let shaped = match self.kind {
            SaturationKind::Tanh => mag.clone().tanh(),
            SaturationKind::Softsign => {
                let ones = Tensor::<3>::ones(z.dims(), &z.device());
                mag.clone().div(mag.clone().add(ones))
            }
        };
        let scale = shaped.div(mag);
        SpectralTensor {
            re: z.re.clone().mul(scale.clone()),
            im: z.im.clone().mul(scale),
        }
    }
}

/// Phase-preserving nonlinearity (same maps as [`AmplitudeSaturation`],
/// named for call sites that think in terms of kept phase).
#[derive(Module, Debug, Default)]
pub struct PhasePreservingNonlinearity {
    /// Wrapped saturation.
    pub saturation: AmplitudeSaturation,
}

impl PhasePreservingNonlinearity {
    /// New with the given curve.
    pub fn new(kind: SaturationKind) -> Self {
        Self {
            saturation: AmplitudeSaturation::new(kind),
        }
    }
    /// Apply.
    pub fn forward(&self, z: &SpectralTensor) -> SpectralTensor {
        self.saturation.forward(z)
    }
}

/// Square-law detector: output is the real per-bin power `|z|^2`
/// (imaginary part zero) — an envelope/power readout, not a waveform.
#[derive(Module, Debug, Default)]
pub struct SquareLawDetector;

impl SquareLawDetector {
    /// New.
    pub fn new() -> Self {
        Self
    }
    /// Apply.
    pub fn forward(&self, z: &SpectralTensor) -> SpectralTensor {
        let power = z.power();
        SpectralTensor {
            re: power.clone(),
            im: Tensor::zeros(z.dims(), &z.device()),
        }
    }
}

/// Kerr-like cubic intermodulation: `z -> z * (1 + κ|z|^2)` with a
/// trainable scalar `κ` (amplitude-dependent gain — the comb-like
/// nonlinear response of driven microwave cavities, first order).
#[derive(Module, Debug)]
pub struct KerrLikeCubic {
    /// Trainable coefficient `κ`, shape `[1]`.
    pub coeff: Param<Tensor<1>>,
}

impl KerrLikeCubic {
    /// New with initial `κ`.
    pub fn new(coeff_init: f32, device: &Device) -> Self {
        Self {
            coeff: Param::from_tensor(Tensor::from_floats([coeff_init], device)),
        }
    }
    /// Apply.
    pub fn forward(&self, z: &SpectralTensor) -> SpectralTensor {
        let kappa = self.coeff.val().reshape([1, 1, 1]);
        let factor = Tensor::<3>::ones(z.dims(), &z.device()).add(kappa.mul(z.power()));
        SpectralTensor {
            re: z.re.clone().mul(factor.clone()),
            im: z.im.clone().mul(factor),
        }
    }
}

/// Comb generator: adds a half-strength copy of each bin into the next
/// higher bin (`y_k = z_k + ½ z_{k-1}`, `y_0 = z_0`), the poor man's
/// harmonic comb of a driven nonlinear resonator. The top bin's spill
/// is dropped (band-limit policy, cf. [`super::MixerNeuron`]).
#[derive(Module, Debug, Default)]
pub struct CombGenerator;

impl CombGenerator {
    /// New.
    pub fn new() -> Self {
        Self
    }
    /// Apply. With a single bin this is the identity.
    pub fn forward(&self, z: &SpectralTensor) -> SpectralTensor {
        let [batch, units, bins] = z.dims();
        if bins <= 1 {
            return z.clone();
        }
        let device = z.device();
        let shift = |t: Tensor<3>| {
            let head = Tensor::<3>::zeros([batch, units, 1], &device);
            let tail = t.slice([0..batch, 0..units, 0..bins - 1]);
            Tensor::cat(vec![head, tail], 2)
        };
        SpectralTensor {
            re: z.re.clone().add(shift(z.re.clone()).mul_scalar(0.5)),
            im: z.im.clone().add(shift(z.im.clone()).mul_scalar(0.5)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn dev() -> Device {
        Device::flex()
    }
    fn v(t: Tensor<3>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn saturation_is_phase_preserving_and_monotone_in_magnitude() {
        // z = 3+4i (|z|=5, phase atan2(4,3)); tanh(5)~0.9999
        let z = SpectralTensor::from_host(1, 1, 1, vec![3.0], vec![4.0], &dev());
        let y = AmplitudeSaturation::default().forward(&z);
        let phase_in = z.phase();
        let phase_out = y.phase();
        assert!((v(phase_in)[0] - v(phase_out)[0]).abs() < 1e-5);
        let m = v(y.magnitude())[0];
        assert!(m < 1.0 && m > 0.99, "{m}");
        // monotone: larger input magnitude -> larger output magnitude
        let small = SpectralTensor::from_host(1, 1, 1, vec![0.1], vec![0.0], &dev());
        let big = SpectralTensor::from_host(1, 1, 1, vec![2.0], vec![0.0], &dev());
        let sat = AmplitudeSaturation::default();
        assert!(v(sat.forward(&big).magnitude())[0] > v(sat.forward(&small).magnitude())[0]);
    }

    #[test]
    fn square_law_is_power_with_zero_imag() {
        let z = SpectralTensor::from_host(1, 1, 1, vec![3.0], vec![4.0], &dev());
        let y = SquareLawDetector::new().forward(&z);
        assert_eq!(v(y.re), vec![25.0]);
        assert_eq!(v(y.im), vec![0.0]);
    }

    #[test]
    fn kerr_scales_by_one_plus_k_power() {
        let z = SpectralTensor::from_host(1, 1, 1, vec![1.0], vec![0.0], &dev());
        let y = KerrLikeCubic::new(0.5, &dev()).forward(&z);
        assert!((v(y.re)[0] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn comb_shifts_half_into_next_bin() {
        let z = SpectralTensor::from_host(1, 1, 3, vec![2.0, 0.0, 0.0], vec![0.0; 3], &dev());
        let y = CombGenerator::new().forward(&z);
        assert_eq!(v(y.re), vec![2.0, 1.0, 0.0]);
    }
}
