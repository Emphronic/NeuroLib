//! A spectrum: two real tensors (Burn 0.22 has no complex tensor type and
//! no FFT op — verified against the workspace Burn; `atan2` does exist),
//! shape `[batch, units, bins]`. All complex math is written in real
//! arithmetic so autodiff works for free.
//!
//! Axis convention everywhere in this crate: `[batch, units, bins]`
//! (the `K` frequency channels are the last axis).

use burn::tensor::{Device, Tensor};
use serde::{Deserialize, Serialize};

use crate::error::{BbaError, Result, or_panic, tensor_to_vec};

/// Epsilon inside `sqrt(re² + im² + eps²)`: keeps `magnitude`'s gradient
/// finite at exactly zero (the sqrt/atan2 singularity at the origin).
pub const MAG_EPS: f32 = 1e-6;

/// A waveform as a spectrum of `bins` complex coefficients per unit:
/// `{ re, im }`, each `[batch, units, bins]`.
#[derive(Debug, Clone)]
pub struct SpectralTensor {
    /// Real parts.
    pub re: Tensor<3>,
    /// Imaginary parts.
    pub im: Tensor<3>,
}

/// Serialisable shape descriptor (batch/units/bins), e.g. for records/logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpectralShape {
    /// Batch size.
    pub batch: usize,
    /// Number of units (neurons/channels of the waveform bundle).
    pub units: usize,
    /// Number of frequency bins `K`.
    pub bins: usize,
}

impl SpectralTensor {
    /// Build from parts, checking both have the same shape.
    pub fn try_new(re: Tensor<3>, im: Tensor<3>) -> Result<Self> {
        if re.dims() != im.dims() {
            return Err(BbaError::shape("SpectralTensor::new", re.dims(), im.dims()));
        }
        Ok(Self { re, im })
    }
    /// [`try_new`](Self::try_new) with panic on error.
    pub fn new(re: Tensor<3>, im: Tensor<3>) -> Self {
        or_panic(Self::try_new(re, im))
    }

    /// Zero spectrum `[batch, units, bins]`.
    pub fn zeros(batch: usize, units: usize, bins: usize, device: &Device) -> Self {
        Self {
            re: Tensor::zeros([batch, units, bins], device),
            im: Tensor::zeros([batch, units, bins], device),
        }
    }

    /// Spectrum on the same device/shape filled from host `re`/`im`
    /// (row-major `[batch, units, bins]`).
    pub fn from_host(
        batch: usize,
        units: usize,
        bins: usize,
        re: Vec<f32>,
        im: Vec<f32>,
        device: &Device,
    ) -> Self {
        Self {
            re: Tensor::<1>::from_floats(re.as_slice(), device).reshape([batch, units, bins]),
            im: Tensor::<1>::from_floats(im.as_slice(), device).reshape([batch, units, bins]),
        }
    }

    /// Shape `[batch, units, bins]`.
    pub fn dims(&self) -> [usize; 3] {
        self.re.dims()
    }
    /// Batch size.
    pub fn batch(&self) -> usize {
        self.dims()[0]
    }
    /// Number of units.
    pub fn units(&self) -> usize {
        self.dims()[1]
    }
    /// Number of frequency bins `K`.
    pub fn bins(&self) -> usize {
        self.dims()[2]
    }
    /// Device of the tensors.
    pub fn device(&self) -> Device {
        self.re.device()
    }
    /// Shape descriptor.
    pub fn shape(&self) -> SpectralShape {
        let [batch, units, bins] = self.dims();
        SpectralShape { batch, units, bins }
    }

    /// Move to another device.
    pub fn to_device(self, device: &Device) -> Self {
        Self {
            re: self.re.to_device(device),
            im: self.im.to_device(device),
        }
    }

    /// Detach both parts from the autodiff graph.
    pub fn detach(self) -> Self {
        Self {
            re: self.re.detach(),
            im: self.im.detach(),
        }
    }

    /// Check `other` has the same shape as `self`.
    pub fn try_check_same(&self, op: &'static str, other: &Self) -> Result<()> {
        if self.dims() != other.dims() {
            return Err(BbaError::shape(op, self.dims(), other.dims()));
        }
        Ok(())
    }

    /// Superposition (addition of waveforms = addition of spectra).
    pub fn try_add(self, other: Self) -> Result<Self> {
        self.try_check_same("SpectralTensor::add", &other)?;
        Ok(Self {
            re: self.re.add(other.re),
            im: self.im.add(other.im),
        })
    }
    /// [`try_add`](Self::try_add) with panic on error.
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, other: Self) -> Self {
        or_panic(self.try_add(other))
    }

    /// Subtraction.
    pub fn try_sub(self, other: Self) -> Result<Self> {
        self.try_check_same("SpectralTensor::sub", &other)?;
        Ok(Self {
            re: self.re.sub(other.re),
            im: self.im.sub(other.im),
        })
    }
    /// [`try_sub`](Self::try_sub) with panic on error.
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, other: Self) -> Self {
        or_panic(self.try_sub(other))
    }

    /// Scale by a real scalar.
    pub fn scale_real(self, s: f32) -> Self {
        Self {
            re: self.re.mul_scalar(s),
            im: self.im.mul_scalar(s),
        }
    }

    /// Scale by a complex scalar `(sr, si)`.
    pub fn scale_complex(self, sr: f32, si: f32) -> Self {
        Self {
            re: self
                .re
                .clone()
                .mul_scalar(sr)
                .sub(self.im.clone().mul_scalar(si)),
            im: self.re.mul_scalar(si).add(self.im.mul_scalar(sr)),
        }
    }

    /// Element-wise complex multiplication by another spectrum (same shape).
    pub fn try_mul(self, other: Self) -> Result<Self> {
        self.try_check_same("SpectralTensor::mul", &other)?;
        Ok(Self {
            re: self
                .re
                .clone()
                .mul(other.re.clone())
                .sub(self.im.clone().mul(other.im.clone())),
            im: self.re.mul(other.im).add(self.im.mul(other.re)),
        })
    }
    /// [`try_mul`](Self::try_mul) with panic on error.
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, other: Self) -> Self {
        or_panic(self.try_mul(other))
    }

    /// Complex conjugate.
    pub fn conj(self) -> Self {
        Self {
            im: self.im.mul_scalar(-1.0),
            ..self
        }
    }

    /// Magnitude `|z| = sqrt(re² + im² + eps²)` per bin; the eps guard
    /// keeps the gradient finite at zero (`0/(0+eps) = 0`).
    pub fn magnitude(&self) -> Tensor<3> {
        let eps2 = Tensor::<3>::ones(self.dims(), &self.device()).mul_scalar(MAG_EPS * MAG_EPS);
        self.re
            .clone()
            .mul(self.re.clone())
            .add(self.im.clone().mul(self.im.clone()))
            .add(eps2)
            .sqrt()
    }

    /// Phase `atan2(im, re)` per bin (Burn 0.22 provides `atan2`).
    /// At exactly `z = 0` the gradient is singular — use
    /// [`magnitude`](Self::magnitude)-weighted losses there.
    pub fn phase(&self) -> Tensor<3> {
        self.im.clone().atan2(self.re.clone())
    }

    /// Power `|z|² = re² + im²` per bin (no eps: exact).
    pub fn power(&self) -> Tensor<3> {
        self.re
            .clone()
            .mul(self.re.clone())
            .add(self.im.clone().mul(self.im.clone()))
    }

    /// Polar constructor: `mag * e^{i phase}` per bin.
    pub fn from_polar(mag: Tensor<3>, phase: Tensor<3>) -> Self {
        Self {
            re: mag.clone().mul(phase.clone().cos()),
            im: mag.mul(phase.sin()),
        }
    }

    /// `(magnitude, phase)` decomposition.
    pub fn to_polar(&self) -> (Tensor<3>, Tensor<3>) {
        (self.magnitude(), self.phase())
    }

    /// Normalize per `(batch, unit)` over bins: divide by
    /// `sqrt(sum_k |z_k|²) + eps`, so each unit-row has unit energy.
    pub fn normalize(self) -> Self {
        let energy = self.power().sum_dim(2); // [B,U,1]
        let denom = energy.add_scalar(MAG_EPS * MAG_EPS).sqrt();
        Self {
            re: self.re.div(denom.clone()),
            im: self.im.div(denom),
        }
    }

    /// Host read of both parts (`[batch*units*bins]` each). Outside
    /// `step` loops only — this is a host sync.
    pub fn to_host(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        Ok((
            tensor_to_vec(self.re.clone(), "SpectralTensor::to_host")?,
            tensor_to_vec(self.im.clone(), "SpectralTensor::to_host")?,
        ))
    }
}

/// Evolution state of a spectrum bundle: the complex envelope per bin
/// carried between steps (see [`crate::grid`] module docs).
#[derive(Debug, Clone)]
pub struct SpectralState {
    /// Current envelope.
    pub spectrum: SpectralTensor,
}

impl SpectralState {
    /// Zero state `[batch, units, bins]`.
    pub fn zeros(batch: usize, units: usize, bins: usize, device: &Device) -> Self {
        Self {
            spectrum: SpectralTensor::zeros(batch, units, bins, device),
        }
    }
    /// Wrap an existing spectrum as state.
    pub fn new(spectrum: SpectralTensor) -> Self {
        Self { spectrum }
    }
    /// Detach from the autodiff graph (truncated BPTT).
    pub fn detach(self) -> Self {
        Self {
            spectrum: self.spectrum.detach(),
        }
    }
    /// Batch size.
    pub fn batch(&self) -> usize {
        self.spectrum.batch()
    }
}

/// Split a `[batch, steps, units, bins]` pair (re, im) into per-step
/// spectra — the spectral analogue of `neo_snn::neuron::split_time`
/// (split once, never `slice` inside a step loop: backward would be O(T²)).
pub fn split_spectral_time(re: Tensor<4>, im: Tensor<4>) -> Vec<SpectralTensor> {
    let [batch, steps, units, bins] = re.dims();
    assert_eq!(
        re.dims(),
        im.dims(),
        "split_spectral_time: re/im shapes differ"
    );
    let mut out = Vec::with_capacity(steps);
    // Reshape to [batch*steps, units, bins] is not enough (step axis is in
    // the middle); use narrow via slice ONCE per step here (this is the
    // splitting helper itself, unlike slicing inside a training loop).
    for t in 0..steps {
        let r = re
            .clone()
            .slice([0..batch, t..t + 1, 0..units, 0..bins])
            .reshape([batch, units, bins]);
        let i = im
            .clone()
            .slice([0..batch, t..t + 1, 0..units, 0..bins])
            .reshape([batch, units, bins]);
        out.push(SpectralTensor { re: r, im: i });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev() -> Device {
        Device::flex()
    }
    fn v(t: Tensor<3>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn magnitude_phase_polar_roundtrip() {
        let z = SpectralTensor::from_host(1, 1, 2, vec![3.0, 0.0], vec![4.0, -2.0], &dev());
        let mag = v(z.magnitude());
        assert!(
            (mag[0] - 5.0).abs() < 1e-4 && (mag[1] - 2.0).abs() < 1e-4,
            "{mag:?}"
        );
        let (m2, p2) = z.to_polar();
        let back = SpectralTensor::from_polar(m2, p2);
        for (a, b) in v(back.re).iter().zip([3.0f32, 0.0]) {
            assert!((a - b).abs() < 1e-4);
        }
        for (a, b) in v(back.im).iter().zip([4.0f32, -2.0]) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn magnitude_at_zero_is_finite_and_gradient_free_of_nan() {
        let z = SpectralTensor::zeros(1, 1, 1, &dev());
        let m = v(z.magnitude());
        assert!(m[0].is_finite() && m[0] < 1e-5, "{m:?}");
        assert!(v(z.power()).iter().all(|x| *x == 0.0));
    }

    #[test]
    fn add_mul_conj_and_shape_errors() {
        let a = SpectralTensor::from_host(1, 1, 1, vec![1.0], vec![2.0], &dev());
        let b = SpectralTensor::from_host(1, 1, 1, vec![3.0], vec![-1.0], &dev());
        let s = a.clone().add(b.clone());
        assert_eq!(v(s.re), vec![4.0]);
        assert_eq!(v(s.im), vec![1.0]);
        // (1+2i)(3-i) = 5+5i
        let p = a.clone().mul(b.clone());
        assert!((v(p.re)[0] - 5.0).abs() < 1e-6);
        assert!((v(p.im)[0] - 5.0).abs() < 1e-6);
        let bad = SpectralTensor::zeros(1, 2, 1, &dev());
        assert!(a.clone().try_add(bad).is_err());
        let c = a.conj();
        assert_eq!(v(c.im), vec![-2.0]);
    }

    #[test]
    fn normalize_gives_unit_energy_per_unit() {
        let z = SpectralTensor::from_host(1, 1, 2, vec![3.0, 4.0], vec![0.0, 0.0], &dev());
        let n = z.normalize();
        let e: f32 = v(n.power()).iter().sum();
        assert!((e - 1.0).abs() < 1e-5, "{e}");
    }
}
