//! Losses on spectra: MSE on coefficients, cross-entropy on magnitude
//! or power (bins as classes), and a circular phase loss.

use burn::tensor::{Tensor, activation::log_softmax};

use crate::error::{BbaError, Result, or_panic};
use crate::spectrum::SpectralTensor;

/// Mean squared error over all coefficients: mean of
/// `(re diff)^2 + (im diff)^2`, returned as a `[1]` tensor.
pub fn try_spectral_mse(pred: &SpectralTensor, target: &SpectralTensor) -> Result<Tensor<1>> {
    pred.try_check_same("spectral_mse", target)?;
    let dre = pred.re.clone().sub(target.re.clone());
    let dim = pred.im.clone().sub(target.im.clone());
    let loss = dre.clone().mul(dre).add(dim.clone().mul(dim)).mean();
    Ok(loss.reshape([1]))
}

/// [`try_spectral_mse`] with panic on error.
pub fn spectral_mse(pred: &SpectralTensor, target: &SpectralTensor) -> Tensor<1> {
    or_panic(try_spectral_mse(pred, target))
}

fn check_targets(op: &'static str, pred: &SpectralTensor, target: &Tensor<2>) -> Result<Tensor<2>> {
    let [batch, _, bins] = pred.dims();
    if target.dims() != [batch, bins] {
        return Err(BbaError::shape(op, [batch, bins], target.dims()));
    }
    // scores[batch, bins]: mean over units of the chosen statistic.
    Ok(match op {
        "power_ce" => pred.power().mean_dim(1).reshape([batch, bins]),
        _ => pred.magnitude().mean_dim(1).reshape([batch, bins]),
    })
}

/// Cross-entropy treating per-bin magnitudes (mean over units) as
/// logits over bins; `target` is one-hot `[batch, bins]`.
pub fn try_magnitude_ce(pred: &SpectralTensor, target: &Tensor<2>) -> Result<Tensor<1>> {
    let scores = check_targets("magnitude_ce", pred, target)?;
    ce_from_scores(scores, target)
}

/// [`try_magnitude_ce`] with panic on error.
pub fn magnitude_ce(pred: &SpectralTensor, target: &Tensor<2>) -> Tensor<1> {
    or_panic(try_magnitude_ce(pred, target))
}

/// Cross-entropy treating per-bin powers as logits (see [`magnitude_ce`]).
pub fn try_power_ce(pred: &SpectralTensor, target: &Tensor<2>) -> Result<Tensor<1>> {
    let scores = check_targets("power_ce", pred, target)?;
    ce_from_scores(scores, target)
}

/// [`try_power_ce`] with panic on error.
pub fn power_ce(pred: &SpectralTensor, target: &Tensor<2>) -> Tensor<1> {
    or_panic(try_power_ce(pred, target))
}

fn ce_from_scores(scores: Tensor<2>, target: &Tensor<2>) -> Result<Tensor<1>> {
    let [batch, _] = scores.dims();
    let logp = log_softmax(scores, 1);
    let loss = target
        .clone()
        .mul(logp)
        .sum()
        .div_scalar(batch as f32)
        .mul_scalar(-1.0);
    Ok(loss.reshape([1]))
}

/// Circular phase loss: `mean(1 - cos(φ_pred - φ_target))` over all
/// coefficients, computed without ever materializing angles:
/// `cos Δφ = Re(pred * conj(target)) / (|pred| |target|)`.
pub fn try_phase_loss(pred: &SpectralTensor, target: &SpectralTensor) -> Result<Tensor<1>> {
    pred.try_check_same("phase_loss", target)?;
    let dot = pred
        .re
        .clone()
        .mul(target.re.clone())
        .add(pred.im.clone().mul(target.im.clone()));
    let denom = pred
        .magnitude()
        .mul(target.magnitude())
        .add_scalar(crate::spectrum::MAG_EPS);
    let cos = dot.div(denom).clamp(-1.0, 1.0);
    let ones = Tensor::<3>::ones(pred.dims(), &pred.device());
    Ok(ones.sub(cos).mean().reshape([1]))
}

/// [`try_phase_loss`] with panic on error.
pub fn phase_loss(pred: &SpectralTensor, target: &SpectralTensor) -> Tensor<1> {
    or_panic(try_phase_loss(pred, target))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn dev() -> Device {
        Device::flex()
    }
    fn v1(t: Tensor<1>) -> f32 {
        t.into_data().try_to_vec::<f32>().unwrap()[0]
    }

    #[test]
    fn mse_zero_for_equal_and_positive_otherwise() {
        let z = SpectralTensor::from_host(1, 1, 2, vec![1.0, 2.0], vec![0.5, -1.0], &dev());
        assert!(v1(spectral_mse(&z, &z.clone())) < 1e-12);
        let w = SpectralTensor::zeros(1, 1, 2, &dev());
        // mean over the 2 coefficients of (re²+im²): (1.25 + 5)/2 = 3.125
        assert!((v1(spectral_mse(&z, &w)) - 3.125).abs() < 1e-6);
    }

    #[test]
    fn phase_loss_zero_for_same_phase_and_max_for_opposite() {
        let z = SpectralTensor::from_host(1, 1, 1, vec![1.0], vec![1.0], &dev());
        assert!(v1(phase_loss(&z, &z.clone())) < 1e-5);
        let neg = SpectralTensor::from_host(1, 1, 1, vec![-1.0], vec![-1.0], &dev());
        assert!((v1(phase_loss(&z, &neg)) - 2.0).abs() < 1e-4);
        // phase-shifted by 90 degrees: cos = 0 -> loss 1
        let rot = SpectralTensor::from_host(1, 1, 1, vec![-1.0], vec![1.0], &dev());
        assert!((v1(phase_loss(&z, &rot)) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn magnitude_ce_prefers_correct_bin() {
        let device = dev();
        // bin0 magnitude 3 (classes: bin0), bin1 magnitude 0.
        let z = SpectralTensor::from_host(1, 1, 2, vec![3.0, 0.0], vec![0.0, 0.0], &device);
        let t0 = Tensor::<1>::from_floats([1.0f32, 0.0], &device).reshape([1, 2]);
        let t1 = Tensor::<1>::from_floats([0.0f32, 1.0], &device).reshape([1, 2]);
        let good = v1(magnitude_ce(&z, &t0));
        let bad = v1(magnitude_ce(&z, &t1));
        assert!(good < bad, "{good} vs {bad}");
        assert!(try_magnitude_ce(&z, &Tensor::zeros([1, 3], &device)).is_err());
    }
}
