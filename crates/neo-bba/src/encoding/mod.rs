//! Encoding scalars/images/time series into spectra, and decoding
//! spectra back to scalars (cf. `neo_snn::encoding`, here the carrier
//! is a spectrum instead of a spike train).
//!
//! Conventions: encoders place the value in bin 0 unless stated
//! otherwise (`image_encode` uses one bin per pixel; `stft_encode`
//! fills all bins as a DFT frame).

use burn::tensor::Tensor;

use crate::error::{BbaError, Result, or_panic};
use crate::spectrum::SpectralTensor;

fn check_bins(op: &'static str, bins: usize) -> Result<()> {
    if bins == 0 {
        return Err(BbaError::InvalidConfig {
            what: op,
            reason: "bins must be >= 1".into(),
        });
    }
    Ok(())
}

/// Amplitude encode: `[batch, units]` -> spectrum with the value as a
/// real coefficient in bin 0 (unit magnitude scaling = the value itself).
pub fn try_amplitude_encode(x: &Tensor<2>, bins: usize) -> Result<SpectralTensor> {
    check_bins("amplitude_encode", bins)?;
    let [batch, units] = x.dims();
    let device = x.device();
    let re = x
        .clone()
        .reshape([batch, units, 1])
        .expand([batch, units, bins]);
    Ok(SpectralTensor {
        re,
        im: Tensor::zeros([batch, units, bins], &device),
    })
}
/// [`try_amplitude_encode`] with panic on error.
pub fn amplitude_encode(x: &Tensor<2>, bins: usize) -> SpectralTensor {
    or_panic(try_amplitude_encode(x, bins))
}

/// Phase encode: value = phase (radians) in bin 0, unit magnitude:
/// `e^{i x}` in bin 0.
pub fn try_phase_encode(x: &Tensor<2>, bins: usize) -> Result<SpectralTensor> {
    check_bins("phase_encode", bins)?;
    let [batch, units] = x.dims();
    let device = x.device();
    let re = x
        .clone()
        .cos()
        .reshape([batch, units, 1])
        .expand([batch, units, bins]);
    let im = x
        .clone()
        .sin()
        .reshape([batch, units, 1])
        .expand([batch, units, bins]);
    // expand would repeat the phase in every bin; zero the tail beyond bin0
    // by masking with [1,0,0,...]:
    let mask_data: Vec<f32> = (0..bins).map(|k| if k == 0 { 1.0 } else { 0.0 }).collect();
    let mask = Tensor::<1>::from_floats(mask_data.as_slice(), &device).reshape([1, 1, bins]);
    Ok(SpectralTensor {
        re: re.mul(mask.clone()),
        im: im.mul(mask),
    })
}
/// [`try_phase_encode`] with panic on error.
pub fn phase_encode(x: &Tensor<2>, bins: usize) -> SpectralTensor {
    or_panic(try_phase_encode(x, bins))
}

/// Complex encode: `(re, im)` real vectors `[batch, units]` -> bin 0.
pub fn try_complex_encode(re: &Tensor<2>, im: &Tensor<2>, bins: usize) -> Result<SpectralTensor> {
    check_bins("complex_encode", bins)?;
    if re.dims() != im.dims() {
        return Err(BbaError::shape("complex_encode", re.dims(), im.dims()));
    }
    let [batch, units] = re.dims();
    let device = re.device();
    let mask_data: Vec<f32> = (0..bins).map(|k| if k == 0 { 1.0 } else { 0.0 }).collect();
    let mask = Tensor::<1>::from_floats(mask_data.as_slice(), &device).reshape([1, 1, bins]);
    Ok(SpectralTensor {
        re: re
            .clone()
            .reshape([batch, units, 1])
            .expand([batch, units, bins])
            .mul(mask.clone()),
        im: im
            .clone()
            .reshape([batch, units, 1])
            .expand([batch, units, bins])
            .mul(mask),
    })
}
/// [`try_complex_encode`] with panic on error.
pub fn complex_encode(re: &Tensor<2>, im: &Tensor<2>, bins: usize) -> SpectralTensor {
    or_panic(try_complex_encode(re, im, bins))
}

/// Image encode: `[batch, h, w]` -> `[batch, 1, h*w]`, one bin per pixel
/// (real coefficient). E.g. 14x14 -> 196 bins.
pub fn try_image_encode(x: &Tensor<3>) -> Result<SpectralTensor> {
    let [batch, h, w] = x.dims();
    if h == 0 || w == 0 {
        return Err(BbaError::InvalidConfig {
            what: "image_encode",
            reason: format!("empty image {h}x{w}"),
        });
    }
    Ok(SpectralTensor {
        re: x.clone().reshape([batch, 1, h * w]),
        im: Tensor::zeros([batch, 1, h * w], &x.device()),
    })
}
/// [`try_image_encode`] with panic on error.
pub fn image_encode(x: &Tensor<3>) -> SpectralTensor {
    or_panic(try_image_encode(x))
}

/// STFT encode: real frame `[batch, samples]` -> `[batch, 1, bins]` by
/// DFT matmul (`X_k = (1/N) sum_n x_n e^{-2πi k n / N}`, `k < bins`).
/// Requires `bins <= samples`.
pub fn try_stft_encode(x: &Tensor<2>, bins: usize) -> Result<SpectralTensor> {
    check_bins("stft_encode", bins)?;
    let [batch, samples] = x.dims();
    if samples == 0 || bins > samples {
        return Err(BbaError::Bins {
            op: "stft_encode",
            expected: samples,
            actual: bins,
        });
    }
    let device = x.device();
    let (mut cos_data, mut sin_data) = (vec![0.0f32; samples * bins], vec![0.0f32; samples * bins]);
    for n in 0..samples {
        for k in 0..bins {
            let ang = std::f32::consts::TAU * (k * n) as f32 / samples as f32;
            cos_data[n * bins + k] = ang.cos() / samples as f32;
            sin_data[n * bins + k] = ang.sin() / samples as f32;
        }
    }
    let cos_m = Tensor::<1>::from_floats(cos_data.as_slice(), &device).reshape([samples, bins]);
    let sin_m = Tensor::<1>::from_floats(sin_data.as_slice(), &device).reshape([samples, bins]);
    Ok(SpectralTensor {
        re: x.clone().matmul(cos_m).reshape([batch, 1, bins]),
        im: x
            .clone()
            .matmul(sin_m)
            .mul_scalar(-1.0)
            .reshape([batch, 1, bins]),
    })
}
/// [`try_stft_encode`] with panic on error.
pub fn stft_encode(x: &Tensor<2>, bins: usize) -> SpectralTensor {
    or_panic(try_stft_encode(x, bins))
}

/// Inverse of the encoders' bin-0 placement as a linear readout is not
/// defined; decoders below reduce over bins:
///
/// * [`magnitude_decode`] — mean magnitude over bins, `[batch, units]`.
pub fn magnitude_decode(z: &SpectralTensor) -> Tensor<2> {
    let [batch, units, _] = z.dims();
    z.magnitude().mean_dim(2).reshape([batch, units])
}

/// Mean power over bins, `[batch, units]`.
pub fn power_decode(z: &SpectralTensor) -> Tensor<2> {
    let [batch, units, _] = z.dims();
    z.power().mean_dim(2).reshape([batch, units])
}

/// Circular mean phase over bins: `atan2(mean im, mean re)`, `[batch, units]`.
pub fn phase_decode(z: &SpectralTensor) -> Tensor<2> {
    let [batch, units, _] = z.dims();
    let mre = z.re.clone().mean_dim(2).reshape([batch, units]);
    let mim = z.im.clone().mean_dim(2).reshape([batch, units]);
    mim.atan2(mre)
}

/// Matched-filter decode: correlation with a template spectrum of the
/// same shape, `sum_k Re(z_k conj(t_k))` per unit, `[batch, units]`.
pub fn try_matched_filter_decode(
    z: &SpectralTensor,
    template: &SpectralTensor,
) -> Result<Tensor<2>> {
    z.try_check_same("matched_filter_decode", template)?;
    let [batch, units, _] = z.dims();
    let corr =
        z.re.clone()
            .mul(template.re.clone())
            .add(z.im.clone().mul(template.im.clone()));
    Ok(corr.sum_dim(2).reshape([batch, units]))
}
/// [`try_matched_filter_decode`] with panic on error.
pub fn matched_filter_decode(z: &SpectralTensor, template: &SpectralTensor) -> Tensor<2> {
    or_panic(try_matched_filter_decode(z, template))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn dev() -> Device {
        Device::flex()
    }
    fn t2(data: Vec<f32>, shape: [usize; 2]) -> Tensor<2> {
        Tensor::<1>::from_floats(data.as_slice(), &dev()).reshape(shape)
    }
    fn v3(t: Tensor<3>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }
    fn v2(t: Tensor<2>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn amplitude_phase_complex_roundtrips_at_bin0() {
        let x = t2(vec![2.0], [1, 1]);
        let z = amplitude_encode(&x, 4);
        assert_eq!(v3(z.re.clone()), vec![2.0, 2.0, 2.0, 2.0]); // expanded all bins (documented)
        let p = phase_encode(&t2(vec![std::f32::consts::FRAC_PI_2], [1, 1]), 3);
        let (re, im) = (v3(p.re.clone()), v3(p.im.clone()));
        assert!(
            re[0].abs() < 1e-6 && (im[0] - 1.0).abs() < 1e-6,
            "{re:?} {im:?}"
        );
        assert!(re[1].abs() < 1e-6 && im[1].abs() < 1e-6);
        let c = complex_encode(&t2(vec![1.0], [1, 1]), &t2(vec![-1.0], [1, 1]), 2);
        assert_eq!(v3(c.re), vec![1.0, 0.0]);
        assert_eq!(v3(c.im), vec![-1.0, 0.0]);
    }

    #[test]
    fn image_encode_flattens_to_bins() {
        let img = Tensor::<1>::from_floats(
            (0..14 * 14)
                .map(|i| i as f32)
                .collect::<Vec<_>>()
                .as_slice(),
            &dev(),
        )
        .reshape([1, 14, 14]);
        let z = image_encode(&img);
        assert_eq!(z.dims(), [1, 1, 196]);
        assert!(try_image_encode(&Tensor::<3>::zeros([1, 0, 4], &dev())).is_err());
    }

    #[test]
    fn stft_of_cosine_peaks_at_its_bin() {
        // cos(2π*2*n/16) over n=0..16 -> bin 2 dominant, real 0.5.
        let x: Vec<f32> = (0..16)
            .map(|n| (std::f32::consts::TAU * 2.0 * n as f32 / 16.0).cos())
            .collect();
        let z = stft_encode(&t2(x.clone(), [1, 16]), 8);
        let mags = v3(z.magnitude());
        let best = mags
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(best, 2, "{mags:?}");
    }

    #[test]
    fn decoders() {
        let z = SpectralTensor::from_host(1, 1, 2, vec![3.0, 0.0], vec![4.0, 0.0], &dev());
        assert!((v2(magnitude_decode(&z))[0] - 2.5).abs() < 1e-5);
        assert!((v2(power_decode(&z))[0] - 12.5).abs() < 1e-5);
        let templ = z.clone();
        assert!((v2(matched_filter_decode(&z, &templ))[0] - 25.0).abs() < 1e-4);
    }
}
