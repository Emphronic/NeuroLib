//! Pure-Rust CPU oracle (f64 by default): complex arithmetic, naive DFT,
//! and a reference implementation of every operator in this crate.
//!
//! Used only by tests and as ground truth for `neo-synk` kernels — the
//! same role `leaky_scan_reference` plays for `neo-snn`. Nothing here
//! touches Burn; shapes are flat row-major slices with the layout stated
//! on each function.
//!
//! Complex numbers are [`Cplx<T>`] with `T: Scalar` (`f64` in practice);
//! a spectrum slice is `[batch, units, bins]` row-major, a gain slice
//! `[out, in, bins]`.

use crate::scalar::Scalar;

/// Complex number over a real scalar type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cplx<T: Scalar = f64> {
    /// Real part.
    pub re: T,
    /// Imaginary part.
    pub im: T,
}

impl<T: Scalar> Cplx<T> {
    /// `re + i*im`.
    pub fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
    /// `0`.
    pub fn zero() -> Self {
        Self {
            re: T::ZERO,
            im: T::ZERO,
        }
    }
    /// `1`.
    pub fn one() -> Self {
        Self {
            re: T::ONE,
            im: T::ZERO,
        }
    }
    /// `e^{i*theta}`.
    pub fn exp_i(theta: T) -> Self {
        Self {
            re: theta.cos(),
            im: theta.sin(),
        }
    }
    /// `self + other`.
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
    /// `self - other`.
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
    /// `self * other`.
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    /// Conjugate.
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    /// Scale by a real scalar.
    pub fn scale(self, s: T) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }
    /// `|z|`.
    pub fn magnitude(self) -> T {
        (self.re * self.re + self.im * self.im).sqrt()
    }
    /// `|z|^2`.
    pub fn power(self) -> T {
        self.re * self.re + self.im * self.im
    }
    /// `arg(z)` in `(-pi, pi]`.
    pub fn phase(self) -> T {
        self.im.atan2(self.re)
    }
    /// `mag * e^{i phase}`.
    pub fn from_polar(mag: T, phase: T) -> Self {
        Self {
            re: mag * phase.cos(),
            im: mag * phase.sin(),
        }
    }
}

const TAU_F64: f64 = std::f64::consts::TAU;

/// Naive DFT: `X[k] = sum_n x[n] * e^{-2πi k n / N}` (no scaling).
pub fn dft(x: &[f64]) -> Vec<Cplx<f64>> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    (0..n)
        .map(|k| {
            let mut acc = Cplx::<f64>::zero();
            for (t, &v) in x.iter().enumerate() {
                let ang = -TAU_F64 * (k * t) as f64 / n as f64;
                acc = acc.add(Cplx::new(v, 0.0).mul(Cplx::exp_i(ang)));
            }
            acc
        })
        .collect()
}

/// Inverse DFT with `1/N` scaling: exact inverse of [`dft`].
pub fn idft(x: &[Cplx<f64>]) -> Vec<Cplx<f64>> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    (0..n)
        .map(|t| {
            let mut acc = Cplx::<f64>::zero();
            for (k, &v) in x.iter().enumerate() {
                let ang = TAU_F64 * (k * t) as f64 / n as f64;
                acc = acc.add(v.mul(Cplx::exp_i(ang)));
            }
            acc.scale(1.0 / n as f64)
        })
        .collect()
}

/// Per-bin complex MAC, reference: `y[b,o,k] = sum_i h[o,i,k] * x[b,i,k]`.
/// `x`: `[batch, in, bins]`, `h`: `[out, in, bins]`, returns `[batch, out, bins]`.
pub fn spectral_mix(
    x: &[Cplx<f64>],
    h: &[Cplx<f64>],
    batch: usize,
    in_u: usize,
    out_u: usize,
    bins: usize,
) -> Vec<Cplx<f64>> {
    debug_assert_eq!(x.len(), batch * in_u * bins);
    debug_assert_eq!(h.len(), out_u * in_u * bins);
    let mut y = vec![Cplx::<f64>::zero(); batch * out_u * bins];
    for b in 0..batch {
        for o in 0..out_u {
            for k in 0..bins {
                let mut acc = Cplx::<f64>::zero();
                for i in 0..in_u {
                    acc = acc.add(h[(o * in_u + i) * bins + k].mul(x[(b * in_u + i) * bins + k]));
                }
                y[(b * out_u + o) * bins + k] = acc;
            }
        }
    }
    y
}

/// Complex affine scan, reference: `z[t] = a[t]*z[t-1] + x[t]`, `z[-1] = z0`.
/// `x`, `a`: `[batch, steps, features]`; `z0`: `[batch, features]`.
pub fn complex_scan(
    x: &[Cplx<f64>],
    a: &[Cplx<f64>],
    z0: &[Cplx<f64>],
    batch: usize,
    steps: usize,
    features: usize,
) -> Vec<Cplx<f64>> {
    let mut y = vec![Cplx::<f64>::zero(); batch * steps * features];
    for b in 0..batch {
        for f in 0..features {
            let mut z = z0[b * features + f];
            for t in 0..steps {
                let idx = (b * steps + t) * features + f;
                z = a[idx].mul(z).add(x[idx]);
                y[idx] = z;
            }
        }
    }
    y
}

/// Pure delay by `tau` (in interval units) on a grid whose bin `k` sits at
/// `freqs_hz[k]`: multiplies bin `k` by `e^{-2πi f_k tau T}` — a linear
/// phase slope across bins.
pub fn delay_spectrum(
    z: &[Cplx<f64>],
    freqs_hz: &[f64],
    tau_intervals: f64,
    interval_secs: f64,
) -> Vec<Cplx<f64>> {
    debug_assert_eq!(z.len(), freqs_hz.len());
    z.iter()
        .zip(freqs_hz)
        .map(|(&v, &f)| v.mul(Cplx::exp_i(-TAU_F64 * f * tau_intervals * interval_secs)))
        .collect()
}

/// Resonator frequency response magnitude `|1 / (1 - a e^{-i phi})|` for a
/// pole `a` at drive phase advance `phi` (per step).
pub fn resonator_response(a: Cplx<f64>, phi: f64) -> f64 {
    let denom = Cplx::<f64>::one().sub(a.mul(Cplx::exp_i(-phi)));
    1.0 / denom.magnitude().max(1e-300)
}

/// Time-domain synthesis of a spectrum (bins `0..K` of an `M = 2K` real
/// DFT frame): `x[n] = sum_k re_k cos(2πkn/M) - im_k sin(2πkn/M)`.
pub fn synth_time(z: &[Cplx<f64>], frames: usize) -> Vec<f64> {
    let bins = z.len();
    let m = 2 * frames.max(1);
    (0..m)
        .map(|n| {
            let mut s = 0.0f64;
            for (k, v) in z.iter().enumerate().take(bins) {
                let ang = TAU_F64 * (k * n) as f64 / m as f64;
                s += v.re * ang.cos() - v.im * ang.sin();
            }
            s
        })
        .collect()
}

/// Analysis: positive-frequency DFT coefficients of a real frame of
/// length `M`, keeping bins `0..K` with the `2/M` (DC: `1/M`) scaling
/// that makes [`synth_time`] its inverse on the kept bins.
pub fn analyze_time(x: &[f64], bins: usize) -> Vec<Cplx<f64>> {
    let m = x.len();
    (0..bins)
        .map(|k| {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (n, &v) in x.iter().enumerate() {
                let ang = TAU_F64 * (k * n) as f64 / m as f64;
                re += v * ang.cos();
                im -= v * ang.sin();
            }
            // With M = 2*bins the given `bins` may be < M/2; scale by 2/M
            // except DC which needs 1/M.
            let scale = if k == 0 { 1.0 } else { 2.0 } / m as f64;
            Cplx::new(re * scale, im * scale)
        })
        .collect()
}

/// Mixer reference: synthesize both spectra to time, multiply pointwise,
/// analyze back, keeping only the first `bins` bins (band-limit policy:
/// sum frequencies above the grid are truncated, not folded — see
/// `neo_bba::neuron::MixerNeuron` docs).
pub fn mixer_product(a: &[Cplx<f64>], b: &[Cplx<f64>], bins: usize) -> Vec<Cplx<f64>> {
    let ta = synth_time(a, bins);
    let tb = synth_time(b, bins);
    let prod: Vec<f64> = ta.iter().zip(&tb).map(|(x, y)| x * y).collect();
    analyze_time(&prod, bins)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Cplx<f64>, b: Cplx<f64>, eps: f64) {
        assert!(
            (a.re - b.re).abs() < eps && (a.im - b.im).abs() < eps,
            "{a:?} vs {b:?}"
        );
    }

    #[test]
    fn dft_idft_roundtrip() {
        let x = vec![1.0, -0.5, 2.0, 0.25, 3.0];
        let back = idft(&dft(&x));
        for (i, &v) in x.iter().enumerate() {
            close(back[i], Cplx::new(v, 0.0), 1e-12);
        }
    }

    #[test]
    fn parseval_holds() {
        let x = vec![1.0, 2.0, -1.0, 0.5];
        let e_time: f64 = x.iter().map(|v| v * v).sum();
        let e_freq: f64 = dft(&x).iter().map(|v| v.power()).sum::<f64>() / x.len() as f64;
        assert!((e_time - e_freq).abs() < 1e-10, "{e_time} vs {e_freq}");
    }

    #[test]
    fn synth_analyze_roundtrip_on_kept_bins() {
        let z = vec![
            Cplx::new(0.5, 0.0),
            Cplx::new(1.0, -0.25),
            Cplx::new(0.0, 0.75),
            Cplx::new(-0.3, 0.1),
        ];
        let back = analyze_time(&synth_time(&z, 4), 4);
        for (a, b) in back.iter().zip(&z) {
            close(*a, *b, 1e-10);
        }
    }

    #[test]
    fn mixer_of_bin1_with_itself_gives_dc_and_bin2_only() {
        // cos^2 = 1/2 + (1/2)cos(2.)
        let mut a = vec![Cplx::<f64>::zero(); 4];
        a[1] = Cplx::new(1.0, 0.0);
        let y = mixer_product(&a, &a, 4);
        close(y[0], Cplx::new(0.5, 0.0), 1e-10);
        close(y[1], Cplx::zero(), 1e-10);
        close(y[2], Cplx::new(0.5, 0.0), 1e-10);
        close(y[3], Cplx::zero(), 1e-10);
    }

    #[test]
    fn delay_is_linear_phase_slope() {
        // freqs 1,2,3 kHz, T=1ms, tau=0.25 interval -> phases -pi/2 * m.
        let z = vec![Cplx::new(1.0, 0.0); 3];
        let y = delay_spectrum(&z, &[1000.0, 2000.0, 3000.0], 0.25, 1e-3);
        close(y[0], Cplx::new(0.0, -1.0), 1e-12);
        close(y[1], Cplx::new(-1.0, 0.0), 1e-12);
        close(y[2], Cplx::new(0.0, 1.0), 1e-12);
    }

    #[test]
    fn resonator_peaks_at_pole_angle() {
        let a = Cplx::from_polar(0.9, 0.7);
        let at = resonator_response(a, 0.7);
        let off = resonator_response(a, 0.0);
        assert!(at > off * 3.0, "{at} vs {off}");
    }
}
