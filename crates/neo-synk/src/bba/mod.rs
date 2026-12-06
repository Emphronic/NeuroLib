//! Kernels for `neo-bba`'s broadband-analog layers: the frequency-domain
//! analogue of [`crate::snn`].
//!
//! Two entry points, mirroring `snn::leaky_scan_forward`'s contract
//! (the `Device` of the tensors picks the implementation; here every
//! device currently takes the reference path, which is itself built from
//! ordinary Burn tensor ops and therefore differentiable):
//!
//! * [`spectral_mix_forward`] — per-bin complex multiply-accumulate
//!   `Y[b,o,k] = sum_i H[o,i,k] * X[b,i,k]`, the frequency-multiplexed MAC
//!   behind `neo_bba::synapse::SpectralSynapse`. Implemented as batched
//!   real matmuls over the bin axis (re/im combined), so on a CubeCL
//!   device Burn's GPU matmul does the work even without a fused kernel.
//! * [`complex_scan_forward`] — complex generalization of
//!   `leaky_scan_forward`: the affine recurrence `z[t] = a*z[t-1] + x[t]`
//!   with complex `a`, solved by a doubling (Hillis-Steele) scan over the
//!   complex affine monoid. [`complex_scan_reference`] is the ground
//!   truth a future fused CubeCL kernel must match (see
//!   `bba_scan_bench` example); no fused kernel is shipped yet — that is
//!   the documented M5 follow-up in `neo-bba`'s `DESIGN.md`.

use burn::tensor::Tensor;

/// Complex product of two tensor pairs (real arithmetic, autodiff-friendly).
fn cmul(
    a_re: Tensor<3>,
    a_im: Tensor<3>,
    b_re: Tensor<3>,
    b_im: Tensor<3>,
) -> (Tensor<3>, Tensor<3>) {
    (
        a_re.clone()
            .mul(b_re.clone())
            .sub(a_im.clone().mul(b_im.clone())),
        a_re.mul(b_im).add(a_im.mul(b_re)),
    )
}

/// Frequency-multiplexed complex MAC (entry point; see module docs).
///
/// * `x_re`, `x_im` — `[batch, in, bins]`.
/// * `h_re`, `h_im` — `[out, in, bins]` (per-bin complex gains).
///
/// Returns `(y_re, y_im)`, each `[batch, out, bins]` with
/// `y[b,o,k] = sum_i h[o,i,k] * x[b,i,k]`.
pub fn spectral_mix_forward(
    x_re: Tensor<3>,
    x_im: Tensor<3>,
    h_re: Tensor<3>,
    h_im: Tensor<3>,
) -> (Tensor<3>, Tensor<3>) {
    spectral_mix_reference(x_re, x_im, h_re, h_im)
}

/// Reference implementation of [`spectral_mix_forward`]: K batched real
/// matmuls (the bin axis becomes the batch axis), re/im combined as
/// `y_re = H_re X_re - H_im X_im`, `y_im = H_re X_im + H_im X_re`.
pub fn spectral_mix_reference(
    x_re: Tensor<3>,
    x_im: Tensor<3>,
    h_re: Tensor<3>,
    h_im: Tensor<3>,
) -> (Tensor<3>, Tensor<3>) {
    // [B,I,K] -> [K,B,I]; [O,I,K] -> [K,O,I] -> [K,I,O] (transposed).
    let xk_re = x_re.permute([2, 0, 1]);
    let xk_im = x_im.permute([2, 0, 1]);
    let hk_re = h_re.permute([2, 0, 1]).permute([0, 2, 1]);
    let hk_im = h_im.permute([2, 0, 1]).permute([0, 2, 1]);

    let y_re = xk_re
        .clone()
        .matmul(hk_re.clone())
        .sub(xk_im.clone().matmul(hk_im.clone()));
    let y_im = xk_re.matmul(hk_im).add(xk_im.matmul(hk_re));

    // [K,B,O] -> [B,O,K].
    (y_re.permute([1, 2, 0]), y_im.permute([1, 2, 0]))
}

/// Complex affine scan (entry point; see module docs).
///
/// * `input_re`, `input_im` — `[batch, steps, features]`.
/// * `state0_re`, `state0_im` — `[batch, features]`, state before `t = 0`.
/// * `a_re`, `a_im` — `[batch, steps, features]` (per-step complex pole;
///   expand a time-constant pole to this shape at the call site).
///
/// Returns `(y_re, y_im)`, each `[batch, steps, features]`, where
/// `y[t] = a[t]*y[t-1] + x[t]` (complex arithmetic).
pub fn complex_scan_forward(
    input_re: Tensor<3>,
    input_im: Tensor<3>,
    state0_re: Tensor<2>,
    state0_im: Tensor<2>,
    a_re: Tensor<3>,
    a_im: Tensor<3>,
) -> (Tensor<3>, Tensor<3>) {
    complex_scan_reference(input_re, input_im, state0_re, state0_im, a_re, a_im)
}

/// Reference implementation: doubling scan over the complex affine monoid
/// `(a, x) : y -> a*y + x` (composition `(a2,x2).(a1,x1) = (a2*a1, a2*x1+x2)`),
/// exactly like `snn::leaky_scan_reference` with complex multiplication.
pub fn complex_scan_reference(
    input_re: Tensor<3>,
    input_im: Tensor<3>,
    state0_re: Tensor<2>,
    state0_im: Tensor<2>,
    a_re: Tensor<3>,
    a_im: Tensor<3>,
) -> (Tensor<3>, Tensor<3>) {
    let [batch, steps, features] = input_re.dims();
    let device = input_re.device();
    if steps == 0 {
        return (input_re, input_im);
    }

    let (mut a_re, mut a_im) = (a_re, a_im);
    let (mut x_re, mut x_im) = (input_re, input_im);

    let mut d = 1usize;
    while d < steps {
        let ones_pad: Tensor<3> = Tensor::ones([batch, d, features], &device);
        let zeros_pad: Tensor<3> = Tensor::zeros([batch, d, features], &device);

        let a_shift_re = Tensor::cat(
            vec![
                ones_pad.clone(),
                a_re.clone().slice([0..batch, 0..(steps - d), 0..features]),
            ],
            1,
        );
        let a_shift_im = Tensor::cat(
            vec![
                zeros_pad.clone(),
                a_im.clone().slice([0..batch, 0..(steps - d), 0..features]),
            ],
            1,
        );
        let x_shift_re = Tensor::cat(
            vec![
                zeros_pad.clone(),
                x_re.clone().slice([0..batch, 0..(steps - d), 0..features]),
            ],
            1,
        );
        let x_shift_im = Tensor::cat(
            vec![
                Tensor::zeros([batch, d, features], &device),
                x_im.clone().slice([0..batch, 0..(steps - d), 0..features]),
            ],
            1,
        );

        let (prod_re, prod_im) = cmul(a_re.clone(), a_im.clone(), x_shift_re, x_shift_im);
        let new_x_re = prod_re.add(x_re);
        let new_x_im = prod_im.add(x_im);
        let (new_a_re, new_a_im) = cmul(a_re, a_im, a_shift_re, a_shift_im);
        a_re = new_a_re;
        a_im = new_a_im;
        x_re = new_x_re;
        x_im = new_x_im;
        d *= 2;
    }

    // state0 enters multiplied by a[0..t] (product of poles up to t).
    let s0_re = state0_re
        .reshape([batch, 1, features])
        .expand([batch, steps, features]);
    let s0_im = state0_im
        .reshape([batch, 1, features])
        .expand([batch, steps, features]);
    let (contrib_re, contrib_im) = cmul(a_re, a_im, s0_re, s0_im);
    (x_re.add(contrib_re), x_im.add(contrib_im))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn dev() -> Device {
        Device::flex()
    }
    fn t3(data: Vec<f32>, shape: [usize; 3]) -> Tensor<3> {
        Tensor::<1>::from_floats(data.as_slice(), &dev()).reshape(shape)
    }
    fn t2(data: Vec<f32>, shape: [usize; 2]) -> Tensor<2> {
        Tensor::<1>::from_floats(data.as_slice(), &dev()).reshape(shape)
    }
    fn v3(t: Tensor<3>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn spectral_mix_matches_hand_computation() {
        // B=1, I=2, O=1, K=2. Bin0: h=(1+i, 2) . x=(3, 1-i);
        // bin1: h=(i, 0.5) . x=(1+i, 2).
        let x_re = t3(vec![3.0, 1.0, 1.0, 2.0], [1, 2, 2]);
        let x_im = t3(vec![0.0, -1.0, 1.0, 0.0], [1, 2, 2]);
        let h_re = t3(vec![1.0, 0.0, 2.0, 0.5], [1, 2, 2]);
        let h_im = t3(vec![1.0, 1.0, 0.0, 0.0], [1, 2, 2]);
        let (y_re, y_im) = spectral_mix_forward(x_re, x_im, h_re, h_im);
        // bin0: (1+i)*3 + 2*(1-i) = 5 + i ; bin1: i*(1+i) + 0.5*2 = 1 + i
        let re = v3(y_re);
        let im = v3(y_im);
        assert!(
            (re[1] - 5.0).abs() < 1e-6 && (im[1] - 1.0).abs() < 1e-6,
            "{re:?} {im:?}"
        );
        assert!(
            (re[2] - 1.0).abs() < 1e-6 && (im[2] - 1.0).abs() < 1e-6,
            "{re:?} {im:?}"
        );
    }

    #[test]
    fn spectral_mix_nonsquare_shapes_match_host_loop() {
        // B=2, I=3, O=2, K=3 — non-square in every axis (catches operand-order bugs).
        let (b, i, o, k) = (2usize, 3usize, 2usize, 3usize);
        let mut seed = 11u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        };
        let xre: Vec<f32> = (0..b * i * k).map(|_| next()).collect();
        let xim: Vec<f32> = (0..b * i * k).map(|_| next()).collect();
        let hre: Vec<f32> = (0..o * i * k).map(|_| next()).collect();
        let him: Vec<f32> = (0..o * i * k).map(|_| next()).collect();
        let (y_re, y_im) = spectral_mix_forward(
            t3(xre.clone(), [b, i, k]),
            t3(xim.clone(), [b, i, k]),
            t3(hre.clone(), [o, i, k]),
            t3(him.clone(), [o, i, k]),
        );
        assert_eq!(y_re.dims(), [b, o, k]);
        let (y_re, y_im) = (v3(y_re), v3(y_im));
        for bb in 0..b {
            for oo in 0..o {
                for kk in 0..k {
                    let (mut sr, mut si) = (0.0f64, 0.0f64);
                    for ii in 0..i {
                        let x = (
                            xre[(bb * i + ii) * k + kk] as f64,
                            xim[(bb * i + ii) * k + kk] as f64,
                        );
                        let h = (
                            hre[(oo * i + ii) * k + kk] as f64,
                            him[(oo * i + ii) * k + kk] as f64,
                        );
                        sr += h.0 * x.0 - h.1 * x.1;
                        si += h.0 * x.1 + h.1 * x.0;
                    }
                    let idx = (bb * o + oo) * k + kk;
                    assert!((y_re[idx] as f64 - sr).abs() < 1e-4, "re {bb} {oo} {kk}");
                    assert!((y_im[idx] as f64 - si).abs() < 1e-4, "im {bb} {oo} {kk}");
                }
            }
        }
    }

    #[test]
    fn complex_scan_matches_sequential_recurrence() {
        // a = 0.5*e^{i*pi/3} constant; compare against a host f64 loop.
        let (b, t, f) = (2usize, 7usize, 3usize);
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        };
        let xre: Vec<f32> = (0..b * t * f).map(|_| next()).collect();
        let xim: Vec<f32> = (0..b * t * f).map(|_| next()).collect();
        let sre: Vec<f32> = (0..b * f).map(|_| next()).collect();
        let sim: Vec<f32> = (0..b * f).map(|_| next()).collect();
        let (ar, ai) = (0.25f32, 0.4330127f32); // 0.5 * e^{i pi/3}
        let are = vec![ar; b * t * f];
        let aim = vec![ai; b * t * f];

        let (yre, yim) = complex_scan_forward(
            t3(xre.clone(), [b, t, f]),
            t3(xim.clone(), [b, t, f]),
            t2(sre.clone(), [b, f]),
            t2(sim.clone(), [b, f]),
            t3(are, [b, t, f]),
            t3(aim, [b, t, f]),
        );
        let yre = v3(yre);
        let yim = v3(yim);
        for bb in 0..b {
            let (mut zr, mut zi) = (sre[bb * f] as f64, sim[bb * f] as f64);
            for tt in 0..t {
                for ff in 0..f {
                    if ff > 0 {
                        continue;
                    }
                    let idx = (bb * t + tt) * f + ff;
                    let (nr, ni) = (
                        ar as f64 * zr - ai as f64 * zi + xre[idx] as f64,
                        ar as f64 * zi + ai as f64 * zr + xim[idx] as f64,
                    );
                    zr = (nr, ni).0;
                    zi = ni;
                    assert!((yre[idx] as f64 - zr).abs() < 1e-4, "re {bb} {tt} {ff}");
                    assert!((yim[idx] as f64 - zi).abs() < 1e-4, "im {bb} {tt} {ff}");
                }
            }
        }
    }

    #[test]
    fn complex_scan_theta_zero_reduces_to_leaky() {
        // a real beta, imag zero: must equal neo-synk's leaky scan.
        let (b, t, f) = (1usize, 5usize, 2usize);
        let x = vec![1.0f32, 0.0, 2.0, 1.0, 0.5, -1.0, 3.0, 0.25, -0.5, 2.0];
        let m0 = vec![0.5f32, -1.0];
        let beta = 0.8f32;
        let (yre, yim) = complex_scan_forward(
            t3(x.clone(), [b, t, f]),
            t3(vec![0.0; b * t * f], [b, t, f]),
            t2(m0.clone(), [b, f]),
            t2(vec![0.0; b * f], [b, f]),
            t3(vec![beta; b * t * f], [b, t, f]),
            t3(vec![0.0; b * t * f], [b, t, f]),
        );
        let want = crate::snn::leaky_scan_reference(
            t3(x, [b, t, f]),
            t2(m0, [b, f]),
            Tensor::<1>::from_floats([beta], &dev()),
        );
        for (idx, (g, w)) in v3(yre).iter().zip(v3(want)).enumerate() {
            assert!((g - w).abs() < 1e-5, "{idx}: {g} vs {w}");
        }
        assert!(v3(yim).iter().all(|v| v.abs() < 1e-6));
    }
}
