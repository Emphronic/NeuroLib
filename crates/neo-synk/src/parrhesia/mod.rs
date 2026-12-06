//! Kernels for `neo-parrhesia` (abliteration / ARA).
//!
//! * [`pairwise_distances`] — `[n, m]` Euclidean distance matrix
//!   between rows of `a` and `b`. On CubeCL devices (wgpu / CUDA /
//!   ROCm compiled in) this is one fused kernel launch per call
//!   ([`gpu`], connected via `#[backend_extension]` with a manual
//!   autodiff backward, like `snn::leaky_scan`); elsewhere it falls
//!   back to [`pairwise_distances_reference`] — the same
//!   `‖a‖² + ‖b‖² − 2abᵀ` identity evaluated with ordinary Burn
//!   tensor ops (chunked broadcast Gram matrix; see that function
//!   for why `Tensor::matmul` is avoided), which is also the
//!   ground truth the kernel is tested against.
//!   This is the hot operation of the ARA loss, evaluated every
//!   optimization step.
//! * [`row_normalize`] — per-row L2 normalization (`‖·‖` clamped
//!   below), used for refusal directions and weight row
//!   normalization. Fused CubeCL kernel (workgroup per row,
//!   shared-memory reduction) on CubeCL devices; Burn-ops
//!   reference ([`row_normalize_reference`]) elsewhere.
//! * [`matmul`] — dense 2-D matmul. On CubeCL devices a fused
//!   tiled kernel ([`gpu::matmul_kernel`]) replaces cubek matmul,
//!   whose tile selection silently returns wrong results for
//!   some shapes on wgpu (verified against CPU reference);
//!   elsewhere plain Burn matmul (correct on flex/CPU).

use burn::tensor::Tensor;

#[cfg(any(feature = "wgpu", feature = "cuda", feature = "rocm"))]
pub mod gpu;

/// `[n, m]` Euclidean distances `‖a_i − b_j‖` between rows.
///
/// On CubeCL devices the fused kernel computes each distance
/// directly as `sqrt(Σ_k (a_ik − b_jk)²)` (numerically sturdier
/// than the `a² + b² − 2ab` identity); the reference path uses the
/// identity with ordinary Burn ops. Autodiff flows through the
/// kernel via its registered manual backward.
pub fn pairwise_distances(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    #[cfg(any(feature = "wgpu", feature = "cuda", feature = "rocm"))]
    {
        if a.dims()[1] > 0 && gpu::is_cube_device(&a.device()) {
            return gpu::pairwise_fused(a, b);
        }
    }
    pairwise_distances_reference(&a, &b)
}

/// Reference implementation with ordinary Burn tensor ops:
/// `sqrt(clamp(‖a‖² + ‖b‖² − 2abᵀ, min=0))`, broadcast over rows/cols.
/// The Gram matrix `abᵀ` is computed as a chunked broadcast
/// multiply-reduce rather than `Tensor::matmul`: some cubek tile
/// configurations on wgpu devices silently return wrong results
/// for certain shapes, while elementwise/reduction kernels do not.
pub fn pairwise_distances_reference(a: &Tensor<2>, b: &Tensor<2>) -> Tensor<2> {
    let (n, k) = (a.dims()[0], a.dims()[1]);
    let m = b.dims()[0];
    let a2 = a.clone().mul(a.clone()).sum_dim(1); // [n, 1]
    let b2 = b.clone().mul(b.clone()).sum_dim(1).transpose(); // [1, m]
    let per_row = (m * k).max(1);
    let block = (4_194_304usize / per_row).clamp(1, n.max(1));
    let mut parts: Vec<Tensor<2>> = Vec::with_capacity(n.div_ceil(block));
    let mut start = 0usize;
    while start < n {
        let end = (start + block).min(n);
        let bm = end - start;
        let ab = a
            .clone()
            .slice([start..end, 0..k])
            .reshape([bm, 1, k])
            .expand([bm, m, k]);
        let bb = b.clone().reshape([1, m, k]).expand([bm, m, k]);
        parts.push(ab.mul(bb).sum_dim(2).reshape([bm, m]));
        start = end;
    }
    let gram = if parts.len() == 1 {
        parts.pop().unwrap()
    } else {
        burn::tensor::Tensor::cat(parts, 0)
    };
    let d2 = a2 + b2 - gram * 2.0;
    // Clamp at a tiny positive value (not 0) before sqrt: the
    // sqrt gradient at exactly-matching rows is inf·0 = NaN in
    // autodiff; 1e-16 keeps exact matches at distance 1e-8 while
    // the clamped-gradient mask keeps derivatives finite.
    d2.clamp_min(1e-16f32).powf_scalar(0.5)
}

/// Dense matmul `a @ b` for `a: [m, k]`, `b: [k, n]` → `[m, n]`.
///
/// On CubeCL devices this runs the fused tiled kernel
/// ([`gpu::matmul_fused`], one launch, autodiff backward
/// registered); `Tensor::matmul` (cubek) is avoided there
/// because some of its tile configurations return wrong results
/// on wgpu for certain shapes. On other devices it is plain
/// Burn matmul. Callers see one entry point either way.
pub fn matmul(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    #[cfg(any(feature = "wgpu", feature = "cuda", feature = "rocm"))]
    {
        if gpu::is_cube_device(&a.device()) {
            return gpu::matmul_fused(a, b);
        }
    }
    a.matmul(b)
}

/// Per-row L2 normalization with the denominator clamped at
/// `1e-12` (zero rows stay ~zero), as `F.normalize` in Heretic.
/// On CubeCL devices this is one fused kernel launch
/// ([`gpu::row_normalize_kernel`], workgroup-per-row); elsewhere
/// the Burn-ops reference below.
pub fn row_normalize(x: Tensor<2>) -> Tensor<2> {
    #[cfg(any(feature = "wgpu", feature = "cuda", feature = "rocm"))]
    {
        if x.dims()[1] > 0 && gpu::is_cube_device(&x.device()) {
            return gpu::row_normalize_fused(x);
        }
    }
    row_normalize_reference(x)
}

/// Burn-ops reference implementation of [`row_normalize`]:
/// one reduce + one broadcast divide.
pub fn row_normalize_reference(x: Tensor<2>) -> Tensor<2> {
    let norms = x.clone().mul(x.clone()).sum_dim(1).sqrt().clamp_min(1e-12f32);
    x.div(norms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    #[test]
    fn reference_distances_match_naive() {
        let dev = Device::flex();
        let a = Tensor::<1>::from_floats([1.0, 0.0, 0.0, 2.0], &dev).reshape([2, 2]);
        let b = Tensor::<1>::from_floats([0.0, 0.0, 3.0, 4.0], &dev).reshape([2, 2]);
        let d = pairwise_distances_reference(&a, &b);
        let v = d.into_data().try_to_vec::<f32>().unwrap();
        // (1,0)-(0,0)=1; (1,0)-(3,4)=√20; (0,2)-(0,0)=2; (0,2)-(3,4)=√13
        let expect = [1.0f32, 20f32.sqrt(), 2.0, 13f32.sqrt()];
        for (got, want) in v.iter().zip(&expect) {
            assert!((got - want).abs() < 1e-5, "{v:?} vs {expect:?}");
        }
    }

    #[test]
    fn row_normalize_gives_unit_rows() {
        let dev = Device::flex();
        let x = Tensor::<1>::from_floats([3.0, 4.0, 0.0, 0.0], &dev).reshape([2, 2]);
        let y = row_normalize(x);
        assert_eq!(y.into_data().try_to_vec::<f32>().unwrap(), vec![0.6, 0.8, 0.0, 0.0]);
    }
}
