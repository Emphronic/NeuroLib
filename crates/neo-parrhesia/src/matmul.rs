//! Backend-safe dense matmul for 2-D tensors.
//!
//! Burn's `Tensor::matmul` dispatches to cubek on wgpu/CUDA/ROCm
//! devices. On some backend/device combinations individual cubek
//! tile configurations silently return wrong results for certain
//! shapes (observed on wgpu/RDNA: e.g. `26×64×26`, `64×64×64`,
//! `128×128×128`, and the `1×896×151936` lm-head shape all diverge
//! from the CPU reference, while other shapes are exact). An
//! abliteration run must be trustworthy on every supported
//! backend, so this crate routes its 2-D matmuls through
//! `neo_synk::parrhesia::matmul`: on CubeCL devices that is a
//! fused tiled kernel with shape-independent tile math (one
//! launch per matmul, autodiff backward registered for ARA);
//! on flex/CPU it is plain Burn matmul, which is correct there.
//! Callers see one ordinary matmul API — no device branching.

use burn::tensor::Tensor;

/// `a @ b` for `a: [m, k]`, `b: [k, n]` → `[m, n]`.
pub fn matmul(a: &Tensor<2>, b: &Tensor<2>) -> Tensor<2> {
    debug_assert_eq!(a.dims()[1], b.dims()[0], "matmul inner dimensions must match");
    neo_synk::parrhesia::matmul(a.clone(), b.clone())
}

/// `a @ wᵀ` for `a: [m, k]`, `w: [n, k]` → `[m, n]`
/// (the linear-layer orientation used by HF checkpoints).
pub fn matmul_bt(a: &Tensor<2>, w: &Tensor<2>) -> Tensor<2> {
    let wt = w.clone().transpose();
    matmul(a, &wt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    fn reference(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            for kk in 0..k {
                let av = a[i * k + kk];
                for j in 0..n {
                    out[i * n + j] += av * b[kk * n + j];
                }
            }
        }
        out
    }

    #[test]
    fn matmul_matches_reference_on_flex() {
        let dev = Device::flex();
        let (m, k, n) = (26usize, 64usize, 26usize);
        let ad: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let bd: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let a = Tensor::<2>::from_data(TensorData::new(ad.clone(), [m, k]), &dev);
        let b = Tensor::<2>::from_data(TensorData::new(bd.clone(), [k, n]), &dev);
        let got = matmul(&a, &b).into_data().try_to_vec::<f32>().unwrap();
        let exp = reference(&ad, &bd, m, k, n);
        let md = got.iter().zip(&exp).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        assert!(md < 1e-3, "maxdiff {md}");
    }
}
