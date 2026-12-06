//! Fused CubeCL pairwise-distance kernel for `neo-parrhesia` under
//! Burn 0.22, connected exactly like `snn::leaky_scan`:
//! `#[backend_extension]` trait with implementations for
//! `CubeBackend` (one impl for every CubeCL runtime), `Autodiff<B>`
//! (manual backward) and, with feature `fusion`, `Fusion<B>`
//! (lazy registration).
//!
//! Kernel: tiled shared-memory staging (16×16 output tiles,
//! 32-wide inner tiles, f32 accumulation — the pattern from
//! cubek-matmul and our quant GEMM) computing
//! `sqrt(Σ_k (a_ik − b_jk)²)` directly — no `‖a‖² + ‖b‖² − 2abᵀ`
//! cancellation, no materialized intermediates, each global
//! element reused across a tile row/column instead of per pair.
//!
//! Backward (for the ARA loss): with `w_ij = g_ij / max(dist_ij, ε)`,
//! `∂L/∂a_i = Σ_j w_ij (a_i − b_j) = a_i·rowsum(w)_i − (w·b)_i`
//! (and symmetrically for `b`), evaluated with ordinary backend
//! ops inside the registered backward — the same pattern as the
//! leaky-scan backward reusing its own forward.

use burn::backend::ops::FloatTensorOps;
use burn::backend::{
    Backend, Dispatch, TensorMetadata,
    autodiff::{
        Autodiff, NodeId,
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    },
    backend_extension,
    cubecl::dtype_to_storage_type,
    tensor::FloatTensor,
};
use burn::tensor::{Shape, Tensor as BTensor};
use burn_cubecl::{CubeBackend, kernel::into_contiguous, tensor::CubeTensor};
use cubecl::{CubeCount, CubeDim, cube, prelude::*};

/// Threads in workgroup (one 16×16 output tile per workgroup).
const THREADS: u32 = 256;

/// Fused pairwise Euclidean distances: `out[i, j] = ‖a_i − b_j‖`.
///
/// Tiled shared-memory kernel (the staging pattern from
/// cubek-matmul / our quant GEMM): each workgroup computes a
/// 16×16 output tile, staging A/B tiles of `32` inner elements
/// into shared memory (each global element loaded once per tile
/// row/column instead of once per pair), accumulating squared
/// differences in a register in f32. The previous naive kernel
/// (one thread per pair, full inner loop over global memory) was
/// slower than the Burn-ops matmul formula; this one reuses each
/// loaded element 16×.
#[cube(launch)]
pub fn pairwise_distances_kernel<F: Float>(
    a: &Tensor<F>,
    b: &Tensor<F>,
    out: &mut Tensor<F>,
    n: u32,
    m: u32,
    d: u32,
    #[define(F)] _dtype: ElemType,
) {
    let tid = UNIT_POS_X;
    let tx = tid % 16u32; // column (j) inside tile
    let ty = tid / 16u32; // row (i) inside tile

    let tiles_j = (m + 15u32) / 16u32;
    let total = ((n + 15u32) / 16u32) * tiles_j;
    // Extra workgroups past the grid clamp to the last tile and do
    // not write; all flows must reach `sync_cube`.
    let cube_raw = u32::cast_from(CUBE_POS);
    let valid = cube_raw < total;
    let cube = if valid { cube_raw } else { total - 1u32 };
    let i0 = (cube / tiles_j) * 16u32;
    let j0 = (cube % tiles_j) * 16u32;

    let mut xs = Shared::<[f32]>::new_slice(512usize); // [kk][i], 32×16
    let mut bs = Shared::<[f32]>::new_slice(512usize); // [kk][j], 32×16
    let mut acc = 0.0f32;

    let mut k0 = 0u32;
    while k0 < d {
        // ── tile loading: 512 elements / 256 threads = 2 per thread ──
        #[unroll]
        for s in 0..2u32 {
            let idx = tid + s * 256u32;
            let kk = idx / 16u32;
            let l = idx % 16u32;
            let c = k0 + kk;

            let row = i0 + l;
            let mut av = 0.0f32;
            if row < n && c < d {
                av = f32::cast_from(a[usize::cast_from(row * d + c)]);
            }
            xs[usize::cast_from(kk * 16u32 + l)] = av;

            let col = j0 + l;
            let mut bv = 0.0f32;
            if col < m && c < d {
                bv = f32::cast_from(b[usize::cast_from(col * d + c)]);
            }
            bs[usize::cast_from(kk * 16u32 + l)] = bv;
        }
        sync_cube();

        #[unroll]
        for kk in 0..32u32 {
            let diff = xs[usize::cast_from(kk * 16u32 + ty)] - bs[usize::cast_from(kk * 16u32 + tx)];
            acc += diff * diff;
        }
        sync_cube();

        k0 += 32u32;
    }

    if valid {
        let i = i0 + ty;
        let j = j0 + tx;
        if i < n && j < m {
            out[usize::cast_from(i * m + j)] = F::cast_from(acc.sqrt());
        }
    }
}

/// Large-tile pairwise kernel (64×64 outputs per workgroup,
/// 4×4 register blocking per thread, K-tiles of 16 staged in
/// shared memory, grouped block ordering for L2 reuse — the
/// Triton matmul recipe). Selected by the host launch for
/// problems with both dims ≥ 64; smaller problems use the
/// 16×16 kernel above. One public entry, no mode branching
/// for callers.
#[cube(launch)]
pub fn pairwise_distances_kernel64<F: Float>(
    a: &Tensor<F>,
    b: &Tensor<F>,
    out: &mut Tensor<F>,
    n: u32,
    m: u32,
    d: u32,
    #[define(F)] _dtype: ElemType,
) {
    let tid = UNIT_POS_X;
    let tx = tid % 16u32;
    let ty = tid / 16u32;

    let tiles_j = (m + 63u32) / 64u32;
    let tiles_i = (n + 63u32) / 64u32;
    let total = tiles_i * tiles_j;
    // Extra workgroups past the grid clamp to the last tile and
    // do not write; all flows must reach `sync_cube`.
    let cube_raw = u32::cast_from(CUBE_POS);
    let valid = cube_raw < total;
    let cube = if valid { cube_raw } else { total - 1u32 };
    // Grouped ordering (Triton GROUP_SIZE_M=8): super-group of
    // 8 tile rows, column-major inside the group, for L2 reuse
    // of staged A/B tiles across neighboring workgroups.
    let group_m = 8u32;
    let width = group_m * tiles_j;
    let group_id = cube / width;
    let in_group = cube % width;
    let remaining = tiles_i - group_id * group_m;
    let group_size = if remaining < group_m { remaining } else { group_m };
    let bi = group_id * group_m + in_group % group_size;
    let bj = in_group / group_size;
    let i0 = bi * 64u32;
    let j0 = bj * 64u32;

    let mut xs = Shared::<[f32]>::new_slice(1024usize); // [kk][i], 16×64
    let mut bs = Shared::<[f32]>::new_slice(1024usize); // [kk][j], 16×64
    let mut acc = Array::<f32>::new(16usize);
    #[unroll]
    for i in 0..16usize {
        acc[i] = 0.0f32;
    }

    let mut k0 = 0u32;
    while k0 < d {
        // Tile loading: 1024 elements / 256 threads = 4 per thread.
        // Consecutive threads load consecutive k (coalesced),
        // shared layout is [kk][l] for broadcast reads in compute.
        #[unroll]
        for s in 0..4u32 {
            let idx = tid + s * 256u32;
            let kk = idx % 16u32;
            let l = idx / 16u32;
            let c = k0 + kk;

            let row = i0 + l;
            let mut av = 0.0f32;
            if row < n && c < d {
                av = f32::cast_from(a[usize::cast_from(row * d + c)]);
            }
            xs[usize::cast_from(kk * 64u32 + l)] = av;

            let col = j0 + l;
            let mut bv = 0.0f32;
            if col < m && c < d {
                bv = f32::cast_from(b[usize::cast_from(col * d + c)]);
            }
            bs[usize::cast_from(kk * 64u32 + l)] = bv;
        }
        sync_cube();

        #[unroll]
        for kk in 0..16u32 {
            let base = kk * 64u32;
            let mut xa = Array::<f32>::new(4usize);
            let mut ba = Array::<f32>::new(4usize);
            #[unroll]
            for i in 0..4u32 {
                xa[i as usize] = xs[usize::cast_from(base + ty + i * 16u32)];
                ba[i as usize] = bs[usize::cast_from(base + tx + i * 16u32)];
            }
            #[unroll]
            for i in 0..4usize {
                #[unroll]
                for j in 0..4usize {
                    let diff = xa[i] - ba[j];
                    acc[i * 4usize + j] += diff * diff;
                }
            }
        }
        sync_cube();

        k0 += 16u32;
    }

    if valid {
        #[unroll]
        for i in 0..4u32 {
            let row = i0 + ty + i * 16u32;
            #[unroll]
            for j in 0..4u32 {
                let col = j0 + tx + j * 16u32;
                if row < n && col < m {
                    out[usize::cast_from(row * m + col)] =
                        F::cast_from(acc[(i * 4u32 + j) as usize].sqrt());
                }
            }
        }
    }
}

/// Output shape `[n, m]` for the fusion registration.
pub fn pairwise_out_shape(a: &Shape, b: &Shape) -> Shape {
    assert_eq!(a.num_dims(), 2, "pairwise_distances: a must be rank 2, got {a:?}");
    assert_eq!(b.num_dims(), 2, "pairwise_distances: b must be rank 2, got {b:?}");
    assert_eq!(a[1], b[1], "pairwise_distances: inner dims differ");
    Shape::new([a[0], b[0]])
}

/// Backend extension: fused pairwise distances.
#[backend_extension(Cube, Autodiff, Fusion: cfg(feature = "fusion"))]
pub trait PairwiseDistancesBackend: Backend {
    #[fusion(dtype = a, shape = pairwise_out_shape(a, b))]
    fn pairwise_distances(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

/// `true`, if the tensor lies on a CubeCL device (wgpu / CUDA / ROCm / cpu-runtime).
pub fn is_cube_device(device: &burn::tensor::Device) -> bool {
    device.identity().is_some()
}

/// Fresh-buffer copy of a CubeTensor (`t + 0`): the result never
/// aliases `t`'s buffer, which protects tile kernels from the
/// fusion allocator recycling a dead input's buffer as their
/// output buffer (in-place hazard between workgroups).
fn cube_fresh_copy(t: CubeTensor) -> CubeTensor {
    let zeros = CubeBackend::float_zeros(
        t.meta.shape().clone(),
        &t.device,
        t.dtype.into(),
    );
    CubeBackend::float_add(t, zeros)
}

impl PairwiseDistancesBackend for CubeBackend {
    fn pairwise_distances(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let dtype = a.dtype;
        // Force a fresh copy of `a`: under Burn's fusion backend
        // intermediate buffers are recycled aggressively, and the
        // output allocation can alias a dead input buffer — the
        // tile kernel would then overwrite input tiles other
        // workgroups still need (observed as nondeterministic
        // corruption in long executor graphs on wgpu). A private
        // copy (kept alive until launch) cannot be aliased.
        let a = into_contiguous(cube_fresh_copy(a));
        let b = into_contiguous(cube_fresh_copy(b));
        let (n, d) = (a.meta.shape().as_slice()[0], a.meta.shape().as_slice()[1]);
        let (m, d_b) = (b.meta.shape().as_slice()[0], b.meta.shape().as_slice()[1]);
        assert_eq!(d, d_b, "pairwise_distances: inner dims differ ({d} vs {d_b})");

        let shape = Shape::new([n, m]);
        let buffer = a.client.empty(n * m * dtype.size());
        let output = CubeTensor::new_contiguous(
            a.client.clone(),
            a.device.clone(),
            shape,
            buffer,
            dtype,
        );
        if n == 0 || m == 0 || d == 0 {
            return output;
        }
        // One kernel family, host-side tile selection by problem
        // size (cubek-style routine selection): 64×64 register-
        // blocked tiles for large problems, 16×16 for small ones
        // (more workgroups there). Callers see a single entry.
        if n >= 64 && m >= 64 {
            let tiles = ((n as u32).div_ceil(64) * (m as u32).div_ceil(64)).max(1);
            pairwise_distances_kernel64::launch(
                &output.client,
                CubeCount::Static(tiles, 1, 1),
                CubeDim::new_1d(THREADS),
                a.into_tensor_arg(),
                b.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                n as u32,
                m as u32,
                d as u32,
                dtype_to_storage_type(dtype),
            );
        } else {
            // One workgroup per 16×16 output tile (see kernel docs).
            let tiles = ((n as u32).div_ceil(16) * (m as u32).div_ceil(16)).max(1);
            let cube_dim = CubeDim::new_1d(THREADS);
            let cube_count = CubeCount::Static(tiles, 1, 1);
            pairwise_distances_kernel::launch(
                &output.client,
                cube_count,
                cube_dim,
                a.into_tensor_arg(),
                b.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                n as u32,
                m as u32,
                d as u32,
                dtype_to_storage_type(dtype),
            );
        }
        output
    }
}

impl<B: PairwiseDistancesBackend, C: CheckpointStrategy> PairwiseDistancesBackend
    for Autodiff<B, C>
{
    fn pairwise_distances(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct PairwiseBackward;

        impl<B: PairwiseDistancesBackend> Backward<B, 2> for PairwiseBackward {
            // (a_node, b_node, dist) — a/b values are checkpointed.
            type State = (NodeId, NodeId, FloatTensor<B>);

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_a, node_b] = ops.parents;
                let grad = grads.consume::<B>(&ops.node); // [n, m]
                let (a_id, b_id, dist) = ops.state;
                let a_val: FloatTensor<B> = checkpointer.retrieve_node_output(a_id);
                let b_val: FloatTensor<B> = checkpointer.retrieve_node_output(b_id);

                // w = g / max(dist, ε); ∂L/∂a = a·rowsum(w) − w·b,
                // ∂L/∂b = b·colsum(w) − wᵀ·a.
                let w = B::float_div(
                    grad.clone(),
                    B::float_clamp_min(dist.clone(), 1e-8f32.into()),
                );
                if let Some(node) = node_a {
                    let row_sum = B::float_expand(
                        B::float_sum_dim(w.clone(), 1),
                        a_val.shape().clone(),
                    );
                    let grad_a = B::float_sub(
                        B::float_mul(a_val.clone(), row_sum),
                        B::float_matmul(w.clone(), b_val.clone()),
                    );
                    grads.register::<B>(node.id, grad_a);
                }
                if let Some(node) = node_b {
                    let col_sum = B::float_expand(
                        B::float_sum_dim(w.clone(), 0),
                        b_val.shape().clone(),
                    );
                    let grad_b = B::float_sub(
                        B::float_mul(b_val.clone(), col_sum),
                        B::float_matmul(B::float_transpose(w), a_val.clone()),
                    );
                    grads.register::<B>(node.id, grad_b);
                }
            }
        }

        match PairwiseBackward
            .prepare::<C>([a.node(), b.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let a_id = prep.checkpoint(&a);
                let b_id = prep.checkpoint(&b);
                let dist = B::pairwise_distances(a.primitive().clone(), b.primitive().clone());
                prep.finish((a_id, b_id, dist.clone()), dist)
            }
            OpsKind::UnTracked(prep) => {
                let dist = B::pairwise_distances(a.into_primitive(), b.into_primitive());
                prep.finish(dist)
            }
        }
    }
}

/// Fused path over `Tensor<2>`. Works for plain and autodiff tensors.
pub fn pairwise_fused(a: BTensor<2>, b: BTensor<2>) -> BTensor<2> {
    BTensor::from_dispatch(Dispatch::pairwise_distances(
        a.into_dispatch(),
        b.into_dispatch(),
    ))
}

// ───────────────────── row_normalize ─────────────────────

/// Fused row normalization: one workgroup per row (the Triton
/// layernorm pattern) — strided coalesced loads, shared-memory
/// tree reduction for the row norm, second strided pass applies
/// `1/max(‖row‖, 1e-12)`. Accumulation in f32.
#[cube(launch)]
pub fn row_normalize_kernel<F: Float>(
    x: &Tensor<F>,
    out: &mut Tensor<F>,
    cols: u32,
    #[define(F)] _dtype: ElemType,
) {
    let row = u32::cast_from(CUBE_POS);
    let tid = UNIT_POS_X;

    // Two strided passes over global memory.
    let mut partial = 0.0f32;
    let mut c = tid;
    while c < cols {
        let v = f32::cast_from(x[usize::cast_from(row * cols + c)]);
        partial += v * v;
        c += 256u32;
    }
    let mut red = Shared::<[f32]>::new_slice(256usize);
    red[usize::cast_from(tid)] = partial;
    sync_cube();
    let mut stride = 128u32;
    while stride > 0 {
        if tid < stride {
            red[usize::cast_from(tid)] += red[usize::cast_from(tid + stride)];
        }
        sync_cube();
        stride /= 2u32;
    }
    let inv = 1.0f32 / red[0usize].sqrt().max(1e-12f32);

    let mut c = tid;
    while c < cols {
        let v = f32::cast_from(x[usize::cast_from(row * cols + c)]);
        out[usize::cast_from(row * cols + c)] = F::cast_from(v * inv);
        c += 256u32;
    }
}

/// Backend extension: fused row normalization. Inference-only
/// (like quant matmul): no Autodiff impl — callers normalize
/// weights/directions, which never require grad.
#[backend_extension(Cube, Fusion: cfg(feature = "fusion"))]
pub trait RowNormalizeBackend: Backend {
    #[fusion(dtype = x, shape = x)]
    fn row_normalize(x: FloatTensor<Self>) -> FloatTensor<Self>;
}

impl RowNormalizeBackend for CubeBackend {
    fn row_normalize(x: FloatTensor<Self>) -> FloatTensor<Self> {
        let dtype = x.dtype;
        let x = into_contiguous(x);
        let (rows, cols) = (x.meta.shape().as_slice()[0], x.meta.shape().as_slice()[1]);
        let shape = Shape::new([rows, cols]);
        let buffer = x.client.empty(rows * cols * dtype.size());
        let output = CubeTensor::new_contiguous(
            x.client.clone(),
            x.device.clone(),
            shape,
            buffer,
            dtype,
        );
        if rows == 0 || cols == 0 {
            return output;
        }
        row_normalize_kernel::launch(
            &output.client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(256),
            x.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            cols as u32,
            dtype_to_storage_type(dtype),
        );
        output
    }
}

/// Fused path over `Tensor<2>` (plain tensors; see trait docs).
pub fn row_normalize_fused(x: BTensor<2>) -> BTensor<2> {
    BTensor::from_dispatch(Dispatch::row_normalize(x.into_dispatch()))
}

// ───────────────────── safe matmul ─────────────────────

/// Tiled dense matmul kernel: `out[i,j] = Σ_k a[i,k]·b[k,j]`,
/// 16×16 output tiles per workgroup, K-tiles of 32 staged in
/// shared memory, f32 accumulation. Exists because some cubek
/// matmul tile configurations silently return wrong results on
/// wgpu devices for certain shapes (verified against CPU
/// reference); this kernel's tile math is shape-independent and
/// is the single matmul path for CubeCL devices in
/// `neo-parrhesia` (one launch per matmul, no caller branching).
#[cube(launch)]
pub fn matmul_kernel<F: Float>(
    a: &Tensor<F>,
    b: &Tensor<F>,
    out: &mut Tensor<F>,
    m: u32,
    n: u32,
    k: u32,
    #[define(F)] _dtype: ElemType,
) {
    let tid = UNIT_POS_X;
    let tx = tid % 16u32; // column (j) inside tile
    let ty = tid / 16u32; // row (i) inside tile

    let tiles_j = (n + 15u32) / 16u32;
    let total = ((m + 15u32) / 16u32) * tiles_j;
    // Extra workgroups past the grid clamp to the last tile and do
    // not write; all flows must reach `sync_cube`.
    let cube_raw = u32::cast_from(CUBE_POS);
    let valid = cube_raw < total;
    let cube = if valid { cube_raw } else { total - 1u32 };
    let i0 = (cube / tiles_j) * 16u32;
    let j0 = (cube % tiles_j) * 16u32;

    let mut a_s = Shared::<[f32]>::new_slice(512usize); // [kk][i], 32×16
    let mut b_s = Shared::<[f32]>::new_slice(512usize); // [kk][j], 32×16
    let mut acc = 0.0f32;

    let mut k0 = 0u32;
    while k0 < k {
        #[unroll]
        for s in 0..2u32 {
            let idx = tid + s * 256u32;
            let kk = idx / 16u32;
            let l = idx % 16u32;
            let c = k0 + kk;

            let row = i0 + l;
            let mut av = 0.0f32;
            if row < m && c < k {
                av = f32::cast_from(a[usize::cast_from(row * k + c)]);
            }
            a_s[usize::cast_from(kk * 16u32 + l)] = av;

            let col = j0 + l;
            let mut bv = 0.0f32;
            if col < n && c < k {
                bv = f32::cast_from(b[usize::cast_from(c * n + col)]);
            }
            b_s[usize::cast_from(kk * 16u32 + l)] = bv;
        }
        sync_cube();

        #[unroll]
        for kk in 0..32u32 {
            acc += a_s[usize::cast_from(kk * 16u32 + ty)] * b_s[usize::cast_from(kk * 16u32 + tx)];
        }
        sync_cube();

        k0 += 32u32;
    }

    if valid {
        let i = i0 + ty;
        let j = j0 + tx;
        if i < m && j < n {
            out[usize::cast_from(i * n + j)] = F::cast_from(acc);
        }
    }
}

/// Output shape `[m, n]` for the fusion registration.
pub fn matmul_out_shape(a: &Shape, b: &Shape) -> Shape {
    assert_eq!(a.num_dims(), 2, "safe_matmul: a must be rank 2, got {a:?}");
    assert_eq!(b.num_dims(), 2, "safe_matmul: b must be rank 2, got {b:?}");
    assert_eq!(a[1], b[0], "safe_matmul: inner dims differ");
    Shape::new([a[0], b[1]])
}

/// Backend extension: tiled matmul (see kernel docs for why this
/// replaces cubek matmul on CubeCL devices).
#[backend_extension(Cube, Autodiff, Fusion: cfg(feature = "fusion"))]
pub trait SafeMatmulBackend: Backend {
    #[fusion(dtype = a, shape = matmul_out_shape(a, b))]
    fn safe_matmul(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
    ) -> FloatTensor<Self>;
}

impl SafeMatmulBackend for CubeBackend {
    fn safe_matmul(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        let dtype = a.dtype;
        // See pairwise_distances: force private copies of both
        // inputs so a recycled output buffer can never alias an
        // input this kernel still reads tile-wise.
        let a = into_contiguous(cube_fresh_copy(a));
        let b = into_contiguous(cube_fresh_copy(b));
        let (m, k) = (a.meta.shape().as_slice()[0], a.meta.shape().as_slice()[1]);
        let (k_b, n) = (b.meta.shape().as_slice()[0], b.meta.shape().as_slice()[1]);
        assert_eq!(k, k_b, "safe_matmul: inner dims differ ({k} vs {k_b})");

        let shape = Shape::new([m, n]);
        let buffer = a.client.empty(m * n * dtype.size());
        let output = CubeTensor::new_contiguous(
            a.client.clone(),
            a.device.clone(),
            shape,
            buffer,
            dtype,
        );
        if m == 0 || n == 0 {
            return output;
        }
        let tiles = ((m as u32).div_ceil(16) * (n as u32).div_ceil(16)).max(1);
        matmul_kernel::launch(
            &output.client,
            CubeCount::Static(tiles, 1, 1),
            CubeDim::new_1d(THREADS),
            a.into_tensor_arg(),
            b.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            m as u32,
            n as u32,
            k as u32,
            dtype_to_storage_type(dtype),
        );
        output
    }
}

impl<B: SafeMatmulBackend, C: CheckpointStrategy> SafeMatmulBackend
    for Autodiff<B, C>
{
    fn safe_matmul(
        a: FloatTensor<Self>,
        b: FloatTensor<Self>,
    ) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct MatmulBackward;

        impl<B: SafeMatmulBackend> Backward<B, 2> for MatmulBackward {
            // (a_node, b_node) — a/b values are checkpointed.
            type State = (NodeId, NodeId);

            fn backward(
                self,
                ops: Ops<Self::State, 2>,
                grads: &mut Gradients,
                checkpointer: &mut Checkpointer,
            ) {
                let [node_a, node_b] = ops.parents;
                let grad = grads.consume::<B>(&ops.node); // [m, n]
                let (a_id, b_id) = ops.state;
                if let Some(node) = node_a {
                    let b_val: FloatTensor<B> = checkpointer.retrieve_node_output(b_id);
                    let grad_a = B::safe_matmul(grad.clone(), B::float_transpose(b_val));
                    grads.register::<B>(node.id, grad_a);
                }
                if let Some(node) = node_b {
                    let a_val: FloatTensor<B> = checkpointer.retrieve_node_output(a_id);
                    let grad_b = B::safe_matmul(B::float_transpose(a_val), grad.clone());
                    grads.register::<B>(node.id, grad_b);
                }
            }
        }

        match MatmulBackward
            .prepare::<C>([a.node(), b.node()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(mut prep) => {
                let a_id = prep.checkpoint(&a);
                let b_id = prep.checkpoint(&b);
                let out = B::safe_matmul(a.primitive().clone(), b.primitive().clone());
                prep.finish((a_id, b_id), out)
            }
            OpsKind::UnTracked(prep) => {
                let out = B::safe_matmul(a.into_primitive(), b.into_primitive());
                prep.finish(out)
            }
        }
    }
}

/// Fused path over `Tensor<2>`. Works for plain and autodiff tensors.
pub fn matmul_fused(a: BTensor<2>, b: BTensor<2>) -> BTensor<2> {
    BTensor::from_dispatch(Dispatch::safe_matmul(
        a.into_dispatch(),
        b.into_dispatch(),
    ))
}

#[cfg(test)]
mod gpu_tests {
    use super::super::{pairwise_distances_reference, row_normalize, row_normalize_reference};
    use super::*;
    use burn::tensor::TensorData;

    fn device() -> burn::tensor::Device {
        #[cfg(feature = "cuda")]
        return burn::tensor::Device::cuda(0usize);
        #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
        return burn::tensor::Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
        #[cfg(all(feature = "rocm", not(any(feature = "cuda", feature = "wgpu"))))]
        return burn::tensor::Device::rocm(0usize);
    }

    fn t2(v: Vec<f32>, shape: [usize; 2], d: &burn::tensor::Device) -> BTensor<2> {
        BTensor::from_data(TensorData::new(v, shape), d)
    }

    #[test]
    fn gpu_pairwise_matches_reference_and_gradients() {
        let d = device();
        let a_data = vec![1.0f32, 0.0, 0.0, 2.0, 3.0, 4.0];
        let b_data = vec![0.0f32, 0.0, 3.5, 4.0];
        let got = pairwise_fused(t2(a_data.clone(), [3, 2], &d), t2(b_data.clone(), [2, 2], &d));
        let want = pairwise_distances_reference(
            &t2(a_data.clone(), [3, 2], &d),
            &t2(b_data.clone(), [2, 2], &d),
        );
        let got_v = got.into_data().try_to_vec::<f32>().unwrap();
        let want_v = want.into_data().try_to_vec::<f32>().unwrap();
        for (g, w) in got_v.iter().zip(&want_v) {
            assert!((g - w).abs() < 1e-4, "gpu={g} ref={w}");
        }

        // Autodiff: grad wrt a through the fused kernel's backward
        // must match the reference op graph's gradient.
        fn run(fused: bool, a_data: &[f32], b_data: &[f32], d: &burn::tensor::Device) -> Vec<f32> {
            let da = d.clone().autodiff();
            let a = t2(a_data.to_vec(), [3, 2], &da).require_grad();
            let b = t2(b_data.to_vec(), [2, 2], &da);
            let dists = if fused {
                pairwise_fused(a.clone(), b.clone())
            } else {
                pairwise_distances_reference(&a, &b)
            };
            let loss = dists.sum();
            let grads = loss.backward();
            a.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap()
        }
        let ga = run(true, &a_data, &b_data, &d);
        let gb = run(false, &a_data, &b_data, &d);
        for (g, w) in ga.iter().zip(&gb) {
            assert!((g - w).abs() < 1e-3, "grad gpu={g} ref={w}");
        }
    }

    #[test]
    fn gpu_pairwise_large_ragged_matches_reference() {
        // ≥64 both dims: exercises the 64×64 register-blocked kernel
        // with grouped ordering and ragged edges (130×70, d=40).
        let d = device();
        let (n, m, dd) = (130usize, 70usize, 40usize);
        let mk = |seed: u32, count: usize| -> Vec<f32> {
            let mut x = seed;
            (0..count)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5
                })
                .collect()
        };
        let a = t2(mk(7, n * dd), [n, dd], &d);
        let b = t2(mk(13, m * dd), [m, dd], &d);
        let got = pairwise_fused(a.clone(), b.clone());
        let want = pairwise_distances_reference(&a, &b);
        let got_v = got.into_data().try_to_vec::<f32>().unwrap();
        let want_v = want.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(got_v.len(), n * m);
        for (g, w) in got_v.iter().zip(&want_v) {
            assert!((g - w).abs() < 1e-3, "gpu={g} ref={w}");
        }
    }

    #[test]
    fn gpu_row_normalize_matches_reference() {
        let d = device();
        // Odd shape: 37 rows × 130 cols (not multiples of 256/64).
        let mut x = 3u32;
        let data: Vec<f32> = (0..37 * 130)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                ((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5
            })
            .collect();
        let t = t2(data, [37, 130], &d);
        let got = row_normalize(t.clone());
        let want = row_normalize_reference(t);
        let got_v = got.into_data().try_to_vec::<f32>().unwrap();
        let want_v = want.into_data().try_to_vec::<f32>().unwrap();
        for (g, w) in got_v.iter().zip(&want_v) {
            assert!((g - w).abs() < 1e-5, "gpu={g} ref={w}");
        }
    }

    #[test]
    fn gpu_safe_matmul_matches_host_reference() {
        // Shapes where cubek matmul diverges on wgpu (26×64×26,
        // 128×128×128) plus ragged and lm-head-like shapes, and a
        // transposed RHS (linear-layer orientation).
        let d = device();
        let mk = |seed: u32, count: usize| -> Vec<f32> {
            let mut x = seed;
            (0..count)
                .map(|_| {
                    x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5
                })
                .collect()
        };
        for (m, k, n) in [(26usize, 64usize, 26usize), (1, 896, 257), (37, 130, 91), (128, 128, 128), (26, 896, 4864)] {
            let ad = mk(7, m * k);
            let bd = mk(13, k * n);
            let a = t2(ad.clone(), [m, k], &d);
            let b = t2(bd.clone(), [k, n], &d);
            let got = matmul_fused(a.clone(), b.clone())
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            for i in 0..m {
                for j in 0..n {
                    let expect: f32 = (0..k).map(|kk| ad[i * k + kk] * bd[kk * n + j]).sum();
                    let g = got[i * n + j];
                    assert!((g - expect).abs() < 1e-3, "shape {m}x{k}x{n} at ({i},{j}): gpu={g} ref={expect}");
                }
            }
            // transposed RHS path: a @ W^T, W [n, k] host-built so
            // W^T[j] picks bd's columns — exercises the view/contiguous
            // handling of a transposed operand.
            let mut wdata = vec![0f32; n * k];
            for j in 0..n {
                for kk in 0..k {
                    wdata[j * k + kk] = bd[kk * n + j];
                }
            }
            let w = t2(wdata, [n, k], &d).transpose();
            let got_t = matmul_fused(a.clone(), w)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            for i in 0..m.min(3) {
                for j in 0..n.min(5) {
                    let expect: f32 = (0..k).map(|kk| ad[i * k + kk] * bd[kk * n + j]).sum();
                    let g = got_t[i * n + j];
                    assert!((g - expect).abs() < 1e-3, "transposed shape {m}x{k}x{n} at ({i},{j}): gpu={g} ref={expect}");
                }
            }
        }
    }

    #[test]
    fn gpu_safe_matmul_backward_matches_reference() {
        let d = device();
        let (m, k, n) = (5usize, 7usize, 3usize);
        let ad: Vec<f32> = (0..m * k).map(|i| (i as f32 - 10.0) * 0.1).collect();
        let bd: Vec<f32> = (0..k * n).map(|i| (i as f32 - 8.0) * 0.1).collect();
        let da = d.clone().autodiff();
        let a = t2(ad.clone(), [m, k], &da).require_grad();
        let b = t2(bd.clone(), [k, n], &da).require_grad();
        let loss = matmul_fused(a.clone(), b.clone()).sum();
        let grads = loss.backward();
        let ga = a.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap();
        // dL/da[i,kk] = sum_j b[kk,j] = row sums of b over j
        for i in 0..m {
            for kk in 0..k {
                let expect: f32 = (0..n).map(|j| bd[kk * n + j]).sum();
                assert!((ga[i * k + kk] - expect).abs() < 1e-4, "grad_a ({i},{kk})");
            }
        }
        let gb = b.grad(&grads).unwrap().into_data().try_to_vec::<f32>().unwrap();
        // dL/db[kk,j] = sum_i a[i,kk]
        for kk in 0..k {
            for j in 0..n {
                let expect: f32 = (0..m).map(|i| ad[i * k + kk]).sum();
                assert!((gb[kk * n + j] - expect).abs() < 1e-4, "grad_b ({kk},{j})");
            }
        }
    }
}
