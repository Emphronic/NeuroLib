//! Directional ablation ("abliteration") — Heretic's classic
//! modifier, faithfully:
//!
//! ```text
//! ΔW = -λ · v · (vᵀ W)        (LoRA: A = vᵀW, B = -λv, rank 1)
//! ```
//!
//! applied per target projection (`attn.o_proj`, `mlp.down_proj`)
//! with a per-layer weight from the linear kernel
//! ([`WeightDistribution`]). The direction `v` is the unit refusal
//! direction ([`crate::direction`]), either per-layer or one global
//! direction interpolated between neighbouring layers.
//!
//! Row-normalization modes (Heretic `RowNormalization`):
//! * `None` — adapter computed against the raw weight;
//! * `Pre` — against the row-normalized weight, with the adapter
//!   rescaled by the original row norms so it applies to the raw
//!   weight;
//! * `Full` (default upstream) — after the edit, rows are
//!   renormalized to their original magnitudes (MPOA-style), and
//!   the resulting dense delta is approximated by a rank-`r` LoRA
//!   via randomized SVD. Base weights are never modified: the
//!   result is a [`LoraAdapter`] (PEFT-compatible export), or
//!   merged on demand by the caller.
//!
//! All dense math runs as Burn tensor ops (cubek matmuls on GPU
//! devices); only the small Gram eigendecomposition and the
//! Gram-Schmidt orthonormalization stay on the host in f64.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use burn::tensor::{Tensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::direction::{WeightDistribution, direction_at};
use crate::error::{ParrhesiaError, Result};
use crate::weights::WeightStore;

// ---------------------------------------------------------------------
// Settings / parameters (upstream names, for config compatibility)
// ---------------------------------------------------------------------

/// How row normalization is applied (Heretic `RowNormalization`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RowNormalization {
    /// No normalization: adapter against the raw weight.
    None,
    /// Adapter computed against row-normalized weights, rescaled
    /// to apply to the raw weight.
    Pre,
    /// Row magnitudes restored after the edit; dense delta is
    /// approximated by a low-rank adapter (default).
    #[default]
    Full,
}

/// Modifier settings (upstream `[modifier.Abliteration]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbliterationSettings {
    /// Orthogonalize directions against the good mean first
    /// ("projected abliteration").
    #[serde(default = "default_true")]
    pub orthogonalize_direction: bool,
    /// Row-normalization mode.
    #[serde(default)]
    pub row_normalization: RowNormalization,
    /// LoRA rank used to approximate the delta under `Full`.
    #[serde(default = "default_full_rank")]
    pub full_normalization_lora_rank: usize,
    /// Symmetric winsorization quantile for residual means
    /// (`1.0` disables).
    #[serde(default = "default_one")]
    pub winsorization_quantile: f64,
}

fn default_true() -> bool {
    true
}
fn default_full_rank() -> usize {
    3
}
fn default_one() -> f64 {
    1.0
}

impl Default for AbliterationSettings {
    fn default() -> Self {
        Self {
            orthogonalize_direction: true,
            row_normalization: RowNormalization::Full,
            full_normalization_lora_rank: 3,
            winsorization_quantile: 1.0,
        }
    }
}

/// One trial's ablation parameters (upstream `Parameters`):
/// a global direction index (fractional layer, `None` = per-layer)
/// and a weight kernel per component.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbliterationParameters {
    /// Global direction position (0-based layer, fractional);
    /// `None` selects per-layer directions.
    pub direction_index: Option<f64>,
    /// Weight kernel per component (`attn.o_proj`, `mlp.down_proj`).
    pub weight_distributions: BTreeMap<String, WeightDistribution>,
}

impl AbliterationParameters {
    /// Weight of `component` at `layer` (0 if the component is not
    /// parameterized — unlisted components are never edited).
    pub fn weight_at(&self, component: &str, layer: usize) -> f64 {
        self.weight_distributions
            .get(component)
            .map(|wd| wd.weight_at(layer))
            .unwrap_or(0.0)
    }
}

// ---------------------------------------------------------------------
// LoRA adapter
// ---------------------------------------------------------------------

/// One edited projection's LoRA delta: effective weight change is
/// `(alpha / r) · B @ A`, exactly PEFT's convention.
#[derive(Debug, Clone)]
pub struct LoraEntry {
    /// Down-projection `A` `[r, in_features]`.
    pub a: Tensor<2>,
    /// Up-projection `B` `[out_features, r]`.
    pub b: Tensor<2>,
    /// PEFT `lora_alpha` for this entry's adapter.
    pub alpha: f64,
}

impl LoraEntry {
    /// Rank `r`.
    pub fn rank(&self) -> usize {
        self.a.dims()[0]
    }

    /// PEFT scaling `alpha / r`.
    pub fn scaling(&self) -> f64 {
        let r = self.rank();
        if r == 0 {
            0.0
        } else {
            self.alpha / r as f64
        }
    }

    /// Dense delta `(alpha/r) · B @ A` `[out, in]`.
    pub fn delta(&self) -> Result<Tensor<2>> {
        Ok(crate::matmul::matmul(&self.b, &self.a).mul_scalar(self.scaling()))
    }
}

/// A complete abliteration adapter: tensor name → delta factors.
/// Base weights are untouched; merge or export explicitly.
#[derive(Debug, Clone, Default)]
pub struct LoraAdapter {
    /// Checkpoint tensor name (`...o_proj.weight`) → factors.
    pub entries: BTreeMap<String, LoraEntry>,
}

impl LoraAdapter {
    /// Number of edited projections.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the adapter edits nothing.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Max rank over entries (PEFT config `r`).
    pub fn rank(&self) -> usize {
        self.entries.values().map(|e| e.rank()).max().unwrap_or(0)
    }

    /// PEFT `lora_alpha` (all our entries share `scaling == 1`, so
    /// alpha == rank of the adapter config).
    pub fn alpha(&self) -> f64 {
        let r = self.rank();
        if r == 0 {
            1.0
        } else {
            self.entries
                .values()
                .next()
                .map(|e| e.alpha)
                .unwrap_or(r as f64)
        }
    }

    /// PEFT module paths targeted by this adapter, sorted.
    pub fn target_modules(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .entries
            .keys()
            .map(|k| k.strip_suffix(".weight").unwrap_or(k).to_string())
            .collect();
        v.sort();
        v
    }

    /// Tensors in PEFT `adapter_model.safetensors` naming:
    /// `base_model.model.{module_path}.lora_{A,B}.default.weight`.
    pub fn export_tensors(&self) -> HashMap<String, Tensor<2>> {
        let mut out = HashMap::new();
        for (name, e) in &self.entries {
            let module = name.strip_suffix(".weight").unwrap_or(name);
            out.insert(
                format!("base_model.model.{module}.lora_A.default.weight"),
                e.a.clone(),
            );
            out.insert(
                format!("base_model.model.{module}.lora_B.default.weight"),
                e.b.clone(),
            );
        }
        out
    }

    /// `adapter_config.json` contents (PEFT `LoraConfig` subset).
    pub fn config_json(&self) -> serde_json::Value {
        serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": self.rank(),
            "lora_alpha": self.alpha(),
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": self.target_modules(),
        })
    }

    /// Write a PEFT adapter folder: `adapter_model.safetensors`
    /// (F32) + `adapter_config.json`.
    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(|e| ParrhesiaError::Io {
            path: dir.display().to_string(),
            source: e,
        })?;
        let tensors = self.export_tensors();
        let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
        for (name, t) in &tensors {
            shapes.insert(name.clone(), t.dims().to_vec());
        }
        WeightStore::save_tensors(&dir.join("adapter_model.safetensors"), &tensors, &shapes)?;
        let cfg = serde_json::to_string_pretty(&self.config_json()).map_err(|e| {
            ParrhesiaError::Serialize {
                path: dir.join("adapter_config.json").display().to_string(),
                detail: e.to_string(),
            }
        })?;
        std::fs::write(dir.join("adapter_config.json"), cfg).map_err(|e| ParrhesiaError::Io {
            path: dir.join("adapter_config.json").display().to_string(),
            source: e,
        })?;
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Core delta computation
// ---------------------------------------------------------------------

fn row_norms(w: &Tensor<2>) -> Tensor<2> {
    w.clone().mul(w.clone()).sum_dim(1).sqrt()
}

fn normalize_rows_dim1(w: &Tensor<2>) -> Tensor<2> {
    let n = row_norms(w).clamp_min(1e-12f32);
    w.clone().div(n)
}

/// LoRA delta for one projection: `ΔW = -λ · v · (vᵀW)` under the
/// configured row-normalization mode (see module docs).
/// `v` must be unit-norm with length `out_features`.
pub fn lora_delta(
    weight: &Tensor<2>,
    v: &Tensor<1>,
    lambda: f64,
    settings: &AbliterationSettings,
    seed: u64,
) -> Result<LoraEntry> {
    let w = weight.clone();
    let out_f = w.dims()[0];
    if v.dims()[0] != out_f {
        return Err(ParrhesiaError::InvalidConfig(format!(
            "lora_delta: direction length {} != out_features {out_f}",
            v.dims()[0]
        )));
    }
    let v_row = v.clone().reshape([1, out_f]);
    let neg_v = v.clone().mul_scalar(-lambda);
    match settings.row_normalization {
        RowNormalization::None => {
            let a = crate::matmul::matmul(&v_row, &w);
            Ok(LoraEntry {
                b: neg_v.reshape([out_f, 1]),
                a,
                alpha: 1.0,
            })
        }
        RowNormalization::Pre => {
            let norms = row_norms(&w);
            let wn = normalize_rows_dim1(&w);
            let a = crate::matmul::matmul(&v_row, &wn);
            let b = norms.mul(neg_v.reshape([out_f, 1]));
            Ok(LoraEntry { b, a, alpha: 1.0 })
        }
        RowNormalization::Full => {
            let norms = row_norms(&w);
            let wn = normalize_rows_dim1(&w);
            let a_row = crate::matmul::matmul(&v_row, &wn);
            let b_col = neg_v.reshape([out_f, 1]);
            // W' = normalize_rows(Wn + B A) * norms ; delta = W' - W
            let edited = wn + crate::matmul::matmul(&b_col, &a_row);
            let restored = normalize_rows_dim1(&edited) * norms;
            let delta = restored - w.clone();
            let rank = settings.full_normalization_lora_rank.max(1);
            let (u, s, vh) = randomized_lowrank_svd(&delta, rank, seed)?;
            let sqrt_s: Vec<f32> = s.iter().map(|x| x.sqrt() as f32).collect();
            let sqrt_t = Tensor::from_data(
                TensorData::new(sqrt_s.clone(), [1, s.len()]),
                &delta.device(),
            );
            let b = u * sqrt_t.clone();
            let a = vh * sqrt_t.transpose();
            Ok(LoraEntry {
                b,
                a,
                alpha: rank as f64,
            })
        }
    }
}

/// Apply abliteration parameters to every targeted projection of
/// the store, producing a LoRA adapter (base weights untouched).
///
/// `directions` are the per-layer unit directions `[layers+1, hidden]`
/// (row 0 = embedding row, Heretic convention). `layer_range`
/// optionally restricts which layers are edited at all.
pub fn apply_ablation(
    store: &WeightStore,
    directions: &Tensor<2>,
    params: &AbliterationParameters,
    settings: &AbliterationSettings,
    layer_range: Option<(usize, usize)>,
    seed: u64,
) -> Result<LoraAdapter> {
    let hidden = directions.dims()[1];
    let global_dir: Option<Tensor<1>> = match params.direction_index {
        Some(idx) => Some(direction_at(directions, idx + 1.0)?),
        None => None,
    };
    let mut entries = BTreeMap::new();
    for target in store.target_modules() {
        if let Some((lo, hi)) = layer_range
            && (target.layer < lo || target.layer >= hi)
        {
            continue;
        }
        let lambda = params.weight_at(&target.component, target.layer);
        if lambda == 0.0 {
            continue;
        }
        let v: Tensor<1> = match &global_dir {
            Some(g) => g.clone(),
            None => directions
                .clone()
                .slice([target.layer + 1..target.layer + 2, 0..hidden])
                .reshape([hidden]),
        };
        let w = store.get(&target.tensor_name)?;
        let entry = lora_delta(&w, &v, lambda, settings, seed)?;
        entries.insert(target.tensor_name.clone(), entry);
    }
    Ok(LoraAdapter { entries })
}

// ---------------------------------------------------------------------
// Randomized low-rank SVD (for FULL row normalization)
// ---------------------------------------------------------------------

fn host_f32(t: &Tensor<2>) -> Vec<f32> {
    t.clone().into_data().try_to_vec::<f32>().unwrap_or_default()
}

fn host_f64_rows(t: &Tensor<2>) -> Vec<Vec<f64>> {
    let dims = t.dims();
    let flat = host_f32(t);
    flat.chunks_exact(dims[1])
        .map(|c| c.iter().map(|v| *v as f64).collect())
        .collect()
}

/// Rank-`r` approximation `(U, S, Vh)` of a dense delta matrix via
/// the randomized range finder (Halko et al.), with power
/// iterations — the deterministic analogue of PyTorch's
/// `svd_lowrank` Heretic uses, seeded for reproducibility.
/// All large matmuls run as Burn ops on the tensor's device
/// (cubek on GPU); only the small Gram eigendecomposition and the
/// orthonormalization run on the host in f64.
/// `U` is `[out, r]` with orthonormal columns, `S` descending
/// singular values, `Vh` is `[r, in]`.
pub fn randomized_lowrank_svd(
    w: &Tensor<2>,
    rank: usize,
    seed: u64,
) -> Result<(Tensor<2>, Vec<f64>, Tensor<2>)> {
    let (out_f, in_f) = (w.dims()[0], w.dims()[1]);
    let dev = w.device();
    let q = (2 * rank + 4).min(out_f.min(in_f));
    let r = rank.min(q);

    // Gaussian sketch Ω [in, q] (Box-Muller, seeded).
    let omega = Tensor::from_data(
        TensorData::new(normal_vector(in_f * q, seed), [in_f, q]),
        &dev,
    );
    let mut y = crate::matmul::matmul(&w, &omega); // [out, q]
    for _ in 0..6 {
        // Y <- W (Wᵀ Y): power iteration on W Wᵀ, rescaled each
        // step so magnitudes stay O(1).
        let wt = w.clone().transpose();
        let z = crate::matmul::matmul(&wt, &y);
        y = crate::matmul::matmul(&w, &z);
        let m = host_f32(&y).iter().fold(0f32, |m, v| m.max(v.abs()));
        if m > 0.0 {
            y = y.mul_scalar(1.0 / m as f64);
        }
    }
    // Orthonormalize Y's columns in f64 (see gram_schmidt_columns).
    let y_host = host_f64_rows(&y);
    let q_cols = gram_schmidt_columns(&y_host, out_f, q);
    let mut q_data = vec![0f32; out_f * q];
    for (j, col) in q_cols.iter().enumerate() {
        for i in 0..out_f {
            q_data[i * q + j] = col[i];
        }
    }
    let q_t = Tensor::from_data(TensorData::new(q_data, [out_f, q]), &dev);
    // B = QᵀW [q, in]; small Gram matrix G = B Bᵀ [q, q] eigendecomposed.
    let qt = q_t.clone().transpose();
    let b = crate::matmul::matmul(&qt, &w);
    let g = crate::matmul::matmul_bt(&b, &b);
    let g_host = host_f64_rows(&g);
    let (eigvals, eigvecs) = jacobi_eigh(&g_host);
    let mut order: Vec<usize> = (0..q).collect();
    order.sort_by(|&a, &bb| {
        eigvals[bb]
            .partial_cmp(&eigvals[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let s: Vec<f64> = order[..r]
        .iter()
        .map(|&i| eigvals[i].max(0.0).sqrt())
        .collect();
    // Ū [q, r]: selected eigenvectors as columns.
    let mut u_data = vec![0f32; q * r];
    for (jj, &col_idx) in order[..r].iter().enumerate() {
        for i in 0..q {
            u_data[i * r + jj] = eigvecs[i][col_idx] as f32;
        }
    }
    let u_tilde = Tensor::from_data(TensorData::new(u_data, [q, r]), &dev);
    let u = crate::matmul::matmul(&q_t, &u_tilde); // [out, r]
    // Vh = diag(1/σ) Ūᵀ B, row-scaled on the host.
    let ut = u_tilde.clone().transpose();
    let mut vh_host = host_f64_rows(&crate::matmul::matmul(&ut, &b));
    for j in 0..r {
        let sigma = s[j];
        let scale = if sigma > 1e-12 { 1.0 / sigma } else { 0.0 };
        for v in &mut vh_host[j] {
            *v *= scale;
        }
    }
    let vh_flat: Vec<f32> = vh_host.iter().flatten().map(|v| *v as f32).collect();
    let vh = Tensor::from_data(TensorData::new(vh_flat, [r, in_f]), &dev);
    Ok((u, s, vh))
}

/// Deterministic standard-normal vector (Box-Muller over a seeded
/// SplitMix64 stream — no external RNG state, reproducible).
pub(crate) fn normal_vector(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = ((next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
        let u2 = (next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let rad = (-2.0 * u1.ln()).sqrt();
        out.push((rad * (2.0 * std::f64::consts::PI * u2).cos()) as f32);
        if out.len() < n {
            out.push((rad * (2.0 * std::f64::consts::PI * u2).sin()) as f32);
        }
    }
    out
}

/// Modified Gram-Schmidt over the columns of a row-major `[rows, cols]`
/// host matrix, in f64 (see the call site for why f32 is not enough
/// after power iterations). Columns whose residual norm is below
/// `1e-10` of the original column norm become zero (they carry no
/// range information beyond rounding noise).
fn gram_schmidt_columns(mat: &[Vec<f64>], rows: usize, cols: usize) -> Vec<Vec<f32>> {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for j in 0..cols {
        let orig_norm: f64 = (0..rows).map(|i| mat[i][j] * mat[i][j]).sum::<f64>().sqrt();
        let mut v: Vec<f64> = (0..rows).map(|i| mat[i][j]).collect();
        for q in &basis {
            let dot: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
            for i in 0..rows {
                v[i] -= dot * q[i];
            }
        }
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-10 * orig_norm && norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        } else {
            for x in &mut v {
                *x = 0.0;
            }
        }
        basis.push(v);
    }
    basis
        .into_iter()
        .map(|col| col.into_iter().map(|x| x as f32).collect())
        .collect()
}

/// Cyclic Jacobi eigendecomposition of a symmetric matrix.
/// Returns `(eigenvalues, V)` with eigenvectors as **columns** of `V`.
fn jacobi_eigh(a_in: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a_in.len();
    let mut a: Vec<Vec<f64>> = a_in.to_vec();
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    for _ in 0..100 {
        // Off-diagonal Frobenius norm.
        let mut off = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                off += a[i][j] * a[i][j];
            }
        }
        if off < 1e-24 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                if a[p][q].abs() < 1e-15 {
                    continue;
                }
                // φ = (a_pp − a_qq) / (2 a_pq); t = s/c is the small
                // root of t² − 2φt − 1 = 0, which annihilates a[p][q]
                // for the J = [[c, s], [-s, c]] convention used below
                // (a'_pq = sc(a_pp−a_qq) + (c²−s²)a_pq).
                let phi = 0.5 * (a[p][p] - a[q][q]) / a[p][q];
                let t = if phi.abs() < 1e-15 {
                    -1.0
                } else {
                    -phi.signum() / (phi.abs() + (phi * phi + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p][k];
                    let aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let eigvals: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    (eigvals, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn t2(data: Vec<f32>, shape: [usize; 2]) -> Tensor<2> {
        Tensor::from_data(TensorData::new(data, shape), &Device::flex())
    }
    fn t1(data: Vec<f32>) -> Tensor<1> {
        let n = data.len();
        Tensor::from_data(TensorData::new(data, [n]), &Device::flex())
    }
    fn host(t: &Tensor<2>) -> Vec<f32> {
        t.clone().into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn rank1_delta_matches_formula() {
        // W = [[1,2],[3,4]], v = (0.6, 0.8) unit, λ=0.5
        // v^T W = (0.6*1+0.8*3, 0.6*2+0.8*4) = (3.0, 4.4)
        // Δ = -0.5 * v ⊗ (v^T W)
        let w = t2(vec![1.0, 2.0, 3.0, 4.0], [2, 2]);
        let v = t1(vec![0.6, 0.8]);
        let settings = AbliterationSettings {
            row_normalization: RowNormalization::None,
            ..Default::default()
        };
        let e = lora_delta(&w, &v, 0.5, &settings, 1).unwrap();
        let d = host(&e.delta().unwrap());
        assert!((d[0] + 0.9).abs() < 1e-6, "{d:?}");
        assert!((d[1] + 1.32).abs() < 1e-6, "{d:?}");
        assert!((d[2] + 1.2).abs() < 1e-6, "{d:?}");
        assert!((d[3] + 1.76).abs() < 1e-6, "{d:?}");
        assert_eq!(e.rank(), 1);
        assert!((e.scaling() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn pre_mode_scales_by_row_norms() {
        let w = t2(vec![1.0, 2.0, 3.0, 4.0], [2, 2]);
        let v = t1(vec![0.6, 0.8]);
        let settings = AbliterationSettings {
            row_normalization: RowNormalization::Pre,
            ..Default::default()
        };
        let e = lora_delta(&w, &v, 0.5, &settings, 1).unwrap();
        let d = host(&e.delta().unwrap());
        let a0 = 0.6 / 5f32.sqrt() + 0.48;
        let a1 = 1.2 / 5f32.sqrt() + 0.64;
        let expect = vec![
            -0.5 * 0.6 * a0 * 5f32.sqrt(),
            -0.5 * 0.6 * a1 * 5f32.sqrt(),
            -0.5 * 0.8 * a0 * 5.0,
            -0.5 * 0.8 * a1 * 5.0,
        ];
        for (got, want) in d.iter().zip(&expect) {
            assert!((got - want).abs() < 1e-5, "{d:?} vs {expect:?}");
        }
    }

    #[test]
    fn full_mode_preserves_row_magnitudes_approximately() {
        let mut data = Vec::new();
        for i in 0..12 {
            data.push(((i * 37 % 11) as f32 - 5.0) * 0.3);
        }
        let w = t2(data, [3, 4]);
        let v = t1(vec![0.6, 0.8, 0.0]);
        let settings = AbliterationSettings {
            row_normalization: RowNormalization::Full,
            full_normalization_lora_rank: 3,
            ..Default::default()
        };
        let e = lora_delta(&w, &v, 0.7, &settings, 7).unwrap();
        let w_new = w.clone() + e.delta().unwrap();
        let before = host(&w.clone().mul(w.clone()).sum_dim(1).sqrt());
        let after = host(&w_new.clone().mul(w_new.clone()).sum_dim(1).sqrt());
        for (x, y) in before.iter().zip(&after) {
            assert!((x - y).abs() / x < 0.05, "row norms {before:?} -> {after:?}");
        }
    }

    #[test]
    fn randomized_svd_reconstructs_low_rank_matrix() {
        // Rank-2 matrix 6x5: A = u1 v1ᵀ + 0.5 u2 v2ᵀ
        let u1 = vec![1.0, 0.0, 2.0, -1.0, 0.5, 1.0];
        let v1 = vec![1.0, 2.0, 0.0, -1.0, 0.5];
        let u2 = vec![0.0, 1.0, 1.0, 1.0, -2.0, 0.0];
        let v2 = vec![0.5, -1.0, 2.0, 0.0, 1.0];
        let mut data = Vec::new();
        for i in 0..6 {
            for j in 0..5 {
                data.push(u1[i] * v1[j] + 0.5 * u2[i] * v2[j]);
            }
        }
        let w = t2(data.clone(), [6, 5]);
        let (u, s, vh) = randomized_lowrank_svd(&w, 2, 42).unwrap();
        let sqrt_t = Tensor::from_data(
            TensorData::new(s.iter().map(|x| x.sqrt() as f32).collect::<Vec<_>>(), [1, 2]),
            &Device::flex(),
        );
        let lhs = u * sqrt_t.clone();
        let rhs = vh * sqrt_t.transpose();
        let approx = crate::matmul::matmul(&lhs, &rhs);
        let diff = approx - w.clone();
        let err = host(&diff.clone().mul(diff))
            .iter()
            .sum::<f32>()
            .sqrt();
        assert!(err < 1e-3, "reconstruction err {err}");
        assert!(s[0] >= s[1] && s[1] > 0.0);
    }
}
