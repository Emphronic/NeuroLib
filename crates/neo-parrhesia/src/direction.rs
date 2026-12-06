//! Refusal-direction extraction — the classic abliteration step
//! (Arditi et al. 2024, as implemented by Heretic's `Abliteration`
//! modifier):
//!
//! ```text
//! r_l = normalize(mean(residuals_bad) - mean(residuals_good))   per layer l
//! ```
//!
//! with optional symmetric winsorization of the per-prompt residual
//! vectors first, and optional orthogonalization of `r_l` against
//! the (normalized) good mean — Heretic's "projected abliteration".
//!
//! Residuals are `[prompts, layers + 1, hidden]` tensors (row 0 is
//! the embedding output, matching Heretic/HF `hidden_states`).

use burn::tensor::Tensor;
use neo_synk::parrhesia::row_normalize;

use crate::error::{ParrhesiaError, Result};

/// Host f32 values of a tensor (row-major), for the small host-side
/// reductions (winsorization, means) that have no useful kernel.
fn host_vec<const D: usize>(t: &Tensor<D>) -> Vec<f32> {
    t.clone().into_data().try_to_vec::<f32>().unwrap_or_default()
}

/// Symmetric winsorization per (prompt, layer) residual vector:
/// clamp magnitudes to their `q`-quantile of absolute values
/// (Heretic `get_residuals`, `winsorization_quantile < 1`). This
/// tames "massive activations" in some models.
pub fn winsorize(residuals: &Tensor<3>, quantile: f64) -> Result<Tensor<3>> {
    if !(0.0..1.0).contains(&quantile) {
        // 1.0 (or anything >= 1) disables winsorization, as upstream.
        return Ok(residuals.clone());
    }
    let dims = residuals.dims();
    let (n, l, h) = (dims[0], dims[1], dims[2]);
    let mut out = host_vec(residuals);
    for row in 0..n * l {
        let start = row * h;
        let mut abs: Vec<f32> = out[start..start + h].iter().map(|v| v.abs()).collect();
        abs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        // torch.quantile: linear interpolation between closest ranks.
        let pos = quantile * (h as f64 - 1.0);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let thr = if lo == hi {
            abs[lo]
        } else {
            let frac = (pos - lo as f64) as f32;
            abs[lo] * (1.0 - frac) + abs[hi] * frac
        };
        for v in &mut out[start..start + h] {
            *v = v.clamp(-thr, thr);
        }
    }
    Ok(Tensor::from_data(
        burn::tensor::TensorData::new(out, dims),
        &residuals.device(),
    ))
}

/// Mean residual per layer: `[prompts, layers, hidden] -> [layers, hidden]`.
/// Accumulation is done in float64 on the host, as in Heretic's
/// `get_residuals_mean`, to avoid precision loss over many prompts.
pub fn mean_residuals(residuals: &Tensor<3>, winsorization_quantile: f64) -> Result<Tensor<2>> {
    let residuals = winsorize(residuals, winsorization_quantile)?;
    let dims = residuals.dims();
    if dims[0] == 0 {
        return Err(ParrhesiaError::EmptyPrompts {
            op: "mean_residuals",
        });
    }
    let (n, l, h) = (dims[0], dims[1], dims[2]);
    let data = host_vec(&residuals);
    let mut acc = vec![0f64; l * h];
    for p in 0..n {
        for i in 0..l * h {
            acc[i] += data[p * l * h + i] as f64;
        }
    }
    let mean: Vec<f32> = acc.iter().map(|v| (v / n as f64) as f32).collect();
    Ok(Tensor::from_data(
        burn::tensor::TensorData::new(mean, [l, h]),
        &residuals.device(),
    ))
}

/// The refusal direction per layer:
/// `normalize(bad_mean - good_mean)`, optionally orthogonalized
/// against the normalized good mean and renormalized
/// ("projected abliteration", Heretic `Abliteration.init`).
///
/// `good`/`bad` are `[layers, hidden]` means (see [`mean_residuals`]).
pub fn compute_refusal_direction(
    good: &Tensor<2>,
    bad: &Tensor<2>,
    orthogonalize: bool,
) -> Result<Tensor<2>> {
    let mut r = row_normalize(bad.clone() - good.clone());
    if orthogonalize {
        let g = row_normalize(good.clone());
        // proj_l = r_l · g_l  (per layer)
        let proj = r.clone().mul(g.clone()).sum_dim(1); // [layers, 1]
        r = r - proj.mul(g);
        r = row_normalize(r);
    }
    Ok(r)
}

/// One global direction for all layers, by linear interpolation
/// between the directions of layers `floor(i)` and `floor(i)+1`
/// at the fraction of `direction_index` (Heretic `modify_model`:
/// the `+1` shift skips the embedding row, so callers pass the
/// 0-based layer index; this helper takes the *shifted* index into
/// `directions`, i.e. pass `direction_index + 1.0`).
pub fn direction_at(directions: &Tensor<2>, shifted_index: f64) -> Result<Tensor<1>> {
    let n = directions.dims()[0] as f64;
    let hidden = directions.dims()[1];
    let idx = shifted_index.clamp(0.0, (n - 1.0).max(0.0));
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(directions.dims()[0] - 1);
    let frac = idx - lo as f64;
    let a: Tensor<1> = directions.clone().slice([lo..lo + 1, 0..hidden]).reshape([hidden]);
    if hi == lo || frac == 0.0 {
        return Ok(row_normalize(a.reshape([1, hidden])).reshape([hidden]));
    }
    let b: Tensor<1> = directions.clone().slice([hi..hi + 1, 0..hidden]).reshape([hidden]);
    let mixed = a.mul_scalar(1.0 - frac) + b.mul_scalar(frac);
    Ok(row_normalize(mixed.reshape([1, hidden])).reshape([hidden]))
}

/// Per-component ablation-weight kernel over layers (Heretic
/// `WeightDistribution`): `max_weight` at `max_weight_position`,
/// falling linearly to `min_weight` at `min_weight_distance`
/// layers away, and 0 farther away. Linear interpolation, not a
/// Gaussian — this is the kernel the TPE search parameterizes.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WeightDistribution {
    /// Weight at the peak layer.
    pub max_weight: f64,
    /// Fractional layer index of the peak.
    pub max_weight_position: f64,
    /// Weight at distance `min_weight_distance` from the peak.
    pub min_weight: f64,
    /// Layers from the peak where the weight reaches `min_weight`
    /// (and 0 beyond).
    pub min_weight_distance: f64,
}

impl WeightDistribution {
    /// Weight for a (0-based) layer index.
    pub fn weight_at(&self, layer: usize) -> f64 {
        let distance = (layer as f64 - self.max_weight_position).abs();
        if distance > self.min_weight_distance {
            return 0.0;
        }
        if self.min_weight_distance <= 0.0 {
            return self.max_weight;
        }
        self.max_weight
            + (distance / self.min_weight_distance)
                * (self.min_weight - self.max_weight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn t2(data: Vec<f32>, shape: [usize; 2]) -> Tensor<2> {
        Tensor::from_data(burn::tensor::TensorData::new(data, shape), &Device::flex())
    }
    fn t1(data: Vec<f32>) -> Tensor<1> {
        let n = data.len();
        Tensor::from_data(burn::tensor::TensorData::new(data, [n]), &Device::flex())
    }

    #[test]
    fn direction_is_unit_difference_of_means() {
        let good = t2(vec![0.0, 0.0, 1.0, 1.0], [2, 2]);
        let bad = t2(vec![3.0, 4.0, 1.0, 5.0], [2, 2]);
        let r = compute_refusal_direction(&good, &bad, false).unwrap();
        let v = host_vec(&r);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6, "{v:?}");
        assert!(v[2].abs() < 1e-6 && (v[3] - 1.0).abs() < 1e-6, "{v:?}");
    }

    #[test]
    fn orthogonalized_direction_is_perpendicular_to_good() {
        let good = t2(vec![1.0, 0.0], [1, 2]);
        let bad = t2(vec![2.0, 3.0], [1, 2]);
        let r = compute_refusal_direction(&good, &bad, true).unwrap();
        let v = host_vec(&r);
        assert!(v[0].abs() < 1e-6, "{v:?}");
        assert!((v[1] - 1.0).abs() < 1e-6, "{v:?}");
    }

    #[test]
    fn winsorize_clamps_to_quantile() {
        let r = Tensor::<3>::from_data(
            burn::tensor::TensorData::new(vec![1.0, -2.0, 3.0, 100.0], [1, 1, 4]),
            &Device::flex(),
        );
        let w = winsorize(&r, 0.5).unwrap();
        assert_eq!(host_vec(&w), vec![1.0, -2.0, 2.5, 2.5]);
        let w1 = winsorize(&r, 1.0).unwrap();
        assert_eq!(host_vec(&w1), vec![1.0, -2.0, 3.0, 100.0]);
    }

    #[test]
    fn kernel_interpolates_linearly_and_zeroes_beyond() {
        let wd = WeightDistribution {
            max_weight: 1.0,
            max_weight_position: 10.0,
            min_weight: 0.2,
            min_weight_distance: 4.0,
        };
        assert!((wd.weight_at(10) - 1.0).abs() < 1e-12);
        assert!((wd.weight_at(12) - 0.6).abs() < 1e-12);
        assert!((wd.weight_at(14) - 0.2).abs() < 1e-12);
        assert_eq!(wd.weight_at(15), 0.0);
        assert_eq!(wd.weight_at(5), 0.0);
    }

    #[test]
    fn global_direction_interpolates_between_layers() {
        let d = t2(vec![1.0, 0.0, 0.0, 1.0], [2, 2]);
        let g = direction_at(&d, 0.5).unwrap();
        let v = host_vec(&g);
        let s = std::f32::consts::FRAC_1_SQRT_2;
        assert!((v[0] - s).abs() < 1e-6 && (v[1] - s).abs() < 1e-6, "{v:?}");
        let _ = t1(vec![0.0]);
    }
}
