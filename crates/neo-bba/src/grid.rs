//! Frequency grid: which physical frequencies the `bins` of a spectrum
//! stand for, and over which signaling interval they are orthogonal.
//!
//! # Time model (read this first)
//!
//! **One step = one signaling interval** of length `T` seconds. Between
//! steps the state is the complex *envelope* per bin (rotating-frame /
//! baseband representation): the fast carrier `e^{i 2π f_k t}` is factored
//! out, so phase is coherent across steps and a per-step phase advance
//! `theta` means "this bin's envelope rotates by `theta` per interval".
//! Limits of this choice are spelled out in the crate-level `DESIGN.md`.
//!
//! # Orthogonality
//!
//! Bins are orthogonal over one interval iff every bin frequency is an
//! integer multiple of `1/T` (then `∫ e^{i2π(f_k-f_j)t} dt = 0` for
//! `k != j`). [`FrequencyGrid::linear`] enforces this by construction
//! (rejecting `df` that is not a multiple of `1/T`); [`FrequencyGrid::log`]
//! cannot guarantee it and is flagged by [`FrequencyGrid::is_orthogonal`]
//! — its channels leak into each other, which is exactly what
//! [`crate::functional::crosstalk_matrix`] measures.

use serde::{Deserialize, Serialize};

use crate::error::{BbaError, Result};

/// Bin spacing of a [`FrequencyGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GridSpacing {
    /// Equal spacing `df` in Hz (`f_k = f_min + k*df`).
    Linear {
        /// Spacing between adjacent bins, Hz.
        df_hz: f64,
    },
    /// Geometric spacing (`f_k = f_min * ratio^k`).
    Log {
        /// Ratio between adjacent bin frequencies (`> 1`).
        ratio: f64,
    },
}

/// The physical frequencies behind a spectrum's `bins` axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrequencyGrid {
    bins: usize,
    spacing: GridSpacing,
    f_min_hz: f64,
    interval_secs: f64,
}

impl FrequencyGrid {
    /// Linear grid `f_k = f_min + k*df`. Fails unless `f_min` and `df`
    /// are integer multiples of `1/interval_secs` (orthogonality over one
    /// interval, see module docs).
    pub fn try_linear(bins: usize, f_min_hz: f64, df_hz: f64, interval_secs: f64) -> Result<Self> {
        Self::check_common("FrequencyGrid::linear", bins, f_min_hz, interval_secs)?;
        if !(df_hz > 0.0 && df_hz.is_finite()) {
            return Err(BbaError::InvalidConfig {
                what: "FrequencyGrid::linear",
                reason: format!("spacing df must be positive and finite, got {df_hz}"),
            });
        }
        let base = 1.0 / interval_secs;
        for (name, f) in [("f_min", f_min_hz), ("df", df_hz)] {
            let m = f / base;
            if (m - m.round()).abs() > 1e-9 {
                return Err(BbaError::InvalidConfig {
                    what: "FrequencyGrid::linear",
                    reason: format!(
                        "{name}={f} Hz is not an integer multiple of 1/T={base} Hz; \
                         bins would not be orthogonal over one interval"
                    ),
                });
            }
        }
        Ok(Self {
            bins,
            spacing: GridSpacing::Linear { df_hz },
            f_min_hz,
            interval_secs,
        })
    }

    /// [`try_linear`](Self::try_linear) with panic on error.
    pub fn linear(bins: usize, f_min_hz: f64, df_hz: f64, interval_secs: f64) -> Self {
        crate::error::or_panic(Self::try_linear(bins, f_min_hz, df_hz, interval_secs))
    }

    /// Log grid `f_k = f_min * ratio^k`. Almost never orthogonal over one
    /// interval (see [`is_orthogonal`](Self::is_orthogonal)); offered for
    /// band-plan-style layouts where crosstalk is measured, not assumed away.
    pub fn try_log(bins: usize, f_min_hz: f64, ratio: f64, interval_secs: f64) -> Result<Self> {
        Self::check_common("FrequencyGrid::log", bins, f_min_hz, interval_secs)?;
        if !(ratio > 1.0 && ratio.is_finite()) {
            return Err(BbaError::InvalidConfig {
                what: "FrequencyGrid::log",
                reason: format!("ratio must be > 1 and finite, got {ratio}"),
            });
        }
        Ok(Self {
            bins,
            spacing: GridSpacing::Log { ratio },
            f_min_hz,
            interval_secs,
        })
    }

    /// [`try_log`](Self::try_log) with panic on error.
    pub fn log(bins: usize, f_min_hz: f64, ratio: f64, interval_secs: f64) -> Self {
        crate::error::or_panic(Self::try_log(bins, f_min_hz, ratio, interval_secs))
    }

    fn check_common(
        op: &'static str,
        bins: usize,
        f_min_hz: f64,
        interval_secs: f64,
    ) -> Result<()> {
        if bins == 0 {
            return Err(BbaError::InvalidConfig {
                what: op,
                reason: "bins must be >= 1".into(),
            });
        }
        if !(f_min_hz >= 0.0 && f_min_hz.is_finite()) {
            return Err(BbaError::InvalidConfig {
                what: op,
                reason: format!("f_min must be finite and >= 0, got {f_min_hz}"),
            });
        }
        if !(interval_secs > 0.0 && interval_secs.is_finite()) {
            return Err(BbaError::InvalidConfig {
                what: op,
                reason: format!("interval T must be positive and finite, got {interval_secs}"),
            });
        }
        Ok(())
    }

    /// Number of bins `K`.
    pub fn bins(&self) -> usize {
        self.bins
    }
    /// Spacing kind.
    pub fn spacing(&self) -> GridSpacing {
        self.spacing
    }
    /// Lowest bin frequency, Hz.
    pub fn f_min_hz(&self) -> f64 {
        self.f_min_hz
    }
    /// Signaling interval length `T`, seconds.
    pub fn interval_secs(&self) -> f64 {
        self.interval_secs
    }
    /// Orthogonality base `1/T`, Hz.
    pub fn base_frequency_hz(&self) -> f64 {
        1.0 / self.interval_secs
    }

    /// All bin frequencies in Hz, length `bins`.
    pub fn frequencies_hz(&self) -> Vec<f64> {
        (0..self.bins).map(|k| self.bin_hz(k)).collect()
    }

    /// Frequency of bin `k`, Hz.
    ///
    /// # Panics
    /// If `k >= bins`.
    pub fn bin_hz(&self, k: usize) -> f64 {
        assert!(
            k < self.bins,
            "FrequencyGrid::bin_hz: bin {k} out of range 0..{}",
            self.bins
        );
        match self.spacing {
            GridSpacing::Linear { df_hz } => self.f_min_hz + k as f64 * df_hz,
            GridSpacing::Log { ratio } => self.f_min_hz * ratio.powi(k as i32),
        }
    }

    /// Nearest bin to frequency `hz` (clamped to the grid range).
    pub fn hz_to_bin(&self, hz: f64) -> usize {
        match self.spacing {
            GridSpacing::Linear { df_hz } => {
                let k = ((hz - self.f_min_hz) / df_hz).round();
                (k.clamp(0.0, (self.bins - 1) as f64)) as usize
            }
            GridSpacing::Log { ratio } => {
                if self.f_min_hz <= 0.0 {
                    return 0;
                }
                let k = (hz / self.f_min_hz).max(1.0).ln() / ratio.ln();
                (k.round().clamp(0.0, (self.bins - 1) as f64)) as usize
            }
        }
    }

    /// Spacing between bins `k` and `k+1` at `k` (Hz): constant for
    /// linear grids, growing for log grids.
    pub fn spacing_at(&self, k: usize) -> f64 {
        match self.spacing {
            GridSpacing::Linear { df_hz } => df_hz,
            GridSpacing::Log { ratio } => self.bin_hz(k) * (ratio - 1.0),
        }
    }

    /// `true` iff every bin frequency is (within float tolerance) an
    /// integer multiple of `1/T` — channels orthogonal over one interval.
    pub fn is_orthogonal(&self) -> bool {
        let base = self.base_frequency_hz();
        self.frequencies_hz()
            .iter()
            .all(|f| ((f / base) - (f / base).round()).abs() < 1e-9)
    }

    /// Per-step envelope phase advance of bin `k` for a free-running
    /// carrier at `bin_hz(k)`: `2π * f_k * T (mod 2π)` mapped to `(-π, π]`.
    /// Zero exactly when the bin sits on the grid (rotating frame).
    pub fn bin_phase_advance(&self, k: usize) -> f64 {
        let p = std::f64::consts::TAU * self.bin_hz(k) * self.interval_secs;
        let p = p % std::f64::consts::TAU;
        if p > std::f64::consts::PI {
            p - std::f64::consts::TAU
        } else {
            p
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_grid_frequencies_and_roundtrip() {
        // T = 1ms -> base 1kHz; df = 10kHz is an integer multiple.
        let g = FrequencyGrid::linear(4, 10_000.0, 10_000.0, 1e-3);
        assert_eq!(
            g.frequencies_hz(),
            vec![10_000.0, 20_000.0, 30_000.0, 40_000.0]
        );
        assert!(g.is_orthogonal());
        assert_eq!(g.hz_to_bin(29_000.0), 2);
        assert_eq!(g.base_frequency_hz(), 1000.0);
    }

    #[test]
    fn non_multiple_df_is_rejected() {
        // df = 1.5kHz is not a multiple of 1kHz.
        assert!(FrequencyGrid::try_linear(4, 0.0, 1500.0, 1e-3).is_err());
        assert!(FrequencyGrid::try_linear(0, 0.0, 1000.0, 1e-3).is_err());
        assert!(FrequencyGrid::try_linear(4, 0.0, 1000.0, 0.0).is_err());
    }

    #[test]
    fn log_grid_is_usually_not_orthogonal() {
        let g = FrequencyGrid::log(4, 1000.0, 1.5, 1e-3);
        assert!(!g.is_orthogonal());
        assert!((g.bin_hz(2) - 2250.0).abs() < 1e-9);
        assert_eq!(g.hz_to_bin(2200.0), 2);
    }
}
