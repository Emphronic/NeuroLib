//! Losses and metrics on spectra, the capacity model, and crosstalk.
//!
//! The capacity claim this crate is built around — with `neurons=1000`,
//! `fan_out=100` (100,000 physical connections) an ANN carries 100k
//! scalars per interval, a `K=10` spectral layer 1M, `K=100` 10M, and
//! `K=100` with phase (complex coefficients) up to 20M — is only
//! realized if the `K` channels stay separable. [`crosstalk_matrix`]
//! and [`effective_capacity`] measure exactly that; see `DESIGN.md`.

mod capacity;
mod losses;
mod metrics;

pub use capacity::{CapacityReport, capacity, capacity_table};
pub use losses::{
    magnitude_ce, phase_loss, power_ce, spectral_mse, try_magnitude_ce, try_phase_loss,
    try_power_ce, try_spectral_mse,
};
pub use metrics::{
    crosstalk_from_grid, crosstalk_matrix, effective_capacity, energy_proxy, lateral_inhibition,
    mean_crosstalk, per_bin_snr,
};
