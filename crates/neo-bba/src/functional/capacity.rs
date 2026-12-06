//! The capacity model: how many scalars per signaling interval a
//! spectral layer carries compared to a scalar (ANN) layer with the
//! same number of physical connections.

/// Capacity of one layer: `physical = neurons * fan_out` connections,
/// each carrying `bins` frequency channels (complex = 2 reals when
/// `use_phase`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapacityReport {
    /// Neurons (output units) in the fan-out model.
    pub neurons: usize,
    /// Fan-out per neuron.
    pub fan_out: usize,
    /// Physical connections `neurons * fan_out`.
    pub physical_connections: u64,
    /// Frequency channels per connection `K`.
    pub bins: usize,
    /// Whether phase is used (complex coefficients count double).
    pub use_phase: bool,
    /// Complex coefficients per interval (`physical * K` when phase is
    /// used — with magnitude-only channels `complex_coefficients` equals
    /// the scalar count instead).
    pub complex_coefficients: u64,
    /// Real scalars per signaling interval.
    pub scalars_per_interval: u64,
}

/// Capacity for `(neurons, fan_out, K, use_phase)`.
///
/// `scalars = neurons * fan_out * K * (2 if use_phase else 1)`. For the
/// canonical `(1000, 100)`: ANN (`K=1`, no phase) = 100k, `K=10` = 1M,
/// `K=100` = 10M, `K=100` with phase = 20M. Whether those channels are
/// actually separable is measured by [`super::crosstalk_matrix`] /
/// [`super::effective_capacity`], not assumed here.
pub fn capacity(neurons: usize, fan_out: usize, bins: usize, use_phase: bool) -> CapacityReport {
    let physical = neurons as u64 * fan_out as u64;
    let complex_coefficients = physical * bins as u64;
    let scalars_per_interval = complex_coefficients * if use_phase { 2 } else { 1 };
    CapacityReport {
        neurons,
        fan_out,
        physical_connections: physical,
        bins,
        use_phase,
        complex_coefficients,
        scalars_per_interval,
    }
}

/// Capacity table over several `K` (same `(neurons, fan_out, use_phase)`).
pub fn capacity_table(
    neurons: usize,
    fan_out: usize,
    bins_list: &[usize],
    use_phase: bool,
) -> Vec<CapacityReport> {
    bins_list
        .iter()
        .map(|&k| capacity(neurons, fan_out, k, use_phase))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_table_is_exact() {
        // neurons=1000, fan_out=100 -> 100,000 physical connections.
        assert_eq!(capacity(1000, 100, 1, false).scalars_per_interval, 100_000);
        assert_eq!(
            capacity(1000, 100, 10, false).scalars_per_interval,
            1_000_000
        );
        assert_eq!(
            capacity(1000, 100, 100, false).scalars_per_interval,
            10_000_000
        );
        assert_eq!(
            capacity(1000, 100, 100, true).scalars_per_interval,
            20_000_000
        );
        assert_eq!(capacity(1000, 100, 100, true).physical_connections, 100_000);
        assert_eq!(
            capacity(1000, 100, 100, true).complex_coefficients,
            10_000_000
        );
        let table = capacity_table(1000, 100, &[1, 10, 100], false);
        assert_eq!(
            table
                .iter()
                .map(|r| r.scalars_per_interval)
                .collect::<Vec<_>>(),
            vec![100_000, 1_000_000, 10_000_000]
        );
    }
}
