//! Capacity table for the canonical model (1000 neurons, fan-out 100).
//!
//! ```text
//! cargo run -p neo-bba --example capacity_table
//! ```

use neo_bba::functional::{capacity, capacity_table};

fn main() {
    println!(
        "neurons=1000 fan_out=100 -> {} physical connections",
        capacity(1000, 100, 1, false).physical_connections
    );
    println!(
        "{:<10} {:>14} {:>14}",
        "K", "scalars (no phase)", "scalars (phase)"
    );
    for r in capacity_table(1000, 100, &[1, 10, 100], false) {
        let rp = capacity(1000, 100, r.bins, true);
        println!(
            "{:<10} {:>14} {:>14}",
            r.bins, r.scalars_per_interval, rp.scalars_per_interval
        );
    }
    println!(
        "note: realized only while channels stay separable — see crosstalk_matrix / effective_capacity"
    );
}
