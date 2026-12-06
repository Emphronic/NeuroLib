//! Telemetry snapshots in the style of `neo_snn::telemetry`: plain
//! host-side summaries of a spectrum (per-bin energy, phase coherence)
//! that a GUI (`neo-gui`) can render later. No UI code in this crate,
//! and snapshots are taken *outside* step loops (host reads).

use crate::error::Result;
use crate::spectrum::SpectralTensor;

/// Per-bin energy snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct BinEnergy {
    /// Mean power per bin over batch/units, length `bins`.
    pub per_bin: Vec<f32>,
    /// Total mean energy per sample.
    pub total: f32,
}

/// Phase coherence per bin: `|mean_batch,units e^{iφ}| ∈ [0, 1]`
/// (1 = perfectly phase-locked across the bundle).
#[derive(Debug, Clone, PartialEq)]
pub struct PhaseCoherence {
    /// Coherence per bin, length `bins`.
    pub per_bin: Vec<f32>,
}

/// Snapshot both quantities from one spectrum.
pub fn snapshot(z: &SpectralTensor) -> Result<(BinEnergy, PhaseCoherence)> {
    let [batch, units, bins] = z.dims();
    let power = crate::error::tensor_to_vec(z.power(), "telemetry::snapshot")?;
    let (re, im) = z.to_host()?;
    let nbu = (batch * units) as f64;
    let mut per_bin = vec![0.0f64; bins];
    let (mut sre, mut sim) = (vec![0.0f64; bins], vec![0.0f64; bins]);
    for idx in 0..batch * units * bins {
        let k = idx % bins;
        per_bin[k] += power[idx] as f64;
        // unit phasors weighted equally (coherence, not amplitude)
        let (r, i) = (re[idx] as f64, im[idx] as f64);
        let m = (r * r + i * i).sqrt().max(1e-30);
        sre[k] += r / m;
        sim[k] += i / m;
    }
    let mut energies = Vec::with_capacity(bins);
    let mut coherence = Vec::with_capacity(bins);
    let mut total = 0.0f64;
    for k in 0..bins {
        let e = per_bin[k] / nbu;
        energies.push(e as f32);
        total += e;
        coherence.push(((sre[k] / nbu).powi(2) + (sim[k] / nbu).powi(2)).sqrt() as f32);
    }
    Ok((
        BinEnergy {
            per_bin: energies,
            total: total as f32,
        },
        PhaseCoherence { per_bin: coherence },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    #[test]
    fn coherent_bundle_has_unit_coherence() {
        let device = Device::flex();
        // identical phasors across units -> coherence 1; bin1 empty.
        let z = SpectralTensor::from_host(
            1,
            2,
            2,
            vec![1.0, 0.0, 1.0, 0.0],
            vec![1.0, 0.0, 1.0, 0.0],
            &device,
        );
        let (energy, coh) = snapshot(&z).unwrap();
        assert!((coh.per_bin[0] - 1.0).abs() < 1e-5, "{coh:?}");
        assert!((energy.per_bin[0] - 2.0).abs() < 1e-5, "{energy:?}");
        // opposite phasors cancel
        let z2 = SpectralTensor::from_host(1, 2, 1, vec![1.0, -1.0], vec![0.0, 0.0], &device);
        let (_, coh2) = snapshot(&z2).unwrap();
        assert!(coh2.per_bin[0] < 1e-5, "{coh2:?}");
    }
}
