//! Analog impairments: thermal noise, phase noise, gain mismatch,
//! quantization, finite bandwidth — all host-generated from a seedable
//! deterministic RNG (cf. `neo_snn::probabilistic::RngSource`), then
//! applied as tensors. Applying noise is a *boundary* operation
//! (front-end model), never inside a `step` loop, so host generation
//! here does not violate the no-sync-per-step rule.
//!
//! Determinism: same seed -> same noise (tested).

use burn::tensor::{Device, Tensor};

use crate::spectrum::SpectralTensor;

/// Deterministic LCG RNG with a Box-Muller gaussian (the crate's default
/// source of randomness for init and noise; `rand` is kept for users).
#[derive(Debug, Clone)]
pub struct LcgRng {
    state: u64,
    spare: Option<f32>,
}

impl LcgRng {
    /// New RNG from a seed.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E3779B97F4A7C15).max(1),
            spare: None,
        }
    }
    /// New RNG seeded from the OS/thread RNG (via `rand`).
    pub fn from_thread_rng() -> Self {
        use rand::Rng;
        Self::new(rand::thread_rng().r#gen::<u64>())
    }

    /// Next raw `u64`.
    pub fn next_u64(&mut self) -> u64 {
        // Knuth MMIX LCG constants.
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }
    /// Uniform in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    /// Uniform in `[lo, hi)`.
    pub fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.next_f32() * (hi - lo)
    }
    /// Standard normal (Box-Muller, cached spare).
    pub fn gaussian(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        loop {
            let u = self.next_f32() * 2.0 - 1.0;
            let v = self.next_f32() * 2.0 - 1.0;
            let s = u * u + v * v;
            if s >= 1.0 || s == 0.0 {
                continue;
            }
            let mul = (-2.0 * s.ln() / s).sqrt();
            self.spare = Some(v * mul);
            return u * mul;
        }
    }
    /// `n` gaussians.
    pub fn gaussians(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.gaussian()).collect()
    }
}

impl Default for LcgRng {
    fn default() -> Self {
        Self::new(42)
    }
}

/// Impairment configuration (all effects off by default).
#[derive(Debug, Clone, Copy)]
pub struct NoiseConfig {
    /// Additive thermal noise std per real/imag component.
    pub thermal_std: f32,
    /// Phase noise std (radians, per bin coefficient).
    pub phase_noise_std: f32,
    /// Per-bin gain mismatch std (relative, log-domain).
    pub gain_mismatch_std: f32,
    /// ADC/DAC bits per component (`None` = ideal float).
    pub quant_bits: Option<u32>,
    /// Quantization full scale.
    pub quant_full_scale: f32,
    /// Seed for all noise draws.
    pub seed: u64,
}

impl Default for NoiseConfig {
    fn default() -> Self {
        Self {
            thermal_std: 0.0,
            phase_noise_std: 0.0,
            gain_mismatch_std: 0.0,
            quant_bits: None,
            quant_full_scale: 1.0,
            seed: 42,
        }
    }
}

impl NoiseConfig {
    /// New (all-off) config with a seed.
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            ..Default::default()
        }
    }
    /// Set thermal noise std.
    pub fn with_thermal_std(mut self, thermal_std: f32) -> Self {
        self.thermal_std = thermal_std;
        self
    }
    /// Set phase noise std (radians).
    pub fn with_phase_noise_std(mut self, phase_noise_std: f32) -> Self {
        self.phase_noise_std = phase_noise_std;
        self
    }
    /// Set per-bin gain mismatch std (relative).
    pub fn with_gain_mismatch_std(mut self, gain_mismatch_std: f32) -> Self {
        self.gain_mismatch_std = gain_mismatch_std;
        self
    }
    /// Set ADC/DAC quantization (`bits` per component, `full_scale`).
    pub fn with_quantization(mut self, bits: u32, full_scale: f32) -> Self {
        self.quant_bits = Some(bits);
        self.quant_full_scale = full_scale;
        self
    }
}

fn host_tensor(data: &[f32], dims: [usize; 3], device: &Device) -> Tensor<3> {
    Tensor::<1>::from_floats(data, device).reshape(dims)
}

/// Apply all configured impairments in order: gain mismatch (per bin,
/// shared across batch/units), phase noise, thermal noise, quantization.
pub fn apply_noise(z: &SpectralTensor, config: &NoiseConfig) -> SpectralTensor {
    let dims = z.dims();
    let device = z.device();
    let n = dims[0] * dims[1] * dims[2];
    let mut rng = LcgRng::new(config.seed);
    let (mut re, mut im) = (z.re.clone(), z.im.clone());

    if config.gain_mismatch_std > 0.0 {
        // One gain per bin, shared over batch and units (hardware-like).
        let gains: Vec<f32> = (0..dims[2])
            .map(|_| (rng.gaussian() * config.gain_mismatch_std).exp())
            .collect();
        let g = Tensor::<1>::from_floats(gains.as_slice(), &device).reshape([1, 1, dims[2]]);
        re = re.mul(g.clone());
        im = im.mul(g);
    }
    if config.phase_noise_std > 0.0 {
        let phase = host_tensor(
            &rng.gaussians(n)
                .iter()
                .map(|v| v * config.phase_noise_std)
                .collect::<Vec<_>>(),
            dims,
            &device,
        );
        let (c, s) = (phase.clone().cos(), phase.sin());
        let (nre, nim) = (
            re.clone().mul(c.clone()).sub(im.clone().mul(s.clone())),
            re.clone().mul(s).add(im.clone().mul(c)),
        );
        re = nre;
        im = nim;
    }
    if config.thermal_std > 0.0 {
        let nre = host_tensor(
            &rng.gaussians(n)
                .iter()
                .map(|v| v * config.thermal_std)
                .collect::<Vec<_>>(),
            dims,
            &device,
        );
        let nim = host_tensor(
            &rng.gaussians(n)
                .iter()
                .map(|v| v * config.thermal_std)
                .collect::<Vec<_>>(),
            dims,
            &device,
        );
        re = re.add(nre);
        im = im.add(nim);
    }
    if let Some(bits) = config.quant_bits {
        re = quantize_tensor(re, bits, config.quant_full_scale);
        im = quantize_tensor(im, bits, config.quant_full_scale);
    }
    SpectralTensor { re, im }
}

/// Uniform quantization of one real tensor: clamp to `±full_scale`,
/// round to `2^bits - 1` steps.
pub fn quantize_tensor(x: Tensor<3>, bits: u32, full_scale: f32) -> Tensor<3> {
    assert!(bits >= 1, "quantize: bits must be >= 1, got {bits}");
    let levels = ((1u64 << bits.min(24)) - 1) as f32;
    let step = 2.0 * full_scale / levels;
    x.clamp(-full_scale, full_scale)
        .div_scalar(step)
        .round()
        .mul_scalar(step)
}

/// Finite bandwidth: zero every bin whose frequency exceeds `cutoff_hz`.
/// `freqs_hz` is the grid (length `bins`).
pub fn finite_bandwidth(z: &SpectralTensor, freqs_hz: &[f64], cutoff_hz: f64) -> SpectralTensor {
    let [batch, units, bins] = z.dims();
    assert_eq!(
        freqs_hz.len(),
        bins,
        "finite_bandwidth: freqs/bins mismatch"
    );
    let device = z.device();
    let mask: Vec<f32> = freqs_hz
        .iter()
        .map(|f| if *f <= cutoff_hz { 1.0 } else { 0.0 })
        .collect();
    let m = Tensor::<1>::from_floats(mask.as_slice(), &device).reshape([1, 1, bins]);
    let _ = (batch, units);
    SpectralTensor {
        re: z.re.clone().mul(m.clone()),
        im: z.im.clone().mul(m),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Device;

    fn dev() -> Device {
        Device::flex()
    }
    fn v(t: Tensor<3>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn deterministic_under_seed() {
        let z =
            SpectralTensor::from_host(1, 1, 3, vec![1.0, 0.5, -0.25], vec![0.0, 0.1, 0.2], &dev());
        let cfg = NoiseConfig::new(7)
            .with_thermal_std(0.1)
            .with_phase_noise_std(0.05);
        let a = apply_noise(&z, &cfg);
        let b = apply_noise(&z, &cfg);
        assert_eq!(v(a.re.clone()), v(b.re.clone()));
        assert_eq!(v(a.im.clone()), v(b.im.clone()));
        let c = apply_noise(&z, &NoiseConfig::new(8).with_thermal_std(0.1));
        assert_ne!(v(c.re), v(a.re));
    }

    #[test]
    fn zero_config_is_identity() {
        let z = SpectralTensor::from_host(1, 1, 2, vec![1.0, 2.0], vec![3.0, 4.0], &dev());
        let y = apply_noise(&z, &NoiseConfig::default());
        assert_eq!(v(y.re), v(z.re));
        assert_eq!(v(y.im), v(z.im));
    }

    #[test]
    fn quantization_snaps_to_grid() {
        let x = Tensor::<1>::from_floats([0.13f32, 0.26, 0.99], &dev()).reshape([1, 1, 3]);
        let y = quantize_tensor(x, 2, 1.0); // levels 3, step 2/3
        let got = v(y);
        for v0 in &got {
            let snapped = (v0 / (2.0f32 / 3.0)).round() * (2.0 / 3.0);
            assert!((v0 - snapped).abs() < 1e-6, "{v0}");
        }
    }

    #[test]
    fn finite_bandwidth_zeroes_high_bins() {
        let z = SpectralTensor::from_host(1, 1, 3, vec![1.0, 1.0, 1.0], vec![0.0; 3], &dev());
        let y = finite_bandwidth(&z, &[1000.0, 2000.0, 3000.0], 2000.0);
        assert_eq!(v(y.re), vec![1.0, 1.0, 0.0]);
    }
}
