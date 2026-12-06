//! [`MixerNeuron`]: analog multiplication of two spectra.
//!
//! Multiplication in time is convolution in frequency: products of bins
//! `k1` and `k2` land at sum (`k1+k2`) and difference (`|k1-k2|`)
//! frequencies. Implemented exactly that way:
//!
//! 1. synthesize both spectra to a real time frame of `M = 2K` samples
//!    (cos/sin basis matmuls, see `reference::synth_time`),
//! 2. multiply pointwise,
//! 3. analyze back to bins `0..K`.
//!
//! # Band-limit / aliasing policy
//!
//! Sum frequencies at or above `K` are **truncated, not folded**
//! (no aliasing back into the kept band). The price is in the docs:
//! a mixer whose inputs occupy the top bins loses its sum terms.
//! With `b = None` the neuron self-mixes (`z * z` in time), which is
//! how ev-detector-like nonlinearities are built from it.

use burn::module::Module;
use burn::tensor::{Device, Tensor};

use crate::error::{BbaError, Result, or_panic};
use crate::spectrum::SpectralTensor;

/// Analog multiplier of spectra (photoelectric/mixer style).
#[derive(Module, Debug)]
pub struct MixerNeuron {
    /// Cosine basis `[M, K]`, `M = 2K` (skipped by Module: derived).
    #[module(skip)]
    cos_mat: Tensor<2>,
    /// Sine basis `[M, K]` (skipped).
    #[module(skip)]
    sin_mat: Tensor<2>,
    /// Analysis scale per bin (`1/M` for DC, `2/M` otherwise), `[K]`.
    #[module(skip)]
    scale: Vec<f32>,
    /// Bins `K`.
    #[module(skip)]
    bins: usize,
}

impl MixerNeuron {
    /// New for `bins` channels (frame length `M = 2*bins`).
    pub fn new(bins: usize, device: &Device) -> Self {
        assert!(bins >= 1, "MixerNeuron: bins must be >= 1");
        let m = 2 * bins;
        let mut cos_data = vec![0.0f32; m * bins];
        let mut sin_data = vec![0.0f32; m * bins];
        for n in 0..m {
            for k in 0..bins {
                let ang = std::f32::consts::TAU * (k * n) as f32 / m as f32;
                cos_data[n * bins + k] = ang.cos();
                sin_data[n * bins + k] = ang.sin();
            }
        }
        let scale: Vec<f32> = (0..bins)
            .map(|k| {
                if k == 0 {
                    1.0 / m as f32
                } else {
                    2.0 / m as f32
                }
            })
            .collect();
        Self {
            cos_mat: Tensor::<1>::from_floats(cos_data.as_slice(), device).reshape([m, bins]),
            sin_mat: Tensor::<1>::from_floats(sin_data.as_slice(), device).reshape([m, bins]),
            scale,
            bins,
        }
    }

    /// Bins `K`.
    pub fn bins(&self) -> usize {
        self.bins
    }

    fn synth(&self, z: &SpectralTensor) -> Tensor<2> {
        let [batch, units, bins] = z.dims();
        debug_assert_eq!(bins, self.bins);
        let re = z.re.clone().reshape([batch * units, bins]);
        let im = z.im.clone().reshape([batch * units, bins]);
        re.matmul(self.cos_mat.clone().transpose())
            .sub(im.matmul(self.sin_mat.clone().transpose()))
    }

    fn analyze(&self, time: Tensor<2>, batch: usize, units: usize) -> SpectralTensor {
        // [BU, M] @ [M, K] -> [BU, K]; im = -sin part.
        let re = time.clone().matmul(self.cos_mat.clone());
        let im = time.matmul(self.sin_mat.clone()).mul_scalar(-1.0);
        let scale =
            Tensor::<1>::from_floats(self.scale.as_slice(), &re.device()).reshape([1, self.bins]);
        SpectralTensor {
            re: re.mul(scale.clone()).reshape([batch, units, self.bins]),
            im: im.mul(scale).reshape([batch, units, self.bins]),
        }
    }

    /// Multiply `a` by `b` (or by itself when `b` is `None`), projected
    /// back onto the grid (band-limit policy in the module docs).
    pub fn try_forward(
        &self,
        a: &SpectralTensor,
        b: Option<&SpectralTensor>,
    ) -> Result<SpectralTensor> {
        if a.bins() != self.bins {
            return Err(BbaError::Bins {
                op: "MixerNeuron::forward",
                expected: self.bins,
                actual: a.bins(),
            });
        }
        let ta = self.synth(a);
        let tb = match b {
            Some(b) => {
                if b.dims() != a.dims() {
                    return Err(BbaError::shape("MixerNeuron::forward", a.dims(), b.dims()));
                }
                self.synth(b)
            }
            None => ta.clone(),
        };
        let [batch, units, _] = a.dims();
        Ok(self.analyze(ta.mul(tb), batch, units))
    }

    /// [`try_forward`](Self::try_forward) with panic on error.
    pub fn forward(&self, a: &SpectralTensor, b: Option<&SpectralTensor>) -> SpectralTensor {
        or_panic(self.try_forward(a, b))
    }
}
