//! [`MaskedSpectralSynapse`]: a [`SpectralSynapse`] whose physical
//! connections are pruned by a binary `[out, in]` mask.

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor};

use crate::error::{BbaError, Result, or_panic};
use crate::noise::LcgRng;
use crate::spectrum::SpectralTensor;
use crate::synapse::{GainParam, SpectralSynapse, SpectralSynapseConfig};

/// [`MaskedSpectralSynapse`] with a trainable mask parameter (values are
/// used as-is; create it binary via [`MaskedSpectralSynapse::new`]).
#[derive(Module, Debug)]
pub struct MaskedSpectralSynapse {
    /// Wrapped per-bin gains.
    pub synapse: SpectralSynapse,
    /// Connection mask `[out, in]`, broadcast over bins.
    pub mask: Param<Tensor<2>>,
}

impl MaskedSpectralSynapse {
    /// Create with a random binary mask of the given `density` (fraction
    /// of kept physical connections), deterministic under `seed`.
    pub fn new(
        config: &SpectralSynapseConfig,
        density: f32,
        seed: u64,
        device: &Device,
    ) -> MaskedSpectralSynapse {
        assert!(
            (0.0..=1.0).contains(&density),
            "MaskedSpectralSynapse: density must be in [0, 1], got {density}"
        );
        let mut rng = LcgRng::new(seed);
        let n = config.out_units * config.in_units;
        let mask_data: Vec<f32> = (0..n)
            .map(|_| if rng.next_f32() < density { 1.0 } else { 0.0 })
            .collect();
        Self {
            synapse: SpectralSynapse::new(config, device),
            mask: Param::from_tensor(
                Tensor::<1>::from_floats(mask_data.as_slice(), device)
                    .reshape([config.out_units, config.in_units]),
            ),
        }
    }

    /// Wrap an existing synapse with an explicit `[out, in]` mask.
    pub fn with_mask(synapse: SpectralSynapse, mask: Tensor<2>) -> Self {
        assert_eq!(
            mask.dims(),
            [synapse.out_units(), synapse.in_units()],
            "MaskedSpectralSynapse::with_mask: mask shape mismatch"
        );
        Self {
            synapse,
            mask: Param::from_tensor(mask),
        }
    }

    /// Kept-connection density (host read; a sync, like telemetry).
    pub fn density(&self) -> f32 {
        let v = self
            .mask
            .val()
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap_or_default();
        if v.is_empty() {
            return 0.0;
        }
        v.iter().filter(|x| **x > 0.5).count() as f32 / v.len() as f32
    }

    /// Effective gains with the mask applied over all bins.
    pub fn effective_gains(&self) -> (Tensor<3>, Tensor<3>) {
        let (h_re, h_im) = self.synapse.effective_gains();
        let m = self
            .mask
            .val()
            .reshape([self.synapse.out_units(), self.synapse.in_units(), 1]);
        (h_re.mul(m.clone()), h_im.mul(m))
    }

    /// Forward with shape checks (delegated to the inner synapse shapes).
    pub fn try_forward(&self, x: &SpectralTensor) -> Result<SpectralTensor> {
        let [batch, units, bins] = x.dims();
        if units != self.synapse.in_units() {
            return Err(BbaError::shape_msg(
                "MaskedSpectralSynapse::forward",
                format!(
                    "[batch, {}, {}]",
                    self.synapse.in_units(),
                    self.synapse.bins()
                ),
                [batch, units, bins],
            ));
        }
        if bins != self.synapse.bins() {
            return Err(BbaError::Bins {
                op: "MaskedSpectralSynapse::forward",
                expected: self.synapse.bins(),
                actual: bins,
            });
        }
        let (h_re, h_im) = self.effective_gains();
        let (y_re, y_im) =
            neo_synk::bba::spectral_mix_forward(x.re.clone(), x.im.clone(), h_re, h_im);
        Ok(SpectralTensor { re: y_re, im: y_im })
    }

    /// [`try_forward`](Self::try_forward) with panic on error.
    pub fn forward(&self, x: &SpectralTensor) -> SpectralTensor {
        or_panic(self.try_forward(x))
    }

    /// Physical connections kept by the mask: `density * out * in`
    /// (recomputed from the mask values, host read).
    pub fn physical_connections(&self) -> usize {
        (self.density() * (self.synapse.out_units() * self.synapse.in_units()) as f32).round()
            as usize
    }
}

/// Convenience constructor mirroring the config style of the other synapses.
impl MaskedSpectralSynapse {
    /// Create from a full config (Cartesian gains) and density.
    pub fn from_config(config: &SpectralSynapseConfig, density: f32, device: &Device) -> Self {
        Self::new(config, density, config.seed, device)
    }
    /// Gain parameterization of the inner synapse.
    pub fn gain_param(&self) -> GainParam {
        self.synapse.gain_param
    }
}
