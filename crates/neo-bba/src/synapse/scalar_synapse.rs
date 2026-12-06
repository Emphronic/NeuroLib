//! [`ScalarSynapse`]: one complex gain per physical connection, shared
//! by all bins — per bin this is exactly a dense ANN layer.

use burn::module::{Module, Param};
use burn::tensor::{Device, Tensor};

use crate::error::{BbaError, Result, or_panic};
use crate::noise::LcgRng;
use crate::spectrum::SpectralTensor;

/// Configuration of a [`ScalarSynapse`].
#[derive(Debug, Clone, Copy)]
pub struct ScalarSynapseConfig {
    /// Input units.
    pub in_units: usize,
    /// Output units.
    pub out_units: usize,
    /// Initialization scale.
    pub init_scale: f32,
    /// Initialization seed.
    pub seed: u64,
}

impl Default for ScalarSynapseConfig {
    fn default() -> Self {
        Self {
            in_units: 1,
            out_units: 1,
            init_scale: 0.5,
            seed: 42,
        }
    }
}

impl ScalarSynapseConfig {
    /// New configuration.
    pub fn new(in_units: usize, out_units: usize) -> Self {
        Self {
            in_units,
            out_units,
            ..Default::default()
        }
    }
    /// Set the initialization scale.
    pub fn with_init_scale(mut self, init_scale: f32) -> Self {
        self.init_scale = init_scale;
        self
    }
    /// Set the initialization seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    /// Create the layer.
    pub fn init(&self, device: &Device) -> ScalarSynapse {
        ScalarSynapse::new(self, device)
    }
}

/// Per-connection complex gain, identical in every bin. With
/// `weight_im == 0` this is a plain dense ANN layer; [`SpectralSynapse`](super::SpectralSynapse)
/// with gains tied across bins reduces to the same thing (tested).
#[derive(Module, Debug)]
pub struct ScalarSynapse {
    /// Real gains `[out, in]`.
    pub weight_re: Param<Tensor<2>>,
    /// Imaginary gains `[out, in]`.
    pub weight_im: Param<Tensor<2>>,
    /// Input units.
    #[module(skip)]
    in_units: usize,
    /// Output units.
    #[module(skip)]
    out_units: usize,
}

impl ScalarSynapse {
    /// Create from configuration.
    pub fn new(config: &ScalarSynapseConfig, device: &Device) -> ScalarSynapse {
        let n = config.out_units * config.in_units;
        let mut rng = LcgRng::new(config.seed);
        let re: Vec<f32> = (0..n).map(|_| rng.gaussian() * config.init_scale).collect();
        let im: Vec<f32> = (0..n).map(|_| rng.gaussian() * config.init_scale).collect();
        Self {
            weight_re: Param::from_tensor(
                Tensor::<1>::from_floats(re.as_slice(), device)
                    .reshape([config.out_units, config.in_units]),
            ),
            weight_im: Param::from_tensor(
                Tensor::<1>::from_floats(im.as_slice(), device)
                    .reshape([config.out_units, config.in_units]),
            ),
            in_units: config.in_units,
            out_units: config.out_units,
        }
    }

    /// Build from explicit `[out, in]` gain tensors.
    pub fn with_tensors(re: Tensor<2>, im: Tensor<2>) -> Self {
        let [out_units, in_units] = re.dims();
        assert_eq!(
            re.dims(),
            im.dims(),
            "ScalarSynapse::with_tensors: re/im shapes differ"
        );
        Self {
            weight_re: Param::from_tensor(re),
            weight_im: Param::from_tensor(im),
            in_units,
            out_units,
        }
    }

    /// Input units.
    pub fn in_units(&self) -> usize {
        self.in_units
    }
    /// Output units.
    pub fn out_units(&self) -> usize {
        self.out_units
    }
    /// Number of physical (= scalar-parameter, per bin) connections: `out * in`.
    pub fn physical_connections(&self) -> usize {
        self.out_units * self.in_units
    }

    /// Forward with shape check on units (bins come from the input).
    pub fn try_forward(&self, x: &SpectralTensor) -> Result<SpectralTensor> {
        let [batch, units, bins] = x.dims();
        if units != self.in_units {
            return Err(BbaError::shape_msg(
                "ScalarSynapse::forward",
                format!("[batch, {}, bins]", self.in_units),
                [batch, units, bins],
            ));
        }
        let h_re = self
            .weight_re
            .val()
            .reshape([self.out_units, self.in_units, 1])
            .expand([self.out_units, self.in_units, bins]);
        let h_im = self
            .weight_im
            .val()
            .reshape([self.out_units, self.in_units, 1])
            .expand([self.out_units, self.in_units, bins]);
        let (y_re, y_im) =
            neo_synk::bba::spectral_mix_forward(x.re.clone(), x.im.clone(), h_re, h_im);
        Ok(SpectralTensor { re: y_re, im: y_im })
    }

    /// [`try_forward`](Self::try_forward) with panic on error.
    pub fn forward(&self, x: &SpectralTensor) -> SpectralTensor {
        or_panic(self.try_forward(x))
    }
}
