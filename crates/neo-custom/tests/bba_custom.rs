//! User-defined BBA neuron through `neo_custom::bba`: a local model
//! written from scratch (not a `neo-bba` builtin), adapted to the
//! `SpectralLayer` contract by `CustomSpectralLayer`.

use burn::tensor::Device;
use neo_bba::error::Result;
use neo_bba::layer::{Detach, Session, SpectralLayer};
use neo_bba::spectrum::SpectralTensor;
use neo_custom::bba::{CustomSpectralLayer, CustomSpectralNeuron, SpectralModelLevel};

#[derive(Debug, Clone)]
struct EchoState {
    z: SpectralTensor,
}

impl Detach for EchoState {
    fn detach(self) -> Self {
        Self { z: self.z.detach() }
    }
}

/// `z' = 0.5 * z + gain * x` — a leaky spectral echo with a plain
/// (non-trainable) scalar gain field.
#[derive(Debug, Clone)]
struct EchoGain {
    gain: f32,
}

impl CustomSpectralNeuron for EchoGain {
    type State = EchoState;

    fn model_id(&self) -> &'static str {
        "test/echo_gain"
    }

    fn init_state(
        &self,
        batch: usize,
        units: usize,
        bins: usize,
        device: &Device,
    ) -> Self::State {
        EchoState {
            z: SpectralTensor::zeros(batch, units, bins, device),
        }
    }

    fn step(&self, x: &SpectralTensor, state: &mut Self::State) -> Result<SpectralTensor> {
        let y = SpectralTensor {
            re: state.z.re.clone().mul_scalar(0.5).add(x.re.clone().mul_scalar(self.gain)),
            im: state.z.im.clone().mul_scalar(0.5).add(x.im.clone().mul_scalar(self.gain)),
        };
        state.z = y.clone();
        Ok(y)
    }

    fn parameter_names(&self) -> Vec<&'static str> {
        vec!["gain"]
    }
}

fn dev() -> Device {
    Device::flex()
}

#[test]
fn custom_bba_neuron_runs_through_spectral_layer_contract() {
    let layer = CustomSpectralLayer::new(EchoGain { gain: 2.0 });
    let x = SpectralTensor::from_host(1, 1, 1, vec![1.0], vec![0.0], &dev());
    let ys = layer.forward_seq(vec![x.clone(), x]);
    // z1 = 2, z2 = 0.5*2 + 2 = 3
    let got: Vec<Vec<f32>> = ys
        .iter()
        .map(|y| y.re.clone().into_data().try_to_vec::<f32>().unwrap())
        .collect();
    assert_eq!(got, vec![vec![2.0], vec![3.0]]);
}

#[test]
fn custom_bba_neuron_session_and_definition() {
    let model = EchoGain { gain: 1.0 };
    let def = model.definition();
    assert_eq!(def.id, "test/echo_gain");
    assert_eq!(def.schema_version, 1);
    assert_eq!(def.bins, None);
    assert_eq!(def.parameters, vec!["gain".to_string()]);
    assert_eq!(def.level, SpectralModelLevel::Custom);

    let session = Session::new(CustomSpectralLayer::new(model), 1, &dev());
    let x = SpectralTensor::from_host(1, 1, 2, vec![1.0, 0.0], vec![0.0, 2.0], &dev());
    let y = session.step(x);
    assert_eq!(y.re.into_data().try_to_vec::<f32>().unwrap(), vec![1.0, 0.0]);
}

#[test]
fn custom_bba_bins_mismatch_is_typed_error() {
    use neo_custom::bba::SaturatingResonator;
    let layer = CustomSpectralLayer::new(SaturatingResonator::new(
        &Default::default(),
        2,
        &dev(),
    ));
    let x = SpectralTensor::from_host(1, 1, 3, vec![0.0; 3], vec![0.0; 3], &dev());
    let err = layer
        .try_step(&x, neo_bba::layer::Deferred::pending(1))
        .unwrap_err()
        .to_string();
    assert!(err.contains("expected 2 bins"), "{err}");
}
