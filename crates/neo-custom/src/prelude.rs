//! Prelude: the names needed to create a user neuron in either
//! network kind.
//!
//! ```ignore
//! use neo_custom::prelude::*;
//! ```

pub use crate::bba::{
    CustomSpectralLayer, CustomSpectralNeuron, SaturatingResonator, SaturatingResonatorConfig,
    SpectralModelLevel, SpectralNeuronDefinition,
};
pub use crate::snn::advanced::{AdvancedNeuronModel, AdvancedToDynamic};
pub use crate::snn::neuron_program::{EquationNeuron, Integrator, NeuronProgram};
pub use crate::snn::simple_neuron::{SimpleNeuron, SimpleNeuronModel};
pub use crate::snn::tensor_neuron::TensorNeuron;
pub use crate::snn::{CustomNeuronInstance, CustomNeuronRegistry, DynamicNeuronModel};
