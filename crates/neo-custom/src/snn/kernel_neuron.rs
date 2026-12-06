//! **KernelNeuron** (level 5): custom optimized computational kernels (GeNN-style).
//!
//! Two distinct mechanisms (§12), honestly scoped:
//!
//! 1. **Automatic `NeuronIR` lowering** ([`crate::snn::neuron_ir`],
//!    [`crate::snn::burn_lowering`]) for *declarative* models. CPU + Burn tensor
//!    lowering implemented; CubeCL/GPU lowering is only available where the used
//!    operations are supported and tested — `check_backend` rejects otherwise.
//!    **Arbitrary Rust is NOT auto-converted to a GPU kernel.**
//! 2. **Manual user kernels**: implement [`NeuronKernel`]; provide a CPU reference
//!    (`cpu_reference`) plus optional backend-specific implementations
//!    (`tensor_impl`, `cubecl_impl` names / [`KernelBackendImpl`]). Custom
//!    operators registered via [`NeuronOperator`] work without forking NeuroLib.
//!
//! No silent CPU fallback when a GPU backend is selected (§12.1).

use neo_snn::expr::{NeuronOperator, OperatorBackend, OperatorRegistry};
use neo_snn::structural::neuron_def::{BackendKind, NeuronCapabilities, NeuronDefinition, NeuronMetadata, ModelLevel};

/// Backend-specific kernel implementation handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelBackendImpl {
    /// CPU reference only.
    CpuReference,
    /// Named Burn tensor implementation.
    Tensor(String),
    /// Named CubeCL kernel.
    CubeCL(String),
    /// Custom backend.
    Custom { /// Backend name.
        backend: String, /// Impl name.
        name: String },
}

/// **NeuronKernel** (level 5). CPU reference is mandatory; backend impls optional.
pub trait NeuronKernel {
    /// State (arbitrary user layout; see `state_layout`).
    type State: Clone;

    /// Stable kernel id.
    fn kernel_id(&self) -> &'static str;

    /// **CPU reference implementation** (always required).
    fn cpu_reference(&self, inputs: &KernelInputs, state: &mut Self::State, out: &mut KernelOutputs);

    /// Backend-specific implementations declared.
    fn backend_impls(&self) -> Vec<KernelBackendImpl> {
        vec![KernelBackendImpl::CpuReference]
    }
    /// Extra kernel parameters.
    fn kernel_params(&self) -> Vec<(String, f64)> { Vec::new() }
    /// Custom state layout name.
    fn state_layout(&self) -> &str { "default" }
    /// Specialized execution notes.
    fn execution_notes(&self) -> &str { "" }

    /// Honest capability check.
    fn supports_backend(&self, backend: &BackendKind) -> bool {
        match backend {
            BackendKind::CpuDynamic | BackendKind::CpuReference => true,
            BackendKind::BurnTensor => self.backend_impls().iter().any(|i| matches!(i, KernelBackendImpl::Tensor(_))),
            BackendKind::CubeCLCpu | BackendKind::GpuKernel => self.backend_impls().iter().any(|i| matches!(i, KernelBackendImpl::CubeCL(_))),
            BackendKind::Custom(_) => self.backend_impls().iter().any(|i| matches!(i, KernelBackendImpl::Custom { .. })),
        }
    }

    /// Unified definition.
    fn definition(&self) -> NeuronDefinition<f32> {
        let mut supported = vec![BackendKind::CpuDynamic, BackendKind::CpuReference];
        for i in self.backend_impls() {
            match i {
                KernelBackendImpl::CpuReference => {}
                KernelBackendImpl::Tensor(_) => supported.push(BackendKind::BurnTensor),
                KernelBackendImpl::CubeCL(_) => { supported.push(BackendKind::CubeCLCpu); supported.push(BackendKind::GpuKernel); }
                KernelBackendImpl::Custom { backend, .. } => supported.push(BackendKind::Custom(backend)),
            }
        }
        NeuronDefinition {
            metadata: NeuronMetadata::new(self.kernel_id(), self.kernel_id()).level(ModelLevel::Kernel),
            state_schema: neo_snn::structural::neuron_def::StateSchema::arbitrary(),
            parameters: neo_snn::structural::neuron_def::ParameterSchema::default(),
            inputs: neo_snn::structural::neuron_def::InputSchema::legacy_scalar_current(),
            outputs: neo_snn::structural::neuron_def::OutputSchema::default(),
            spike_rule: neo_snn::structural::neuron_def::SpikeRule::Custom,
            reset_rule: neo_snn::structural::neuron_def::ResetRule::Custom,
            capabilities: NeuronCapabilities { supported_backends: supported, full_control: true, arbitrary_rust_callbacks: true, ..Default::default() },
        }
    }
}

/// Kernel inputs.
#[derive(Debug, Clone, Default)]
pub struct KernelInputs {
    /// Named scalar inputs.
    pub scalars: std::collections::BTreeMap<String, f64>,
    /// Extra kernel params.
    pub params: std::collections::BTreeMap<String, f64>,
}
/// Kernel outputs.
#[derive(Debug, Clone, Default)]
pub struct KernelOutputs {
    /// Named outputs.
    pub values: std::collections::BTreeMap<String, f64>,
    /// Spike.
    pub spiked: bool,
}

/// Type-erased kernel wrapper.
pub struct KernelNeuron<K: NeuronKernel> {
    /// Inner kernel.
    pub kernel: K,
    /// Custom operator registry (shared with `Expr`).
    pub operators: OperatorRegistry,
}

impl<K: NeuronKernel> KernelNeuron<K> {
    /// Wrap.
    pub fn new(kernel: K) -> Self { Self { kernel, operators: OperatorRegistry::new() } }
    /// Register a custom operator.
    pub fn register_operator(&mut self, op: NeuronOperator) { self.operators.register(op); }
    /// Run CPU reference.
    pub fn run_cpu(&self, inputs: &KernelInputs, state: &mut K::State) -> KernelOutputs {
        let mut out = KernelOutputs::default();
        self.kernel.cpu_reference(inputs, state, &mut out);
        out
    }
    /// Honest backend support.
    pub fn supports_backend(&self, backend: &BackendKind) -> bool { self.kernel.supports_backend(backend) }
    /// Is a custom op available on `backend`?
    pub fn operator_supports(&self, name: &str, backend: OperatorBackend) -> bool { self.operators.supports(name, backend) }
}

/// Re-export for callers.
pub use neo_snn::expr::NeuronOperator as CustomOperator;
