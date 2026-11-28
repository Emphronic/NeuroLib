//! P0: freeze legacy public contracts. These compile-time assertions fail if
//! `DynamicNeuronModel` / `SpikingLayer` / registry / codec / migration surfaces
//! change incompatibly. Old user models keep compiling; nothing is rewritten.

use neo_snn::scalar::Scalar;
use neo_snn::spiking_layer::SpikingLayer;
use neo_snn::structural::custom::{CustomCodec, CustomNeuronInstance, CustomNeuronRegistry, CustomStateEntry, DynamicNeuronModel};
use neo_snn::structural::{StateMigration, StructuralResult, NeuronParam};
use neo_snn::stateful::Detach;

// --- DynamicNeuronModel exact surface (signature freeze) ---
fn assert_dynamic_surface<T: Scalar, M: DynamicNeuronModel<T>>(m: &M, state: &mut M::State, ctx: &neo_snn::structural::custom::NeuronStepContext<T>) {
    let _id: &'static str = m.model_id();
    let _ver: u32 = m.schema_version();
    let _init: M::State = m.init_state();
    let _step: StructuralResult<bool> = m.step(T::ZERO, state, ctx);
    let _validate: StructuralResult<()> = m.validate(&neo_snn::structural::ParamLimits::default());
    let _mem: Option<T> = m.membrane(state);
    let _thr: Option<T> = m.threshold();
    let _range: Option<(T, T)> = m.membrane_range();
    let mut mm = m.clone();
    mm.state_set_mem(state, T::ZERO);
    let _finite: bool = M::state_is_finite(state);
    let _obs = m.observe(state);
    let _params = m.params();
    let _set = mm.set_param(NeuronParam::Threshold, T::ONE);
    let _mig = m.migrate_from_custom(state_to_entry(state), StateMigration::Compatible);
    let _migb = m.migrate_from_builtin(None, StateMigration::Reset);
    let _x = m.crossover(m, true);
    let _ = _migb; let _ = _x; let _ = _set; let _ = _params; let _ = _obs; let _ = _finite; let _ = _range; let _ = _thr; let _ = _mem; let _ = _step; let _ = _init; let _ = _ver; let _ = _id;
    let _codec: Option<Box<dyn CustomCodec<T>>> = m.codec();
    let _custom = m.custom_params();
    let _ = _custom; let _ = _codec;
    let _gp = m.get_custom_param("x");
    let _sp = mm.set_custom_param("x", T::ONE);
    let _ = _gp; let _ = _sp;
    let _ = _mig;
}

fn state_to_entry<S: CustomStateEntry<T>, T: Scalar>(_s: &mut S) -> &dyn CustomStateEntry<T> { unreachable!() }

// --- SpikingLayer exact surface ---
fn assert_spiking_layer<L: SpikingLayer>(l: &L) {
    let _ = l;
}

#[test]
fn legacy_contracts_freeze() {
    // compile-time only; the assertion fns aren't called
    let _: fn(&(), &mut (), &neo_snn::structural::custom::NeuronStepContext<f32>) = |_, _, _| {};
    fn _gen<T: Scalar, M: DynamicNeuronModel<T>>() {}
    fn _gen2<L: SpikingLayer>() {}
    let _ = assert_spiking_layer::<NoopLayer>;
    let _ = assert_dynamic_surface::<f32, NoopDyn>;
}

struct NoopLayer;
impl SpikingLayer for NoopLayer {
    type Input = burn::tensor::Tensor<2>;
    type Output = burn::tensor::Tensor<2>;
    type State = NoopDetach;
    fn init_state(&self, _b: usize, _d: &burn::tensor::Device) -> Self::State { NoopDetach }
    fn step<S: neo_snn::surrogate::Surrogate + ?Sized>(&self, x: Self::Input, s: Self::State, _surr: &S) -> (Self::Output, Self::State) { (x, s) }
}
#[derive(Clone)]
struct NoopDetach;
impl Detach for NoopDetach { fn detach(self) -> Self { self } }

#[derive(Clone, Debug)]
struct NoopDyn;
#[derive(Clone, Debug, PartialEq)]
struct NoopState;
impl CustomStateEntry<f32> for NoopState {
    fn as_any(&self) -> &dyn std::any::Any { self }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any { self }
    fn model_id(&self) -> &'static str { "noop" }
    fn schema_version(&self) -> u32 { 1 }
    fn is_finite(&self) -> bool { true }
    fn membrane(&self) -> Option<f32> { None }
    fn set_membrane(&mut self, _v: f32) {}
    fn cloned_box(&self) -> Box<dyn CustomStateEntry<f32>> { Box::new(self.clone()) }
    fn state_eq_box(&self, _o: &dyn CustomStateEntry<f32>) -> bool { true }
}
impl DynamicNeuronModel<f32> for NoopDyn {
    type State = NoopState;
    fn model_id(&self) -> &'static str { "noop" }
    fn init_state(&self) -> Self::State { NoopState }
    fn step(&self, _i: f32, _s: &mut Self::State, _c: &neo_snn::structural::custom::NeuronStepContext<f32>) -> StructuralResult<bool> { Ok(false) }
}

#[test]
fn registry_and_instance_surface() {
    let mut reg = CustomNeuronRegistry::<f32>::new();
    let _ = reg.register_instance(CustomNeuronInstance::new(NoopDyn));
    let _ = reg.definition("noop");
    let _ = reg.get("noop");
    let _ = reg.create("noop", 1, &[], &[]);
    // new NeuronDefinition adapter
    let _def = neo_snn::structural::neuron_def::NeuronDefinition::from_dynamic(&NoopDyn);
    let inst = CustomNeuronInstance::new(NoopDyn);
    let _ = inst.definition();
    let _ = inst.supported_backends();
    let _ = inst.supports_autodiff();
    let _ = inst.supports_batching();
    let _ = inst.supports_custom_events();
    let _ = inst.supports_sparse_execution();
    let _ = reg; // registry unused after asserts
}
