//! P5 TensorNeuron + P6 NeuronIR->Burn lowering + equivalence + P7 custom ops.

use std::collections::BTreeMap;

use burn::tensor::{Device, Tensor};
use neo_custom::snn::burn_lowering::{check_tensor_lowering, step_tensor, tensor_to_vec};
use neo_snn::expr::{Expr, NeuronOperator, OperatorRegistry};
use neo_custom::snn::neuron_ir::{NeuronIR, step_ir};
use neo_custom::snn::neuron_program::NeuronProgram;
use neo_snn::structural::neuron_def::BackendKind;

#[test]
fn p5_tensor_neuron_definition() {
    // reuse existing SpikingLayer custom FHN via TensorNeuron wrapper
    use neo_snn::spiking_layer::SpikingLayer;
    use neo_snn::stateful::Detach;
    use neo_snn::surrogate::Surrogate;

    #[derive(Clone)]
    struct Tiny;
    #[derive(Clone)]
    struct TinyState;
    impl Detach for TinyState { fn detach(self) -> Self { self } }
    impl SpikingLayer for Tiny {
        type Input = Tensor<2>;
        type Output = Tensor<2>;
        type State = TinyState;
        fn init_state(&self, _b: usize, _d: &Device) -> Self::State { TinyState }
        fn step<S: Surrogate + ?Sized>(&self, x: Tensor<2>, s: TinyState, _surr: &S) -> (Tensor<2>, TinyState) { (x, s) }
    }

    let tn = neo_custom::snn::tensor_neuron::TensorNeuron::new(Tiny, "test/tensor").learnable(vec!["a".into()]);
    let def = tn.definition();
    assert_eq!(def.metadata.level, neo_snn::structural::neuron_def::ModelLevel::Tensor);
    assert!(def.supports_autodiff());
    assert!(def.supports_batching());
    assert!(def.capabilities.training.tbptt);
    assert!(def.capabilities.training.surrogate_gradients);
    assert!(def.capabilities.training.learnable_parameters);
    assert!(def.capabilities.arbitrary_rust_callbacks); // not auto-ported to GPU
    assert!(def.supported_backends().contains(&BackendKind::BurnTensor));
    assert!(!def.check_backend(&BackendKind::GpuKernel).is_ok());
}

#[test]
fn p6_ir_to_burn_tensor_equivalence() {
    let dev = Device::flex();
    let prog = NeuronProgram::builder("user/fhn")
        .state("v", -1.0).state("w", 0.0)
        .parameter("a", 0.7).parameter("b", 0.8).parameter("tau", 12.5)
        .derivative("v", Expr::var("v").sub(Expr::var("v").pow(Expr::c(3.0)).div(Expr::c(3.0))).sub(Expr::var("w")))
        .derivative("w", Expr::var("v").add(Expr::param("a")).sub(Expr::param("b").mul(Expr::var("w"))).div(Expr::param("tau")))
        .integrator(neo_custom::snn::neuron_program::Integrator::Euler)
        .dt(0.1)
        .build_program();
    let ir = NeuronIR::lower(prog).unwrap();
    assert!(check_tensor_lowering(&ir).is_ok());
    assert!(ir.check_backend(&BackendKind::CpuReference).is_ok());
    assert!(ir.check_backend(&BackendKind::BurnTensor).is_ok()); // real Burn tensor lowering + equivalence test

    // CPU reference
    let mut cpu = ir.initial_state();
    // tensor
    let n = 1usize;
    let mut tstate: BTreeMap<String, Tensor<1>> = ir.variables.iter().map(|v| (v.name.clone(), Tensor::full([n], v.initial.unwrap_or(0.0) as f32, &dev))).collect();
    let tparams: BTreeMap<String, Tensor<1>> = ir.params_map().iter().map(|(k, v)| (k.clone(), Tensor::full([n], *v as f32, &dev))).collect();
    let empty_in = BTreeMap::new();
    let ops = OperatorRegistry::new();

    for step in 0..50u64 {
        // CPU
        let (ncpu, _) = step_ir(&ir, &cpu, &BTreeMap::new(), &BTreeMap::new(), &[], None, &ops).unwrap();
        cpu = ncpu;
        // tensor
        let (nt, _spike) = step_tensor(&ir, &tstate, &empty_in, &tparams, step as f64 * 0.1, 0.1, step, &dev).unwrap();
        tstate = nt;
    }
    let cpu_v = cpu.get("v").unwrap();
    let cpu_w = cpu.get("w").unwrap();
    let tv = tensor_to_vec(tstate.get("v").unwrap())[0] as f64;
    let tw = tensor_to_vec(tstate.get("w").unwrap())[0] as f64;
    assert!((cpu_v - tv).abs() < 1e-3, "v cpu={cpu_v} tensor={tv}");
    assert!((cpu_w - tw).abs() < 1e-3, "w cpu={cpu_w} tensor={tw}");
}

#[test]
fn p6_no_silent_cpu_fallback_unsupported_rejected() {
    // custom operator not lowered
    let p = NeuronProgram::builder("u").state("x", 1.0).derivative("x", Expr::custom("myop", vec![Expr::var("x")])).build_program();
    // `lower` accepts custom op structurally; tensor lowering rejects
    let ir = NeuronIR::lower(p).unwrap();
    assert!(check_tensor_lowering(&ir).is_err());
}

#[test]
fn p7_custom_operator_cpu_without_fork() {
    let p = NeuronProgram::builder("u").state("x", 3.0).derivative("x", Expr::custom("sq", vec![Expr::var("x")])).build_program();
    let ir = NeuronIR::lower(p).unwrap();
    let mut reg = OperatorRegistry::new();
    reg.register(NeuronOperator::custom("sq").arity(1).cpu(|a| Ok(a[0] * a[0])).differentiation(neo_snn::expr::DifferentiationRule::Custom(Expr::c(2.0).mul(Expr::local("arg0")))).fusable(true));
    // CPU execution with registered op
    let s = ir.initial_state();
    let (s2, _) = step_ir(&ir, &s, &BTreeMap::new(), &BTreeMap::new(), &[], None, &reg).unwrap();
    // dx/dt = x^2 = 9; Euler dt=1 -> x=3+9=12
    assert_eq!(s2.get("x"), Some(12.0));
    // unregistered -> error, no silent fallback
    assert!(step_ir(&ir, &s, &BTreeMap::new(), &BTreeMap::new(), &[], None, &OperatorRegistry::new()).is_err());
    // operator metadata declared
    let op = reg.get("sq").unwrap();
    assert!(op.backends.cpu && !op.backends.cubecl && op.fusable);
}

// ---------------------------------------------------------------------
// P5 gradient correctness on real Burn backend (existing custom tensor path)
// ---------------------------------------------------------------------

#[test]
fn p5_gradient_finite_and_correct_simple() {
    use burn::tensor::Tensor;
    let dev = Device::flex().autodiff();
    // f(x)=sum(x^2); df/dx=2x
    let x = Tensor::<1>::from_floats([1.0f32, 2.0, 3.0], &dev).require_grad();
    let loss = x.clone().powf_scalar(2.0f32).sum();
    let grads = loss.backward();
    let g = x.grad(&grads).unwrap();
    let v = tensor_to_vec(&g);
    assert!((v[0] - 2.0).abs() < 1e-3 && (v[1] - 4.0).abs() < 1e-3 && (v[2] - 6.0).abs() < 1e-3, "{v:?}");
    assert!(v.iter().all(|x| x.is_finite()));
}
