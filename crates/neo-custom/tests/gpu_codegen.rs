//! P6/P7 GPU honest checks + CubeCL source generation. GPU execution tests are
//! `#[cfg(feature="wgpu")]` and require a real wgpu device; Flex/CPU ≠ GPU.

use neo_custom::snn::burn_lowering::check_tensor_lowering;
use neo_custom::snn::cubecl_lowering::{check_cubecl_lowering, generate_cubecl_kernel};
use neo_snn::expr::Expr;
use neo_custom::snn::neuron_ir::NeuronIR;
use neo_custom::snn::neuron_program::{Integrator, NeuronProgram};
use neo_snn::structural::neuron_def::BackendKind;

fn fhn_ir() -> NeuronIR {
    NeuronProgram::builder("user/fhn").state("v", -1.0).state("w", 0.0)
        .parameter("a", 0.7).parameter("b", 0.8).parameter("tau", 12.5)
        .derivative("v", Expr::var("v").sub(Expr::var("v").pow(Expr::c(3.0)).div(Expr::c(3.0))).sub(Expr::var("w")))
        .derivative("w", Expr::var("v").add(Expr::param("a")).sub(Expr::param("b").mul(Expr::var("w"))).div(Expr::param("tau")))
        .integrator(Integrator::Euler).dt(0.1).build().unwrap().ir
}

#[test]
fn cubecl_source_generation() {
    let ir = fhn_ir();
    assert!(check_tensor_lowering(&ir).is_ok());
    assert!(check_cubecl_lowering(&ir).is_ok());
    let src = generate_cubecl_kernel(&ir, "neuron_step").unwrap();
    assert!(src.contains("#[cube(launch_unchecked)]"));
    assert!(src.contains("pub fn neuron_step"));
    assert!(src.contains("NOT compiled/executed"));
    // honest: generated source is not claimed as a tested GPU backend
    assert!(ir.check_backend(&BackendKind::GpuKernel).is_err());
    assert!(ir.check_backend(&BackendKind::CubeCLCpu).is_err());
}

#[test]
fn cubecl_rejects_unsupported() {
    // custom operator needs explicit CubeCL kernel
    let p = NeuronProgram::builder("u").state("x", 1.0).derivative("x", Expr::custom("nope", vec![Expr::var("x")])).build_program();
    let ir = NeuronIR::lower(p).unwrap();
    assert!(check_cubecl_lowering(&ir).is_err());
    assert!(generate_cubecl_kernel(&ir, "k").is_err());
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_gpu_tensor_execution_real_device() {
    use burn::tensor::{Device, DeviceKind, Tensor};
    use std::collections::BTreeMap;
    // Real wgpu GPU device (e.g. AMD RX 5500 XT / Vulkan|DX12|Metal). NOT Flex.
    let device = Device::wgpu(DeviceKind::DiscreteGpu(0));
    let ir = fhn_ir();
    let n = 4usize;
    let states: BTreeMap<String, Tensor<1>> = ir.variables.iter()
        .map(|v| (v.name.clone(), Tensor::full([n], v.initial.unwrap_or(0.0) as f32, &device))).collect();
    let params: BTreeMap<String, Tensor<1>> = ir.params_map().iter().map(|(k, v)| (k.clone(), Tensor::full([n], *v as f32, &device))).collect();
    let (next, _spike) = neo_custom::snn::burn_lowering::step_tensor(&ir, &states, &BTreeMap::new(), &params, 0.0, 0.1, 0, &device).unwrap();
    assert!(next.values().all(|t| t.clone().into_data().as_slice::<f32>().unwrap().iter().all(|x| x.is_finite())));
}
