//! Checking a user model on the GPU (wgpu, e.g. AMD RX 5500 XT).
//!
//! Run on your machine:
//! ```bash
//! cargo run -p neo-custom --features wgpu --example gpu_custom_neuron
//! ```
//!
//! Requires a wgpu adapter. On Windows with AMD: DX12/Vulkan. NOT Flex/CPU.
//! Make sure a physical GPU is selected (see the adapter output below).

use std::collections::BTreeMap;

use burn::tensor::{Device, DeviceKind, Tensor};
use neo_custom::snn::burn_lowering::{check_tensor_lowering, step_tensor, tensor_to_vec};
use neo_snn::expr::Expr;
use neo_custom::snn::neuron_ir::{NeuronIR, step_ir};
use neo_custom::snn::neuron_program::{Integrator, NeuronProgram};
use neo_snn::expr::OperatorRegistry;
use neo_snn::structural::neuron_def::BackendKind;

fn my_custom_model() -> NeuronIR {
    // User model. No changes to the NeuroLib sources.
    // Example: FitzHugh-Nagumo, two variables.
    NeuronProgram::builder("user/my_fhn")
        .state("v", -1.0).state("w", 0.0)
        .parameter("a", 0.7).parameter("b", 0.8).parameter("tau", 12.5)
        .input("current")
        .derivative("v", Expr::var("v").sub(Expr::var("v").pow(Expr::c(3.0)).div(Expr::c(3.0))).sub(Expr::var("w")).add(Expr::input("current")))
        .derivative("w", Expr::var("v").add(Expr::param("a")).sub(Expr::param("b").mul(Expr::var("w"))).div(Expr::param("tau")))
        .integrator(Integrator::Euler).dt(0.1)
        .build().unwrap().ir
}

fn main() {
    let ir = my_custom_model();

    // 1) Can it be lowered to a Burn tensor at all (and to GPU)?
    match check_tensor_lowering(&ir) {
        Ok(()) => println!("check_tensor_lowering: OK (no silent CPU fallback, no unsupported operations)"),
        Err(e) => { println!("check_tensor_lowering: FAILED {e}"); return; }
    }
    println!("check_backend(BurnTensor): {:?}", ir.check_backend(&BackendKind::BurnTensor).is_ok());
    println!("check_backend(GpuKernel):  {:?} (CubeCL/GPU auto-exec NOT claimed)", ir.check_backend(&BackendKind::GpuKernel).is_ok());

    // 2) GPU selection. `Device::wgpu(DeviceKind::DiscreteGpu(0))`. NOT Flex.
    //    On Windows: DX12/Vulkan; on Linux: Vulkan; you can set `WGPU_BACKEND=DX12|VULKAN`.
    let device = Device::wgpu(DeviceKind::DiscreteGpu(0));
    println!("device: {device:?}");
    println!("-> Check the adapter name in the wgpu logs: it should be your AMD RX 5500 XT, NOT software Vulkan/lavapipe.");

    let n = 1024usize; // batch/units on the GPU
    let dt = 0.1f32;
    let params: BTreeMap<String, Tensor<1>> = ir.params_map().iter().map(|(k, v)| (k.clone(), Tensor::full([n], *v as f32, &device))).collect();
    let inputs: BTreeMap<String, Tensor<1>> = [("current".to_string(), Tensor::full([n], 0.5f32, &device))].into_iter().collect();

    // 3) Initial state on the GPU
    let mut gpu: BTreeMap<String, Tensor<1>> = ir.variables.iter().map(|v| (v.name.clone(), Tensor::full([n], v.initial.unwrap_or(0.0) as f32, &device))).collect();

    // CPU reference with the same initial values
    let mut cpu = ir.initial_state();
    let mut cpu_inputs = BTreeMap::new();
    cpu_inputs.insert("current".to_string(), 0.5f64);

    // 4) One step: GPU vs CPU reference
    let (gpu_next, _spike_gpu) = step_tensor(&ir, &gpu, &inputs, &params, 0.0, dt as f64, 0, &device).unwrap();
    let (cpu_next, _) = step_ir(&ir, &cpu, &cpu_inputs, &BTreeMap::new(), &[], Some(dt as f64), &OperatorRegistry::new()).unwrap();

    let gpu_v = tensor_to_vec(gpu_next.get("v").unwrap())[0];
    println!("GPU v[0]={gpu_v}   CPU v={}   |diff|={}", cpu_next.get("v").unwrap(), (gpu_v as f64 - cpu_next.get("v").unwrap()).abs());
    assert!((gpu_v as f64 - cpu_next.get("v").unwrap()).abs() < 1e-3, "GPU vs CPU mismatch");

    // 5) Running a sequence on the GPU
    for step in 1..10u64 {
        let (next, _) = step_tensor(&ir, &gpu, &inputs, &params, step as f64 * dt as f64, dt as f64, step, &device).unwrap();
        gpu = next;
        let _ = &mut cpu;
    }
    println!("GPU sequence finite: {}", gpu.values().all(|t| t.clone().into_data().as_slice::<f32>().unwrap().iter().all(|x| x.is_finite())));
    println!("OK. If adapter = your RX 5500 XT, the user model runs through the graphics card (wgpu).");
}
