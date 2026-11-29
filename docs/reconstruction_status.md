# NeuroLib — reconstruction status (user neural models)

Status of the five-level architecture. **Honest capability reporting:** a backend
is only listed as supported where implemented and tested; nothing is silently
computed on CPU when a GPU backend is selected; arbitrary Rust is **not**
auto-converted to a GPU kernel.

## Levels

| Level | Interface | Status |
|---|---|---|
| 1 SimpleNeuron | `simple_neuron::SimpleNeuronModel` + `SimpleNeuron` (→ legacy `DynamicNeuronModel`) | **Implemented + tested.** Charge required; Fire/Reset default from `SpikeRule`/`ResetRule`, fully overridable. Multi-variable state (`VariableState`), arbitrary extra Rust fields, custom params. Examples: IF/LIF/ALIF/Izhikevich/AdEx (`examples/simple_neuron_levels.rs`). |
| 2 EquationNeuron | `neuron_program::NeuronProgram` + `expr::Expr` → `neuron_ir::NeuronIR` → CPU `step_ir`; `EquationNeuron` | **Implemented + tested.** Arbitrary #state/params/inputs; differential/discrete/algebraic/conditional/event-driven/stochastic; integrators Euler/Midpoint(RK2)/RK4/ExponentialEuler (Adaptive = later phase, rejected); event/reset DSL (multi-condition, priority, once/repeating, spike/received/time/state, modulator); validation (unknown var/param/input, type, cycle, invalid condition, missing param, unknown op, ports); NaN/Inf check; `optimize` (constant folding, CSE, simplification, dead-var elimination); serde serialization. |
| 3 AdvancedNeuron | `advanced::AdvancedNeuronModel` + `AdvancedNeuronInstance` + `AdvancedToDynamic` | **Implemented + tested.** Full step control (no forced Charge→Fire→Reset); arbitrary Rust state; multi-port in/out; custom events; optional hooks; `reset_state`; `validate`; `observe`/`observe_all`; binary reduction for legacy network; full `NeuronOutput` separately. |
| 4 TensorNeuron | `tensor_neuron::TensorNeuron<L: SpikingLayer>` | **Implemented + tested.** `SpikingLayer` **not** rewritten; arbitrary tensor state; batch; `Detach`; `Surrogate`; custom tensor ops; Burn autodiff; BPTT/TBPTT; learnable params; `ResetGradientPolicy`; per-variable `GradientPolicy`; `custom_tensor_neuron` FHN keeps working. |
| 5 KernelNeuron | `kernel_neuron::NeuronKernel` + `kernel_neuron::CustomOperator` (`expr::NeuronOperator`) | **CPU + custom-op + IR-lowering scope implemented + tested.** Mandatory `cpu_reference`; optional `KernelBackendImpl::{Tensor,CubeCL,Custom}`; honest `supports_backend`. **CubeCL/GPU path is NOT auto-generated** (see P6/P7). |

## Shared `NeuronDefinition` (P1)

`structural::neuron_def::NeuronDefinition` = `NeuronMetadata` + `StateSchema` +
`ParameterSchema` + `InputSchema` + `OutputSchema` + spike rule + reset rule +
`NeuronCapabilities`. `NeuronDefinition::from_dynamic`, `CustomNeuronInstance::definition`,
`CustomNeuronRegistry::definition`, `EquationNeuron::definition`, `TensorNeuron::definition`,
`NeuronKernel::definition`. `NeuronCapabilities::{supported_backends, supports_autodiff,
supports_batching, supports_custom_events, supports_sparse_execution, check_backend}`.
**Parameter change mechanisms are distinct:** manual / `learnable` / `evolvable` + `CustomParamMutation`.

## Backends (§12/§13) — what is real

- **CPU dynamic** (`DynamicNetwork` + legacy `DynamicNeuronModel`): always.
- **CPU reference** (`neuron_ir::step_ir`): always (no GPU, no silent CPU mixing).
- **Burn tensor** (`burn_lowering`, Burn 0.22 runtime `Device`, autodiff where supported): `Expr` elementwise + Euler/Midpoint/RK4; **rejects** custom ops, stochastic, event-driven, exponential-euler, discrete event actions; no silent CPU fallback; autodiff only for supported ops. (`check_tensor_lowering`.)
- **CubeCL / GPU kernel**: **not** auto-generated. `NeuronOperator::cubecl(...)`, `NeuronKernel::KernelBackendImpl::CubeCL`, `BackendKind::{CubeCLCpu,GpuKernel}` exist; `check_backend` rejects unless a real backend impl is provided + tested. Flex ≠ GPU proof.

## Serialization / migration / registry (P14)

Preserved + extended: `CustomNeuronRegistry`, `CustomCodec`, `schema_version`, `StateMigration`
(+`on_migration`/`on_checkpoint_*`), state+parameter independent, checkpoint `FORMAT_VERSION` +
checksum, `UnknownCustomModel`, `UnsupportedSchemaVersion`, restoration-continuation. **Added:**
`NeuronProgram`/`NeuronIR` serde JSON auto-serialization; stable ids; separate
`schema_version`/`config_version`; `NeuronMetadata` serde.

## Evolution (P15)

Existing `DynamicNeuronModel::mutate`/`crossover`, `CustomParamMutation`, structural evolution,
`model_mutate_prob`, custom hooks. Added `neuron_evolution::{EvolutionMode::{Parameter,Structural,
Model}, StructuralMutation, mutate_parameter, structural_crossover_hint}`, `EvolutionCapabilities`,
`AdvancedNeuronModel::on_evolution_*`. Arbitrary Rust is not blindly mutated.

## Monitoring (P16)

`monitor::{StateMonitor, ParameterMonitor, SpikeMonitor, EventMonitor, InputMonitor, OutputMonitor,
GradientMonitor, SolverMonitor, StepTrace}`. Step trace renders §16 block. **Debug mode.**

## Synaptic integration (P9)

Separation kept: neuron dynamics / synapse transfer / network delivery / plasticity. Custom neurons
run in `DynamicNetwork` with current+conductance synapses, delays, modulators, STP, STDP, Reward
STDP, inhibitory plasticity, Dale, custom rules (existing `structural`). `event_engine::{EventRouter,
EventQueue, SynapseAdapter, CurrentSynapse, ConductanceSynapse, Route}` routes **all** `NeuronOutput`
kinds ordered; full multi-output is not reduced inside `event_engine`. Legacy `DynamicNetwork`
reduces to binary spike (documented); `AdvancedToDynamic::step_advanced` / `step_ir` expose full output.
**Non-breaking `step_multi`** on `DynamicNeuronModel`/`CustomNeuronInstance`/`NeuronModel`
returns full `NeuronOutput`; `AdvancedToDynamic` overrides it; legacy `step`→`bool` unchanged.

## Explicitly NOT done (honest, not promised)

- **CubeCL execution**: `NeuronIR -> CubeCL` **source generation** (`cubecl_lowering::generate_cubecl_kernel`, `check_cubecl_lowering`) implemented; generated `#[cube]` source is **not auto-compiled/executed** here; Euler emission (multi-stage RK needs explicit lowering); `check_backend(CubeCLCpu/GpuKernel)` returns `Err` (no silent CPU). Manual CubeCL via `neo-synk` + `NeuronOperator::cubecl` + `KernelBackendImpl::CubeCL`. (§12.1/§12.2.)
- **GPU tensor execution**: real `NeuronIR -> Burn wgpu` path (`burn_lowering::step_tensor` + `Device::wgpu`, `neo-snn/features/wgpu`, `cubecl` feature); no silent CPU fallback. `check_backend(BurnTensor)` reflects actual `check_tensor_lowering`. **`check_backend(GpuKernel)` stays `Err`.** A `#[cfg(feature="wgpu")]` test exists; **physical GPU verification must run on your RX 5500 XT** (see commands below); not claimed as verified here. Flex≠GPU. (§18.5.)
- **Adaptive solver**: separate later phase; `Integrator::Adaptive` rejected (§5.4).
- **Full multi-port *routing* inside `DynamicNetwork`'s core spike loop**: core reduces to binary for synaptic propagation; `step_multi` exposes full `NeuronOutput` + `event_engine` routes it; `step_advanced`/`step_ir` carry multi-output. Legacy scalar/bool preserved.
- **IR optimizations**: constant folding/CSE/simplification/dead-var elimination done; state-layout/fusion/loop/backend-specific lowering partial (§11.2).
- **Arbitrary Rust → GPU**: never promised (§2.2/§22.8).

## Test GPU on your machine (AMD RX 5500 XT, wgpu)

```bash
# requires a wgpu-capable adapter (Vulkan on Linux, DX12/Metal on Win/Mac; or software lavapipe)
cargo test -p neo-snn --features wgpu --test gpu_codegen wgpu_gpu_tensor_execution_real_device
# manual CubeCL fused kernels already in neo-synk:
cargo test -p neo-synk --features wgpu gpu_
```
Verify it picked your physical GPU (wgpu adapter name); a `Flex`/CPU device is **not** GPU proof.
`check_backend(GpuKernel)` is `Err` until a real CubeCL/GPU path is tested on hardware.

## P0 (frozen contracts)

`DynamicNeuronModel` + `SpikingLayer` unchanged; `tests/legacy_api_freeze.rs`,
`tests/custom_dynamic_neuron.rs`, `tests/custom_tensor_neuron.rs`, registry/codec/migration
regression tests; examples `custom_dynamic_neuron`, `custom_tensor_neuron`, `mixed_custom_network`.
