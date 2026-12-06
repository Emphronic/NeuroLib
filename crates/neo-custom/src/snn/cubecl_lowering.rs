//! **P6/P7 GPU**: `NeuronIR -> CubeCL`.
//!
//! Two honest, distinct things:
//!
//! 1. **GPU tensor execution** (no hand-written CubeCL): use [`crate::snn::burn_lowering::step_tensor`]
//!    with a **wgpu** `Device` (`Device::wgpu(DeviceKind::DiscreteGpu(0))`, Burn `wgpu`
//!    feature; e.g. AMD RX 5500 XT / Vulkan|DX12|Metal). Burn lowers tensor ops to
//!    CubeCL/wgpu. **No silent CPU fallback.** Not feature-gated in this module but
//!    requires `neo-snn/features/wgpu`. Not verifiable on a GPU-less CI machine;
//!    `NeuronIR::check_backend(GpuKernel)` does NOT return `Ok` here.
//! 2. **CubeCL kernel source generation** ([`generate_cubecl_kernel`]): emit a
//!    `#[cube]` kernel string from `NeuronIR`. **Generated source is not auto-compiled
//!    or executed here** (CubeCL compiles `#[cube]` at Rust-compile-time); caller
//!    writes it into a `cubecl` crate / uses `neo_synk`. [`check_cubecl_lowering`]
//!    rejects unsupported ops. Manual CubeCL kernels use
//!    [`crate::snn::kernel_neuron::KernelBackendImpl::CubeCL`] / `NeuronOperator::cubecl`.
//!
//! Arbitrary Rust trait implementations are **not** converted to GPU. Autodiff on
//! GPU requires Burn/CubeCL-supported ops + a backward path.

use neo_snn::expr::Expr;
use crate::snn::burn_lowering::LoweringError;
use crate::snn::neuron_ir::NeuronIR;
use crate::snn::neuron_program::{Integrator, UpdateKind};

/// Check CubeCL lowering support (no silent CPU fallback).
pub fn check_cubecl_lowering(ir: &NeuronIR) -> Result<(), LoweringError> {
    // reuse tensor checks + extra
    crate::snn::burn_lowering::check_tensor_lowering(ir)?;
    for op in &ir.custom_operators {
        return Err(LoweringError::Unsupported(format!("custom operator `{op}` needs an explicit CubeCL kernel (NeuronOperator::cubecl)")));
    }
    Ok(())
}

/// Expr -> CubeCL scalar expression string.
fn expr_cubecl(e: &Expr, states_idx: &dyn Fn(&str) -> Option<usize>, params_idx: &dyn Fn(&str) -> Option<usize>, inputs_idx: &dyn Fn(&str) -> Option<usize>, locals: &dyn Fn(&str) -> Option<usize>, n: usize) -> Result<String, LoweringError> {
    match e {
        Expr::Const(v) => Ok(format!("{v}f32")),
        Expr::Var(v) => states_idx(v).map(|i| format!("out[i + {i}u32 * {n}u32]")).or_else(|| states_idx(v).map(|_| String::new())).ok_or_else(|| LoweringError::Missing(v.clone())).map(|_| {
            // current-state array read: `s[i + idx*N]`
            let idx = states_idx(v).unwrap();
            format!("s[i + {idx}u32 * {n}u32]")
        }),
        Expr::PrevVar(v) => states_idx(v).map(|idx| format!("prev[i + {idx}u32 * {n}u32]")).ok_or_else(|| LoweringError::Missing(v.clone())),
        Expr::Param(p) => params_idx(p).map(|idx| format!("params[{idx}u32]")).ok_or_else(|| LoweringError::Missing(p.clone())),
        Expr::Input(i) => Ok(inputs_idx(i).map(|idx| format!("inputs[i + {idx}u32 * {n}u32]")).unwrap_or_else(|| "0f32".into())),
        Expr::EventInput(i) => Ok(inputs_idx(i).map(|idx| format!("events[i + {idx}u32 * {n}u32]")).unwrap_or_else(|| "0f32".into())),
        Expr::Local(l) => locals(l).map(|_| format!("l_{l}")).ok_or_else(|| LoweringError::Missing(l.clone())),
        Expr::Time => Ok("t".into()),
        Expr::Dt => Ok("dt".into()),
        Expr::Step => Ok("step".into()),
        Expr::Spike => Ok("spike".into()),
        Expr::Add(a, b) => Ok(format!("({} + {})", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Sub(a, b) => Ok(format!("({} - {})", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Mul(a, b) => Ok(format!("({} * {})", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Div(a, b) => Ok(format!("({} / {})", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Pow(a, b) => Ok(format!("({}).powf({})", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Rem(a, b) => Ok(format!("({} % {})", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Neg(a) => Ok(format!("(-{})", ec(a, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Exp(a) => Ok(format!("({}).exp()", ec(a, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Ln(a) => Ok(format!("({}).ln()", ec(a, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Sin(a) => Ok(format!("({}).sin()", ec(a, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Cos(a) => Ok(format!("({}).cos()", ec(a, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Tanh(a) => Ok(format!("({}).tanh()", ec(a, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Sigmoid(a) => Ok(format!("(1f32 / (1f32 + (-({})).exp()))", ec(a, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Sqrt(a) => Ok(format!("({}).sqrt()", ec(a, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Abs(a) => Ok(format!("({}).abs()", ec(a, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Log { base, arg } => Ok(format!("({}).ln() / ({}).ln()", ec(arg, states_idx, params_idx, inputs_idx, locals, n)?, ec(base, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Min(a, b) => Ok(format!("({}).min({})", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Max(a, b) => Ok(format!("({}).max({})", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Clamp(a, b, c) => Ok(format!("({}).clamp({}, {})", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?, ec(c, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Cmp(op, a, b) => Ok(format!("(({} {} {}) as u32 as f32)", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, cube_cmp(*op), ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::And(a, b) => Ok(format!("((({} != 0f32) && ({} != 0f32)) as u32 as f32)", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Or(a, b) => Ok(format!("((({} != 0f32) || ({} != 0f32)) as u32 as f32)", ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Not(a) => Ok(format!("(({} == 0f32) as u32 as f32)", ec(a, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::If(c, a, b) => Ok(format!("if {} != 0f32 {{ {} }} else {{ {} }}", ec(c, states_idx, params_idx, inputs_idx, locals, n)?, ec(a, states_idx, params_idx, inputs_idx, locals, n)?, ec(b, states_idx, params_idx, inputs_idx, locals, n)?)),
        Expr::Custom { name, .. } => Err(LoweringError::Unsupported(format!("custom operator `{name}` needs explicit CubeCL kernel"))),
    }
}

fn ec(e: &Expr, s: &dyn Fn(&str) -> Option<usize>, p: &dyn Fn(&str) -> Option<usize>, i: &dyn Fn(&str) -> Option<usize>, l: &dyn Fn(&str) -> Option<usize>, n: usize) -> Result<String, LoweringError> { expr_cubecl(e, s, p, i, l, n) }

fn cube_cmp(op: neo_snn::expr::CmpOp) -> &'static str {
    use neo_snn::expr::CmpOp::*;
    match op { Lt => "<", Le => "<=", Gt => ">", Ge => ">=", Eq => "==", Ne => "!=" }
}

/// Generate a CubeCL `#[cube]` kernel source string from `NeuronIR`.
/// **Not compiled/executed here.** `n` = number of neurons.
pub fn generate_cubecl_kernel(ir: &NeuronIR, kernel_name: &str) -> Result<String, LoweringError> {
    check_cubecl_lowering(ir)?;
    let vars: Vec<String> = ir.variables.iter().map(|v| v.name.clone()).collect();
    let params: Vec<String> = ir.parameters.iter().map(|p| p.name.clone()).collect();
    let inputs: Vec<String> = ir.inputs.iter().map(|p| p.id.clone()).collect();
    let n_vars = vars.len().max(1);
    let s_idx = |v: &str| vars.iter().position(|x| x == v);
    let p_idx = |p: &str| params.iter().position(|x| x == p);
    let i_idx = |i: &str| inputs.iter().position(|x| x == i);
    let _l_idx = |l: &str| ir.locals.iter().position(|(n, _)| n == l).map(|_| 0usize);

    let mut out = String::new();
    out.push_str("// Auto-generated by neo-snn `NeuronIR -> CubeCL`. NOT compiled/executed by NeuroLib.\n");
    out.push_str("// Requires `cubecl::prelude::*`. Verify + compile + test on target GPU (no silent CPU fallback).\n");
    out.push_str("use cubecl::prelude::*;\n\n");
    out.push_str(&format!("#[cube(launch_unchecked)]\npub fn {kernel_name}(\n    s: &Array<f32>,\n    prev: &Array<f32>,\n    params: &Array<f32>,\n    inputs: &Array<f32>,\n    events: &Array<f32>,\n    out: &mut Array<f32>,\n    dt: f32,\n    t: f32,\n    step: u32,\n    n: u32,\n    n_vars: u32,\n) {{\n"));
    out.push_str("    let i = ABSOLUTE_POS;\n    if i >= n { return; }\n");
    // params constant per kernel; caller passes already-evaluated param values in `params`
    let _ = params;
    // locals
    let local_names: Vec<String> = ir.locals.iter().map(|(n, _)| n.clone()).collect();
    let s_idx2 = |v: &str| s_idx(v);
    let p_idx2 = |p: &str| p_idx(p);
    let i_idx2 = |i: &str| i_idx(i);
    let l_idx2 = |l: &str| local_names.iter().position(|x| x == l);
    for (name, expr) in &ir.locals {
        let safe = name.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect::<String>();
        let val = expr_cubecl(expr, &s_idx2, &p_idx2, &i_idx2, &l_idx2, n_vars)?;
        out.push_str(&format!("    let l_{safe} = {val};\n"));
    }
    // differential derivatives -> k1, then Euler (documented; RK4 requires multi-stage emission, rejected here)
    if matches!(ir.integrator, Integrator::Rk4 | Integrator::Midpoint | Integrator::ExponentialEuler | Integrator::Adaptive) {
        return Err(LoweringError::Unsupported(format!("generated CubeCL kernel currently emits Euler only; integrator {:?} needs multi-stage lowering", ir.integrator)));
    }
    let mut has_diff = false;
    for (idx, var) in vars.iter().enumerate() {
        let kind = ir.updates.iter().find(|(v, _)| v == var).map(|(_, k)| k);
        let safe = var.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect::<String>();
        match kind {
            Some(UpdateKind::Differential(d)) => {
                has_diff = true;
                let val = expr_cubecl(d, &s_idx2, &p_idx2, &i_idx2, &l_idx2, n_vars)?;
                out.push_str(&format!("    let k_{safe} = {val};\n"));
                out.push_str(&format!("    out[i + {idx}u32 * n] = s[i + {idx}u32 * n] + dt * k_{safe};\n"));
            }
            Some(UpdateKind::Discrete(d)) => {
                let val = expr_cubecl(d, &s_idx2, &p_idx2, &i_idx2, &l_idx2, n_vars)?;
                out.push_str(&format!("    out[i + {idx}u32 * n] = {val};\n"));
            }
            Some(UpdateKind::Algebraic(a)) => {
                let val = expr_cubecl(a, &s_idx2, &p_idx2, &i_idx2, &l_idx2, n_vars)?;
                out.push_str(&format!("    out[i + {idx}u32 * n] = {val};\n"));
            }
            _ => { out.push_str(&format!("    out[i + {idx}u32 * n] = s[i + {idx}u32 * n];\n")); }
        }
    }
    let _ = has_diff;
    let _ = n_vars;
    out.push_str("}\n");
    Ok(out)
}
