//! **P6**: lowering `NeuronIR` to Burn tensors (`NeuronIR -> Burn Tensor Executor`).
//!
//! Element-wise tensor execution of a declarative [`NeuronProgram`]. Burn 0.22
//! uses runtime [`Device`] (no backend type parameter); device selection decides
//! CPU/GPU. Autodiff is available where the selected device supports it AND the
//! used ops are differentiable (§10.3); nothing is silently computed on CPU.
//!
//! Scope (honest, checked): arithmetic, math, comparisons, logic, `if`,
//! integrators Euler/Midpoint/RK4 for `Differential`, `Discrete`, `Algebraic`,
//! `Conditional`, scalar/batched tensors. **Custom operators, `Stochastic`,
//! `EventDriven`, `ExponentialEuler`, spike `on_spike` mutation and discrete
//! event outputs are NOT lowered to tensors** — `check_tensor_lowering` rejects
//! them; `NeuronIR::check_backend(BurnTensor)` reflects real support. No silent
//! CPU fallback.
//!
//! Scalar `NeuronProgram` (CPU reference) remains available; results are
//! compared in tests for equivalence.

use std::collections::{BTreeMap, BTreeSet};

use burn::tensor::{Device, Tensor, activation::sigmoid};

use neo_snn::expr::{CmpOp, Expr};
use crate::snn::neuron_ir::NeuronIR;
use crate::snn::neuron_program::{Integrator, UpdateKind};

/// Tensor value: scalar tensor or bool tensor.
#[derive(Debug, Clone)]
pub enum TensorValue {
    /// Float tensor.
    Scalar(Tensor<1>),
    /// Bool tensor.
    Bool(burn::tensor::Tensor<1, burn::tensor::Bool>),
}

impl TensorValue {
    /// Unwrap scalar.
    pub fn into_scalar(self) -> Tensor<1> {
        match self {
            TensorValue::Scalar(t) => t,
            TensorValue::Bool(b) => b.float(),
        }
    }
    /// Unwrap bool.
    pub fn into_bool(self) -> burn::tensor::Tensor<1, burn::tensor::Bool> {
        match self {
            TensorValue::Bool(b) => b,
            TensorValue::Scalar(t) => t.greater_elem(0.5f32),
        }
    }
}

/// Tensor-eval context.
pub struct TensorEvalCtx<'a> {
    /// Current state tensors.
    pub states: &'a BTreeMap<String, Tensor<1>>,
    /// Previous state.
    pub prev: &'a BTreeMap<String, Tensor<1>>,
    /// Params (scalar tensors).
    pub params: &'a BTreeMap<String, Tensor<1>>,
    /// Inputs.
    pub inputs: &'a BTreeMap<String, Tensor<1>>,
    /// Events.
    pub events: &'a BTreeMap<String, Tensor<1>>,
    /// Locals.
    pub locals: &'a BTreeMap<String, Tensor<1>>,
    /// `t`.
    pub time: f64,
    /// `dt`.
    pub dt: f64,
    /// step.
    pub step: u64,
    /// `spike`.
    pub spike: bool,
    /// device.
    pub device: &'a Device,
    /// shape reference (first state tensor) for constants.
    pub shape_ref: Option<&'a Tensor<1>>,
}

fn const_tensor(ctx: &TensorEvalCtx, v: f64) -> Tensor<1> {
    if let Some(r) = ctx.shape_ref {
        r.full_like(v as f32)
    } else if let Some(r) = ctx.states.values().next() {
        r.full_like(v as f32)
    } else {
        Tensor::full([1usize], v as f32, ctx.device)
    }
}

/// Evaluate `Expr` to a tensor. `UnknownOperator`/custom ops -> error.
pub fn eval_tensor(expr: &Expr, ctx: &TensorEvalCtx) -> Result<TensorValue, LoweringError> {
    match expr {
        Expr::Const(v) => Ok(TensorValue::Scalar(const_tensor(ctx, *v))),
        Expr::Var(v) => ctx.states.get(v).cloned().map(TensorValue::Scalar).ok_or_else(|| LoweringError::Missing(v.clone())),
        Expr::PrevVar(v) => ctx.prev.get(v).cloned().map(TensorValue::Scalar).ok_or_else(|| LoweringError::Missing(v.clone())),
        Expr::Param(p) => ctx.params.get(p).cloned().map(TensorValue::Scalar).ok_or_else(|| LoweringError::Missing(p.clone())),
        Expr::Input(i) => Ok(ctx.inputs.get(i).cloned().map(TensorValue::Scalar).unwrap_or_else(|| TensorValue::Scalar(const_tensor(ctx, 0.0)))),
        Expr::EventInput(i) => Ok(ctx.events.get(i).cloned().map(TensorValue::Scalar).unwrap_or_else(|| TensorValue::Scalar(const_tensor(ctx, 0.0)))),
        Expr::Local(l) => ctx.locals.get(l).cloned().map(TensorValue::Scalar).ok_or_else(|| LoweringError::Missing(l.clone())),
        Expr::Time => Ok(TensorValue::Scalar(const_tensor(ctx, ctx.time))),
        Expr::Dt => Ok(TensorValue::Scalar(const_tensor(ctx, ctx.dt))),
        Expr::Step => Ok(TensorValue::Scalar(const_tensor(ctx, ctx.step as f64))),
        Expr::Spike => Ok(TensorValue::Scalar(const_tensor(ctx, if ctx.spike { 1.0 } else { 0.0 }))),
        Expr::Add(a, b) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)? + eval_scalar(b, ctx)?)),
        Expr::Sub(a, b) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)? - eval_scalar(b, ctx)?)),
        Expr::Mul(a, b) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)? * eval_scalar(b, ctx)?)),
        Expr::Div(a, b) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)? / eval_scalar(b, ctx)?)),
        Expr::Pow(a, b) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.powf(eval_scalar(b, ctx)?))),
        Expr::Rem(a, b) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.remainder(eval_scalar(b, ctx)?))),
        Expr::Neg(a) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.neg())),
        Expr::Exp(a) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.exp())),
        Expr::Ln(a) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.log())),
        Expr::Sin(a) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.sin())),
        Expr::Cos(a) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.cos())),
        Expr::Tanh(a) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.tanh())),
        Expr::Sigmoid(a) => Ok(TensorValue::Scalar(sigmoid(eval_scalar(a, ctx)?))),
        Expr::Sqrt(a) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.sqrt())),
        Expr::Abs(a) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.abs())),
        Expr::Log { base, arg } => {
            let b = eval_scalar(base, ctx)?;
            let x = eval_scalar(arg, ctx)?;
            Ok(TensorValue::Scalar(x.log().div(b.log())))
        }
        Expr::Min(a, b) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.min_pair(eval_scalar(b, ctx)?))),
        Expr::Max(a, b) => Ok(TensorValue::Scalar(eval_scalar(a, ctx)?.max_pair(eval_scalar(b, ctx)?))),
        Expr::Clamp(a, b, c) => {
            let x = eval_scalar(a, ctx)?;
            let lo = eval_scalar(b, ctx)?;
            let hi = eval_scalar(c, ctx)?;
            Ok(TensorValue::Scalar(x.max_pair(lo).min_pair(hi)))
        }
        Expr::Cmp(op, a, b) => {
            let x = eval_scalar(a, ctx)?;
            let y = eval_scalar(b, ctx)?;
            let bt = match op {
                CmpOp::Lt => x.lower(y),
                CmpOp::Le => x.lower_equal(y),
                CmpOp::Gt => x.greater(y),
                CmpOp::Ge => x.greater_equal(y),
                CmpOp::Eq => x.equal(y),
                CmpOp::Ne => x.not_equal(y),
            };
            Ok(TensorValue::Bool(bt))
        }
        Expr::And(a, b) => Ok(TensorValue::Bool(eval_bool(a, ctx)? & eval_bool(b, ctx)?)),
        Expr::Or(a, b) => Ok(TensorValue::Bool(eval_bool(a, ctx)? | eval_bool(b, ctx)?)),
        Expr::Not(a) => Ok(TensorValue::Bool(!eval_bool(a, ctx)?)),
        Expr::If(c, a, b) => {
            let cond = eval_bool(c, ctx)?;
            let on_true = eval_scalar(a, ctx)?;
            let on_false = eval_scalar(b, ctx)?;
            // mask_where(mask, value): keep self where mask false, `value` where true
            Ok(TensorValue::Scalar(on_false.mask_where(cond, on_true)))
        }
        Expr::Custom { name, .. } => Err(LoweringError::Unsupported(format!("custom operator `{name}` not lowered to tensor"))),
    }
}

fn eval_scalar(e: &Expr, ctx: &TensorEvalCtx) -> Result<Tensor<1>, LoweringError> {
    Ok(eval_tensor(e, ctx)?.into_scalar())
}
fn eval_bool(e: &Expr, ctx: &TensorEvalCtx) -> Result<burn::tensor::Tensor<1, burn::tensor::Bool>, LoweringError> {
    Ok(eval_tensor(e, ctx)?.into_bool())
}

/// Lowering error.
#[derive(Debug, Clone, PartialEq)]
pub enum LoweringError {
    /// Missing name.
    Missing(String),
    /// Unsupported op/lowering.
    Unsupported(String),
}

impl std::fmt::Display for LoweringError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self { LoweringError::Missing(m) => write!(f, "missing `{m}`"), LoweringError::Unsupported(u) => write!(f, "unsupported: {u}") }
    }
}
impl std::error::Error for LoweringError {}

/// Check whether `ir` can be lowered to Burn tensor (no silent CPU fallback).
pub fn check_tensor_lowering(ir: &NeuronIR) -> Result<(), LoweringError> {
    // no custom operators
    if !ir.custom_operators.is_empty() {
        return Err(LoweringError::Unsupported(format!("custom operators {:?}", ir.custom_operators)));
    }
    if matches!(ir.integrator, Integrator::ExponentialEuler | Integrator::Adaptive) {
        return Err(LoweringError::Unsupported(format!("integrator {:?}", ir.integrator)));
    }
    for (_, k) in &ir.updates {
        match k {
            UpdateKind::Stochastic { .. } => return Err(LoweringError::Unsupported("stochastic update".into())),
            UpdateKind::EventDriven { .. } => return Err(LoweringError::Unsupported("event-driven update".into())),
            _ => {}
        }
    }
    if !ir.events.is_empty() || !ir.on_spike.is_empty() {
        return Err(LoweringError::Unsupported("discrete event actions not lowered to tensor".into()));
    }
    Ok(())
}

/// One tensor step (Euler/Midpoint/RK4 for `Differential`; `Discrete`/`Algebraic`/`Conditional`).
/// `states` maps var -> tensor `[N]`. `inputs` scalar tensors. Returns next states + spike bool tensor.
pub fn step_tensor(
    ir: &NeuronIR,
    states: &BTreeMap<String, Tensor<1>>,
    inputs: &BTreeMap<String, Tensor<1>>,
    params: &BTreeMap<String, Tensor<1>>,
    time: f64,
    dt: f64,
    step: u64,
    device: &Device,
) -> Result<(BTreeMap<String, Tensor<1>>, Option<burn::tensor::Tensor<1, burn::tensor::Bool>>), LoweringError> {
    check_tensor_lowering(ir)?;
    let empty = BTreeMap::new();
    let prev = states.clone();
    let mut working = states.clone();

    let diff_vars: BTreeSet<String> = ir.updates.iter().filter(|(_, k)| matches!(k, UpdateKind::Differential(_))).map(|(v, _)| v.clone()).collect();

    let shape_ref = states.values().next();
    macro_rules! mk_ctx {
        ($w:expr, $locals:expr, $t:expr, $spike:expr) => {
            TensorEvalCtx {
                states: $w, prev: &prev, params, inputs, events: &empty, locals: $locals, time: $t, dt, step, spike: $spike, device, shape_ref,
            }
        };
    }

    // locals
    let mut locals: BTreeMap<String, Tensor<1>> = BTreeMap::new();
    for (name, expr) in &ir.locals {
        let ctx = mk_ctx!(&working, &locals, time, false);
        let v = eval_scalar(expr, &ctx)?;
        locals.insert(name.clone(), v);
    }

    let deriv = |w: &BTreeMap<String, Tensor<1>>, t: f64| -> Result<BTreeMap<String, Tensor<1>>, LoweringError> {
        let ctx = mk_ctx!(w, &locals, t, false);
        let mut out = BTreeMap::new();
        for (var, kind) in &ir.updates {
            if let UpdateKind::Differential(expr) = kind {
                out.insert(var.clone(), eval_scalar(expr, &ctx)?);
            }
        }
        Ok(out)
    };

    if !diff_vars.is_empty() {
        let add_scaled = |base: &BTreeMap<String, Tensor<1>>, k: &BTreeMap<String, Tensor<1>>, s: f64| -> BTreeMap<String, Tensor<1>> {
            let mut out = base.clone();
            for v in &diff_vars {
                let b = base.get(v).cloned().unwrap_or_else(|| k.get(v).cloned().unwrap());
                let kv = k.get(v).cloned().unwrap();
                out.insert(v.clone(), b + kv * s as f32);
            }
            out
        };
        match ir.integrator {
            Integrator::Euler => {
                let k1 = deriv(&working, time)?;
                working = add_scaled(&working, &k1, dt);
            }
            Integrator::Midpoint => {
                let k1 = deriv(&working, time)?;
                let mid = add_scaled(&working, &k1, dt / 2.0);
                let k2 = deriv(&mid, time + dt / 2.0)?;
                working = add_scaled(&working, &k2, dt);
            }
            Integrator::Rk4 => {
                let k1 = deriv(&working, time)?;
                let k2 = deriv(&add_scaled(&working, &k1, dt / 2.0), time + dt / 2.0)?;
                let k3 = deriv(&add_scaled(&working, &k2, dt / 2.0), time + dt / 2.0)?;
                let k4 = deriv(&add_scaled(&working, &k3, dt), time + dt)?;
                let mut next = working.clone();
                for v in &diff_vars {
                    let b = working.get(v).cloned().unwrap();
                    let (k1v, k2v, k3v, k4v) = (k1.get(v).cloned().unwrap(), k2.get(v).cloned().unwrap(), k3.get(v).cloned().unwrap(), k4.get(v).cloned().unwrap());
                    next.insert(v.clone(), b + (k1v + k2v * 2.0f32 + k3v * 2.0f32 + k4v) * (dt as f32 / 6.0));
                }
                working = next;
            }
            _ => return Err(LoweringError::Unsupported(format!("integrator {:?}", ir.integrator))),
        }
    }

    // discrete/algebraic/conditional
    let snap = working.clone();
    for (var, kind) in &ir.updates {
        let ctx = mk_ctx!(&snap, &locals, time + dt, false);
        match kind {
            UpdateKind::Algebraic(e) => { let v = eval_scalar(e, &mk_ctx!(&working, &locals, time + dt, false))?; working.insert(var.clone(), v); }
            UpdateKind::Discrete(e) => { let v = eval_scalar(e, &ctx)?; working.insert(var.clone(), v); }
            UpdateKind::Conditional { condition, then, otherwise } => {
                let cond = eval_bool(condition, &ctx)?;
                let t = eval_scalar(then, &ctx)?;
                let f = eval_scalar(otherwise, &ctx)?;
                working.insert(var.clone(), f.mask_where(cond, t));
            }
            _ => {}
        }
    }

    // spike
    let spike = match &ir.spike_when {
        None => None,
        Some(c) => Some(eval_bool(c, &mk_ctx!(&working, &locals, time + dt, false))?),
    };

    Ok((working, spike))
}

/// Convert tensor state to a scalar `Vec<f32>` (CPU readback for comparison; NOT used inside GPU exec).
pub fn tensor_to_vec(t: &Tensor<1>) -> Vec<f32> {
    t.clone().into_data().as_slice::<f32>().unwrap_or(&[]).to_vec()
}
