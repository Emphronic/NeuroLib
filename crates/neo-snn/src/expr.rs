//! Declarative mathematical expression tree (`Expr`).
//!
//! The expression language used by [`NeuronProgram`](crate::neuron_program::NeuronProgram)
//! and [`NeuronIR`](crate::neuron_ir::NeuronIR). Expressions are **data**, never
//! executed Rust strings: a model built from `Expr` can be validated, type-checked,
//! optimized, serialized and (for backends that support the used operations) lowered
//! to a CPU executor, a Burn tensor graph or a GPU kernel.
//!
//! # Supported operations
//!
//! * arithmetic: `+ - * / pow rem`, unary negation;
//! * math: `exp ln log sin cos tanh sigmoid sqrt abs min max clamp`;
//! * logic: comparisons (`< <= > >= == !=`), `and or not`, conditional `if` / `select`;
//! * variables: current state, previous state (`prev`), parameters, inputs,
//!   time `t`, `dt`, local temporaries, spike/event reads;
//! * custom operators: [`Expr::custom`] + [`OperatorRegistry`].
//!
//! Nothing here executes arbitrary user code: a custom operator must be registered
//! explicitly with a backend implementation (see [`CustomOperator`]).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

/// Comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum CmpOp {
    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `==`
    Eq,
    /// `!=`
    Ne,
}

impl fmt::Display for CmpOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
        };
        f.write_str(s)
    }
}

/// A mathematical expression. Values are scalars (`f64`); boolean results are
/// represented as `1.0`/`0.0`. Conditions require a boolean context and are
/// checked by [`Expr::infer_type`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Expr {
    /// Numeric constant.
    Const(f64),
    /// Current value of a state variable.
    Var(String),
    /// Value of a state variable at the start of the current step (`prev`).
    PrevVar(String),
    /// Model parameter.
    Param(String),
    /// Value of an input port (scalar contribution this step).
    Input(String),
    /// Event read on an input port (pending event count/strength this step).
    EventInput(String),
    /// Local temporary bound by [`NeuronProgram`](crate::neuron_program::NeuronProgram) `.local(...)`.
    Local(String),
    /// Current model time `t`.
    Time,
    /// Current time step `dt`.
    Dt,
    /// Current step index.
    Step,
    /// Whether a spike was emitted this step (`1.0`/`0.0`).
    Spike,
    /// Addition.
    Add(Box<Expr>, Box<Expr>),
    /// Subtraction.
    Sub(Box<Expr>, Box<Expr>),
    /// Multiplication.
    Mul(Box<Expr>, Box<Expr>),
    /// Division.
    Div(Box<Expr>, Box<Expr>),
    /// Power `a^b`.
    Pow(Box<Expr>, Box<Expr>),
    /// Remainder `a mod b`.
    Rem(Box<Expr>, Box<Expr>),
    /// Unary minus.
    Neg(Box<Expr>),
    /// `e^x`.
    Exp(Box<Expr>),
    /// Natural logarithm.
    Ln(Box<Expr>),
    /// Logarithm with explicit base.
    Log { /// Base.
        base: Box<Expr>,
        /// Argument.
        arg: Box<Expr>,
    },
    /// `sin`.
    Sin(Box<Expr>),
    /// `cos`.
    Cos(Box<Expr>),
    /// `tanh`.
    Tanh(Box<Expr>),
    /// `sigmoid(x) = 1 / (1 + e^{-x})`.
    Sigmoid(Box<Expr>),
    /// Square root.
    Sqrt(Box<Expr>),
    /// Absolute value.
    Abs(Box<Expr>),
    /// Minimum of two.
    Min(Box<Expr>, Box<Expr>),
    /// Maximum of two.
    Max(Box<Expr>, Box<Expr>),
    /// `clamp(x, lo, hi)`.
    Clamp(Box<Expr>, Box<Expr>, Box<Expr>),
    /// Comparison producing `1.0`/`0.0`.
    Cmp(CmpOp, Box<Expr>, Box<Expr>),
    /// Logical AND (`1.0` if both truthy).
    And(Box<Expr>, Box<Expr>),
    /// Logical OR.
    Or(Box<Expr>, Box<Expr>),
    /// Logical NOT.
    Not(Box<Expr>),
    /// Conditional expression `if cond then a else b`.
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    /// Registered custom operator applied to arguments.
    Custom {
        /// Operator name (see [`OperatorRegistry`]).
        name: String,
        /// Arguments.
        args: Vec<Expr>,
    },
}

/// Static type of an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    /// Real scalar.
    Scalar,
    /// Boolean (`1.0`/`0.0`); required in condition positions.
    Bool,
}

/// Error kind of expression validation.
#[derive(Debug, Clone, PartialEq)]
pub enum ExprError {
    /// Reference to an undeclared state variable.
    UnknownVariable(String),
    /// Reference to an undeclared parameter.
    UnknownParameter(String),
    /// Reference to an undeclared input port.
    UnknownInput(String),
    /// Reference to an undeclared local.
    UnknownLocal(String),
    /// Reference to an undeclared event.
    UnknownEvent(String),
    /// `prev` used on a variable that has no `prev` binding (not a state var).
    InvalidPrev(String),
    /// Boolean value used where a scalar is required or vice versa.
    TypeMismatch {
        /// What was expected.
        expected: ValueType,
        /// What was found.
        found: ValueType,
        /// Where (subexpression rendered).
        at: String,
    },
    /// Condition of `if` / `and` / `or` / `not` / comparison-free boolean misuse.
    InvalidCondition(String),
    /// Custom operator not registered.
    UnknownOperator(String),
    /// Custom operator arity mismatch.
    OperatorArity {
        /// Operator name.
        name: String,
        /// Expected arity.
        expected: usize,
        /// Provided.
        found: usize,
    },
    /// Cyclic dependency between expressions.
    CyclicDependency(Vec<String>),
    /// A constant expression is invalid (e.g. literal negative sqrt domain is not
    /// an error, but `ln` of literal `0`... only `rem` by zero constant).
    InvalidConstant(String),
}

impl fmt::Display for ExprError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExprError::UnknownVariable(v) => write!(f, "unknown state variable `{v}`"),
            ExprError::UnknownParameter(p) => write!(f, "unknown parameter `{p}`"),
            ExprError::UnknownInput(i) => write!(f, "unknown input port `{i}`"),
            ExprError::UnknownLocal(l) => write!(f, "unknown local `{l}`"),
            ExprError::UnknownEvent(e) => write!(f, "unknown event `{e}`"),
            ExprError::InvalidPrev(v) => write!(f, "`prev` is invalid for non-state `{v}`"),
            ExprError::TypeMismatch { expected, found, at } => {
                write!(f, "type mismatch at `{at}`: expected {expected:?}, found {found:?}")
            }
            ExprError::InvalidCondition(at) => write!(f, "invalid condition at `{at}`"),
            ExprError::UnknownOperator(op) => write!(f, "unknown custom operator `{op}`"),
            ExprError::OperatorArity { name, expected, found } => {
                write!(f, "operator `{name}` expects {expected} args, got {found}")
            }
            ExprError::CyclicDependency(cycle) => {
                write!(f, "cyclic dependency: {}", cycle.join(" -> "))
            }
            ExprError::InvalidConstant(msg) => write!(f, "invalid constant: {msg}"),
        }
    }
}

impl std::error::Error for ExprError {}

/// Result of expression validation.
pub type ExprResult<T> = Result<T, ExprError>;

/// Names known to a scope when validating.
#[derive(Debug, Clone, Default)]
pub struct Scope<'a> {
    /// Declared state variables.
    pub states: &'a [String],
    /// Declared parameters.
    pub params: &'a [String],
    /// Declared input ports.
    pub inputs: &'a [String],
    /// Declared event-input ports (subset of inputs that carry events).
    pub event_inputs: &'a [String],
    /// Locals bound in this expression context.
    pub locals: &'a [String],
    /// Known custom operators (name -> arity); `None` means "registry not available,
    /// do not check arity".
    pub operators: Option<&'a BTreeMap<String, usize>>,
}

/// Set of free references gathered from an expression.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct References {
    /// State variables read (`Var`).
    pub states: BTreeSet<String>,
    /// Previous-state variables read (`PrevVar`).
    pub prev_states: BTreeSet<String>,
    /// Parameters read.
    pub params: BTreeSet<String>,
    /// Inputs read.
    pub inputs: BTreeSet<String>,
    /// Event inputs read.
    pub event_inputs: BTreeSet<String>,
    /// Locals read.
    pub locals: BTreeSet<String>,
    /// Custom operators used.
    pub operators: BTreeSet<String>,
    /// Whether `Time` is used.
    pub uses_time: bool,
    /// Whether `Dt` is used.
    pub uses_dt: bool,
    /// Whether `Step` is used.
    pub uses_step: bool,
    /// Whether `Spike` is used.
    pub uses_spike: bool,
}

impl Expr {
    /// Constant.
    pub fn c(v: f64) -> Self {
        Expr::Const(v)
    }
    /// Current-state variable.
    pub fn var(name: impl Into<String>) -> Self {
        Expr::Var(name.into())
    }
    /// Previous-state variable.
    pub fn prev(name: impl Into<String>) -> Self {
        Expr::PrevVar(name.into())
    }
    /// Parameter.
    pub fn param(name: impl Into<String>) -> Self {
        Expr::Param(name.into())
    }
    /// Input port.
    pub fn input(name: impl Into<String>) -> Self {
        Expr::Input(name.into())
    }
    /// Event input.
    pub fn event_input(name: impl Into<String>) -> Self {
        Expr::EventInput(name.into())
    }
    /// Local temporary.
    pub fn local(name: impl Into<String>) -> Self {
        Expr::Local(name.into())
    }
    /// `t`.
    pub fn time() -> Self {
        Expr::Time
    }
    /// `dt`.
    pub fn dt() -> Self {
        Expr::Dt
    }
    /// Custom operator.
    pub fn custom(name: impl Into<String>, args: Vec<Expr>) -> Self {
        Expr::Custom { name: name.into(), args }
    }

    /// `self + other`.
    pub fn add(self, other: Expr) -> Expr {
        Expr::Add(Box::new(self), Box::new(other))
    }
    /// `self - other`.
    pub fn sub(self, other: Expr) -> Expr {
        Expr::Sub(Box::new(self), Box::new(other))
    }
    /// `self * other`.
    pub fn mul(self, other: Expr) -> Expr {
        Expr::Mul(Box::new(self), Box::new(other))
    }
    /// `self / other`.
    pub fn div(self, other: Expr) -> Expr {
        Expr::Div(Box::new(self), Box::new(other))
    }
    /// `self ^ other`.
    pub fn pow(self, other: Expr) -> Expr {
        Expr::Pow(Box::new(self), Box::new(other))
    }
    /// `self rem other`.
    pub fn rem(self, other: Expr) -> Expr {
        Expr::Rem(Box::new(self), Box::new(other))
    }
    /// `-self`.
    pub fn neg(self) -> Expr {
        Expr::Neg(Box::new(self))
    }
    /// `self < other`.
    pub fn lt(self, other: Expr) -> Expr {
        Expr::Cmp(CmpOp::Lt, Box::new(self), Box::new(other))
    }
    /// `self <= other`.
    pub fn le(self, other: Expr) -> Expr {
        Expr::Cmp(CmpOp::Le, Box::new(self), Box::new(other))
    }
    /// `self > other`.
    pub fn gt(self, other: Expr) -> Expr {
        Expr::Cmp(CmpOp::Gt, Box::new(self), Box::new(other))
    }
    /// `self >= other` (plan shorthand `v.ge(threshold)`).
    pub fn ge(self, other: Expr) -> Expr {
        Expr::Cmp(CmpOp::Ge, Box::new(self), Box::new(other))
    }
    /// `self == other`.
    pub fn eq(self, other: Expr) -> Expr {
        Expr::Cmp(CmpOp::Eq, Box::new(self), Box::new(other))
    }
    /// `self != other`.
    pub fn ne(self, other: Expr) -> Expr {
        Expr::Cmp(CmpOp::Ne, Box::new(self), Box::new(other))
    }
    /// `self and other`.
    pub fn and(self, other: Expr) -> Expr {
        Expr::And(Box::new(self), Box::new(other))
    }
    /// `self or other`.
    pub fn or(self, other: Expr) -> Expr {
        Expr::Or(Box::new(self), Box::new(other))
    }
    /// `not self`.
    pub fn not(self) -> Expr {
        Expr::Not(Box::new(self))
    }
    /// `if self then then else otherwise`.
    pub fn if_then_else(self, then: Expr, otherwise: Expr) -> Expr {
        Expr::If(Box::new(self), Box::new(then), Box::new(otherwise))
    }
    /// `min(self, other)`.
    pub fn min(self, other: Expr) -> Expr {
        Expr::Min(Box::new(self), Box::new(other))
    }
    /// `max(self, other)`.
    pub fn max(self, other: Expr) -> Expr {
        Expr::Max(Box::new(self), Box::new(other))
    }
    /// `exp(self)`.
    pub fn exp(self) -> Expr {
        Expr::Exp(Box::new(self))
    }
    /// `ln(self)`.
    pub fn ln(self) -> Expr {
        Expr::Ln(Box::new(self))
    }
    /// `sqrt(self)`.
    pub fn sqrt(self) -> Expr {
        Expr::Sqrt(Box::new(self))
    }
    /// `tanh(self)`.
    pub fn tanh(self) -> Expr {
        Expr::Tanh(Box::new(self))
    }
    /// `sigmoid(self)`.
    pub fn sigmoid(self) -> Expr {
        Expr::Sigmoid(Box::new(self))
    }
    /// `abs(self)`.
    pub fn abs(self) -> Expr {
        Expr::Abs(Box::new(self))
    }
    /// `sin(self)`.
    pub fn sin(self) -> Expr {
        Expr::Sin(Box::new(self))
    }
    /// `cos(self)`.
    pub fn cos(self) -> Expr {
        Expr::Cos(Box::new(self))
    }

    /// Gather all free references.
    pub fn references(&self) -> References {
        let mut refs = References::default();
        self.collect_refs(&mut refs, &BTreeSet::new());
        refs
    }

    fn collect_refs(&self, refs: &mut References, bound: &BTreeSet<String>) {
        match self {
            Expr::Const(_) => {}
            Expr::Var(v) => {
                if !bound.contains(v) {
                    refs.states.insert(v.clone());
                }
            }
            Expr::PrevVar(v) => {
                refs.prev_states.insert(v.clone());
            }
            Expr::Param(p) => {
                refs.params.insert(p.clone());
            }
            Expr::Input(i) => {
                refs.inputs.insert(i.clone());
            }
            Expr::EventInput(i) => {
                refs.event_inputs.insert(i.clone());
            }
            Expr::Local(l) => {
                if !bound.contains(l) {
                    refs.locals.insert(l.clone());
                }
            }
            Expr::Time => refs.uses_time = true,
            Expr::Dt => refs.uses_dt = true,
            Expr::Step => refs.uses_step = true,
            Expr::Spike => refs.uses_spike = true,
            Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Mul(a, b)
            | Expr::Div(a, b)
            | Expr::Pow(a, b)
            | Expr::Rem(a, b)
            | Expr::Min(a, b)
            | Expr::Max(a, b)
            | Expr::And(a, b)
            | Expr::Or(a, b)
            | Expr::Cmp(_, a, b) => {
                a.collect_refs(refs, bound);
                b.collect_refs(refs, bound);
            }
            Expr::Neg(a)
            | Expr::Exp(a)
            | Expr::Ln(a)
            | Expr::Sin(a)
            | Expr::Cos(a)
            | Expr::Tanh(a)
            | Expr::Sigmoid(a)
            | Expr::Sqrt(a)
            | Expr::Abs(a)
            | Expr::Not(a) => a.collect_refs(refs, bound),
            Expr::Log { base, arg } => {
                base.collect_refs(refs, bound);
                arg.collect_refs(refs, bound);
            }
            Expr::Clamp(a, b, c) | Expr::If(a, b, c) => {
                a.collect_refs(refs, bound);
                b.collect_refs(refs, bound);
                c.collect_refs(refs, bound);
            }
            Expr::Custom { name, args } => {
                refs.operators.insert(name.clone());
                for a in args {
                    a.collect_refs(refs, bound);
                }
            }
        }
    }

    /// Infer the static type, checking names against `scope`.
    pub fn infer_type(&self, scope: &Scope) -> ExprResult<ValueType> {
        match self {
            Expr::Const(_) => Ok(ValueType::Scalar),
            Expr::Var(v) => {
                if scope.states.iter().any(|s| s == v) {
                    Ok(ValueType::Scalar)
                } else {
                    Err(ExprError::UnknownVariable(v.clone()))
                }
            }
            Expr::PrevVar(v) => {
                if scope.states.iter().any(|s| s == v) {
                    Ok(ValueType::Scalar)
                } else {
                    Err(ExprError::InvalidPrev(v.clone()))
                }
            }
            Expr::Param(p) => {
                if scope.params.iter().any(|s| s == p) {
                    Ok(ValueType::Scalar)
                } else {
                    Err(ExprError::UnknownParameter(p.clone()))
                }
            }
            Expr::Input(i) => {
                if scope.inputs.iter().any(|s| s == i) {
                    Ok(ValueType::Scalar)
                } else {
                    Err(ExprError::UnknownInput(i.clone()))
                }
            }
            Expr::EventInput(i) => {
                if scope.event_inputs.iter().any(|s| s == i)
                    || scope.inputs.iter().any(|s| s == i)
                {
                    Ok(ValueType::Scalar)
                } else {
                    Err(ExprError::UnknownEvent(i.clone()))
                }
            }
            Expr::Local(l) => {
                if scope.locals.iter().any(|s| s == l) {
                    Ok(ValueType::Scalar)
                } else {
                    Err(ExprError::UnknownLocal(l.clone()))
                }
            }
            Expr::Time | Expr::Dt | Expr::Step | Expr::Spike => Ok(ValueType::Scalar),
            Expr::Add(a, b)
            | Expr::Sub(a, b)
            | Expr::Mul(a, b)
            | Expr::Div(a, b)
            | Expr::Pow(a, b)
            | Expr::Rem(a, b) => {
                expect_scalar(a, scope)?;
                expect_scalar(b, scope)?;
                Ok(ValueType::Scalar)
            }
            Expr::Neg(a)
            | Expr::Exp(a)
            | Expr::Ln(a)
            | Expr::Sin(a)
            | Expr::Cos(a)
            | Expr::Tanh(a)
            | Expr::Sigmoid(a)
            | Expr::Sqrt(a)
            | Expr::Abs(a) => {
                expect_scalar(a, scope)?;
                Ok(ValueType::Scalar)
            }
            Expr::Log { base, arg } => {
                expect_scalar(base, scope)?;
                expect_scalar(arg, scope)?;
                Ok(ValueType::Scalar)
            }
            Expr::Min(a, b) | Expr::Max(a, b) => {
                expect_scalar(a, scope)?;
                expect_scalar(b, scope)?;
                Ok(ValueType::Scalar)
            }
            Expr::Clamp(a, b, c) => {
                expect_scalar(a, scope)?;
                expect_scalar(b, scope)?;
                expect_scalar(c, scope)?;
                Ok(ValueType::Scalar)
            }
            Expr::Cmp(_, a, b) => {
                expect_scalar(a, scope)?;
                expect_scalar(b, scope)?;
                Ok(ValueType::Bool)
            }
            Expr::And(a, b) | Expr::Or(a, b) => {
                expect_bool(a, scope)?;
                expect_bool(b, scope)?;
                Ok(ValueType::Bool)
            }
            Expr::Not(a) => {
                expect_bool(a, scope)?;
                Ok(ValueType::Bool)
            }
            Expr::If(cond, a, b) => {
                expect_bool(cond, scope)?;
                expect_scalar(a, scope)?;
                expect_scalar(b, scope)?;
                Ok(ValueType::Scalar)
            }
            Expr::Custom { name, args } => {
                for a in args {
                    expect_scalar(a, scope)?;
                }
                if let Some(ops) = scope.operators {
                    match ops.get(name) {
                        Some(&arity) => {
                            if arity != args.len() {
                                return Err(ExprError::OperatorArity {
                                    name: name.clone(),
                                    expected: arity,
                                    found: args.len(),
                                });
                            }
                        }
                        None => return Err(ExprError::UnknownOperator(name.clone())),
                    }
                }
                Ok(ValueType::Scalar)
            }
        }
    }

    /// Validate names + types against `scope`.
    pub fn validate(&self, scope: &Scope) -> ExprResult<ValueType> {
        self.infer_type(scope)
    }

    /// Is the expression statically a boolean condition?
    pub fn is_condition(&self, scope: &Scope) -> bool {
        matches!(self.infer_type(scope), Ok(ValueType::Bool))
    }

    /// Constant folding + algebraic simplification (safe identities only).
    pub fn simplify(&self) -> Expr {
        match self {
            Expr::Add(a, b) => simplify_add(a.simplify(), b.simplify()),
            Expr::Sub(a, b) => simplify_sub(a.simplify(), b.simplify()),
            Expr::Mul(a, b) => simplify_mul(a.simplify(), b.simplify()),
            Expr::Div(a, b) => simplify_div(a.simplify(), b.simplify()),
            Expr::Pow(a, b) => simplify_pow(a.simplify(), b.simplify()),
            Expr::Rem(a, b) => fold2(a.simplify(), b.simplify(), Expr::Rem, |x, y| {
                if y == 0.0 { None } else { Some(x % y) }
            }),
            Expr::Neg(a) => match a.simplify() {
                Expr::Const(v) => Expr::Const(-v),
                Expr::Neg(inner) => *inner,
                other => Expr::Neg(Box::new(other)),
            },
            Expr::Exp(a) => fold1(a.simplify(), Expr::Exp, f64::exp),
            Expr::Ln(a) => fold1(a.simplify(), Expr::Ln, f64::ln),
            Expr::Sin(a) => fold1(a.simplify(), Expr::Sin, f64::sin),
            Expr::Cos(a) => fold1(a.simplify(), Expr::Cos, f64::cos),
            Expr::Tanh(a) => fold1(a.simplify(), Expr::Tanh, f64::tanh),
            Expr::Sigmoid(a) => fold1(a.simplify(), Expr::Sigmoid, sigmoid_f64),
            Expr::Sqrt(a) => fold1(a.simplify(), Expr::Sqrt, f64::sqrt),
            Expr::Abs(a) => fold1(a.simplify(), Expr::Abs, f64::abs),
            Expr::Log { base, arg } => match (base.simplify(), arg.simplify()) {
                (Expr::Const(b), Expr::Const(x)) if b > 0.0 && b != 1.0 && x > 0.0 => {
                    Expr::Const(x.ln() / b.ln())
                }
                (b, x) => Expr::Log { base: Box::new(b), arg: Box::new(x) },
            },
            Expr::Min(a, b) => fold2(a.simplify(), b.simplify(), Expr::Min, |x, y| {
                Some(if x <= y { x } else { y })
            }),
            Expr::Max(a, b) => fold2(a.simplify(), b.simplify(), Expr::Max, |x, y| {
                Some(if x >= y { x } else { y })
            }),
            Expr::Clamp(a, b, c) => {
                let (a, b, c) = (a.simplify(), b.simplify(), c.simplify());
                match (&a, &b, &c) {
                    (Expr::Const(x), Expr::Const(lo), Expr::Const(hi)) => {
                        Expr::Const(x.clamp(*lo, *hi))
                    }
                    _ => Expr::Clamp(Box::new(a), Box::new(b), Box::new(c)),
                }
            }
            Expr::Cmp(op, a, b) => match (a.simplify(), b.simplify()) {
                (Expr::Const(x), Expr::Const(y)) => {
                    Expr::Const(if cmp_f64(*op, x, y) { 1.0 } else { 0.0 })
                }
                (a, b) => Expr::Cmp(*op, Box::new(a), Box::new(b)),
            },
            Expr::And(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::Const(x), Expr::Const(y)) => {
                    Expr::Const(if truthy(x) && truthy(y) { 1.0 } else { 0.0 })
                }
                (a, b) => Expr::And(Box::new(a), Box::new(b)),
            },
            Expr::Or(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::Const(x), Expr::Const(y)) => {
                    Expr::Const(if truthy(x) || truthy(y) { 1.0 } else { 0.0 })
                }
                (a, b) => Expr::Or(Box::new(a), Box::new(b)),
            },
            Expr::Not(a) => match a.simplify() {
                Expr::Const(x) => Expr::Const(if truthy(x) { 0.0 } else { 1.0 }),
                other => Expr::Not(Box::new(other)),
            },
            Expr::If(c, a, b) => match c.simplify() {
                Expr::Const(x) => {
                    if truthy(x) { a.simplify() } else { b.simplify() }
                }
                c => Expr::If(Box::new(c), Box::new(a.simplify()), Box::new(b.simplify())),
            },
            Expr::Custom { name, args } => Expr::Custom {
                name: name.clone(),
                args: args.iter().map(Expr::simplify).collect(),
            },
            other => other.clone(),
        }
    }

    /// Render to a stable string (for error messages, CSE keys, debug output).
    pub fn render(&self) -> String {
        let mut s = String::new();
        self.render_into(&mut s);
        s
    }

    fn render_into(&self, out: &mut String) {
        match self {
            Expr::Const(v) => out.push_str(&fmt_num(*v)),
            Expr::Var(v) => out.push_str(v),
            Expr::PrevVar(v) => {
                out.push_str("prev(");
                out.push_str(v);
                out.push(')');
            }
            Expr::Param(p) => out.push_str(p),
            Expr::Input(i) => out.push_str(i),
            Expr::EventInput(i) => {
                out.push_str("event(");
                out.push_str(i);
                out.push(')');
            }
            Expr::Local(l) => out.push_str(l),
            Expr::Time => out.push('t'),
            Expr::Dt => out.push_str("dt"),
            Expr::Step => out.push_str("step"),
            Expr::Spike => out.push_str("spike"),
            Expr::Add(a, b) => render_bin(out, a, "+", b),
            Expr::Sub(a, b) => render_bin(out, a, "-", b),
            Expr::Mul(a, b) => render_bin(out, a, "*", b),
            Expr::Div(a, b) => render_bin(out, a, "/", b),
            Expr::Pow(a, b) => render_bin(out, a, "^", b),
            Expr::Rem(a, b) => render_bin(out, a, "mod", b),
            Expr::Neg(a) => {
                out.push_str("(-");
                a.render_into(out);
                out.push(')');
            }
            Expr::Exp(a) => render_fn1(out, "exp", a),
            Expr::Ln(a) => render_fn1(out, "ln", a),
            Expr::Sin(a) => render_fn1(out, "sin", a),
            Expr::Cos(a) => render_fn1(out, "cos", a),
            Expr::Tanh(a) => render_fn1(out, "tanh", a),
            Expr::Sigmoid(a) => render_fn1(out, "sigmoid", a),
            Expr::Sqrt(a) => render_fn1(out, "sqrt", a),
            Expr::Abs(a) => render_fn1(out, "abs", a),
            Expr::Not(a) => render_fn1(out, "not", a),
            Expr::Min(a, b) => render_fn2(out, "min", a, b),
            Expr::Max(a, b) => render_fn2(out, "max", a, b),
            Expr::And(a, b) => render_fn2(out, "and", a, b),
            Expr::Or(a, b) => render_fn2(out, "or", a, b),
            Expr::Cmp(op, a, b) => render_bin(out, a, &op.to_string(), b),
            Expr::Log { base, arg } => render_fn2(out, "log", base, arg),
            Expr::Clamp(a, b, c) => {
                out.push_str("clamp(");
                a.render_into(out);
                out.push(',');
                b.render_into(out);
                out.push(',');
                c.render_into(out);
                out.push(')');
            }
            Expr::If(c, a, b) => {
                out.push_str("if(");
                c.render_into(out);
                out.push(',');
                a.render_into(out);
                out.push(',');
                b.render_into(out);
                out.push(')');
            }
            Expr::Custom { name, args } => {
                out.push_str(name);
                out.push('(');
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    a.render_into(out);
                }
                out.push(')');
            }
        }
    }
}

fn expect_scalar(e: &Expr, scope: &Scope) -> ExprResult<()> {
    match e.infer_type(scope)? {
        ValueType::Scalar => Ok(()),
        ValueType::Bool => Err(ExprError::TypeMismatch {
            expected: ValueType::Scalar,
            found: ValueType::Bool,
            at: e.render(),
        }),
    }
}

fn expect_bool(e: &Expr, scope: &Scope) -> ExprResult<()> {
    match e.infer_type(scope)? {
        ValueType::Bool => Ok(()),
        ValueType::Scalar => Err(ExprError::TypeMismatch {
            expected: ValueType::Bool,
            found: ValueType::Scalar,
            at: e.render(),
        }),
    }
}

/// `pub fn` helper for rendering.
pub fn truthy(v: f64) -> bool {
    v != 0.0 && v.is_finite()
}

/// Compare two scalars.
pub fn cmp_f64(op: CmpOp, a: f64, b: f64) -> bool {
    match op {
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
    }
}

/// Logistic sigmoid.
pub fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn fmt_num(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn fold1(e: Expr, wrap: fn(Box<Expr>) -> Expr, f: fn(f64) -> f64) -> Expr {
    match e {
        Expr::Const(v) => {
            let r = f(v);
            if r.is_finite() { Expr::Const(r) } else { wrap(Box::new(Expr::Const(v))) }
        }
        other => wrap(Box::new(other)),
    }
}

fn fold2(
    a: Expr,
    b: Expr,
    wrap: fn(Box<Expr>, Box<Expr>) -> Expr,
    f: impl Fn(f64, f64) -> Option<f64>,
) -> Expr {
    match (a, b) {
        (Expr::Const(x), Expr::Const(y)) => match f(x, y) {
            Some(r) if r.is_finite() => Expr::Const(r),
            _ => wrap(Box::new(Expr::Const(x)), Box::new(Expr::Const(y))),
        },
        (a, b) => wrap(Box::new(a), Box::new(b)),
    }
}

fn simplify_add(a: Expr, b: Expr) -> Expr {
    match (a, b) {
        (Expr::Const(0.0), b) => b,
        (a, Expr::Const(0.0)) => a,
        (Expr::Const(x), Expr::Const(y)) => Expr::Const(x + y),
        // `x + x = 2x`
        (a, b) if a == b => Expr::Mul(Box::new(Expr::Const(2.0)), Box::new(a)),
        (a, b) => Expr::Add(Box::new(a), Box::new(b)),
    }
}

fn simplify_sub(a: Expr, b: Expr) -> Expr {
    match (a, b) {
        (a, Expr::Const(0.0)) => a,
        (Expr::Const(0.0), b) => Expr::Neg(Box::new(b)),
        (Expr::Const(x), Expr::Const(y)) => Expr::Const(x - y),
        (a, b) if a == b => Expr::Const(0.0),
        (a, b) => Expr::Sub(Box::new(a), Box::new(b)),
    }
}

fn simplify_mul(a: Expr, b: Expr) -> Expr {
    match (a, b) {
        (Expr::Const(0.0), _) | (_, Expr::Const(0.0)) => Expr::Const(0.0),
        (Expr::Const(1.0), b) => b,
        (a, Expr::Const(1.0)) => a,
        (Expr::Const(x), Expr::Const(y)) => Expr::Const(x * y),
        (a, b) => Expr::Mul(Box::new(a), Box::new(b)),
    }
}

fn simplify_div(a: Expr, b: Expr) -> Expr {
    match (a, b) {
        (a, Expr::Const(1.0)) => a,
        (Expr::Const(0.0), _) => Expr::Const(0.0),
        (Expr::Const(x), Expr::Const(y)) if y != 0.0 => Expr::Const(x / y),
        (a, b) if a == b => Expr::Const(1.0),
        (a, b) => Expr::Div(Box::new(a), Box::new(b)),
    }
}

fn simplify_pow(a: Expr, b: Expr) -> Expr {
    match (a, b) {
        (_, Expr::Const(0.0)) => Expr::Const(1.0),
        (a, Expr::Const(1.0)) => a,
        (Expr::Const(1.0), _) => Expr::Const(1.0),
        (Expr::Const(0.0), Expr::Const(y)) if y > 0.0 => Expr::Const(0.0),
        (Expr::Const(x), Expr::Const(y)) => {
            let r = x.powf(y);
            if r.is_finite() { Expr::Const(r) } else { Expr::Pow(Box::new(Expr::Const(x)), Box::new(Expr::Const(y))) }
        }
        (a, b) => Expr::Pow(Box::new(a), Box::new(b)),
    }
}

fn render_bin(out: &mut String, a: &Expr, op: &str, b: &Expr) {
    out.push('(');
    a.render_into(out);
    out.push(' ');
    out.push_str(op);
    out.push(' ');
    b.render_into(out);
    out.push(')');
}

fn render_fn1(out: &mut String, name: &str, a: &Expr) {
    out.push_str(name);
    out.push('(');
    a.render_into(out);
    out.push(')');
}

fn render_fn2(out: &mut String, name: &str, a: &Expr, b: &Expr) {
    out.push_str(name);
    out.push('(');
    a.render_into(out);
    out.push(',');
    b.render_into(out);
    out.push(')');
}

// ---------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------

/// Everything an expression can read at evaluation time.
#[derive(Debug, Clone)]
pub struct EvalContext<'a> {
    /// Current state values.
    pub states: &'a BTreeMap<String, f64>,
    /// State at start of step (`prev`); defaults to `states` if `None`.
    pub prev_states: Option<&'a BTreeMap<String, f64>>,
    /// Parameter values.
    pub params: &'a BTreeMap<String, f64>,
    /// Input-port scalar values this step.
    pub inputs: &'a BTreeMap<String, f64>,
    /// Event counts/strengths this step per port.
    pub events: &'a BTreeMap<String, f64>,
    /// Local temporaries.
    pub locals: &'a BTreeMap<String, f64>,
    /// Current time `t`.
    pub time: f64,
    /// Current `dt`.
    pub dt: f64,
    /// Current step index.
    pub step: u64,
    /// Spike flag (`1.0`/`0.0`).
    pub spike: f64,
    /// Custom-operator registry; `None` -> custom ops are an error.
    pub operators: Option<&'a OperatorRegistry>,
}

impl<'a> EvalContext<'a> {
    /// Minimal context.
    pub fn new(
        states: &'a BTreeMap<String, f64>,
        params: &'a BTreeMap<String, f64>,
        inputs: &'a BTreeMap<String, f64>,
        events: &'a BTreeMap<String, f64>,
        locals: &'a BTreeMap<String, f64>,
    ) -> Self {
        Self {
            states,
            prev_states: None,
            params,
            inputs,
            events,
            locals,
            time: 0.0,
            dt: 1.0,
            step: 0,
            spike: 0.0,
            operators: None,
        }
    }
}

/// Evaluation error (runtime, not validation).
#[derive(Debug, Clone, PartialEq)]
pub enum EvalError {
    /// Name not found at runtime.
    Missing(String),
    /// Custom operator not registered.
    UnknownOperator(String),
    /// Custom operator failed.
    OperatorFailed { /// Operator name.
        name: String, /// Message.
        message: String },
    /// Custom operator arity mismatch.
    OperatorArity {
        /// Operator name.
        name: String,
        /// Expected.
        expected: usize,
        /// Given.
        found: usize,
    },
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalError::Missing(m) => write!(f, "missing `{m}`"),
            EvalError::UnknownOperator(op) => write!(f, "unknown custom operator `{op}`"),
            EvalError::OperatorFailed { name, message } => {
                write!(f, "operator `{name}` failed: {message}")
            }
            EvalError::OperatorArity { name, expected, found } => {
                write!(f, "operator `{name}` expects {expected} args, got {found}")
            }
        }
    }
}

impl std::error::Error for EvalError {}

/// Evaluate an expression. NaN/Inf propagate naturally; callers check finiteness.
pub fn eval(expr: &Expr, ctx: &EvalContext) -> Result<f64, EvalError> {
    match expr {
        Expr::Const(v) => Ok(*v),
        Expr::Var(v) => ctx.states.get(v).copied().ok_or_else(|| EvalError::Missing(v.clone())),
        Expr::PrevVar(v) => ctx
            .prev_states
            .or(Some(ctx.states))
            .and_then(|m| m.get(v))
            .copied()
            .ok_or_else(|| EvalError::Missing(v.clone())),
        Expr::Param(p) => ctx.params.get(p).copied().ok_or_else(|| EvalError::Missing(p.clone())),
        Expr::Input(i) => Ok(ctx.inputs.get(i).copied().unwrap_or(0.0)),
        Expr::EventInput(i) => Ok(ctx.events.get(i).copied().unwrap_or(0.0)),
        Expr::Local(l) => ctx.locals.get(l).copied().ok_or_else(|| EvalError::Missing(l.clone())),
        Expr::Time => Ok(ctx.time),
        Expr::Dt => Ok(ctx.dt),
        Expr::Step => Ok(ctx.step as f64),
        Expr::Spike => Ok(ctx.spike),
        Expr::Add(a, b) => Ok(eval(a, ctx)? + eval(b, ctx)?),
        Expr::Sub(a, b) => Ok(eval(a, ctx)? - eval(b, ctx)?),
        Expr::Mul(a, b) => Ok(eval(a, ctx)? * eval(b, ctx)?),
        Expr::Div(a, b) => Ok(eval(a, ctx)? / eval(b, ctx)?),
        Expr::Pow(a, b) => Ok(eval(a, ctx)?.powf(eval(b, ctx)?)),
        Expr::Rem(a, b) => Ok(eval(a, ctx)? % eval(b, ctx)?),
        Expr::Neg(a) => Ok(-eval(a, ctx)?),
        Expr::Exp(a) => Ok(eval(a, ctx)?.exp()),
        Expr::Ln(a) => Ok(eval(a, ctx)?.ln()),
        Expr::Sin(a) => Ok(eval(a, ctx)?.sin()),
        Expr::Cos(a) => Ok(eval(a, ctx)?.cos()),
        Expr::Tanh(a) => Ok(eval(a, ctx)?.tanh()),
        Expr::Sigmoid(a) => Ok(sigmoid_f64(eval(a, ctx)?)),
        Expr::Sqrt(a) => Ok(eval(a, ctx)?.sqrt()),
        Expr::Abs(a) => Ok(eval(a, ctx)?.abs()),
        Expr::Log { base, arg } => Ok(eval(arg, ctx)?.ln() / eval(base, ctx)?.ln()),
        Expr::Min(a, b) => Ok(eval(a, ctx)?.min(eval(b, ctx)?)),
        Expr::Max(a, b) => Ok(eval(a, ctx)?.max(eval(b, ctx)?)),
        Expr::Clamp(a, b, c) => Ok(eval(a, ctx)?.clamp(eval(b, ctx)?, eval(c, ctx)?)),
        Expr::Cmp(op, a, b) => {
            Ok(if cmp_f64(*op, eval(a, ctx)?, eval(b, ctx)?) { 1.0 } else { 0.0 })
        }
        Expr::And(a, b) => Ok(if truthy(eval(a, ctx)?) && truthy(eval(b, ctx)?) { 1.0 } else { 0.0 }),
        Expr::Or(a, b) => Ok(if truthy(eval(a, ctx)?) || truthy(eval(b, ctx)?) { 1.0 } else { 0.0 }),
        Expr::Not(a) => Ok(if truthy(eval(a, ctx)?) { 0.0 } else { 1.0 }),
        Expr::If(c, a, b) => {
            if truthy(eval(c, ctx)?) { eval(a, ctx) } else { eval(b, ctx) }
        }
        Expr::Custom { name, args } => {
            let values: Vec<f64> = args.iter().map(|a| eval(a, ctx)).collect::<Result<_, _>>()?;
            let reg = ctx.operators.ok_or_else(|| EvalError::UnknownOperator(name.clone()))?;
            reg.eval_cpu(name, &values)
        }
    }
}

// ---------------------------------------------------------------------
// Custom operators (P7 seed)
// ---------------------------------------------------------------------

/// CPU implementation of a custom operator.
pub type CpuOperatorFn = Arc<dyn Fn(&[f64]) -> Result<f64, String> + Send + Sync>;

/// Which backends a custom operator provides an implementation for.
/// A backend not listed here cannot run a model using this operator
/// (unless explicitly allowed fallback exists).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OperatorBackends {
    /// CPU reference / dynamic engine.
    pub cpu: bool,
    /// Burn tensor lowering.
    pub tensor: bool,
    /// CubeCL / GPU kernel lowering.
    pub cubecl: bool,
}

/// Rule used for differentiation of a custom operator.
#[derive(Debug, Clone, PartialEq)]
pub enum DifferentiationRule {
    /// Operator is not differentiable.
    NotDifferentiable,
    /// Use a custom derivative expression (args named `arg0`, `arg1`, ...).
    Custom(Expr),
    /// Forward pass value, gradient is straight-through (identity).
    StraightThrough,
    /// Zero gradient.
    Zero,
    /// Derivative handled by the backend's autodiff of the implementation.
    BackendAutodiff,
}

/// Error behavior of a custom operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorErrorBehavior {
    /// Return `NaN`.
    NaN,
    /// Propagate an error.
    Error,
    /// Saturate to a bound.
    Saturate,
}

/// A user-registered custom mathematical operator.
///
/// Registered into an [`OperatorRegistry`]; never loaded from strings.
#[derive(Clone)]
pub struct NeuronOperator {
    /// Operator name used in [`Expr::Custom`].
    pub name: String,
    /// Expected number of arguments.
    pub arity: usize,
    /// Available backend implementations.
    pub backends: OperatorBackends,
    /// Differentiation rule.
    pub differentiation: DifferentiationRule,
    /// Error behavior.
    pub error_behavior: OperatorErrorBehavior,
    /// Whether the operator may be fused with surrounding operations.
    pub fusable: bool,
    /// CPU implementation.
    pub cpu: Option<CpuOperatorFn>,
    /// Name of the tensor implementation (Burn extension), if any.
    pub tensor_impl: Option<String>,
    /// Name of the CubeCL kernel implementation, if any.
    pub cubecl_impl: Option<String>,
}

impl NeuronOperator {
    /// Start building a custom operator `NeuronOperator::custom("my_operator")`.
    pub fn custom(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            arity: 1,
            backends: OperatorBackends::default(),
            differentiation: DifferentiationRule::NotDifferentiable,
            error_behavior: OperatorErrorBehavior::Error,
            fusable: false,
            cpu: None,
            tensor_impl: None,
            cubecl_impl: None,
        }
    }

    /// Set arity.
    pub fn arity(mut self, arity: usize) -> Self {
        self.arity = arity;
        self
    }
    /// Provide a CPU implementation (enables `backends.cpu`).
    pub fn cpu(mut self, f: impl Fn(&[f64]) -> Result<f64, String> + Send + Sync + 'static) -> Self {
        self.cpu = Some(Arc::new(f));
        self.backends.cpu = true;
        self
    }
    /// Declare a tensor (Burn) implementation by name (enables `backends.tensor`).
    pub fn tensor(mut self, impl_name: impl Into<String>) -> Self {
        self.tensor_impl = Some(impl_name.into());
        self.backends.tensor = true;
        self
    }
    /// Declare a CubeCL kernel implementation by name (enables `backends.cubecl`).
    pub fn cubecl(mut self, kernel_name: impl Into<String>) -> Self {
        self.cubecl_impl = Some(kernel_name.into());
        self.backends.cubecl = true;
        self
    }
    /// Set differentiation rule.
    pub fn differentiation(mut self, rule: DifferentiationRule) -> Self {
        self.differentiation = rule;
        self
    }
    /// Set error behavior.
    pub fn error_behavior(mut self, behavior: OperatorErrorBehavior) -> Self {
        self.error_behavior = behavior;
        self
    }
    /// Set fusion eligibility.
    pub fn fusable(mut self, fusable: bool) -> Self {
        self.fusable = fusable;
        self
    }
}

impl std::fmt::Debug for NeuronOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NeuronOperator")
            .field("name", &self.name)
            .field("arity", &self.arity)
            .field("backends", &self.backends)
            .field("differentiation", &self.differentiation)
            .field("error_behavior", &self.error_behavior)
            .field("fusable", &self.fusable)
            .field("tensor_impl", &self.tensor_impl)
            .field("cubecl_impl", &self.cubecl_impl)
            .finish()
    }
}

/// Registry of custom operators. Pass `&registry` in [`EvalContext::operators`]
/// and use it for IR validation.
#[derive(Default, Clone, Debug)]
pub struct OperatorRegistry {
    ops: BTreeMap<String, NeuronOperator>,
}

impl OperatorRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self::default()
    }
    /// Register an operator; replaces any existing with the same name.
    pub fn register(&mut self, op: NeuronOperator) {
        self.ops.insert(op.name.clone(), op);
    }
    /// Look up.
    pub fn get(&self, name: &str) -> Option<&NeuronOperator> {
        self.ops.get(name)
    }
    /// name -> arity map for [`Scope::operators`].
    pub fn arities(&self) -> BTreeMap<String, usize> {
        self.ops.iter().map(|(k, v)| (k.clone(), v.arity)).collect()
    }
    /// CPU-evaluate `name(args)`.
    pub fn eval_cpu(&self, name: &str, args: &[f64]) -> Result<f64, EvalError> {
        let op = self.ops.get(name).ok_or_else(|| EvalError::UnknownOperator(name.to_string()))?;
        if op.arity != args.len() {
            return Err(EvalError::OperatorArity {
                name: name.to_string(),
                expected: op.arity,
                found: args.len(),
            });
        }
        let f = op.cpu.as_ref().ok_or_else(|| EvalError::UnknownOperator(name.to_string()))?;
        let raw = f(args).map_err(|message| EvalError::OperatorFailed { name: name.to_string(), message })?;
        match op.error_behavior {
            OperatorErrorBehavior::Error => Ok(raw),
            OperatorErrorBehavior::NaN => Ok(if raw.is_finite() { raw } else { f64::NAN }),
            OperatorErrorBehavior::Saturate => Ok(if raw.is_nan() { 0.0 } else { raw }),
        }
    }
    /// Is operator `name` available on `backend`?
    pub fn supports(&self, name: &str, backend: OperatorBackend) -> bool {
        self.ops.get(name).is_some_and(|op| match backend {
            OperatorBackend::Cpu => op.backends.cpu,
            OperatorBackend::Tensor => op.backends.tensor,
            OperatorBackend::CubeCL => op.backends.cubecl,
        })
    }
}

/// Backend query for [`OperatorRegistry::supports`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorBackend {
    /// CPU reference.
    Cpu,
    /// Burn tensor.
    Tensor,
    /// CubeCL / GPU.
    CubeCL,
}

// ---------------------------------------------------------------------
// Reset action DSL
// ---------------------------------------------------------------------

/// A single state assignment `var := expr`, evaluated against a snapshot
/// taken **before** any reset assignment is applied (simultaneous reset).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Assign {
    /// Target state variable.
    pub var: String,
    /// Value expression (`set(v, c)` / `add(u, d)`: `add(u,d)` = `u + d`).
    pub value: Expr,
}

impl Assign {
    /// `set(var, expr)`.
    pub fn set(var: impl Into<String>, value: Expr) -> Self {
        Self { var: var.into(), value }
    }
    /// `add(var, expr)`: `var := var + expr`.
    pub fn add(var: impl Into<String>, delta: Expr) -> Self {
        let var = var.into();
        Self { var: var.clone(), value: Expr::var(var).add(delta) }
    }
}

/// Build a `set(var, expr)` reset action.
pub fn set(var: impl Into<String>, value: Expr) -> Assign {
    Assign::set(var, value)
}

/// Build an `add(var, expr)` reset action.
pub fn add(var: impl Into<String>, delta: Expr) -> Assign {
    Assign::add(var, delta)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope_states(states: &[&str]) -> Vec<String> {
        states.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn arithmetic_and_logic_types() {
        let states = scope_states(&["v", "u"]);
        let params = scope_states(&["a", "b"]);
        let scope = Scope { states: &states, params: &params, ..Default::default() };
        // v' = 0.04 v^2 + 5 v + 140 - u + I
        let e = Expr::var("v").pow(Expr::c(2.0)).mul(Expr::c(0.04))
            .add(Expr::c(5.0).mul(Expr::var("v")))
            .add(Expr::c(140.0))
            .sub(Expr::var("u"))
            .add(Expr::input("current"));
        let scope_with_input = Scope { inputs: &scope_states(&["current"]), ..scope.clone() };
        assert_eq!(e.infer_type(&scope_with_input).unwrap(), ValueType::Scalar);
        // condition
        let cond = Expr::var("v").ge(Expr::param("a"));
        assert_eq!(cond.infer_type(&scope).unwrap(), ValueType::Bool);
        // scalar in condition position -> error
        assert!(matches!(
            Expr::var("v").and(Expr::var("u")).infer_type(&scope),
            Err(ExprError::TypeMismatch { .. })
        ));
        // bool in scalar position -> error
        assert!(matches!(
            Expr::var("v").add(cond.clone()).infer_type(&scope),
            Err(ExprError::TypeMismatch { .. })
        ));
        // unknown names
        assert!(matches!(
            Expr::var("nope").infer_type(&scope),
            Err(ExprError::UnknownVariable(_))
        ));
        assert!(matches!(
            Expr::param("nope").infer_type(&scope),
            Err(ExprError::UnknownParameter(_))
        ));
    }

    #[test]
    fn constant_folding_and_simplification() {
        let e = Expr::c(2.0).add(Expr::c(3.0)).mul(Expr::var("v").add(Expr::c(0.0)));
        assert_eq!(e.simplify(), Expr::c(5.0).mul(Expr::var("v")));
        assert_eq!(Expr::var("v").sub(Expr::var("v")).simplify(), Expr::c(0.0));
        assert_eq!(Expr::var("v").mul(Expr::c(1.0)).simplify(), Expr::var("v"));
        assert_eq!(Expr::var("v").pow(Expr::c(1.0)).simplify(), Expr::var("v"));
        assert_eq!(Expr::c(4.0).sqrt().simplify(), Expr::c(2.0));
        assert_eq!(Expr::c(1.0).ln().simplify(), Expr::c(0.0));
        // `if true` folds
        let e = Expr::c(1.0).if_then_else(Expr::var("v"), Expr::c(9.0));
        assert_eq!(e.simplify(), Expr::var("v"));
    }

    #[test]
    fn evaluation_reads_all_channels() {
        let states: BTreeMap<String, f64> = [("v".into(), -60.0), ("u".into(), -12.0)].into_iter().collect();
        let params: BTreeMap<String, f64> = [("c".into(), -65.0)].into_iter().collect();
        let inputs: BTreeMap<String, f64> = [("current".into(), 15.0)].into_iter().collect();
        let events: BTreeMap<String, f64> = [("presynaptic_spike".into(), 1.0)].into_iter().collect();
        let locals = BTreeMap::new();
        let ctx = EvalContext::new(&states, &params, &inputs, &events, &locals);
        let e = Expr::var("v").add(Expr::input("current")).add(Expr::event_input("presynaptic_spike"));
        assert_eq!(eval(&e, &ctx).unwrap(), -44.0);
        let prev = Expr::prev("v");
        assert_eq!(eval(&prev, &ctx).unwrap(), -60.0);
        assert_eq!(eval(&Expr::param("c"), &ctx).unwrap(), -65.0);
    }

    #[test]
    fn custom_operator_registration_and_eval() {
        let mut reg = OperatorRegistry::new();
        reg.register(
            NeuronOperator::custom("my_operator")
                .arity(1)
                .cpu(|args| Ok(args[0] * args[0] + 1.0))
                .differentiation(DifferentiationRule::Custom(
                    Expr::c(2.0).mul(Expr::local("arg0")),
                )),
        );
        assert!(reg.supports("my_operator", OperatorBackend::Cpu));
        assert!(!reg.supports("my_operator", OperatorBackend::CubeCL));
        let states = BTreeMap::new();
        let params = BTreeMap::new();
        let inputs = BTreeMap::new();
        let events = BTreeMap::new();
        let locals = BTreeMap::new();
        let ctx = EvalContext { operators: Some(&reg), ..EvalContext::new(&states, &params, &inputs, &events, &locals) };
        let e = Expr::custom("my_operator", vec![Expr::c(3.0)]);
        assert_eq!(eval(&e, &ctx).unwrap(), 10.0);
        // unknown op
        let bad = Expr::custom("nope", vec![]);
        assert!(matches!(eval(&bad, &ctx), Err(EvalError::UnknownOperator(_))));
    }

    #[test]
    fn reset_assignments_are_simultaneous_helpers() {
        let a = set("v", Expr::param("c"));
        let b = add("u", Expr::param("d"));
        assert_eq!(a.var, "v");
        assert_eq!(b.value, Expr::var("u").add(Expr::param("d")));
    }
}
