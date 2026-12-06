//! Scalar calculation type of the CPU part of the library (own copy of the
//! `neo_snn::scalar::Scalar` pattern, without its `StatsScalar` bound so
//! the crate also builds without feature `snn`).
//!
//! [`Scalar`] is the minimum set of operations that is enough for the
//! pure-Rust [`reference`](crate::reference) oracle: arithmetic,
//! comparison, `exp`/`ln`/`sqrt`/`tanh`/`sin`/`cos`/`atan2`, conversion
//! from/to `f64`. Implemented for `f32` and `f64`.
//!
//! All generic library types are declared as `Type<T = f32>`.
//!
//! Burn layers do not use this trait: the type of their tensors is
//! selected by the backend at runtime.

use std::fmt::{Debug, Display};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Real scalar for the CPU reference oracle.
pub trait Scalar:
    Copy
    + Debug
    + Display
    + Default
    + PartialEq
    + PartialOrd
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    /// Zero.
    const ZERO: Self;
    /// Unit.
    const ONE: Self;

    /// Constant from `f64`: this is how literals are written in generalized code.
    fn c(v: f64) -> Self {
        Self::from_f64(v)
    }
    /// From `f64`.
    fn from_f64(v: f64) -> Self;
    /// To `f64`.
    fn to_f64(self) -> f64;
    /// From `f32` (expansion or rounding).
    fn from_f32(v: f32) -> Self {
        Self::from_f64(f64::from(v))
    }
    /// In `f32` (rounded).
    fn to_f32(self) -> f32 {
        self.to_f64() as f32
    }
    /// From the integer `usize`.
    fn from_usize(v: usize) -> Self {
        Self::from_f64(v as f64)
    }
    /// `e^x`.
    fn exp(self) -> Self;
    /// Natural logarithm.
    fn ln(self) -> Self;
    /// Square root.
    fn sqrt(self) -> Self;
    /// Hyperbolic tangent.
    fn tanh(self) -> Self;
    /// Sine.
    fn sin(self) -> Self;
    /// Cosine.
    fn cos(self) -> Self;
    /// `atan2(self, other)`.
    fn atan2(self, other: Self) -> Self;
    /// Module.
    fn abs(self) -> Self;
    /// A whole degree.
    fn powi(self, n: i32) -> Self;
    /// Is the number finite (not `NaN` and not `±∞`).
    fn is_finite(self) -> bool;

    /// The smaller of the two (`NaN` is ignored, as with `f32::min`).
    #[allow(clippy::eq_op)]
    fn min(self, other: Self) -> Self {
        if other < self || self != self {
            other
        } else {
            self
        }
    }
    /// The greater of the two (`NaN` is ignored, as with `f32::max`).
    #[allow(clippy::eq_op)]
    fn max(self, other: Self) -> Self {
        if other > self || self != self {
            other
        } else {
            self
        }
    }
    /// Limit to range `[lo, hi]`.
    fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }
}

macro_rules! impl_scalar {
    ($t:ty) => {
        impl Scalar for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn exp(self) -> Self {
                <$t>::exp(self)
            }
            fn ln(self) -> Self {
                <$t>::ln(self)
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            fn tanh(self) -> Self {
                <$t>::tanh(self)
            }
            fn sin(self) -> Self {
                <$t>::sin(self)
            }
            fn cos(self) -> Self {
                <$t>::cos(self)
            }
            fn atan2(self, other: Self) -> Self {
                <$t>::atan2(self, other)
            }
            fn abs(self) -> Self {
                <$t>::abs(self)
            }
            fn powi(self, n: i32) -> Self {
                <$t>::powi(self, n)
            }
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }
            #[allow(clippy::eq_op)]
            fn min(self, other: Self) -> Self {
                <$t>::min(self, other)
            }
            #[allow(clippy::eq_op)]
            fn max(self, other: Self) -> Self {
                <$t>::max(self, other)
            }
            fn clamp(self, lo: Self, hi: Self) -> Self {
                <$t>::clamp(self, lo, hi)
            }
        }
    };
}

impl_scalar!(f32);
impl_scalar!(f64);

#[cfg(test)]
mod tests {
    use super::*;

    fn norm<T: Scalar>(x: T, y: T) -> T {
        (x * x + y * y).sqrt()
    }

    #[test]
    fn scalar_works_for_f32_and_f64() {
        assert_eq!(norm(3.0f32, 4.0), 5.0);
        assert_eq!(norm(3.0f64, 4.0), 5.0);
        assert_eq!(f32::c(0.5), 0.5);
        assert_eq!(<f64 as Scalar>::from_f32(0.25), 0.25);
        assert_eq!(Scalar::clamp(5.0f64, 0.0, 1.0), 1.0);
        assert!(!Scalar::is_finite(f32::NAN));
        assert!((f64::c(0.1) - 0.1).abs() < 1e-17);
        assert!((f64::c(1.0).atan2(f64::c(1.0)) - core::f64::consts::FRAC_PI_4).abs() < 1e-15);
    }
}
