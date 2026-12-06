//! Typed crate errors.
//!
//! Shape checks and tensor-data extraction return [`BbaError`] with the
//! operation name, expected and actual shape, rather than panicking with
//! impersonal text somewhere inside Burn.
//!
//! API convention (identical to `neo-snn`): for operations that can fail,
//! there is a pair `try_xxx` (returns [`Result`]) and `xxx` (calls
//! `try_xxx` and panics with the same error text). Existing code keeps
//! working; new code can handle the error.

use burn::tensor::{Tensor, TensorData};

/// Result of crate operations.
pub type Result<T> = core::result::Result<T, BbaError>;

/// Error `neo-bba`.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum BbaError {
    /// The shape of the tensor did not coincide with the expected one.
    #[error("{op}: expected shape {expected}, received {actual}")]
    Shape {
        /// The operation in which a discrepancy was found.
        op: &'static str,
        /// What was expected (human readable, for example `[batch, units, bins]`).
        expected: String,
        /// What's received.
        actual: String,
    },
    /// The number of frequency bins did not match the layer/grid configuration.
    #[error("{op}: expected {expected} bins, received {actual}")]
    Bins {
        /// Operation.
        op: &'static str,
        /// Expected number of bins.
        expected: usize,
        /// Actual number of bins.
        actual: usize,
    },
    /// Invalid configuration parameter.
    #[error("{what}: {reason}")]
    InvalidConfig {
        /// What parameter or layer.
        what: &'static str,
        /// What exactly is wrong.
        reason: String,
    },
    /// Failed to read tensor data as `f32`.
    #[error("{op}: tensor data is not readable as f32 ({detail})")]
    Data {
        /// Operation.
        op: &'static str,
        /// Details from Burn.
        detail: String,
    },
    /// An empty sequence where at least one step is needed.
    #[error("{op}: the sequence does not contain any steps")]
    EmptySequence {
        /// Operation.
        op: &'static str,
    },
    /// Error (de)serializing state.
    #[error("{what}: {reason}")]
    Record {
        /// What was saved/loaded.
        what: &'static str,
        /// Reason.
        reason: String,
    },
}

impl BbaError {
    /// shape error; `expected`/`actual` are formatted as `[a, b, c]`.
    pub fn shape(
        op: &'static str,
        expected: impl core::fmt::Debug,
        actual: impl core::fmt::Debug,
    ) -> Self {
        BbaError::Shape {
            op,
            expected: format!("{expected:?}"),
            actual: format!("{actual:?}"),
        }
    }

    /// shape error with free text description of what is expected.
    pub fn shape_msg(
        op: &'static str,
        expected: impl Into<String>,
        actual: impl core::fmt::Debug,
    ) -> Self {
        BbaError::Shape {
            op,
            expected: expected.into(),
            actual: format!("{actual:?}"),
        }
    }
}

/// Tensor data as `Vec<f32>` without panic.
pub(crate) fn tensor_to_vec<const D: usize>(
    tensor: Tensor<D>,
    op: &'static str,
) -> Result<Vec<f32>> {
    let data: TensorData = tensor.into_data();
    data.try_to_vec::<f32>().map_err(|e| BbaError::Data {
        op,
        detail: format!("{e:?}"),
    })
}

/// Expands the result of `try_*` into a value or panics with the error
/// text (behavior of the previous `expect`, but with a typed message).
#[track_caller]
pub(crate) fn or_panic<T>(result: Result<T>) -> T {
    match result {
        Ok(v) => v,
        Err(e) => panic!("{e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_name_operation_and_shapes() {
        let e = BbaError::shape("SpectralSynapse::forward", [2, 3, 4], [2, 5, 4]);
        let msg = e.to_string();
        assert!(msg.contains("SpectralSynapse::forward"));
        assert!(msg.contains("[2, 3, 4]") && msg.contains("[2, 5, 4]"));
    }

    #[test]
    fn bins_error_mentions_both_counts() {
        let msg = BbaError::Bins {
            op: "x",
            expected: 8,
            actual: 4,
        }
        .to_string();
        assert!(msg.contains('8') && msg.contains('4') && msg.contains("bins"));
    }
}
