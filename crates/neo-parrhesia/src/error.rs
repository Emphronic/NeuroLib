//! Typed errors for `neo-parrhesia` (same convention as the other
//! NeuroLib crates: `try_*` operations return [`Result`]).

/// Result of fallible `neo-parrhesia` operations.
pub type Result<T> = std::result::Result<T, ParrhesiaError>;

/// Errors of direction extraction, ablation, optimization and I/O.
#[derive(Debug, thiserror::Error)]
pub enum ParrhesiaError {
    /// Tensor computation failed (shape mismatch, device error, ...).
    #[error("tensor error in {op}: {detail}")]
    Tensor {
        /// Operation that failed.
        op: &'static str,
        /// Details from the tensor backend.
        detail: String,
    },
    /// Invalid configuration (bad layer range, empty prompt set, ...).
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    /// A checkpoint/config file could not be read or parsed.
    #[error("failed to load {path}: {detail}")]
    Load {
        /// Path that failed.
        path: String,
        /// Details.
        detail: String,
    },
    /// A tensor name expected in the checkpoint is absent.
    #[error("tensor `{0}` not found in checkpoint")]
    MissingTensor(String),
    /// Unsupported architecture / operation for this model shape.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// I/O error while reading prompts or writing artifacts.
    #[error("io error on {path}: {source}")]
    Io {
        /// Path involved.
        path: String,
        /// Source error.
        #[source]
        source: std::io::Error,
    },
    /// Serialization error (safetensors / JSON / TOML).
    #[error("serialization error on {path}: {detail}")]
    Serialize {
        /// Path involved.
        path: String,
        /// Details.
        detail: String,
    },
    /// Empty prompt set where at least one prompt is required.
    #[error("{op}: prompt set must not be empty")]
    EmptyPrompts {
        /// Operation that received the empty set.
        op: &'static str,
    },
}

impl ParrhesiaError {
    /// Tensor error with an operation name.
    pub fn tensor(op: &'static str, e: impl std::fmt::Display) -> Self {
        ParrhesiaError::Tensor {
            op,
            detail: e.to_string(),
        }
    }

    /// Load error with path and details.
    pub fn load(path: impl std::fmt::Display, detail: impl std::fmt::Display) -> Self {
        ParrhesiaError::Load {
            path: path.to_string(),
            detail: detail.to_string(),
        }
    }
}

impl From<std::io::Error> for ParrhesiaError {
    fn from(e: std::io::Error) -> Self {
        ParrhesiaError::Io {
            path: "<io>".into(),
            source: e,
        }
    }
}

/// Expand a [`Result`] into a panic with the typed message (the
/// `try_*` pair convention of the Heretic-style APIs).
#[track_caller]
pub fn or_panic<T>(result: Result<T>) -> T {
    match result {
        Ok(v) => v,
        Err(e) => panic!("{e}"),
    }
}
