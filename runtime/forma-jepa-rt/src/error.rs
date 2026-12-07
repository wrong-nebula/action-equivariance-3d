//! Error types for the `forma-jepa-rt` inference runtime.

use std::fmt;
use std::io;

/// Unified runtime error for loading weights, executing ViT inference, or running CLI commands.
#[derive(Debug)]
pub enum RtError {
    /// Filesystem or subprocess I/O failure.
    Io(io::Error),
    /// JSON parsing or serialization failure.
    Json(serde_json::Error),
    /// Safetensors deserialization or tensor lookup failure.
    SafeTensor(safetensors::SafeTensorError),
    /// Invalid model configuration, tensor shape, or CLI invocation.
    Invalid(String),
}

impl RtError {
    /// Construct a validation or configuration error with a descriptive message.
    #[must_use]
    pub fn invalid(msg: impl Into<String>) -> Self {
        Self::Invalid(msg.into())
    }
}

impl fmt::Display for RtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "io error: {err}"),
            Self::Json(err) => write!(f, "json error: {err}"),
            Self::SafeTensor(err) => write!(f, "safetensors error: {err}"),
            Self::Invalid(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for RtError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Json(err) => Some(err),
            Self::SafeTensor(err) => Some(err),
            Self::Invalid(_) => None,
        }
    }
}

impl From<io::Error> for RtError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<serde_json::Error> for RtError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

impl From<safetensors::SafeTensorError> for RtError {
    fn from(err: safetensors::SafeTensorError) -> Self {
        Self::SafeTensor(err)
    }
}

/// Convenience result alias for `forma-jepa-rt`.
pub type RtResult<T> = Result<T, RtError>;
