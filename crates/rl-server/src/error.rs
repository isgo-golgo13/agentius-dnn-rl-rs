//! API failures as HTTP responses.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use rl_core::RlError;
use rl_core::wire::ApiError;
use rl_telemetry::KnobError;
use thiserror::Error;

/// Why a request failed.
#[derive(Debug, Error)]
pub enum ApiFailure {
    /// The request broke a rule.
    #[error("{0}")]
    BadRequest(String),
    /// The thing asked for does not exist.
    #[error("{0}")]
    NotFound(String),
    /// A knob change was outside its bounds.
    #[error("{0}")]
    Knob(#[from] KnobError),
    /// The policy rejected the observation, or inference failed.
    #[error("{0}")]
    Policy(#[from] RlError),
    /// A run record could not be read.
    #[error("{0}")]
    Storage(String),
}

impl IntoResponse for ApiFailure {
    fn into_response(self) -> Response {
        let status = match &self {
            Self::BadRequest(_) | Self::Policy(RlError::ObservationShape { .. }) => {
                StatusCode::BAD_REQUEST
            }
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::Knob(_) => StatusCode::UNPROCESSABLE_ENTITY,
            Self::Policy(_) | Self::Storage(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        if status.is_server_error() {
            tracing::error!(error = %self, "request failed");
        }
        let body = ApiError {
            error: self.to_string(),
        };
        (status, Json(body)).into_response()
    }
}
