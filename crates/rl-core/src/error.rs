//! Errors shared by every crate.

use thiserror::Error;

/// A reinforcement-learning operation failed.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum RlError {
    /// The action index is outside the environment's action set.
    #[error("action {action} is out of range: the environment has {count} actions")]
    InvalidAction {
        /// The rejected action.
        action: usize,
        /// How many actions exist.
        count: usize,
    },
    /// `step` was called after the episode ended; call `reset` first.
    #[error("the episode is over; reset the environment before stepping again")]
    EpisodeOver,
    /// An observation does not have the length the policy was built for.
    #[error("observation has {got} values, expected {expected}")]
    ObservationShape {
        /// The length the policy expects.
        expected: usize,
        /// The length it was given.
        got: usize,
    },
    /// A training plan field is outside its allowed range.
    #[error("plan: `{field}` {reason}")]
    InvalidPlan {
        /// The field.
        field: &'static str,
        /// What is wrong with it.
        reason: String,
    },
    /// No environment is registered under this name.
    #[error("unknown environment `{0}`")]
    UnknownEnvironment(String),
    /// The plan and the environment disagree, or a tensor operation failed.
    #[error("compute: {0}")]
    Compute(String),
}
