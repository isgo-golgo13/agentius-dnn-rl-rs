//! The policy contract.

use crate::env::EnvSpec;
use crate::error::RlError;

/// Observation in, action out.
///
/// A policy is inference only: frozen weights, no gradients, no learning.
/// The same observation always yields the same action, which is what lets a
/// policy sit on a hot path.
pub trait Policy: Send + Sync {
    /// The shape the policy was built for.
    fn spec(&self) -> EnvSpec;

    /// Choose an action for `observation`.
    fn act(&self, observation: &[f32]) -> Result<usize, RlError>;
}
