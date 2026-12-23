//! The environment contract.

use serde::{Deserialize, Serialize};

use crate::error::RlError;

/// The fixed shape of an environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvSpec {
    /// Length of every observation vector.
    pub observation_dim: usize,
    /// Number of discrete actions; actions are `0..action_count`.
    pub action_count: usize,
    /// Steps after which an episode is cut off.
    pub max_steps: u32,
}

/// What one action produced.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// The observation after the action.
    pub observation: Vec<f32>,
    /// The reward for the action.
    pub reward: f32,
    /// True when the episode reached a terminal state. No future reward
    /// follows a terminal state.
    pub terminal: bool,
    /// True when the episode was cut off at `max_steps` without reaching a
    /// terminal state. Future reward would have followed.
    pub truncated: bool,
}

impl Step {
    /// True when the episode is over for either reason.
    #[must_use]
    pub fn is_over(&self) -> bool {
        self.terminal || self.truncated
    }
}

/// Something an agent acts in: discrete actions, vector observations.
pub trait Environment: Send {
    /// The environment's fixed shape.
    fn spec(&self) -> EnvSpec;

    /// Start a new episode and return its first observation. The same seed
    /// always starts the same episode.
    fn reset(&mut self, seed: u64) -> Vec<f32>;

    /// Apply `action` and return what happened.
    fn step(&mut self, action: usize) -> Result<Step, RlError>;
}
