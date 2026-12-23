//! The learner contract and the records training produces.

use serde::{Deserialize, Serialize};

use crate::env::Environment;
use crate::error::RlError;

/// One step of experience.
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    /// The observation the action was chosen from.
    pub observation: Vec<f32>,
    /// The action taken.
    pub action: usize,
    /// The reward received.
    pub reward: f32,
    /// The observation that followed.
    pub next_observation: Vec<f32>,
    /// True when `next_observation` is terminal, so nothing is bootstrapped
    /// from it. A truncated episode is not terminal.
    pub terminal: bool,
}

/// What happened in one training episode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpisodeRecord {
    /// Episode number, from 0.
    pub episode: u32,
    /// Steps taken.
    pub steps: u32,
    /// Sum of rewards, undiscounted.
    pub episode_return: f32,
    /// Exploration rate at the end of the episode.
    pub epsilon: f32,
    /// Mean loss over the episode's updates; `None` before learning starts.
    pub mean_loss: Option<f32>,
}

/// Receives training records as they happen.
pub trait MetricsSink {
    /// One episode finished.
    fn episode(&mut self, record: &EpisodeRecord);
}

/// A sink that drops every record.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoMetrics;

impl MetricsSink for NoMetrics {
    fn episode(&mut self, _record: &EpisodeRecord) {}
}

/// The summary of a finished training run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainReport {
    /// Episodes run.
    pub episodes: u32,
    /// Environment steps taken.
    pub total_steps: u64,
    /// Gradient updates applied.
    pub updates: u64,
    /// Mean return over the last tenth of the episodes.
    pub final_mean_return: f32,
}

/// Turns interaction with an environment into a trained policy.
pub trait Learner {
    /// Train in `environment`, reporting each episode to `sink`.
    fn train(
        &mut self,
        environment: &mut dyn Environment,
        sink: &mut dyn MetricsSink,
    ) -> Result<TrainReport, RlError>;
}
