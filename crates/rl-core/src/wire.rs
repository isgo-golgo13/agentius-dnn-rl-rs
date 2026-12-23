//! Types that cross the HTTP boundary between `rl-server` and
//! `rl-frontend`, and the manifest stored beside every set of weights.

use serde::{Deserialize, Serialize};

use crate::env::EnvSpec;
use crate::learner::{EpisodeRecord, TrainReport};

/// `GET /healthz`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Health {
    /// Always `ok` when the server answers.
    pub status: String,
    /// Server crate version.
    pub version: String,
}

/// Everything needed to rebuild a policy from its weights file, and the
/// evidence it was promoted on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyManifest {
    /// Policy identifier.
    pub id: String,
    /// Weights version, from 1.
    pub version: u32,
    /// The environment the policy was trained in.
    pub environment: String,
    /// The algorithm that trained it.
    pub algorithm: String,
    /// The shape the policy accepts and produces.
    pub spec: EnvSpec,
    /// Width of each hidden layer.
    pub hidden: Vec<usize>,
    /// The seed of the training run.
    pub seed: u64,
    /// Mean greedy return over the evaluation episodes.
    pub eval_mean_return: f32,
    /// Evaluation episodes run.
    pub eval_episodes: u32,
    /// When the weights were written, in seconds since the Unix epoch.
    pub created_unix: u64,
}

/// One line of `GET /api/policies`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyStatus {
    /// The manifest of the active version.
    pub manifest: PolicyManifest,
    /// Every version on disk, ascending.
    pub versions: Vec<u32>,
}

/// One line of `GET /api/runs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    /// Run directory name.
    pub run: String,
    /// The policy the run trained.
    pub policy: String,
    /// The weights version the run wrote.
    pub version: u32,
    /// True when the run's weights became the active version.
    pub promoted: bool,
    /// The training summary.
    pub report: TrainReport,
    /// Mean greedy return of the trained weights.
    pub eval_mean_return: f32,
}

/// `GET /api/runs/{run}`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunDetail {
    /// The run's summary.
    pub summary: RunSummary,
    /// Every training episode, in order.
    pub episodes: Vec<EpisodeRecord>,
}

/// `POST /api/act` request body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActRequest {
    /// Which policy to ask.
    pub policy: String,
    /// The observation.
    pub observation: Vec<f32>,
}

/// `POST /api/act` response body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActReply {
    /// The policy that answered.
    pub policy: String,
    /// The weights version that answered.
    pub version: u32,
    /// The chosen action.
    pub action: usize,
}

/// The body of every non-2xx API response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiError {
    /// What went wrong, safe to show an operator.
    pub error: String,
}

/// The current value of every knob.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KnobsView {
    /// Lowest exploration rate the policy may run at.
    pub exploration_floor: f32,
    /// Most decisions per second the caller should ask for.
    pub rate_cap: f32,
}

/// `GET /api/status`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerStatus {
    /// Deployment environment label, read from the deployment.
    pub environment: String,
    /// Tensor device: `cpu` or `gpu`.
    pub device: String,
    /// Every policy with an active version, loaded and ready to act.
    pub policies: Vec<PolicyStatus>,
    /// The knobs.
    pub knobs: KnobsView,
}
