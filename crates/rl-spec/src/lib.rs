//! Policies as typed TOML.
//!
//! A policy file is parsed into a [`PlanSpec`] (the raw shape, unknown keys
//! rejected) and converted with `TryFrom` into an `rl_core::TrainPlan`,
//! which can only exist if every hyperparameter is in range. A typo in a
//! policy file stops the run before any compute is spent.

use std::fs;
use std::path::{Path, PathBuf};

use rl_core::{Exploration, PlanParts, PolicyId, Promotion, RlError, TrainPlan, Training};
use serde::Deserialize;
use thiserror::Error;

/// The algorithms this workspace implements.
pub const ALGORITHMS: &[&str] = &["dqn"];

/// Loading a policy file failed.
#[derive(Debug, Error)]
pub enum SpecError {
    /// The file cannot be read.
    #[error("cannot read `{path}`: {source}")]
    Read {
        /// The path.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
    /// The file is not valid policy TOML.
    #[error("`{origin}` is not a valid policy file: {source}")]
    Parse {
        /// File name, or `<inline>`.
        origin: String,
        /// The TOML error, with line and column.
        #[source]
        source: Box<toml::de::Error>,
    },
    /// The file names an algorithm that is not implemented.
    #[error("`{origin}`: algorithm `{algorithm}` is not implemented; available: dqn")]
    Algorithm {
        /// File name, or `<inline>`.
        origin: String,
        /// The algorithm it named.
        algorithm: String,
    },
    /// A field is out of range.
    #[error("`{origin}`: {source}")]
    Invalid {
        /// File name, or `<inline>`.
        origin: String,
        /// The rule that failed.
        #[source]
        source: RlError,
    },
}

/// A policy file exactly as written in TOML.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanSpec {
    /// Policy identifier, kebab-case.
    pub id: String,
    /// Registered environment name.
    pub environment: String,
    /// Learning algorithm.
    pub algorithm: String,
    /// Seed.
    #[serde(default)]
    pub seed: u64,
    /// `[network]`
    pub network: NetworkSpec,
    /// `[training]`
    pub training: TrainingSpec,
    /// `[exploration]`
    pub exploration: ExplorationSpec,
    /// `[promotion]`
    pub promotion: PromotionSpec,
}

/// `[network]`
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkSpec {
    /// Width of each hidden layer.
    pub hidden: Vec<usize>,
}

/// `[training]`
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingSpec {
    /// Episodes to run.
    pub episodes: u32,
    /// Discount factor.
    pub gamma: f32,
    /// Optimizer step size.
    pub learning_rate: f64,
    /// Transitions per update.
    pub batch_size: usize,
    /// Replay buffer capacity.
    pub buffer_capacity: usize,
    /// Steps collected before the first update.
    pub warmup_steps: u64,
    /// Steps between updates.
    #[serde(default = "one")]
    pub train_every: u64,
    /// Steps between target-network refreshes.
    pub target_sync_steps: u64,
}

fn one() -> u64 {
    1
}

/// `[exploration]`
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExplorationSpec {
    /// Epsilon at step 0.
    pub start: f32,
    /// Epsilon after `decay_steps`.
    pub end: f32,
    /// Steps over which epsilon falls.
    pub decay_steps: u64,
}

/// `[promotion]`
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromotionSpec {
    /// Greedy episodes run to score the weights.
    pub eval_episodes: u32,
    /// The mean greedy return the weights must reach.
    pub min_mean_return: f32,
}

impl TryFrom<PlanSpec> for TrainPlan {
    type Error = RlError;

    fn try_from(spec: PlanSpec) -> Result<Self, Self::Error> {
        Self::try_new(PlanParts {
            id: PolicyId::parse(spec.id)?,
            environment: spec.environment,
            seed: spec.seed,
            hidden: spec.network.hidden,
            training: Training {
                episodes: spec.training.episodes,
                gamma: spec.training.gamma,
                learning_rate: spec.training.learning_rate,
                batch_size: spec.training.batch_size,
                buffer_capacity: spec.training.buffer_capacity,
                warmup_steps: spec.training.warmup_steps,
                train_every: spec.training.train_every,
                target_sync_steps: spec.training.target_sync_steps,
            },
            exploration: Exploration {
                start: spec.exploration.start,
                end: spec.exploration.end,
                decay_steps: spec.exploration.decay_steps,
            },
            promotion: Promotion {
                eval_episodes: spec.promotion.eval_episodes,
                min_mean_return: spec.promotion.min_mean_return,
            },
        })
    }
}

impl PlanSpec {
    /// Parse and validate TOML text. `origin` names the source in errors.
    pub fn compile(text: &str, origin: &str) -> Result<TrainPlan, SpecError> {
        let spec: Self = toml::from_str(text).map_err(|source| SpecError::Parse {
            origin: origin.to_owned(),
            source: Box::new(source),
        })?;
        if !ALGORITHMS.contains(&spec.algorithm.as_str()) {
            return Err(SpecError::Algorithm {
                origin: origin.to_owned(),
                algorithm: spec.algorithm,
            });
        }
        TrainPlan::try_from(spec).map_err(|source| SpecError::Invalid {
            origin: origin.to_owned(),
            source,
        })
    }

    /// Read, parse and validate a policy file.
    pub fn load(path: &Path) -> Result<TrainPlan, SpecError> {
        let text = fs::read_to_string(path).map_err(|source| SpecError::Read {
            path: path.to_path_buf(),
            source,
        })?;
        Self::compile(&text, &path.display().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r#"
id = "corridor-dqn"
environment = "corridor"
algorithm = "dqn"
seed = 7

[network]
hidden = [32, 32]

[training]
episodes = 200
gamma = 0.99
learning_rate = 0.001
batch_size = 32
buffer_capacity = 5000
warmup_steps = 200
target_sync_steps = 100

[exploration]
start = 1.0
end = 0.05
decay_steps = 2000

[promotion]
eval_episodes = 20
min_mean_return = 0.9
"#;

    #[test]
    fn good_policy_compiles() -> Result<(), SpecError> {
        let plan = PlanSpec::compile(GOOD, "corridor-dqn.toml")?;
        assert_eq!(plan.id().as_str(), "corridor-dqn");
        assert_eq!(plan.hidden(), [32, 32]);
        assert_eq!(plan.training().train_every, 1);
        Ok(())
    }

    #[test]
    fn unknown_key_is_rejected() {
        let text = GOOD.replace("gamma =", "gama =");
        assert!(matches!(
            PlanSpec::compile(&text, "x"),
            Err(SpecError::Parse { .. })
        ));
    }

    #[test]
    fn out_of_range_gamma_is_rejected() {
        let text = GOOD.replace("gamma = 0.99", "gamma = 1.5");
        assert!(matches!(
            PlanSpec::compile(&text, "x"),
            Err(SpecError::Invalid { .. })
        ));
    }

    #[test]
    fn unknown_algorithm_is_rejected() {
        let text = GOOD.replace("\"dqn\"", "\"sac\"");
        assert!(matches!(
            PlanSpec::compile(&text, "x"),
            Err(SpecError::Algorithm { .. })
        ));
    }
}
