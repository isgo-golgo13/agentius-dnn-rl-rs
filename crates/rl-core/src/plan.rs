//! The training plan: every hyperparameter of one run, validated.
//!
//! A [`TrainPlan`] can only be built through [`TrainPlan::try_new`], so
//! holding one proves every field is in range. `rl-spec` turns TOML into
//! [`PlanParts`] and calls it.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::RlError;

/// Names one policy. Lower-case kebab-case, 1 to 64 bytes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct PolicyId(String);

impl PolicyId {
    /// Validate `value` and wrap it.
    pub fn parse(value: impl Into<String>) -> Result<Self, RlError> {
        let value = value.into();
        let bytes = value.as_bytes();
        let mut previous_hyphen = true;
        let mut valid = !bytes.is_empty() && bytes.len() <= 64;
        for byte in bytes {
            match byte {
                b'a'..=b'z' | b'0'..=b'9' => previous_hyphen = false,
                b'-' if !previous_hyphen => previous_hyphen = true,
                _ => valid = false,
            }
        }
        if valid && !previous_hyphen {
            Ok(Self(value))
        } else {
            Err(RlError::InvalidPlan {
                field: "id",
                reason: format!("is `{value}`; use lower-case letters, digits and single hyphens"),
            })
        }
    }

    /// The identifier text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PolicyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for PolicyId {
    type Error = RlError;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(value)
    }
}

impl From<PolicyId> for String {
    fn from(value: PolicyId) -> Self {
        value.0
    }
}

/// The optimisation settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Training {
    /// Episodes to run.
    pub episodes: u32,
    /// Discount factor, in `(0, 1]`.
    pub gamma: f32,
    /// Optimizer step size.
    pub learning_rate: f64,
    /// Transitions per update.
    pub batch_size: usize,
    /// Most transitions the replay buffer holds.
    pub buffer_capacity: usize,
    /// Environment steps collected before the first update.
    pub warmup_steps: u64,
    /// Environment steps between updates.
    pub train_every: u64,
    /// Environment steps between target-network refreshes.
    pub target_sync_steps: u64,
}

/// The epsilon-greedy schedule: linear from `start` to `end` over
/// `decay_steps` environment steps, then flat.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Exploration {
    /// Epsilon at step 0.
    pub start: f32,
    /// Epsilon after `decay_steps`.
    pub end: f32,
    /// Steps over which epsilon falls.
    pub decay_steps: u64,
}

impl Exploration {
    /// Epsilon at environment step `step`.
    #[must_use]
    pub fn epsilon(&self, step: u64) -> f32 {
        if self.decay_steps == 0 || step >= self.decay_steps {
            return self.end;
        }
        let progress = step as f32 / self.decay_steps as f32;
        self.start + (self.end - self.start) * progress
    }
}

/// When freshly trained weights may replace the active ones.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Promotion {
    /// Greedy episodes run to score the weights.
    pub eval_episodes: u32,
    /// The mean greedy return the weights must reach.
    pub min_mean_return: f32,
}

/// The unvalidated pieces of a plan.
#[derive(Debug, Clone)]
pub struct PlanParts {
    /// Policy identifier.
    pub id: PolicyId,
    /// Registered environment name.
    pub environment: String,
    /// Seed for the environment, exploration and weight initialisation.
    pub seed: u64,
    /// Width of each hidden layer.
    pub hidden: Vec<usize>,
    /// Optimisation settings.
    pub training: Training,
    /// Exploration schedule.
    pub exploration: Exploration,
    /// Promotion rule.
    pub promotion: Promotion,
}

/// A validated training plan.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrainPlan {
    id: PolicyId,
    environment: String,
    seed: u64,
    hidden: Vec<usize>,
    training: Training,
    exploration: Exploration,
    promotion: Promotion,
}

fn invalid(field: &'static str, reason: impl Into<String>) -> RlError {
    RlError::InvalidPlan {
        field,
        reason: reason.into(),
    }
}

impl TrainPlan {
    /// Validate `parts` and build the plan.
    pub fn try_new(parts: PlanParts) -> Result<Self, RlError> {
        let PlanParts {
            id,
            environment,
            seed,
            hidden,
            training,
            exploration,
            promotion,
        } = parts;

        if environment.trim().is_empty() {
            return Err(invalid("environment", "must not be empty"));
        }
        if hidden.is_empty() || hidden.len() > 8 {
            return Err(invalid("network.hidden", "needs 1 to 8 layers"));
        }
        if hidden.iter().any(|width| *width == 0 || *width > 4096) {
            return Err(invalid("network.hidden", "widths must be 1 to 4096"));
        }
        if training.episodes == 0 {
            return Err(invalid("training.episodes", "must be at least 1"));
        }
        if !(training.gamma > 0.0 && training.gamma <= 1.0) {
            return Err(invalid("training.gamma", "must be in (0, 1]"));
        }
        if !(training.learning_rate > 0.0 && training.learning_rate <= 1.0) {
            return Err(invalid("training.learning_rate", "must be in (0, 1]"));
        }
        if training.batch_size == 0 {
            return Err(invalid("training.batch_size", "must be at least 1"));
        }
        if training.buffer_capacity < training.batch_size {
            return Err(invalid(
                "training.buffer_capacity",
                "must be at least batch_size",
            ));
        }
        if training.train_every == 0 {
            return Err(invalid("training.train_every", "must be at least 1"));
        }
        if training.target_sync_steps == 0 {
            return Err(invalid("training.target_sync_steps", "must be at least 1"));
        }
        for (field, value) in [
            ("exploration.start", exploration.start),
            ("exploration.end", exploration.end),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(invalid(field, "must be in [0, 1]"));
            }
        }
        if exploration.end > exploration.start {
            return Err(invalid("exploration.end", "must not exceed start"));
        }
        if promotion.eval_episodes == 0 {
            return Err(invalid("promotion.eval_episodes", "must be at least 1"));
        }
        if !promotion.min_mean_return.is_finite() {
            return Err(invalid(
                "promotion.min_mean_return",
                "must be a finite number",
            ));
        }

        Ok(Self {
            id,
            environment: environment.trim().to_owned(),
            seed,
            hidden,
            training,
            exploration,
            promotion,
        })
    }

    /// Policy identifier.
    #[must_use]
    pub fn id(&self) -> &PolicyId {
        &self.id
    }

    /// Registered environment name.
    #[must_use]
    pub fn environment(&self) -> &str {
        &self.environment
    }

    /// Seed.
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Width of each hidden layer.
    #[must_use]
    pub fn hidden(&self) -> &[usize] {
        &self.hidden
    }

    /// Optimisation settings.
    #[must_use]
    pub fn training(&self) -> Training {
        self.training
    }

    /// Exploration schedule.
    #[must_use]
    pub fn exploration(&self) -> Exploration {
        self.exploration
    }

    /// Promotion rule.
    #[must_use]
    pub fn promotion(&self) -> Promotion {
        self.promotion
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epsilon_falls_linearly_then_holds() {
        let schedule = Exploration {
            start: 1.0,
            end: 0.1,
            decay_steps: 100,
        };
        assert!((schedule.epsilon(0) - 1.0).abs() < 1e-6);
        assert!((schedule.epsilon(50) - 0.55).abs() < 1e-6);
        assert!((schedule.epsilon(100) - 0.1).abs() < 1e-6);
        assert!((schedule.epsilon(10_000) - 0.1).abs() < 1e-6);
    }

    #[test]
    fn policy_id_rules() {
        assert!(PolicyId::parse("corridor-dqn").is_ok());
        assert!(PolicyId::parse("Corridor").is_err());
        assert!(PolicyId::parse("a--b").is_err());
        assert!(PolicyId::parse("").is_err());
    }
}
