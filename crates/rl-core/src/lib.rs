//! The contracts of the reinforcement-learning stack.
//!
//! This crate has no tensors, no I/O and no async runtime, so it builds for
//! `wasm32-unknown-unknown` and is the only workspace crate the frontend
//! depends on.
//!
//! - [`Environment`]: something an agent acts in.
//! - [`Policy`]: observation in, action out. Inference only; the hot path.
//! - [`Learner`]: turns interaction with an environment into a trained policy.
//! - [`TrainPlan`]: every hyperparameter of one training run, validated.

pub mod env;
pub mod error;
pub mod learner;
pub mod plan;
pub mod policy;
pub mod rng;
pub mod wire;

pub use env::{EnvSpec, Environment, Step};
pub use error::RlError;
pub use learner::{EpisodeRecord, Learner, MetricsSink, TrainReport, Transition};
pub use plan::{Exploration, PlanParts, PolicyId, Promotion, TrainPlan, Training};
pub use policy::Policy;
pub use rng::Rng;
