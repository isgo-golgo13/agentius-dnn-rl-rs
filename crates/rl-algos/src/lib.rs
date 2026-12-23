//! Learning algorithms on Burn autodiff.
//!
//! [`Dqn`] is deep Q-learning with a replay buffer and a target network. It
//! implements `rl_core::Learner`, and hands back the trained network on a
//! plain (no-gradient) device, ready to be saved and frozen.

mod dqn;

pub use dqn::Dqn;
