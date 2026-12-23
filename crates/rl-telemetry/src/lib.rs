//! The two channels between a policy on the hot path and whatever watches
//! it from the cold path (an operator, or a language-model observer).
//!
//! - **Up**: [`Decision`] records, one per action the policy took.
//! - **Down**: [`Knobs`], a small set of numeric settings, each with hard
//!   bounds. A change outside its bounds is rejected by code. An observer can
//!   therefore suggest a bad value, but it cannot push the policy outside
//!   the range a human approved.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// One action a policy took.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    /// The policy that decided.
    pub policy: String,
    /// The weights version that decided.
    pub version: u32,
    /// Monotonic step counter of the caller.
    pub step: u64,
    /// The chosen action.
    pub action: usize,
    /// The reward that followed, when the caller knows it.
    pub reward: Option<f32>,
}

/// A knob change was refused.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum KnobError {
    /// The value is outside the knob's bounds, or is not a number.
    #[error("`{knob}` = {value} is outside its bounds [{min}, {max}]")]
    OutOfBounds {
        /// The knob.
        knob: &'static str,
        /// The rejected value.
        value: f32,
        /// Lowest allowed value.
        min: f32,
        /// Highest allowed value.
        max: f32,
    },
}

/// A number that can only hold values inside `[min, max]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Bounded {
    name: &'static str,
    min: f32,
    max: f32,
    value: f32,
}

impl Bounded {
    /// A knob named `name`, starting at `value`.
    pub fn new(name: &'static str, min: f32, max: f32, value: f32) -> Result<Self, KnobError> {
        let mut knob = Self {
            name,
            min,
            max,
            value: min,
        };
        knob.set(value)?;
        Ok(knob)
    }

    /// The current value.
    #[must_use]
    pub fn get(&self) -> f32 {
        self.value
    }

    /// Change the value; refused when it is outside the bounds.
    pub fn set(&mut self, value: f32) -> Result<(), KnobError> {
        if value.is_finite() && value >= self.min && value <= self.max {
            self.value = value;
            Ok(())
        } else {
            Err(KnobError::OutOfBounds {
                knob: self.name,
                value,
                min: self.min,
                max: self.max,
            })
        }
    }
}

/// A requested change to one knob.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "knob", content = "value", rename_all = "snake_case")]
pub enum KnobChange {
    /// Lowest exploration rate the policy may run at.
    ExplorationFloor(f32),
    /// Most decisions per second the caller should ask for.
    RateCap(f32),
}

/// Every knob an observer may turn.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Knobs {
    exploration_floor: Bounded,
    rate_cap: Bounded,
}

impl Knobs {
    /// The default knobs: no exploration, 1000 decisions per second.
    pub fn new() -> Result<Self, KnobError> {
        Ok(Self {
            exploration_floor: Bounded::new("exploration_floor", 0.0, 0.2, 0.0)?,
            rate_cap: Bounded::new("rate_cap", 1.0, 100_000.0, 1_000.0)?,
        })
    }

    /// Lowest exploration rate the policy may run at.
    #[must_use]
    pub fn exploration_floor(&self) -> f32 {
        self.exploration_floor.get()
    }

    /// Most decisions per second.
    #[must_use]
    pub fn rate_cap(&self) -> f32 {
        self.rate_cap.get()
    }

    /// Apply one change, or refuse it and leave every knob as it was.
    pub fn apply(&mut self, change: KnobChange) -> Result<(), KnobError> {
        match change {
            KnobChange::ExplorationFloor(value) => self.exploration_floor.set(value),
            KnobChange::RateCap(value) => self.rate_cap.set(value),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_bounds_change_is_applied() -> Result<(), KnobError> {
        let mut knobs = Knobs::new()?;
        knobs.apply(KnobChange::ExplorationFloor(0.05))?;
        assert!((knobs.exploration_floor() - 0.05).abs() < f32::EPSILON);
        Ok(())
    }

    #[test]
    fn out_of_bounds_change_is_refused_and_nothing_moves() -> Result<(), KnobError> {
        let mut knobs = Knobs::new()?;
        let before = knobs;
        assert!(knobs.apply(KnobChange::ExplorationFloor(0.9)).is_err());
        assert!(knobs.apply(KnobChange::RateCap(f32::NAN)).is_err());
        assert!(knobs.apply(KnobChange::RateCap(0.0)).is_err());
        assert_eq!(knobs, before);
        Ok(())
    }
}
