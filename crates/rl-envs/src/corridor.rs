//! A one-dimensional corridor.

use rl_core::{EnvSpec, Environment, RlError, Rng, Step};

/// Reward for reaching the right end.
pub const GOAL_REWARD: f32 = 1.0;
/// Reward for falling off the left end.
pub const PIT_REWARD: f32 = -1.0;
/// Reward for every other step.
pub const STEP_REWARD: f32 = -0.01;

/// A corridor of `length` cells. The agent starts on a random interior cell.
/// Action 0 moves left, action 1 moves right. Reaching the right end ends
/// the episode with [`GOAL_REWARD`]; the left end ends it with
/// [`PIT_REWARD`]; every other step costs [`STEP_REWARD`].
///
/// The observation is a one-hot vector of the agent's cell, so the optimal
/// policy ("always move right") is easy to verify.
#[derive(Debug, Clone)]
pub struct Corridor {
    length: usize,
    max_steps: u32,
    position: usize,
    steps: u32,
    over: bool,
}

impl Corridor {
    /// A corridor of `length` cells (at least 3) cut off at `max_steps`.
    #[must_use]
    pub fn new(length: usize, max_steps: u32) -> Self {
        let length = length.max(3);
        Self {
            length,
            max_steps: max_steps.max(1),
            position: length / 2,
            steps: 0,
            over: true,
        }
    }

    fn observe(&self) -> Vec<f32> {
        let mut observation = vec![0.0; self.length];
        if let Some(cell) = observation.get_mut(self.position) {
            *cell = 1.0;
        }
        observation
    }
}

impl Environment for Corridor {
    fn spec(&self) -> EnvSpec {
        EnvSpec {
            observation_dim: self.length,
            action_count: 2,
            max_steps: self.max_steps,
        }
    }

    fn reset(&mut self, seed: u64) -> Vec<f32> {
        // Interior cells are 1..=length-2.
        let interior = self.length - 2;
        self.position = 1 + Rng::new(seed).below(interior);
        self.steps = 0;
        self.over = false;
        self.observe()
    }

    fn step(&mut self, action: usize) -> Result<Step, RlError> {
        if self.over {
            return Err(RlError::EpisodeOver);
        }
        match action {
            0 => self.position -= 1,
            1 => self.position += 1,
            other => {
                return Err(RlError::InvalidAction {
                    action: other,
                    count: 2,
                });
            }
        }
        self.steps += 1;

        let (reward, terminal) = if self.position == self.length - 1 {
            (GOAL_REWARD, true)
        } else if self.position == 0 {
            (PIT_REWARD, true)
        } else {
            (STEP_REWARD, false)
        };
        let truncated = !terminal && self.steps >= self.max_steps;
        self.over = terminal || truncated;

        Ok(Step {
            observation: self.observe(),
            reward,
            terminal,
            truncated,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walking_right_reaches_the_goal() -> Result<(), RlError> {
        let mut env = Corridor::new(9, 40);
        env.reset(3);
        let mut last = None;
        for _ in 0..9 {
            let step = env.step(1)?;
            let over = step.is_over();
            last = Some(step);
            if over {
                break;
            }
        }
        let last = last.ok_or(RlError::EpisodeOver)?;
        assert!(last.terminal);
        assert!((last.reward - GOAL_REWARD).abs() < f32::EPSILON);
        assert_eq!(env.step(1), Err(RlError::EpisodeOver));
        Ok(())
    }

    #[test]
    fn walking_left_falls_in_the_pit() -> Result<(), RlError> {
        let mut env = Corridor::new(9, 40);
        env.reset(3);
        loop {
            let step = env.step(0)?;
            if step.is_over() {
                assert!(step.terminal);
                assert!((step.reward - PIT_REWARD).abs() < f32::EPSILON);
                return Ok(());
            }
        }
    }

    #[test]
    fn reset_is_deterministic_and_one_hot() {
        let mut a = Corridor::new(9, 40);
        let mut b = Corridor::new(9, 40);
        let first = a.reset(11);
        assert_eq!(first, b.reset(11));
        assert_eq!(first.len(), 9);
        assert!((first.iter().sum::<f32>() - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn invalid_action_is_rejected() {
        let mut env = Corridor::new(9, 40);
        env.reset(1);
        assert!(matches!(
            env.step(2),
            Err(RlError::InvalidAction {
                action: 2,
                count: 2
            })
        ));
    }

    #[test]
    fn idling_is_truncated() -> Result<(), RlError> {
        let mut env = Corridor::new(9, 4);
        env.reset(0);
        // Alternate so the agent never reaches an end.
        let mut last = env.step(1)?;
        for index in 1..4 {
            last = env.step(index % 2)?;
        }
        assert!(last.truncated);
        assert!(!last.terminal);
        Ok(())
    }
}
