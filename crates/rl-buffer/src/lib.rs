//! The replay buffer.
//!
//! A fixed-capacity ring: once full, the newest transition overwrites the
//! oldest. Sampling is uniform and driven by the caller's [`Rng`], so a run
//! is reproducible from its seed.

use rl_core::{Rng, Transition};

/// A ring buffer of transitions.
#[derive(Debug, Clone)]
pub struct ReplayBuffer {
    capacity: usize,
    items: Vec<Transition>,
    next: usize,
}

impl ReplayBuffer {
    /// A buffer that holds up to `capacity` transitions (at least 1).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            items: Vec::with_capacity(capacity.min(1 << 16)),
            next: 0,
        }
    }

    /// Add a transition, overwriting the oldest when full.
    pub fn push(&mut self, transition: Transition) {
        match self.items.get_mut(self.next) {
            Some(slot) => *slot = transition,
            None => self.items.push(transition),
        }
        self.next = (self.next + 1) % self.capacity;
    }

    /// Transitions held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// True when nothing is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// `count` transitions drawn uniformly, with replacement. Empty when the
    /// buffer is empty.
    pub fn sample(&self, count: usize, rng: &mut Rng) -> Vec<&Transition> {
        if self.items.is_empty() {
            return Vec::new();
        }
        (0..count)
            .filter_map(|_| self.items.get(rng.below(self.items.len())))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transition(action: usize) -> Transition {
        Transition {
            observation: vec![0.0],
            action,
            reward: 0.0,
            next_observation: vec![0.0],
            terminal: false,
        }
    }

    #[test]
    fn oldest_is_overwritten_when_full() {
        let mut buffer = ReplayBuffer::new(3);
        for action in 0..5 {
            buffer.push(transition(action));
        }
        assert_eq!(buffer.len(), 3);
        let mut held: Vec<usize> = buffer.items.iter().map(|item| item.action).collect();
        held.sort_unstable();
        assert_eq!(held, vec![2, 3, 4]);
    }

    #[test]
    fn sampling_is_reproducible() {
        let mut buffer = ReplayBuffer::new(8);
        for action in 0..8 {
            buffer.push(transition(action));
        }
        let draw = |seed| -> Vec<usize> {
            buffer
                .sample(16, &mut Rng::new(seed))
                .iter()
                .map(|item| item.action)
                .collect()
        };
        assert_eq!(draw(5), draw(5));
        assert_eq!(draw(5).len(), 16);
        assert!(ReplayBuffer::new(4).sample(3, &mut Rng::new(1)).is_empty());
    }
}
