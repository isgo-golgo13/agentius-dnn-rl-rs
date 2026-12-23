//! Deep Q-learning.
//!
//! Three pieces keep it stable:
//!
//! - a **replay buffer**, so each update learns from a random mix of past
//!   steps instead of the last few, which are strongly correlated;
//! - a **target network**, a periodic frozen copy of the network being
//!   trained, so the value being chased does not move on every update;
//! - the **Huber loss**, which is quadratic for small errors and linear for
//!   large ones, so one surprising reward cannot blow up the gradients.

use burn::module::Module;
use burn::nn::loss::{HuberLossConfig, Reduction};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Device, Int, Tensor, TensorData};
use rl_buffer::ReplayBuffer;
use rl_core::{
    EnvSpec, Environment, EpisodeRecord, Learner, MetricsSink, RlError, Rng, TrainPlan,
    TrainReport, Transition,
};
use rl_nets::{Compute, NetShape, QNetwork, argmax, observations_tensor};

fn compute_error(error: impl std::fmt::Debug) -> RlError {
    RlError::Compute(format!("{error:?}"))
}

/// A DQN learner for one [`TrainPlan`].
pub struct Dqn {
    plan: TrainPlan,
    compute: Compute,
    trained: Option<QNetwork>,
}

impl Dqn {
    /// A learner that will run `plan` on `compute`.
    #[must_use]
    pub fn new(plan: TrainPlan, compute: Compute) -> Self {
        Self {
            plan,
            compute,
            trained: None,
        }
    }

    /// The plan this learner runs.
    #[must_use]
    pub fn plan(&self) -> &TrainPlan {
        &self.plan
    }

    /// The trained network, on a plain device, once [`Learner::train`] has
    /// succeeded.
    #[must_use]
    pub fn trained(&self) -> Option<&QNetwork> {
        self.trained.as_ref()
    }
}

/// One gradient step on a sampled batch. Returns the updated network and
/// the batch loss.
#[allow(clippy::too_many_arguments)]
fn update(
    online: QNetwork,
    target: &QNetwork,
    batch: &[&Transition],
    spec: EnvSpec,
    gamma: f32,
    learning_rate: f64,
    optimizer: &mut burn::optim::ModuleOptimizer,
    train_device: &Device,
    plain_device: &Device,
) -> Result<(QNetwork, f32), RlError> {
    let rows = batch.len();
    let dim = spec.observation_dim;

    let observations: Vec<&[f32]> = batch.iter().map(|t| t.observation.as_slice()).collect();
    let next: Vec<&[f32]> = batch
        .iter()
        .map(|t| t.next_observation.as_slice())
        .collect();

    // The value being chased: r + gamma * max_a Q_target(s', a), with no
    // bootstrap from a terminal state. Computed on the plain device, so no
    // gradient flows into the target network.
    let next_values = target
        .forward(observations_tensor(&next, dim, plain_device)?)
        .max_dim(1)
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(compute_error)?;
    let targets: Vec<f32> = batch
        .iter()
        .zip(&next_values)
        .map(|(transition, next_value)| {
            if transition.terminal {
                transition.reward
            } else {
                transition.reward + gamma * next_value
            }
        })
        .collect();

    let actions: Vec<i64> = batch
        .iter()
        .map(|t| i64::try_from(t.action).unwrap_or(0))
        .collect();
    let actions: Tensor<2, Int> =
        Tensor::from_data(TensorData::new(actions, [rows, 1]), train_device);
    let targets: Tensor<2> = Tensor::from_data(TensorData::new(targets, [rows, 1]), train_device);

    // Q(s, a) for the action that was actually taken.
    let predicted = online
        .forward(observations_tensor(&observations, dim, train_device)?)
        .gather(1, actions);

    let loss = HuberLossConfig::new(1.0)
        .init()
        .forward(predicted, targets, Reduction::Mean);
    let loss_value = loss
        .clone()
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(compute_error)?
        .first()
        .copied()
        .unwrap_or(0.0);

    let gradients = GradientsParams::from_grads(loss.backward(), &online);
    let online = optimizer.step(learning_rate, online, gradients);
    Ok((online, loss_value))
}

impl Learner for Dqn {
    fn train(
        &mut self,
        environment: &mut dyn Environment,
        sink: &mut dyn MetricsSink,
    ) -> Result<TrainReport, RlError> {
        let spec = environment.spec();
        if spec.observation_dim == 0 || spec.action_count == 0 {
            return Err(RlError::Compute(
                "the environment has no observations or no actions".to_owned(),
            ));
        }
        let training = self.plan.training();
        let exploration = self.plan.exploration();
        let seed = self.plan.seed();

        let plain_device = self.compute.inference_device()?;
        let train_device = self.compute.training_device()?;
        plain_device.seed(seed);

        let shape = NetShape::new(spec, self.plan.hidden());
        let mut online = QNetwork::new(&shape, &train_device);
        let mut target = online.valid();
        let mut optimizer = AdamConfig::new().init();
        let mut buffer = ReplayBuffer::new(training.buffer_capacity);
        let mut rng = Rng::new(seed);

        let mut total_steps: u64 = 0;
        let mut updates: u64 = 0;
        let mut returns: Vec<f32> = Vec::new();

        for episode in 0..training.episodes {
            let mut observation = environment.reset(seed.wrapping_add(u64::from(episode)));
            let mut episode_return = 0.0_f32;
            let mut steps: u32 = 0;
            let mut loss_sum = 0.0_f32;
            let mut loss_count: u32 = 0;
            let mut epsilon;

            loop {
                epsilon = exploration.epsilon(total_steps);
                let action = if rng.next_f32() < epsilon {
                    rng.below(spec.action_count)
                } else {
                    let values = online.values(&observation, &train_device)?;
                    argmax(&values).unwrap_or(0)
                };

                let step = environment.step(action)?;
                episode_return += step.reward;
                steps += 1;
                total_steps += 1;

                let over = step.is_over();
                buffer.push(Transition {
                    observation,
                    action,
                    reward: step.reward,
                    next_observation: step.observation.clone(),
                    terminal: step.terminal,
                });
                observation = step.observation;

                let warmed_up =
                    total_steps >= training.warmup_steps && buffer.len() >= training.batch_size;
                if warmed_up && total_steps.is_multiple_of(training.train_every) {
                    let batch = buffer.sample(training.batch_size, &mut rng);
                    let (next_online, loss) = update(
                        online,
                        &target,
                        &batch,
                        spec,
                        training.gamma,
                        training.learning_rate,
                        &mut optimizer,
                        &train_device,
                        &plain_device,
                    )?;
                    online = next_online;
                    updates += 1;
                    loss_sum += loss;
                    loss_count += 1;
                }
                if total_steps.is_multiple_of(training.target_sync_steps) {
                    target = online.valid();
                }
                if over {
                    break;
                }
            }

            returns.push(episode_return);
            sink.episode(&EpisodeRecord {
                episode,
                steps,
                episode_return,
                epsilon,
                mean_loss: (loss_count > 0).then(|| loss_sum / loss_count as f32),
            });
        }

        let tail = (returns.len() / 10).max(1);
        let final_mean_return = returns.iter().rev().take(tail).sum::<f32>() / tail as f32;

        self.trained = Some(online.valid());
        Ok(TrainReport {
            episodes: training.episodes,
            total_steps,
            updates,
            final_mean_return,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_core::learner::NoMetrics;
    use rl_core::{Exploration, PlanParts, PolicyId, Promotion, Training};
    use rl_envs::Corridor;

    fn plan() -> Result<TrainPlan, RlError> {
        TrainPlan::try_new(PlanParts {
            id: PolicyId::parse("corridor-test")?,
            environment: "corridor".to_owned(),
            seed: 7,
            hidden: vec![24],
            training: Training {
                episodes: 120,
                gamma: 0.95,
                learning_rate: 0.005,
                batch_size: 32,
                buffer_capacity: 2000,
                warmup_steps: 100,
                train_every: 1,
                target_sync_steps: 50,
            },
            exploration: Exploration {
                start: 1.0,
                end: 0.05,
                decay_steps: 600,
            },
            promotion: Promotion {
                eval_episodes: 10,
                min_mean_return: 0.9,
            },
        })
    }

    #[test]
    fn dqn_learns_to_walk_right() -> Result<(), RlError> {
        let mut environment = Corridor::new(7, 30);
        let mut learner = Dqn::new(plan()?, Compute::Cpu);
        let report = learner.train(&mut environment, &mut NoMetrics)?;
        assert!(report.updates > 0);

        let device = Compute::Cpu.inference_device()?;
        let network = learner
            .trained()
            .ok_or_else(|| RlError::Compute("no trained network".to_owned()))?;
        // From every interior cell the greedy action must be "right" (1).
        for cell in 1..6 {
            let mut observation = vec![0.0; 7];
            if let Some(slot) = observation.get_mut(cell) {
                *slot = 1.0;
            }
            let values = network.values(&observation, &device)?;
            assert_eq!(argmax(&values), Some(1), "cell {cell}: {values:?}");
        }
        Ok(())
    }
}
