//! The Q-network: a small multilayer perceptron.

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::relu;
use burn::tensor::{Device, Tensor, TensorData};
use rl_core::{EnvSpec, RlError};

/// The layer sizes of a [`QNetwork`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetShape {
    /// Length of the observation vector.
    pub observation_dim: usize,
    /// Width of each hidden layer.
    pub hidden: Vec<usize>,
    /// Number of actions; one output per action.
    pub action_count: usize,
}

impl NetShape {
    /// The shape for an environment and a list of hidden widths.
    #[must_use]
    pub fn new(spec: EnvSpec, hidden: &[usize]) -> Self {
        Self {
            observation_dim: spec.observation_dim,
            hidden: hidden.to_vec(),
            action_count: spec.action_count,
        }
    }
}

/// Maps an observation to one value per action. ReLU between layers, no
/// activation on the output.
#[derive(Module, Debug)]
pub struct QNetwork {
    hidden: Vec<Linear>,
    output: Linear,
}

impl QNetwork {
    /// A freshly initialised network on `device`.
    #[must_use]
    pub fn new(shape: &NetShape, device: &Device) -> Self {
        let mut hidden = Vec::with_capacity(shape.hidden.len());
        let mut width = shape.observation_dim;
        for next in &shape.hidden {
            hidden.push(LinearConfig::new(width, *next).init(device));
            width = *next;
        }
        Self {
            hidden,
            output: LinearConfig::new(width, shape.action_count).init(device),
        }
    }

    /// `[batch, observation_dim]` in, `[batch, action_count]` out.
    pub fn forward(&self, observations: Tensor<2>) -> Tensor<2> {
        let mut x = observations;
        for layer in &self.hidden {
            x = relu(layer.forward(x));
        }
        self.output.forward(x)
    }

    /// The action values of one observation, as plain numbers.
    pub fn values(&self, observation: &[f32], device: &Device) -> Result<Vec<f32>, RlError> {
        let input = observations_tensor(&[observation], observation.len(), device)?;
        self.forward(input)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|error| RlError::Compute(format!("{error:?}")))
    }
}

/// Stack observations into a `[rows, dim]` tensor on `device`.
pub fn observations_tensor(
    rows: &[&[f32]],
    dim: usize,
    device: &Device,
) -> Result<Tensor<2>, RlError> {
    let mut flat = Vec::with_capacity(rows.len() * dim);
    for row in rows {
        if row.len() != dim {
            return Err(RlError::ObservationShape {
                expected: dim,
                got: row.len(),
            });
        }
        flat.extend_from_slice(row);
    }
    Ok(Tensor::from_data(
        TensorData::new(flat, [rows.len(), dim]),
        device,
    ))
}

/// The index of the largest value; the lowest index wins a tie, so the
/// choice is deterministic. `None` for an empty slice.
#[must_use]
pub fn argmax(values: &[f32]) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (index, value) in values.iter().enumerate() {
        match best {
            Some((_, top)) if *value <= top => {}
            _ => best = Some((index, *value)),
        }
    }
    best.map(|(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Compute;

    #[test]
    fn argmax_breaks_ties_low() {
        assert_eq!(argmax(&[0.1, 0.9, 0.9]), Some(1));
        assert_eq!(argmax(&[]), None);
        assert_eq!(argmax(&[-2.0, -1.0]), Some(1));
    }

    #[test]
    fn forward_has_one_value_per_action() -> Result<(), RlError> {
        let device = Compute::Cpu.inference_device()?;
        let shape = NetShape {
            observation_dim: 4,
            hidden: vec![8, 8],
            action_count: 3,
        };
        let net = QNetwork::new(&shape, &device);
        assert_eq!(net.values(&[0.0, 1.0, 0.0, 0.0], &device)?.len(), 3);
        assert!(matches!(
            net.values(&[0.0; 4], &device),
            Ok(values) if values.len() == 3
        ));
        Ok(())
    }

    #[test]
    fn wrong_observation_length_is_rejected() -> Result<(), RlError> {
        let device = Compute::Cpu.inference_device()?;
        let rows: [&[f32]; 1] = [&[1.0, 2.0]];
        assert!(matches!(
            observations_tensor(&rows, 3, &device),
            Err(RlError::ObservationShape {
                expected: 3,
                got: 2
            })
        ));
        Ok(())
    }
}
