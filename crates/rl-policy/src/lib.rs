//! The frozen inference policy.
//!
//! [`FrozenPolicy`] is what runs on a hot path: weights loaded once, no
//! gradients, no learning, no randomness. The same observation always gives
//! the same action. It is the only thing a product needs to ship; training
//! code never has to be linked in.

use std::path::Path;

use burn::tensor::Device;
use rl_core::wire::PolicyManifest;
use rl_core::{EnvSpec, Policy, RlError};
use rl_nets::{Compute, QNetwork, argmax};
use rl_weights::WeightsError;

/// A policy with frozen weights.
pub struct FrozenPolicy {
    network: QNetwork,
    device: Device,
    manifest: PolicyManifest,
}

impl FrozenPolicy {
    /// Freeze `network` (already on a plain device) under `manifest`.
    #[must_use]
    pub fn new(network: QNetwork, device: Device, manifest: PolicyManifest) -> Self {
        Self {
            network,
            device,
            manifest,
        }
    }

    /// Load one version of a policy from `root`.
    pub fn load(root: &Path, id: &str, version: u32, compute: Compute) -> Result<Self, LoadError> {
        let device = compute.inference_device()?;
        let (network, manifest) = rl_weights::load(root, id, version, &device)?;
        Ok(Self::new(network, device, manifest))
    }

    /// Load the active version of a policy; `None` when none was promoted.
    pub fn load_active(root: &Path, id: &str, compute: Compute) -> Result<Option<Self>, LoadError> {
        match rl_weights::active(root, id)? {
            Some(version) => Self::load(root, id, version, compute).map(Some),
            None => Ok(None),
        }
    }

    /// The manifest the weights were saved with.
    #[must_use]
    pub fn manifest(&self) -> &PolicyManifest {
        &self.manifest
    }
}

impl Policy for FrozenPolicy {
    fn spec(&self) -> EnvSpec {
        self.manifest.spec
    }

    fn act(&self, observation: &[f32]) -> Result<usize, RlError> {
        let expected = self.manifest.spec.observation_dim;
        if observation.len() != expected {
            return Err(RlError::ObservationShape {
                expected,
                got: observation.len(),
            });
        }
        let values = self.network.values(observation, &self.device)?;
        argmax(&values).ok_or_else(|| RlError::Compute("the network has no outputs".to_owned()))
    }
}

/// Loading a frozen policy failed.
#[derive(Debug)]
pub enum LoadError {
    /// The weights could not be read.
    Weights(WeightsError),
    /// The device could not be created.
    Device(RlError),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Weights(error) => write!(f, "{error}"),
            Self::Device(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Weights(error) => Some(error),
            Self::Device(error) => Some(error),
        }
    }
}

impl From<WeightsError> for LoadError {
    fn from(error: WeightsError) -> Self {
        Self::Weights(error)
    }
}

impl From<RlError> for LoadError {
    fn from(error: RlError) -> Self {
        Self::Device(error)
    }
}

/// Run `episodes` greedy episodes of `policy` in `environment` and return
/// the mean undiscounted return. Episode `i` is seeded with `seed + i`, so
/// two policies scored with the same arguments face the same episodes.
pub fn evaluate(
    policy: &dyn Policy,
    environment: &mut dyn rl_core::Environment,
    episodes: u32,
    seed: u64,
) -> Result<f32, RlError> {
    if episodes == 0 {
        return Err(RlError::Compute(
            "evaluation needs at least 1 episode".to_owned(),
        ));
    }
    let mut total = 0.0_f32;
    for episode in 0..episodes {
        let mut observation = environment.reset(seed.wrapping_add(u64::from(episode)));
        loop {
            let step = environment.step(policy.act(&observation)?)?;
            total += step.reward;
            if step.is_over() {
                break;
            }
            observation = step.observation;
        }
    }
    Ok(total / episodes as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rl_core::Environment;
    use rl_envs::Corridor;
    use rl_nets::NetShape;

    fn manifest(spec: EnvSpec) -> PolicyManifest {
        PolicyManifest {
            id: "roundtrip".to_owned(),
            version: 0,
            environment: "corridor".to_owned(),
            algorithm: "dqn".to_owned(),
            spec,
            hidden: vec![8],
            seed: 1,
            eval_mean_return: 0.0,
            eval_episodes: 1,
            created_unix: 0,
        }
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        // Under the build directory, never the system temp directory.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/test-scratch")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn weights_round_trip_and_versions_never_overwrite() -> Result<(), Box<dyn std::error::Error>> {
        let root = scratch("weights-round-trip");
        let spec = Corridor::new(5, 10).spec();
        let device = Compute::Cpu.inference_device()?;
        let network = QNetwork::new(&NetShape::new(spec, &[8]), &device);
        let observation = [0.0, 0.0, 1.0, 0.0, 0.0];
        let before = network.values(&observation, &device)?;

        let first = rl_weights::save(&root, &network, manifest(spec))?;
        let second = rl_weights::save(&root, &network, manifest(spec))?;
        assert_eq!((first.version, second.version), (1, 2));
        assert_eq!(rl_weights::versions(&root, "roundtrip")?, vec![1, 2]);

        assert!(FrozenPolicy::load_active(&root, "roundtrip", Compute::Cpu)?.is_none());
        assert!(rl_weights::promote(&root, "roundtrip", 9).is_err());
        rl_weights::promote(&root, "roundtrip", 2)?;

        let policy = FrozenPolicy::load_active(&root, "roundtrip", Compute::Cpu)?
            .ok_or("no active policy")?;
        assert_eq!(policy.manifest().version, 2);
        let after = policy.network.values(&observation, &policy.device)?;
        assert_eq!(before, after);
        assert_eq!(
            policy.act(&observation)?,
            argmax(&before).ok_or("no values")?
        );
        assert!(matches!(
            policy.act(&[0.0; 3]),
            Err(RlError::ObservationShape {
                expected: 5,
                got: 3
            })
        ));
        Ok(())
    }
}
