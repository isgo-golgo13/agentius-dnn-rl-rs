//! Shared server state, built once at boot.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::Context;
use rl_core::wire::{KnobsView, PolicyStatus, ServerStatus};
use rl_nets::Compute;
use rl_policy::FrozenPolicy;
use rl_telemetry::{KnobChange, KnobError, Knobs};

use crate::settings::Settings;

/// Everything a request handler needs.
pub struct Inner {
    /// Frozen policies, one per policy id with an active version.
    pub policies: BTreeMap<String, FrozenPolicy>,
    /// Every version on disk per policy id, as found at boot.
    pub versions: BTreeMap<String, Vec<u32>>,
    /// The knobs. A plain mutex: the lock is held for a few instructions
    /// and never across an await.
    knobs: Mutex<Knobs>,
    /// The deployment's environment label.
    pub environment: String,
    /// Tensor device.
    pub compute: Compute,
    /// Root of the training run records.
    pub runs: PathBuf,
}

/// Cheaply cloneable handle to [`Inner`].
#[derive(Clone)]
pub struct AppState(Arc<Inner>);

impl std::ops::Deref for AppState {
    type Target = Inner;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AppState {
    /// Load the active version of every policy under the weights root.
    /// Weights are read once, here; requests never touch the disk for them.
    pub fn boot(settings: &Settings) -> anyhow::Result<Self> {
        let mut policies = BTreeMap::new();
        let mut versions = BTreeMap::new();
        for id in rl_weights::policies(&settings.weights)? {
            versions.insert(id.clone(), rl_weights::versions(&settings.weights, &id)?);
            match FrozenPolicy::load_active(&settings.weights, &id, settings.compute)
                .with_context(|| format!("loading policy `{id}`"))?
            {
                Some(policy) => {
                    tracing::info!(policy = %id, version = policy.manifest().version, "policy loaded");
                    policies.insert(id, policy);
                }
                None => tracing::warn!(policy = %id, "no active version; not loaded"),
            }
        }
        if policies.is_empty() {
            tracing::warn!(
                weights = %settings.weights.display(),
                "no active policy found; train one with `make train`"
            );
        }

        Ok(Self(Arc::new(Inner {
            policies,
            versions,
            knobs: Mutex::new(Knobs::new()?),
            environment: settings.environment.clone(),
            compute: settings.compute,
            runs: settings.runs.clone(),
        })))
    }

    /// The current knob values.
    pub fn knobs(&self) -> KnobsView {
        let knobs = self.knobs.lock().unwrap_or_else(PoisonError::into_inner);
        KnobsView {
            exploration_floor: knobs.exploration_floor(),
            rate_cap: knobs.rate_cap(),
        }
    }

    /// Apply one knob change, or refuse it.
    pub fn turn(&self, change: KnobChange) -> Result<KnobsView, KnobError> {
        let mut knobs = self.knobs.lock().unwrap_or_else(PoisonError::into_inner);
        knobs.apply(change)?;
        Ok(KnobsView {
            exploration_floor: knobs.exploration_floor(),
            rate_cap: knobs.rate_cap(),
        })
    }

    /// The status page's data.
    pub fn status(&self) -> ServerStatus {
        ServerStatus {
            environment: self.environment.clone(),
            device: self.compute.as_str().to_owned(),
            policies: self
                .policies
                .iter()
                .map(|(id, policy)| PolicyStatus {
                    manifest: policy.manifest().clone(),
                    versions: self.versions.get(id).cloned().unwrap_or_default(),
                })
                .collect(),
            knobs: self.knobs(),
        }
    }
}
