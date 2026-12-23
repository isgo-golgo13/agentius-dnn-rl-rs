//! Versioned policy weights.
//!
//! ```text
//! weights/
//! └── <policy-id>/
//!     ├── ACTIVE                 # the promoted version number
//!     ├── v0001/
//!     │   ├── policy.safetensors
//!     │   └── manifest.toml
//!     └── v0002/ ...
//! ```
//!
//! Versions are never overwritten. Promotion is a one-line change to
//! `ACTIVE`, so a rollback is the same operation with an older number.

use std::fs;
use std::path::{Path, PathBuf};

use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::Device;
use rl_core::wire::PolicyManifest;
use rl_nets::{NetShape, QNetwork};
use thiserror::Error;

const WEIGHTS_FILE: &str = "policy.safetensors";
const MANIFEST_FILE: &str = "manifest.toml";
const ACTIVE_FILE: &str = "ACTIVE";

/// Reading or writing weights failed.
#[derive(Debug, Error)]
pub enum WeightsError {
    /// A file or directory operation failed.
    #[error("{action} `{path}`: {source}")]
    Io {
        /// What was being done.
        action: &'static str,
        /// The path.
        path: PathBuf,
        /// The I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A manifest or the `ACTIVE` file is malformed.
    #[error("`{path}` is malformed: {reason}")]
    Malformed {
        /// The path.
        path: PathBuf,
        /// What is wrong.
        reason: String,
    },
    /// The safetensors file could not be written or read.
    #[error("weights `{path}`: {reason}")]
    Store {
        /// The path.
        path: PathBuf,
        /// What went wrong.
        reason: String,
    },
    /// The file's tensors do not match the network the manifest describes.
    #[error("weights `{path}` do not match their manifest: {reason}")]
    Mismatch {
        /// The path.
        path: PathBuf,
        /// What does not match.
        reason: String,
    },
    /// The policy has no such version.
    #[error("policy `{id}` has no version {version}")]
    NoSuchVersion {
        /// Policy identifier.
        id: String,
        /// The missing version.
        version: u32,
    },
}

fn io(action: &'static str, path: &Path) -> impl FnOnce(std::io::Error) -> WeightsError {
    let path = path.to_path_buf();
    move |source| WeightsError::Io {
        action,
        path,
        source,
    }
}

fn version_dir(root: &Path, id: &str, version: u32) -> PathBuf {
    root.join(id).join(format!("v{version:04}"))
}

/// Every version of policy `id` on disk, ascending. Empty when the policy
/// has never been saved.
pub fn versions(root: &Path, id: &str) -> Result<Vec<u32>, WeightsError> {
    let dir = root.join(id);
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut found = Vec::new();
    for entry in fs::read_dir(&dir).map_err(io("listing", &dir))? {
        let name = entry.map_err(io("listing", &dir))?.file_name();
        if let Some(version) = name
            .to_str()
            .and_then(|name| name.strip_prefix('v'))
            .and_then(|digits| digits.parse::<u32>().ok())
        {
            found.push(version);
        }
    }
    found.sort_unstable();
    Ok(found)
}

/// Every policy under `root`, in name order.
pub fn policies(root: &Path) -> Result<Vec<String>, WeightsError> {
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    let mut found = Vec::new();
    for entry in fs::read_dir(root).map_err(io("listing", root))? {
        let entry = entry.map_err(io("listing", root))?;
        if entry.path().is_dir()
            && let Some(name) = entry.file_name().to_str()
        {
            found.push(name.to_owned());
        }
    }
    found.sort();
    Ok(found)
}

/// The promoted version of policy `id`, when one was promoted.
pub fn active(root: &Path, id: &str) -> Result<Option<u32>, WeightsError> {
    let path = root.join(id).join(ACTIVE_FILE);
    if !path.is_file() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path).map_err(io("reading", &path))?;
    text.trim()
        .parse::<u32>()
        .map(Some)
        .map_err(|_| WeightsError::Malformed {
            path,
            reason: "expected a version number".to_owned(),
        })
}

/// Make `version` the active version of policy `id`.
pub fn promote(root: &Path, id: &str, version: u32) -> Result<(), WeightsError> {
    if !version_dir(root, id, version).join(MANIFEST_FILE).is_file() {
        return Err(WeightsError::NoSuchVersion {
            id: id.to_owned(),
            version,
        });
    }
    let path = root.join(id).join(ACTIVE_FILE);
    fs::write(&path, format!("{version}\n")).map_err(io("writing", &path))
}

/// The manifest of one version.
pub fn manifest(root: &Path, id: &str, version: u32) -> Result<PolicyManifest, WeightsError> {
    let path = version_dir(root, id, version).join(MANIFEST_FILE);
    if !path.is_file() {
        return Err(WeightsError::NoSuchVersion {
            id: id.to_owned(),
            version,
        });
    }
    let text = fs::read_to_string(&path).map_err(io("reading", &path))?;
    toml::from_str(&text).map_err(|error| WeightsError::Malformed {
        path,
        reason: error.to_string(),
    })
}

/// Write `network` as the next version of its policy and return the
/// manifest with that version filled in. `draft.version` is ignored.
pub fn save(
    root: &Path,
    network: &QNetwork,
    draft: PolicyManifest,
) -> Result<PolicyManifest, WeightsError> {
    let version = versions(root, &draft.id)?.last().copied().unwrap_or(0) + 1;
    let dir = version_dir(root, &draft.id, version);
    fs::create_dir_all(&dir).map_err(io("creating", &dir))?;

    let weights_path = dir.join(WEIGHTS_FILE);
    let mut store = SafetensorsStore::from_file(weights_path.clone());
    network
        .save_into(&mut store)
        .map_err(|error| WeightsError::Store {
            path: weights_path,
            reason: error.to_string(),
        })?;

    let manifest = PolicyManifest { version, ..draft };
    let manifest_path = dir.join(MANIFEST_FILE);
    let text = toml::to_string_pretty(&manifest).map_err(|error| WeightsError::Malformed {
        path: manifest_path.clone(),
        reason: error.to_string(),
    })?;
    fs::write(&manifest_path, text).map_err(io("writing", &manifest_path))?;
    Ok(manifest)
}

/// Rebuild the network of one version on `device`. Every tensor the
/// network needs must be present in the file with the right shape.
pub fn load(
    root: &Path,
    id: &str,
    version: u32,
    device: &Device,
) -> Result<(QNetwork, PolicyManifest), WeightsError> {
    let manifest = manifest(root, id, version)?;
    let shape = NetShape::new(manifest.spec, &manifest.hidden);
    let mut network = QNetwork::new(&shape, device);

    let path = version_dir(root, id, version).join(WEIGHTS_FILE);
    let mut store = SafetensorsStore::from_file(path.clone());
    let result = network
        .load_from(&mut store)
        .map_err(|error| WeightsError::Store {
            path: path.clone(),
            reason: error.to_string(),
        })?;
    if !result.is_success() || !result.missing.is_empty() {
        return Err(WeightsError::Mismatch {
            path,
            reason: format!(
                "{} tensors missing, {} errors",
                result.missing.len(),
                result.errors.len()
            ),
        });
    }
    Ok((network, manifest))
}
