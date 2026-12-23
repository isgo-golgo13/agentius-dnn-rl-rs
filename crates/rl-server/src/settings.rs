//! Server settings, read from the environment.

use std::env;
use std::path::PathBuf;

use anyhow::bail;
use rl_nets::Compute;

/// Everything the server reads at boot.
#[derive(Debug, Clone)]
pub struct Settings {
    /// `BIND`: listen address. Default `0.0.0.0:8080`.
    pub bind: String,
    /// `AGENT_ENV`: the deployment's environment label (`non-prod`,
    /// `pre-prod`, `uat`, `prod`). Default `non-prod`.
    pub environment: String,
    /// `RL_DEVICE`: `cpu` or `gpu`. Default `cpu`.
    pub compute: Compute,
    /// `WEIGHTS_DIR`: root of the versioned weights. Default `weights`.
    pub weights: PathBuf,
    /// `RUNS_DIR`: root of the training run records. Default `runs`.
    pub runs: PathBuf,
    /// `FRONTEND_DIST`: the trunk output directory.
    pub frontend_dist: PathBuf,
}

fn var(name: &str) -> Option<String> {
    env::var(name).ok().filter(|value| !value.trim().is_empty())
}

impl Settings {
    /// Read every setting, failing on the first malformed one.
    pub fn from_env() -> anyhow::Result<Self> {
        let environment = var("AGENT_ENV").unwrap_or_else(|| "non-prod".to_owned());
        if !matches!(
            environment.as_str(),
            "non-prod" | "pre-prod" | "uat" | "prod"
        ) {
            bail!("AGENT_ENV is `{environment}`; use non-prod, pre-prod, uat or prod");
        }
        let compute = match var("RL_DEVICE") {
            Some(value) => Compute::parse(&value)?,
            None => Compute::Cpu,
        };
        Ok(Self {
            bind: var("BIND").unwrap_or_else(|| "0.0.0.0:8080".to_owned()),
            environment,
            compute,
            weights: var("WEIGHTS_DIR").map_or_else(|| PathBuf::from("weights"), PathBuf::from),
            runs: var("RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from),
            frontend_dist: var("FRONTEND_DIST")
                .map_or_else(|| PathBuf::from("crates/rl-frontend/dist"), PathBuf::from),
        })
    }
}
