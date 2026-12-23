//! `agentius-rl`: train, evaluate and promote a policy.
//!
//! ```text
//! agentius-rl train <policy.toml>
//! agentius-rl eval <policy-id> [version]
//! agentius-rl promote <policy-id> <version>
//! agentius-rl list
//! ```
//!
//! Settings come from the environment: `RL_DEVICE` (`cpu` or `gpu`, default
//! `cpu`), `WEIGHTS_DIR` (default `weights`), `RUNS_DIR` (default `runs`).

mod run;
mod sink;

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, bail};
use rl_nets::Compute;
use rl_policy::{FrozenPolicy, evaluate};

const USAGE: &str = "usage:
  agentius-rl train <policy.toml>
  agentius-rl eval <policy-id> [version]
  agentius-rl promote <policy-id> <version>
  agentius-rl list";

/// Where things live and what computes.
pub struct Settings {
    /// Tensor device.
    pub compute: Compute,
    /// Root of the versioned weights.
    pub weights: PathBuf,
    /// Root of the training run records.
    pub runs: PathBuf,
}

fn var(name: &str) -> Option<String> {
    env::var(name).ok().filter(|value| !value.trim().is_empty())
}

impl Settings {
    fn from_env() -> anyhow::Result<Self> {
        let compute = match var("RL_DEVICE") {
            Some(value) => Compute::parse(&value)?,
            None => Compute::Cpu,
        };
        Ok(Self {
            compute,
            weights: var("WEIGHTS_DIR").map_or_else(|| PathBuf::from("weights"), PathBuf::from),
            runs: var("RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from),
        })
    }
}

fn parse_version(text: &str) -> anyhow::Result<u32> {
    text.parse()
        .with_context(|| format!("`{text}` is not a version number"))
}

fn eval(settings: &Settings, id: &str, version: Option<u32>) -> anyhow::Result<()> {
    let version = match version {
        Some(version) => version,
        None => rl_weights::active(&settings.weights, id)?
            .with_context(|| format!("policy `{id}` has no active version; name one"))?,
    };
    let policy = FrozenPolicy::load(&settings.weights, id, version, settings.compute)?;
    let manifest = policy.manifest().clone();
    let mut environment = rl_envs::make(&manifest.environment)?;
    let mean = evaluate(
        &policy,
        environment.as_mut(),
        manifest.eval_episodes,
        run::EVAL_SEED,
    )?;
    println!(
        "{id} v{version}: mean greedy return {mean:.3} over {} episodes (recorded {:.3})",
        manifest.eval_episodes, manifest.eval_mean_return
    );
    Ok(())
}

fn list(settings: &Settings) -> anyhow::Result<()> {
    let policies = rl_weights::policies(&settings.weights)?;
    if policies.is_empty() {
        println!("no policies under `{}`", settings.weights.display());
    }
    for id in policies {
        let versions = rl_weights::versions(&settings.weights, &id)?;
        let active = rl_weights::active(&settings.weights, &id)?;
        println!("{id}: versions {versions:?}, active {active:?}");
    }
    Ok(())
}

fn dispatch(args: &[String]) -> anyhow::Result<()> {
    let settings = Settings::from_env()?;
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["train", path] => run::train(&settings, Path::new(path)),
        ["eval", id] => eval(&settings, id, None),
        ["eval", id, version] => eval(&settings, id, Some(parse_version(version)?)),
        ["promote", id, version] => {
            let version = parse_version(version)?;
            rl_weights::promote(&settings.weights, id, version)?;
            println!("{id}: v{version} is now active");
            Ok(())
        }
        ["list"] => list(&settings),
        _ => bail!("{USAGE}"),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}
