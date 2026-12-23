//! Reads training run records from disk.

use std::fs;
use std::path::Path;

use rl_core::EpisodeRecord;
use rl_core::wire::{RunDetail, RunSummary};

use crate::error::ApiFailure;

/// True when `name` is a safe run directory name: lower-case letters,
/// digits and hyphens only, so it can never climb out of the runs root.
fn is_run_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 96
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn read_summary(dir: &Path) -> Result<RunSummary, ApiFailure> {
    let path = dir.join("summary.json");
    let text = fs::read_to_string(&path)
        .map_err(|error| ApiFailure::Storage(format!("reading `{}`: {error}", path.display())))?;
    serde_json::from_str(&text)
        .map_err(|error| ApiFailure::Storage(format!("`{}`: {error}", path.display())))
}

/// Every finished run under `root`, newest name last. A directory without a
/// summary is a run still in progress and is skipped.
pub fn list(root: &Path) -> Result<Vec<RunSummary>, ApiFailure> {
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    let entries = fs::read_dir(root)
        .map_err(|error| ApiFailure::Storage(format!("listing `{}`: {error}", root.display())))?;
    let mut runs = Vec::new();
    for entry in entries {
        let dir = entry
            .map_err(|error| ApiFailure::Storage(error.to_string()))?
            .path();
        if dir.join("summary.json").is_file() {
            runs.push(read_summary(&dir)?);
        }
    }
    runs.sort_by(|a, b| a.run.cmp(&b.run));
    Ok(runs)
}

/// One run with every episode.
pub fn detail(root: &Path, name: &str) -> Result<RunDetail, ApiFailure> {
    if !is_run_name(name) {
        return Err(ApiFailure::BadRequest(format!(
            "`{name}` is not a run name"
        )));
    }
    let dir = root.join(name);
    if !dir.join("summary.json").is_file() {
        return Err(ApiFailure::NotFound(format!("no run named `{name}`")));
    }
    let summary = read_summary(&dir)?;

    let path = dir.join("episodes.jsonl");
    let text = fs::read_to_string(&path)
        .map_err(|error| ApiFailure::Storage(format!("reading `{}`: {error}", path.display())))?;
    let episodes = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(serde_json::from_str::<EpisodeRecord>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| ApiFailure::Storage(format!("`{}`: {error}", path.display())))?;

    Ok(RunDetail { summary, episodes })
}

#[cfg(test)]
mod tests {
    use super::is_run_name;

    #[test]
    fn run_names_cannot_escape_the_root() {
        assert!(is_run_name("corridor-dqn-v0001"));
        assert!(!is_run_name("../secrets"));
        assert!(!is_run_name("a/b"));
        assert!(!is_run_name(""));
        assert!(!is_run_name("Upper"));
    }
}
