//! One training run: learn, score, save, and promote if the score earns it.

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Context;
use rl_algos::Dqn;
use rl_core::Learner;
use rl_core::wire::{PolicyManifest, RunSummary};
use rl_policy::{FrozenPolicy, evaluate};
use rl_spec::PlanSpec;

use crate::Settings;
use crate::sink::RunSink;

/// Evaluation episodes use seeds far from the training seeds, so a policy
/// is scored on episodes it did not train on.
pub const EVAL_SEED: u64 = 1_000_000;

/// Train the policy described by the file at `path`.
pub fn train(settings: &Settings, path: &Path) -> anyhow::Result<()> {
    let plan = PlanSpec::load(path)?;
    let id = plan.id().to_string();
    let mut environment = rl_envs::make(plan.environment())?;
    let spec = environment.spec();

    let next_version = rl_weights::versions(&settings.weights, &id)?
        .last()
        .copied()
        .unwrap_or(0)
        + 1;
    let run = format!("{id}-v{next_version:04}");
    let run_dir = settings.runs.join(&run);
    fs::create_dir_all(&run_dir).with_context(|| format!("creating `{}`", run_dir.display()))?;

    println!(
        "training `{id}` in `{}` on {} ({} episodes)",
        plan.environment(),
        settings.compute.as_str(),
        plan.training().episodes
    );

    let mut sink = RunSink::create(&run_dir, (plan.training().episodes / 10).max(1))?;
    let mut learner = Dqn::new(plan.clone(), settings.compute);
    let report = learner.train(environment.as_mut(), &mut sink)?;
    sink.finish()?;

    let network = learner
        .trained()
        .context("training finished without a network")?
        .clone();
    let device = settings.compute.inference_device()?;
    let draft = PolicyManifest {
        id: id.clone(),
        version: 0,
        environment: plan.environment().to_owned(),
        algorithm: "dqn".to_owned(),
        spec,
        hidden: plan.hidden().to_vec(),
        seed: plan.seed(),
        eval_mean_return: 0.0,
        eval_episodes: plan.promotion().eval_episodes,
        created_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_secs()),
    };

    // Score the frozen policy exactly as it will run in production.
    let policy = FrozenPolicy::new(network.clone(), device, draft.clone());
    let eval_mean_return = evaluate(
        &policy,
        environment.as_mut(),
        plan.promotion().eval_episodes,
        EVAL_SEED,
    )?;

    let manifest = rl_weights::save(
        &settings.weights,
        &network,
        PolicyManifest {
            eval_mean_return,
            ..draft
        },
    )?;

    // Promote only when the new weights clear the plan's bar and are at
    // least as good as the weights they would replace.
    let bar = plan.promotion().min_mean_return;
    let incumbent = match rl_weights::active(&settings.weights, &id)? {
        Some(version) => Some(rl_weights::manifest(&settings.weights, &id, version)?),
        None => None,
    };
    let beats_incumbent = incumbent
        .as_ref()
        .is_none_or(|active| eval_mean_return >= active.eval_mean_return);
    let promoted = eval_mean_return >= bar && beats_incumbent;
    if promoted {
        rl_weights::promote(&settings.weights, &id, manifest.version)?;
    }

    let summary = RunSummary {
        run: run.clone(),
        policy: id.clone(),
        version: manifest.version,
        promoted,
        report,
        eval_mean_return,
    };
    let summary_path = run_dir.join("summary.json");
    fs::write(&summary_path, serde_json::to_string_pretty(&summary)?)
        .with_context(|| format!("writing `{}`", summary_path.display()))?;

    println!(
        "saved {id} v{}: mean greedy return {eval_mean_return:.3} over {} episodes",
        manifest.version, manifest.eval_episodes
    );
    match (promoted, incumbent) {
        (true, _) => println!("promoted: v{} is now active", manifest.version),
        (false, _) if eval_mean_return < bar => {
            println!("not promoted: below the plan's bar of {bar:.3}");
        }
        (false, Some(active)) => println!(
            "not promoted: active v{} scored {:.3}",
            active.version, active.eval_mean_return
        ),
        (false, None) => println!("not promoted"),
    }
    println!("run record: {}", run_dir.display());
    Ok(())
}
