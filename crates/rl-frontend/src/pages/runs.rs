//! The runs page: every training run and its reward curve.

use leptos::prelude::*;
use leptos::task::spawn_local;
use rl_core::wire::{RunDetail, RunSummary};

use crate::api;
use crate::components::frame::Frame;
use crate::components::reward_curve::RewardCurve;
use crate::components::stat::Stat;

const RUNS_INFO: &str = "Each run is one training session and writes one weights version. The \
     gold line is the ten-episode moving average of the return; the thin line is every episode.";

#[derive(Debug, Clone, PartialEq)]
enum Loaded<T> {
    Waiting,
    Ready(T),
    Failed(String),
}

/// `/runs`
#[component]
pub fn RunsPage() -> impl IntoView {
    let runs = RwSignal::new(Loaded::<Vec<RunSummary>>::Waiting);
    let detail = RwSignal::new(Loaded::<RunDetail>::Waiting);
    let selected = RwSignal::new(None::<String>);

    let open = move |name: String| {
        selected.set(Some(name.clone()));
        detail.set(Loaded::Waiting);
        spawn_local(async move {
            match api::run(&name).await {
                Ok(run) => detail.set(Loaded::Ready(run)),
                Err(reason) => detail.set(Loaded::Failed(reason)),
            }
        });
    };

    spawn_local(async move {
        match api::runs().await {
            Ok(list) => {
                // Open the newest run straight away.
                if let Some(last) = list.last() {
                    open(last.run.clone());
                }
                runs.set(Loaded::Ready(list));
            }
            Err(reason) => runs.set(Loaded::Failed(reason)),
        }
    });

    view! {
        <Frame title="RUNS" info=RUNS_INFO>
            {move || match runs.get() {
                Loaded::Waiting => view! { <p class="down">"LINKING"</p> }.into_any(),
                Loaded::Failed(reason) => view! {
                    <p class="down">"SERVER DOWN"</p>
                    <Stat label="Reason" value=reason />
                }
                    .into_any(),
                Loaded::Ready(list) if list.is_empty() => view! {
                    <Stat label="Runs" value="0" />
                }
                    .into_any(),
                Loaded::Ready(list) => view! {
                    <div class="run-list">
                        {list
                            .into_iter()
                            .map(|run| {
                                let name = run.run.clone();
                                let label = run.run.to_uppercase();
                                let is_selected = {
                                    let name = name.clone();
                                    move || selected.get().as_deref() == Some(name.as_str())
                                };
                                view! {
                                    <button
                                        type="button"
                                        class="run-button"
                                        class:selected=is_selected
                                        on:click=move |_| open(name.clone())
                                    >
                                        {label}
                                    </button>
                                }
                            })
                            .collect_view()}
                    </div>
                }
                    .into_any(),
            }}
            {move || match detail.get() {
                Loaded::Waiting => ().into_any(),
                Loaded::Failed(reason) => view! { <Stat label="Fault" value=reason /> }.into_any(),
                Loaded::Ready(run) => {
                    let returns: Vec<f32> = run
                        .episodes
                        .iter()
                        .map(|episode| episode.episode_return)
                        .collect();
                    let summary = run.summary;
                    view! {
                        <RewardCurve returns=returns />
                        <Stat label="Policy" value=summary.policy.clone() />
                        <Stat label="Version" value=format!("v{}", summary.version) />
                        <Stat
                            label="Promoted"
                            value=if summary.promoted { "YES" } else { "NO" }
                        />
                        <Stat label="Steps" value=summary.report.total_steps.to_string() />
                        <Stat label="Updates" value=summary.report.updates.to_string() />
                        <Stat
                            label="Greedy return"
                            value=format!("{:.3}", summary.eval_mean_return)
                        />
                    }
                        .into_any()
                }
            }}
        </Frame>
    }
}
