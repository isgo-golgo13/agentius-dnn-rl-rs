//! The command page: server, active policies, knobs.

use leptos::prelude::*;

use crate::app::{Link, LinkSignal};
use crate::components::frame::Frame;
use crate::components::stat::Stat;
use crate::components::status_light::StatusLight;

const POLICIES_INFO: &str = "A policy listed here has an active version loaded in memory and is \
     answering act requests. Its return is the mean of greedy evaluation episodes, scored before \
     the version was promoted.";

const KNOBS_INFO: &str = "Knobs are the only settings an observer may change while a policy \
     runs. Each has hard bounds; a value outside them is refused by the server.";

/// `/`
#[component]
pub fn CommandPage() -> impl IntoView {
    let link = expect_context::<LinkSignal>();

    view! {
        {move || match link.get() {
            Link::Connecting => view! { <p class="down">"LINKING"</p> }.into_any(),
            Link::Down(reason) => view! {
                <Frame title="LINK">
                    <p class="down">"SERVER DOWN"</p>
                    <Stat label="Reason" value=reason />
                </Frame>
            }
                .into_any(),
            Link::Up(status) => {
                let count = status.policies.len();
                let armed = count > 0;
                let cards = status
                    .policies
                    .into_iter()
                    .map(|policy| {
                        let manifest = policy.manifest;
                        let versions = policy
                            .versions
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", ");
                        let layers = manifest
                            .hidden
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(" x ");
                        let score = format!(
                            "{:.3} / {} EP",
                            manifest.eval_mean_return, manifest.eval_episodes
                        );
                        view! {
                            <Frame title="POLICY" info=POLICIES_INFO>
                                <Stat label="Id" value=manifest.id />
                                <Stat label="Active" value=format!("v{}", manifest.version) />
                                <Stat label="On disk" value=versions />
                                <Stat label="Environment" value=manifest.environment />
                                <Stat label="Algorithm" value=manifest.algorithm.to_uppercase() />
                                <Stat label="Hidden" value=layers />
                                <Stat label="Return" value=score />
                            </Frame>
                        }
                    })
                    .collect_view();
                view! {
                    <div class="grid">
                        <Frame title="SERVER">
                            <Stat label="Device" value=status.device.to_uppercase() />
                            <Stat label="Policies" value=count.to_string() />
                            <div class="stat">
                                <span class="stat-label">"Hot path"</span>
                                <StatusLight
                                    on=armed
                                    label=if armed { "ARMED" } else { "NO POLICY" }
                                />
                            </div>
                        </Frame>
                        <Frame title="KNOBS" info=KNOBS_INFO>
                            <Stat
                                label="Exploration floor"
                                value=format!("{:.2}", status.knobs.exploration_floor)
                            />
                            <Stat
                                label="Rate cap"
                                value=format!("{:.0} / s", status.knobs.rate_cap)
                            />
                        </Frame>
                    </div>
                    <div class="grid" style="margin-top: 1rem">{cards}</div>
                }
                    .into_any()
            }
        }}
    }
}
