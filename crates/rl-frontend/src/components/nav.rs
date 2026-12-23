//! The header.

use leptos::prelude::*;
use leptos_router::components::A;

use crate::app::{Link, LinkSignal};

/// Title, page links, and the deployment's environment label.
#[component]
pub fn Nav() -> impl IntoView {
    let link = expect_context::<LinkSignal>();
    let environment = move || match link.get() {
        Link::Up(status) => status.environment.to_uppercase(),
        Link::Connecting => "LINKING".to_owned(),
        Link::Down(_) => "DOWN".to_owned(),
    };

    view! {
        <nav class="nav">
            <span class="nav-title">"AGENTIUS RL " <span>"COMMAND"</span></span>
            <div class="nav-links">
                <A href="/">"COMMAND"</A>
                <A href="/runs">"RUNS"</A>
            </div>
            <span class="nav-env">{environment}</span>
        </nav>
    }
}
