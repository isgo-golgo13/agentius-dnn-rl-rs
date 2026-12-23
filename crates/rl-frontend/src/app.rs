//! The app shell: shared status, navigation, routes.

use leptos::prelude::*;
use leptos::task::spawn_local;
use leptos_router::components::{Route, Router, Routes};
use leptos_router::path;
use rl_core::wire::ServerStatus;

use crate::api;
use crate::components::nav::Nav;
use crate::pages::command::CommandPage;
use crate::pages::runs::RunsPage;

/// What the deck knows about the server.
#[derive(Debug, Clone, PartialEq)]
pub enum Link {
    /// The first status request has not answered yet.
    Connecting,
    /// The server answered.
    Up(ServerStatus),
    /// The server did not answer; the text says why.
    Down(String),
}

/// The server link, shared with every page through context.
pub type LinkSignal = RwSignal<Link>;

/// The root component.
#[component]
pub fn App() -> impl IntoView {
    let link: LinkSignal = RwSignal::new(Link::Connecting);
    provide_context(link);

    spawn_local(async move {
        match api::status().await {
            Ok(status) => link.set(Link::Up(status)),
            Err(reason) => link.set(Link::Down(reason)),
        }
    });

    view! {
        <Router>
            <div class="deck">
                <Nav />
                <Routes fallback=|| view! { <p class="down">"NO SUCH PAGE"</p> }>
                    <Route path=path!("/") view=CommandPage />
                    <Route path=path!("/runs") view=RunsPage />
                </Routes>
            </div>
        </Router>
    }
}
