//! A titled panel.

use leptos::prelude::*;

use crate::components::info_dialog::InfoDialog;

/// A bordered panel with a title. When `info` is given, the header carries
/// an INFO button that opens the text in a dialog, so explanations never sit
/// loose in the panel.
#[component]
pub fn Frame(
    /// The panel title.
    title: &'static str,
    /// Explanation shown behind the INFO button.
    #[prop(optional)]
    info: Option<&'static str>,
    children: Children,
) -> impl IntoView {
    view! {
        <section class="frame">
            <header class="frame-head">
                <span class="frame-title">{title}</span>
                {info.map(|text| view! { <InfoDialog text=text /> })}
            </header>
            {children()}
        </section>
    }
}
