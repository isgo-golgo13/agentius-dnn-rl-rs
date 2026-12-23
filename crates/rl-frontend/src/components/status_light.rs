//! An SVG status light.

use leptos::prelude::*;

/// A small SVG light and a label. Gold and filled when `on`; a hollow red
/// ring when not.
#[component]
pub fn StatusLight(
    /// True when the thing the light stands for is working.
    on: bool,
    /// The label beside the light.
    #[prop(into)]
    label: String,
) -> impl IntoView {
    let (fill, stroke) = if on {
        ("#ffd700", "#ffd700")
    } else {
        ("none", "#dc1414")
    };
    view! {
        <span class="light">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
                <circle cx="6" cy="6" r="4.5" fill=fill stroke=stroke stroke-width="1.5" />
            </svg>
            {label}
        </span>
    }
}
