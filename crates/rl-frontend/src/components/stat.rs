//! One label and value.

use leptos::prelude::*;

/// A label on the left and its value on the right.
#[component]
pub fn Stat(
    /// The label.
    label: &'static str,
    /// The value.
    #[prop(into)]
    value: String,
) -> impl IntoView {
    view! {
        <div class="stat">
            <span class="stat-label">{label}</span>
            <span class="stat-value">{value}</span>
        </div>
    }
}
