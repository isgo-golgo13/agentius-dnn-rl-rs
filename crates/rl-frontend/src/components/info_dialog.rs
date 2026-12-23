//! The INFO button and its dialog.

use leptos::prelude::*;

/// A red INFO button. Clicking it opens `text` in a dialog; clicking
/// anywhere outside the dialog closes it.
#[component]
pub fn InfoDialog(
    /// The explanation.
    text: &'static str,
) -> impl IntoView {
    let open = RwSignal::new(false);

    view! {
        <button class="info-button" type="button" on:click=move |_| open.set(true)>
            "INFO"
        </button>
        <Show when=move || open.get()>
            <div class="dialog-backdrop" on:click=move |_| open.set(false)>
                <div class="dialog" role="dialog" on:click=|event| event.stop_propagation()>
                    {text}
                </div>
            </div>
        </Show>
    }
}
