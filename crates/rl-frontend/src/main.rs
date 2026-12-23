//! The operator deck: a Leptos CSR app, built by trunk.

mod api;
mod app;
mod components;
mod pages;

fn main() {
    leptos::mount::mount_to_body(app::App);
}
