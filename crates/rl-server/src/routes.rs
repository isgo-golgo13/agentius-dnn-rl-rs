//! HTTP routes.

use std::path::Path as FsPath;

use axum::extract::{Path, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use rl_core::Policy;
use rl_core::wire::{ActReply, ActRequest, Health, KnobsView, RunDetail, RunSummary, ServerStatus};
use rl_telemetry::KnobChange;
use tower_http::services::{ServeDir, ServeFile};
use tower_http::trace::TraceLayer;

use crate::error::ApiFailure;
use crate::runs;
use crate::state::AppState;

/// The whole application: API routes first, then the deck's static files,
/// with `index.html` answering every other path so client-side routes load.
pub fn router(state: AppState, frontend_dist: &FsPath) -> Router {
    let deck =
        ServeDir::new(frontend_dist).fallback(ServeFile::new(frontend_dist.join("index.html")));

    Router::new()
        .route("/healthz", get(health))
        .route("/api/status", get(status))
        .route("/api/act", post(act))
        .route("/api/knobs", post(turn_knob))
        .route("/api/runs", get(list_runs))
        .route("/api/runs/{run}", get(run_detail))
        .fallback_service(deck)
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn health() -> Json<Health> {
    Json(Health {
        status: "ok".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
    })
}

async fn status(State(state): State<AppState>) -> Json<ServerStatus> {
    Json(state.status())
}

/// The hot path over HTTP: one observation in, one action out, from frozen
/// weights already in memory. A product that links `rl-policy` directly
/// skips the HTTP hop and calls `FrozenPolicy::act` itself.
async fn act(
    State(state): State<AppState>,
    Json(request): Json<ActRequest>,
) -> Result<Json<ActReply>, ApiFailure> {
    let policy = state.policies.get(&request.policy).ok_or_else(|| {
        ApiFailure::NotFound(format!("no active policy named `{}`", request.policy))
    })?;
    let action = policy.act(&request.observation)?;
    Ok(Json(ActReply {
        policy: request.policy,
        version: policy.manifest().version,
        action,
    }))
}

async fn turn_knob(
    State(state): State<AppState>,
    Json(change): Json<KnobChange>,
) -> Result<Json<KnobsView>, ApiFailure> {
    let knobs = state.turn(change)?;
    tracing::info!(?change, "knob changed");
    Ok(Json(knobs))
}

async fn list_runs(State(state): State<AppState>) -> Result<Json<Vec<RunSummary>>, ApiFailure> {
    Ok(Json(runs::list(&state.runs)?))
}

async fn run_detail(
    State(state): State<AppState>,
    Path(run): Path<String>,
) -> Result<Json<RunDetail>, ApiFailure> {
    Ok(Json(runs::detail(&state.runs, &run)?))
}
