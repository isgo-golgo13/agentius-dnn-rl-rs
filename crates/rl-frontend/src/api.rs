//! Calls to `rl-server`. Request and response types come from `rl-core`,
//! so this file cannot drift from the server.

use gloo_net::http::{Request, Response};
use rl_core::wire::{ApiError, RunDetail, RunSummary, ServerStatus};
use serde::de::DeserializeOwned;

/// Decode a 2xx body, or turn a failure into the server's own message.
async fn decode<T: DeserializeOwned>(response: Response) -> Result<T, String> {
    if response.ok() {
        return response
            .json::<T>()
            .await
            .map_err(|error| error.to_string());
    }
    let status = response.status();
    match response.json::<ApiError>().await {
        Ok(body) => Err(body.error),
        Err(_) => Err(format!("the server answered {status}")),
    }
}

async fn get<T: DeserializeOwned>(path: &str) -> Result<T, String> {
    let response = Request::get(path)
        .send()
        .await
        .map_err(|error| error.to_string())?;
    decode(response).await
}

/// `GET /api/status`
pub async fn status() -> Result<ServerStatus, String> {
    get("/api/status").await
}

/// `GET /api/runs`
pub async fn runs() -> Result<Vec<RunSummary>, String> {
    get("/api/runs").await
}

/// `GET /api/runs/{run}`
pub async fn run(name: &str) -> Result<RunDetail, String> {
    get(&format!("/api/runs/{name}")).await
}
