use serde_json::Value;

use crate::litellm::{LiteLlmCallFinalizer, ProviderCacheCounters, TerminalStatus};
use crate::proxy_support::UpstreamEndpoint;
use crate::state::AppState;
use crate::telemetry;

pub(crate) async fn send_streaming_messages_request(
    state: &AppState,
    endpoint: &UpstreamEndpoint,
    url: &str,
    req: &Value,
    started: std::time::Instant,
) -> Result<reqwest::Response, reqwest::Error> {
    let mut req_builder = state.http_stream.post(url).json(req);
    if !endpoint.api_key.is_empty() {
        req_builder = req_builder.bearer_auth(&endpoint.api_key);
    }
    match req_builder.send().await {
        Ok(r) => {
            let status = r.status();
            telemetry::record_upstream_litellm(
                "messages",
                started.elapsed(),
                &status.as_u16().to_string(),
            );
            if !status.is_success() {
                if status.is_server_error() {
                    if let Some(id) = endpoint.backend_id.as_deref() {
                        state.fleet.record_failure(id);
                    }
                }
                telemetry::record_upstream_litellm_error(
                    "messages",
                    telemetry::upstream_error_kind(status),
                );
            } else if let Some(id) = endpoint.backend_id.as_deref() {
                state.fleet.record_success(id);
            }
            Ok(r)
        }
        Err(e) => {
            if let Some(id) = endpoint.backend_id.as_deref() {
                state.fleet.record_failure(id);
            }
            telemetry::record_upstream_litellm("messages", started.elapsed(), "error");
            telemetry::record_upstream_litellm_error("messages", telemetry::reqwest_error_kind(&e));
            Err(e)
        }
    }
}

pub(crate) async fn finalize_stream_network_error(
    finalizer: &mut LiteLlmCallFinalizer,
    e: &reqwest::Error,
) {
    finalizer
        .finalize(
            TerminalStatus::NetworkError,
            Some(telemetry::reqwest_error_kind(e)),
            Some(&e.to_string()),
            ProviderCacheCounters::default(),
        )
        .await;
}
