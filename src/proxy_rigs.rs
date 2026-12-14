//! Multi-rig plumbing for the smart proxy: the merged `/v1/models` listing, the model → rig index
//! it feeds, and the per-request decision to send a chat straight to one named rig.

use crate::proxy::ProxyState;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::future::join_all;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::RwLock;

/// Model ID → position in `UpstreamClient::all_endpoints` of the non-primary rig that serves it.
/// Models the primary serves are never indexed, so they keep their normal strategy routing.
pub type RigModelIndex = Arc<RwLock<HashMap<String, usize>>>;

/// A chat request that goes straight to one rig instead of through strategy routing.
pub(crate) struct RigRoute {
    pub(crate) index: usize,
    pub(crate) role: String,
    pub(crate) match_reason: &'static str,
}

/// Refreshes the model → rig index from one probe round. `probed[i]` is `Some(models)` when rig `i`
/// answered; a rig that did not answer keeps its last known models so requests for them still reach
/// it, until an answering rig serves the same model and takes it over.
pub(crate) async fn remember_rig_models(index: &RigModelIndex, probed: &[Option<&[String]>]) {
    let primary_models: &[String] = probed.first().copied().flatten().unwrap_or(&[]);
    let mut map = index.write().await;
    map.retain(|model, rig| {
        !primary_models.contains(model) && !matches!(probed.get(*rig), Some(Some(_)))
    });
    // Every entry left belongs to an offline rig, so the first answering rig serving a model claims it.
    let mut claimed: HashSet<&str> = HashSet::new();
    for (rig, models) in probed.iter().enumerate().skip(1) {
        for model in models.unwrap_or(&[]) {
            if !primary_models.contains(model) && claimed.insert(model) {
                map.insert(model.clone(), rig);
            }
        }
    }
}

/// Records one probe round: the model → rig index, per-rig full model lists (for automatic
/// cross-family discovery even when `--secondary-model` is omitted), and per-rig health.
pub(crate) async fn record_rig_probe(state: &ProxyState, probed: &[Option<&[String]>]) {
    state
        .upstream
        .set_rig_health(probed.iter().map(Option::is_some).collect());
    remember_rig_models(&state.rig_models, probed).await;
    let mut all = state.rig_all_models.write().await;
    if all.len() < probed.len() {
        all.resize_with(probed.len(), Vec::new);
    }
    for (idx, models) in probed.iter().enumerate() {
        if let Some(list) = models {
            all[idx] = list.to_vec();
        }
    }
}

/// Probes every rig in parallel and returns the deduplicated model IDs, primary models first.
/// An offline secondary / extra rig is skipped; an offline primary falls back to its pinned model.
pub(crate) async fn list_all_rig_models(state: &ProxyState) -> Vec<String> {
    let upstream = &state.upstream;
    // Every probe carries `MODEL_PROBE_TIMEOUT`, so one offline rig cannot stall the listing.
    let probes = join_all(
        upstream
            .all_endpoints()
            .into_iter()
            .map(|(_, ep)| async move { upstream.probe_models_for_endpoint(ep).await.ok() }),
    )
    .await;
    let probed: Vec<Option<&[String]>> = probes.iter().map(|p| p.as_deref()).collect();
    record_rig_probe(state, &probed).await;

    let mut models = probes[0].clone().unwrap_or_else(|| {
        vec![upstream
            .primary
            .model
            .clone()
            .unwrap_or_else(|| "local-model".into())]
    });
    for extra in probes.iter().skip(1).flatten().flatten() {
        if !models.contains(extra) {
            models.push(extra.clone());
        }
    }
    models
}

fn bad_request(message: String) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({ "error": { "message": message, "type": "invalid_rig_target" } })),
    )
        .into_response()
}

/// Decides whether this chat request targets one specific rig:
/// an `x-dyno-rig` header (`primary`, `secondary`, `rig-N`, or a rig label) always does;
/// otherwise a requested model that only a non-primary rig serves does, unless a strategy was named.
pub(crate) async fn resolve_rig_route(
    state: &ProxyState,
    headers: &HeaderMap,
    model: &str,
    explicit_strategy: bool,
) -> Result<Option<RigRoute>, Response> {
    let endpoints = state.upstream.all_endpoints();
    let route = |index: usize, match_reason| RigRoute {
        index,
        role: endpoints[index].0.clone(),
        match_reason,
    };
    if let Some(target) = headers.get("x-dyno-rig").and_then(|v| v.to_str().ok()) {
        if explicit_strategy {
            return Err(bad_request(
                "x-dyno-rig sends the request straight to one rig and cannot be combined with a strategy"
                    .into(),
            ));
        }
        return match state.upstream.endpoint_index_by_target(target) {
            Some(index) => Ok(Some(route(index, "explicit_rig_target"))),
            None => {
                let known: Vec<String> = endpoints
                    .iter()
                    .map(|(role, ep)| ep.label.clone().unwrap_or_else(|| role.clone()))
                    .collect();
                Err(bad_request(format!(
                    "unknown rig '{target}' (attached rigs: {})",
                    known.join(", ")
                )))
            }
        };
    }
    if explicit_strategy {
        return Ok(None);
    }
    let mut index = state.rig_models.read().await.get(model).copied();
    // First request for an unknown model on a multi-rig proxy that has never probed: learn the
    // rigs' models once (bounded by the probe timeout) instead of silently using the primary.
    if index.is_none() && endpoints.len() > 1 && !state.upstream.rig_health_known() {
        list_all_rig_models(state).await;
        index = state.rig_models.read().await.get(model).copied();
    }
    Ok(index
        .filter(|i| *i < endpoints.len())
        .map(|i| route(i, "model_rig_route")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|m| m.to_string()).collect()
    }

    #[tokio::test]
    async fn indexes_only_models_the_primary_does_not_serve() {
        let index = RigModelIndex::default();
        let (primary, spark1, spark2) = (s(&["glm"]), s(&["qwen", "glm"]), s(&["inkling", "qwen"]));
        remember_rig_models(&index, &[Some(&primary), Some(&spark1), Some(&spark2)]).await;
        let map = index.read().await.clone();
        assert_eq!(map.get("glm"), None);
        assert_eq!(map.get("qwen"), Some(&1), "first rig serving a model wins");
        assert_eq!(map.get("inkling"), Some(&2));
    }

    #[tokio::test]
    async fn offline_rig_keeps_its_models_and_answering_rig_replaces_them() {
        let index = RigModelIndex::default();
        let (primary, spark1, spark2) = (s(&["glm"]), s(&["qwen"]), s(&["inkling"]));
        remember_rig_models(&index, &[Some(&primary), Some(&spark1), Some(&spark2)]).await;

        // spark-2 stops answering; spark-1 swaps its model.
        let spark1_new = s(&["deepseek"]);
        remember_rig_models(&index, &[Some(&primary), Some(&spark1_new), None]).await;
        let map = index.read().await.clone();
        assert_eq!(map.get("inkling"), Some(&2));
        assert_eq!(map.get("deepseek"), Some(&1));
        assert_eq!(map.get("qwen"), None);

        // spark-1 starts serving inkling while spark-2 is still offline: the live rig takes it over.
        let spark1_inkling = s(&["deepseek", "inkling"]);
        remember_rig_models(&index, &[Some(&primary), Some(&spark1_inkling), None]).await;
        assert_eq!(index.read().await.get("inkling"), Some(&1));

        // The primary starts serving inkling itself: it takes the model back.
        let primary_new = s(&["glm", "inkling"]);
        remember_rig_models(&index, &[Some(&primary_new), Some(&spark1_new), None]).await;
        assert_eq!(index.read().await.get("inkling"), None);
    }
}
