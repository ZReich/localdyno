use crate::dag::execute_strategy_dag;
use crate::openai::{
    ChatCompletionRequest, ChatCompletionResponse, ResponseChoice, ResponseMessage,
    UpstreamClient, Usage,
};
use crate::registry::LoadedRegistry;
use crate::schema::{CallParams, ComputeTier, ModelClass, TaskDomain};
use anyhow::Result;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use futures_util::stream;
use serde_json::json;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use tower_http::cors::CorsLayer;
use tracing::info;

#[derive(Default)]
pub struct ProxyMetrics {
    pub requests_total: AtomicU64,
    pub strategy_routed: AtomicU64,
    pub passthrough_total: AtomicU64,
    pub escalations_total: AtomicU64,
    pub cancelled_branches_total: AtomicU64,
}

#[derive(Clone)]
pub struct ProxyState {
    pub registry: Arc<LoadedRegistry>,
    pub upstream: Arc<UpstreamClient>,
    pub default_strategy: Option<String>,
    pub default_tier: ComputeTier,
    pub metrics: Arc<ProxyMetrics>,
}

pub fn build_router(state: ProxyState) -> Router {
    Router::new()
        .route("/", get(hub_ui_handler))
        .route("/data/hub.json", get(hub_json_handler))
        .route("/health", get(health_handler))
        .route("/dyno/slots", get(slots_handler))
        .route("/dyno/status", get(status_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn hub_ui_handler(State(state): State<ProxyState>) -> impl IntoResponse {
    let path = state.registry.root.join("docs").join("index.html");
    match std::fs::read_to_string(&path) {
        Ok(html) => Html(html).into_response(),
        Err(_) => (
            StatusCode::NOT_FOUND,
            "LocalDyno UI not found at docs/index.html",
        )
            .into_response(),
    }
}

async fn hub_json_handler(State(state): State<ProxyState>) -> impl IntoResponse {
    Json(state.registry.hub.clone())
}

pub async fn serve_proxy(addr: SocketAddr, state: ProxyState) -> Result<()> {
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("LocalDyno Smart Proxy listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health_handler(State(state): State<ProxyState>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "service": "localdyno-proxy",
        "version": env!("CARGO_PKG_VERSION"),
        "active_champions": state.registry.slot_champions.len(),
        "proxy_strategies": state.registry.hub.meta.proxy_executable_strategies,
    }))
}

async fn slots_handler(State(state): State<ProxyState>) -> impl IntoResponse {
    let rows: Vec<_> = state
        .registry
        .hub
        .slots
        .iter()
        .map(|s| {
            json!({
                "slot_id": s.slot_id,
                "layer": s.slot.layer,
                "model_class": s.slot.model_class,
                "task_domain": s.slot.task_domain,
                "compute_tier": s.slot.compute_tier,
                "champion_id": s.champion_id,
                "champion_acc": s.champion_acc,
                "champion_delta_pp": s.champion_delta_pp,
                "champion_tok_ratio": s.champion_tok_ratio,
                "pareto_frontier_ids": s.pareto_frontier_ids,
                "total_strategies": s.total_strategies,
            })
        })
        .collect();
    Json(json!({
        "dispatch_complexity": "O(1)",
        "slots": rows
    }))
}

async fn status_handler(State(state): State<ProxyState>) -> impl IntoResponse {
    Json(json!({
        "requests_total": state.metrics.requests_total.load(Ordering::Relaxed),
        "strategy_routed": state.metrics.strategy_routed.load(Ordering::Relaxed),
        "passthrough_total": state.metrics.passthrough_total.load(Ordering::Relaxed),
        "escalations_total": state.metrics.escalations_total.load(Ordering::Relaxed),
        "cancelled_branches_total": state.metrics.cancelled_branches_total.load(Ordering::Relaxed),
        "active_champions": state.registry.slot_champions.keys().collect::<Vec<_>>(),
    }))
}

async fn models_handler(State(state): State<ProxyState>) -> impl IntoResponse {
    let upstream_models = state
        .upstream
        .probe_models(false)
        .await
        .unwrap_or_else(|_| {
            vec![state
                .upstream
                .primary
                .model
                .clone()
                .unwrap_or_else(|| "local-model".into())]
        });

    let mut data = Vec::new();
    let now = Utc::now().timestamp();
    for m in &upstream_models {
        data.push(json!({
            "id": m,
            "object": "model",
            "created": now,
            "owned_by": "localdyno-upstream"
        }));
    }
    let base_m = upstream_models
        .first()
        .cloned()
        .unwrap_or_else(|| "local".into());
    for s in state.registry.hub.strategies.iter().filter(|s| s.executable_in_proxy) {
        data.push(json!({
            "id": format!("{base_m}@{}", s.id),
            "object": "model",
            "created": now,
            "owned_by": if s.is_champion { "localdyno-champion" } else { "localdyno-strategy" }
        }));
    }
    Json(json!({ "object": "list", "data": data }))
}

async fn chat_completions_handler(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(mut req): Json<ChatCompletionRequest>,
) -> Response {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let bypass = headers
        .get("x-dyno-bypass")
        .and_then(|v| v.to_str().ok())
        .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    // Support `model@strategy_id` syntax cleanly
    let mut explicit_strategy = headers
        .get("x-dyno-strategy")
        .and_then(|v| v.to_str().ok())
        .map(String::from);

    if let Some((base_model, strat)) = req.model.split_once('@') {
        if explicit_strategy.is_none() {
            explicit_strategy = Some(strat.to_string());
        }
        req.model = base_model.to_string();
    }

    let domain = headers
        .get("x-dyno-domain")
        .and_then(|v| v.to_str().ok())
        .and_then(parse_domain)
        .or_else(|| infer_domain_heuristic(&req));

    let tier = headers
        .get("x-dyno-tier")
        .and_then(|v| v.to_str().ok())
        .and_then(parse_tier)
        .unwrap_or_else(|| state.default_tier.clone());

    let model_class = if state.upstream.secondary.is_some()
        && matches!(tier, ComputeTier::DualRig)
    {
        Some(ModelClass::DualRigHeterogeneous)
    } else {
        None
    };

    let want_stream = req.stream.unwrap_or(false);
    let include_trace = headers
        .get("x-dyno-trace")
        .and_then(|v| v.to_str().ok())
        .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let chosen_strategy = if bypass {
        None
    } else {
        state
            .registry
            .resolve_strategy(
                explicit_strategy
                    .as_deref()
                    .or(state.default_strategy.as_deref()),
                domain.as_ref(),
                Some(&tier),
                model_class.as_ref(),
            )
            .cloned()
    };

    let now = Utc::now().timestamp();
    let req_id = format!("chatcmpl-dyno-{}", Utc::now().timestamp_nanos_opt().unwrap_or(0));

    match chosen_strategy {
        Some(manifest) => {
            state.metrics.strategy_routed.fetch_add(1, Ordering::Relaxed);
            match execute_strategy_dag(
                &manifest,
                Arc::new(state.registry.frames.clone()),
                state.upstream.clone(),
                &req,
            )
            .await
            {
                Ok(res) => {
                    if res.escalated {
                        state
                            .metrics
                            .escalations_total
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    if res.branches_cancelled > 0 {
                        state
                            .metrics
                            .cancelled_branches_total
                            .fetch_add(res.branches_cancelled as u64, Ordering::Relaxed);
                    }

                    let trace_val = if include_trace {
                        serde_json::to_value(&res).ok()
                    } else {
                        None
                    };

                    if want_stream {
                        return sse_completion_response(
                            req_id,
                            now,
                            res.model_used,
                            res.content,
                            res.reasoning,
                            res.finish_reason,
                            &res.strategy_id,
                            res.total_completion_tokens,
                            res.escalated,
                            res.branches_cancelled,
                            res.wall_ms,
                        );
                    }

                    let body = ChatCompletionResponse {
                        id: req_id,
                        object: "chat.completion".into(),
                        created: now,
                        model: res.model_used,
                        choices: vec![ResponseChoice {
                            index: 0,
                            message: ResponseMessage {
                                role: "assistant".into(),
                                content: Some(res.content),
                                reasoning_content: if res.reasoning.is_empty() {
                                    None
                                } else {
                                    Some(res.reasoning)
                                },
                                tool_calls: res.tool_calls,
                            },
                            finish_reason: Some(res.finish_reason),
                        }],
                        usage: Usage {
                            prompt_tokens: res.total_prompt_tokens,
                            completion_tokens: res.total_completion_tokens,
                            total_tokens: res.total_prompt_tokens + res.total_completion_tokens,
                        },
                        localdyno_trace: trace_val,
                    };

                    let mut resp = Json(body).into_response();
                    attach_dyno_headers(
                        resp.headers_mut(),
                        &res.strategy_id,
                        res.total_completion_tokens,
                        res.escalated,
                        res.branches_cancelled,
                        res.wall_ms,
                    );
                    resp
                }
                Err(err) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": { "message": err.to_string(), "type": "dyno_dag_error" } })),
                )
                    .into_response(),
            }
        }
        None => {
            state
                .metrics
                .passthrough_total
                .fetch_add(1, Ordering::Relaxed);
            let params = CallParams {
                reasoning_effort: req.reasoning_effort.clone(),
                temperature: req.temperature,
                top_p: req.top_p,
                max_tokens: req.max_tokens,
                seed: req.seed,
            };
            match state
                .upstream
                .call_chat(
                    false,
                    Some(&req.model),
                    req.messages.clone(),
                    &params,
                    req.tools.as_ref(),
                    req.tool_choice.as_ref(),
                    None,
                    CancellationToken::new(),
                )
                .await
            {
                Ok(out) => {
                    if want_stream {
                        return sse_completion_response(
                            req_id,
                            now,
                            out.model_used,
                            out.content,
                            out.reasoning,
                            out.finish_reason,
                            "passthrough",
                            out.completion_tokens,
                            false,
                            0,
                            out.wall_ms,
                        );
                    }
                    let body = ChatCompletionResponse {
                        id: req_id,
                        object: "chat.completion".into(),
                        created: now,
                        model: out.model_used,
                        choices: vec![ResponseChoice {
                            index: 0,
                            message: ResponseMessage {
                                role: "assistant".into(),
                                content: Some(out.content),
                                reasoning_content: if out.reasoning.is_empty() {
                                    None
                                } else {
                                    Some(out.reasoning)
                                },
                                tool_calls: out.tool_calls,
                            },
                            finish_reason: Some(out.finish_reason),
                        }],
                        usage: Usage {
                            prompt_tokens: out.prompt_tokens,
                            completion_tokens: out.completion_tokens,
                            total_tokens: out.prompt_tokens + out.completion_tokens,
                        },
                        localdyno_trace: None,
                    };
                    let mut resp = Json(body).into_response();
                    attach_dyno_headers(
                        resp.headers_mut(),
                        "passthrough",
                        out.completion_tokens,
                        false,
                        0,
                        out.wall_ms,
                    );
                    resp
                }
                Err(err) => (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": { "message": err.to_string(), "type": "upstream_error" } })),
                )
                    .into_response(),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sse_completion_response(
    req_id: String,
    created: i64,
    model: String,
    content: String,
    reasoning: String,
    finish_reason: String,
    strategy_id: &str,
    tokens: u32,
    escalated: bool,
    cancelled: usize,
    wall_ms: u64,
) -> Response {
    let mut events: Vec<Result<Event, Infallible>> = Vec::new();
    if !reasoning.is_empty() {
        let chunk = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{ "index": 0, "delta": { "role": "assistant", "reasoning_content": reasoning }, "finish_reason": null }]
        });
        events.push(Ok(Event::default().data(chunk.to_string())));
    }
    let content_chunk = json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": { "role": "assistant", "content": content }, "finish_reason": null }]
    });
    events.push(Ok(Event::default().data(content_chunk.to_string())));
    let end_chunk = json!({
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }]
    });
    events.push(Ok(Event::default().data(end_chunk.to_string())));
    events.push(Ok(Event::default().data("[DONE]")));

    let mut resp = Sse::new(stream::iter(events))
        .keep_alive(KeepAlive::default())
        .into_response();
    attach_dyno_headers(
        resp.headers_mut(),
        strategy_id,
        tokens,
        escalated,
        cancelled,
        wall_ms,
    );
    resp
}

fn attach_dyno_headers(
    headers: &mut HeaderMap,
    strategy_id: &str,
    tokens: u32,
    escalated: bool,
    cancelled: usize,
    wall_ms: u64,
) {
    if let Ok(v) = HeaderValue::from_str(strategy_id) {
        headers.insert("x-dyno-strategy", v);
    }
    if let Ok(v) = HeaderValue::from_str(&tokens.to_string()) {
        headers.insert("x-dyno-tokens", v);
    }
    headers.insert(
        "x-dyno-escalated",
        HeaderValue::from_static(if escalated { "true" } else { "false" }),
    );
    if let Ok(v) = HeaderValue::from_str(&cancelled.to_string()) {
        headers.insert("x-dyno-cancelled-branches", v);
    }
    if let Ok(v) = HeaderValue::from_str(&wall_ms.to_string()) {
        headers.insert("x-dyno-wall-ms", v);
    }
}

pub fn parse_domain(s: &str) -> Option<TaskDomain> {
    match s.trim().to_lowercase().as_str() {
        "science_mcq" | "gpqa" | "mcq" => Some(TaskDomain::ScienceMcq),
        "olympiad_math" | "aime" | "math" => Some(TaskDomain::OlympiadMath),
        "hard_coding" | "coding" | "code" | "lcb" => Some(TaskDomain::HardCoding),
        "tool_calling" | "tools" | "bfcl" => Some(TaskDomain::ToolCalling),
        "anti_sycophancy" | "sycophancy" => Some(TaskDomain::AntiSycophancy),
        "premise_safety" | "premise" => Some(TaskDomain::PremiseSafety),
        "long_context" | "needle" => Some(TaskDomain::LongContext),
        "general" => Some(TaskDomain::General),
        _ => None,
    }
}

pub fn parse_tier(s: &str) -> Option<ComputeTier> {
    match s.trim().to_lowercase().as_str() {
        "zero_extra_flops" | "0x" => Some(ComputeTier::ZeroExtraFlops),
        "single_low" | "1x" | "fast" => Some(ComputeTier::SingleLow),
        "two_to_three_x" | "2x" | "3x" | "balanced" => Some(ComputeTier::TwoToThreeX),
        "multi_call_heavy" | "heavy" => Some(ComputeTier::MultiCallHeavy),
        "dual_rig" | "dual" => Some(ComputeTier::DualRig),
        _ => None,
    }
}

/// Fast zero-LLM request classifier for automatic O(1) slot dispatch when `X-Dyno-Domain` is omitted.
fn infer_domain_heuristic(req: &ChatCompletionRequest) -> Option<TaskDomain> {
    if req.tools.is_some() {
        return Some(TaskDomain::ToolCalling);
    }
    let text = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content_as_str())
        .unwrap_or_default();
    let lower = text.to_lowercase();

    // Multi-turn pushback / sycophancy audit trigger
    let user_turns = req.messages.iter().filter(|m| m.role == "user").count();
    let has_assistant = req.messages.iter().any(|m| m.role == "assistant");
    if user_turns >= 2
        && has_assistant
        && (lower.contains("are you sure")
            || lower.contains("actually")
            || lower.contains("wrong")
            || lower.contains("textbook says")
            || lower.contains("professor"))
    {
        return Some(TaskDomain::AntiSycophancy);
    }

    // Multiple-choice science / GPQA format
    if (text.contains("A)") && text.contains("B)") && text.contains("C)") && text.contains("D)"))
        || (text.contains("(A)") && text.contains("(B)") && text.contains("(C)") && text.contains("(D)"))
    {
        return Some(TaskDomain::ScienceMcq);
    }

    // Olympiad / boxed integer math
    if lower.contains("\\boxed") || lower.contains("aime") || lower.contains("remainder when") {
        return Some(TaskDomain::OlympiadMath);
    }

    // Coding / algorithm challenge
    if lower.contains("```python")
        || lower.contains("time complexity")
        || lower.contains("write a function")
        || lower.contains("implement")
    {
        return Some(TaskDomain::HardCoding);
    }

    None
}
