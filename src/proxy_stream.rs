//! Per-request response plumbing for the smart proxy's chat route: the shared routing context,
//! live-event recording, and the two live (incremental) SSE responders.

use crate::dag::{execute_strategy_dag_streaming, DagExecutionResult};
use crate::openai::{CallOutcome, ChatCompletionRequest, StreamDelta, Usage};
use crate::pipeline::PipelineTelemetry;
use crate::proxy::{record_live_event, ForegroundGuard, LiveRouteEvent, ProxyState};
use crate::schema::{CallParams, FrameCatalog, StrategyManifest};
use crate::sse::{live_sse_with_guard, ChunkMeta, StreamFinal, StreamTask};
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use chrono::Utc;
use serde_json::json;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::mpsc::{self, UnboundedReceiver};
use tokio_util::sync::{CancellationToken, DropGuard};

/// Per-request routing facts shared by the JSON, buffered-SSE, and live-SSE response paths.
pub(crate) struct RouteCtx {
    /// Live-event id, taken from the request counter when the request was admitted.
    pub(crate) seq: u64,
    pub(crate) meta: ChunkMeta,
    pub(crate) domain: String,
    pub(crate) match_reason: String,
    pub(crate) rig_label: String,
    pub(crate) prompt_preview: String,
    pub(crate) pipeline: Option<PipelineTelemetry>,
}

pub(crate) fn usage_of(prompt_tokens: u32, completion_tokens: u32) -> Usage {
    Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens + completion_tokens,
    }
}

pub(crate) fn passthrough_params(req: &ChatCompletionRequest) -> CallParams {
    CallParams {
        reasoning_effort: req.reasoning_effort.clone(),
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_tokens,
        seed: req.seed,
        extra: req.extra.clone(),
    }
}

pub(crate) fn gateway_error(message: &str, kind: &str) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        Json(json!({ "error": { "message": message, "type": kind } })),
    )
        .into_response()
}

pub(crate) fn mark_stream_mode(mut resp: Response, mode: &'static str) -> Response {
    resp.headers_mut()
        .insert("x-dyno-stream", HeaderValue::from_static(mode));
    resp
}

pub(crate) async fn record_strategy_run(state: &ProxyState, ctx: &RouteCtx, res: &DagExecutionResult) {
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
    state.odometer.record(
        res.total_prompt_tokens as u64,
        res.total_completion_tokens as u64,
        if res.model_used.is_empty() {
            &ctx.meta.model
        } else {
            &res.model_used
        },
        &ctx.rig_label,
        Some(&res.strategy_id),
    );
    if let Some(ref tel) = ctx.pipeline {
        state.odometer.record_pipeline_metrics(
            tel.avoided_upstream_calls,
            tel.expanded_output_bytes,
            tel.prompt_tokens_trimmed,
            tel.prefix_tokens_preserved as u64,
        );
    }
    record_live_event(
        state,
        LiveRouteEvent {
            seq: ctx.seq,
            timestamp: Utc::now().to_rfc3339(),
            domain: ctx.domain.clone(),
            strategy_id: res.strategy_id.clone(),
            match_reason: ctx.match_reason.clone(),
            nodes_run: res
                .nodes
                .iter()
                .filter(|n| !n.skipped)
                .map(|n| format!("{}({})", n.op, n.node_id))
                .collect(),
            escalated: res.escalated,
            branches_cancelled: res.branches_cancelled,
            total_tokens: res.total_completion_tokens,
            wall_ms: res.wall_ms,
            prompt_preview: ctx.prompt_preview.clone(),
            answer_preview: res.content.chars().take(90).collect(),
            pipeline: ctx.pipeline.clone(),
        },
    )
    .await;
}

pub(crate) async fn record_passthrough_run(state: &ProxyState, ctx: &RouteCtx, out: &CallOutcome) {
    state.odometer.record(
        out.prompt_tokens as u64,
        out.completion_tokens as u64,
        if out.model_used.is_empty() {
            &ctx.meta.model
        } else {
            &out.model_used
        },
        &ctx.rig_label,
        Some("passthrough"),
    );
    if let Some(ref tel) = ctx.pipeline {
        state.odometer.record_pipeline_metrics(
            tel.avoided_upstream_calls,
            tel.expanded_output_bytes,
            tel.prompt_tokens_trimmed,
            tel.prefix_tokens_preserved as u64,
        );
    }
    record_live_event(
        state,
        LiveRouteEvent {
            seq: ctx.seq,
            timestamp: Utc::now().to_rfc3339(),
            domain: ctx.domain.clone(),
            strategy_id: "passthrough".into(),
            match_reason: ctx.match_reason.clone(),
            nodes_run: vec!["passthrough".into()],
            escalated: false,
            branches_cancelled: 0,
            total_tokens: out.completion_tokens,
            wall_ms: out.wall_ms,
            prompt_preview: ctx.prompt_preview.clone(),
            answer_preview: out.content.chars().take(90).collect(),
            pipeline: ctx.pipeline.clone(),
        },
    )
    .await;
}

/// True incremental passthrough to rig `rig_index` (0 = primary): every upstream delta is forwarded the moment it arrives.
pub(crate) async fn stream_passthrough_live(
    state: ProxyState,
    req: ChatCompletionRequest,
    ctx: RouteCtx,
    fg_guard: ForegroundGuard,
    rig_index: usize,
) -> Response {
    let cancel = CancellationToken::new();
    let cancel_on_drop = cancel.clone().drop_guard();
    let (tx, rx) = mpsc::unbounded_channel();
    let meta = ctx.meta.clone();
    let task = tokio::spawn(async move {
        let outcome = state
            .upstream
            .call_chat_streaming_on(
                state.upstream.endpoint_at(rig_index),
                Some(&req.model),
                req.messages.clone(),
                &passthrough_params(&req),
                req.tools.as_ref(),
                req.tool_choice.as_ref(),
                None,
                cancel,
                Some(&tx),
            )
            .await;
        drop(tx);
        let out = outcome.map_err(|e| e.to_string())?;
        record_passthrough_run(&state, &ctx, &out).await;
        Ok(StreamFinal {
            usage: usage_of(out.prompt_tokens, out.completion_tokens),
            finish_reason: out.finish_reason,
        })
    });
    live_response(meta, rx, task, cancel_on_drop, fg_guard, "passthrough", "upstream_error").await
}

/// True incremental streaming for a strategy whose output is one terminal `chat_call`.
pub(crate) async fn stream_strategy_live(
    state: ProxyState,
    manifest: StrategyManifest,
    frames: Arc<FrameCatalog>,
    manifests: Arc<BTreeMap<String, StrategyManifest>>,
    req: ChatCompletionRequest,
    ctx: RouteCtx,
    fg_guard: ForegroundGuard,
) -> Response {
    let cancel = CancellationToken::new();
    let cancel_on_drop = cancel.clone().drop_guard();
    let (tx, rx) = mpsc::unbounded_channel();
    let meta = ctx.meta.clone();
    let strategy_id = manifest.id.clone();
    let task = tokio::spawn(async move {
        let res = execute_strategy_dag_streaming(
            &manifest,
            frames,
            manifests,
            state.upstream.clone(),
            &req,
            tx,
            cancel,
        )
        .await
        .map_err(|e| e.to_string())?;
        record_strategy_run(&state, &ctx, &res).await;
        Ok(StreamFinal {
            usage: usage_of(res.total_prompt_tokens, res.total_completion_tokens),
            finish_reason: res.finish_reason,
        })
    });
    live_response(meta, rx, task, cancel_on_drop, fg_guard, &strategy_id, "dyno_dag_error").await
}

/// Token and wall-time totals are unknown when a live stream's headers go out; they arrive in the
/// closing chunk's `usage` instead.
async fn live_response(
    meta: ChunkMeta,
    rx: UnboundedReceiver<StreamDelta>,
    task: StreamTask,
    cancel_on_drop: DropGuard,
    fg_guard: ForegroundGuard,
    strategy_id: &str,
    error_kind: &str,
) -> Response {
    match live_sse_with_guard(meta, rx, task, cancel_on_drop, fg_guard).await {
        Ok(resp) => {
            let mut resp = mark_stream_mode(resp, "live");
            if let Ok(v) = HeaderValue::from_str(strategy_id) {
                resp.headers_mut().insert("x-dyno-strategy", v);
            }
            resp
        }
        Err(message) => gateway_error(&message, error_kind),
    }
}
