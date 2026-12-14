//! Per-request response plumbing for the smart proxy's chat route: the shared routing context,
//! live-event recording, and the two live (incremental) SSE responders.

use crate::dag::{execute_strategy_dag_streaming, DagExecutionResult};
use crate::openai::{
    indexed_tool_calls, CallOutcome, ChatCompletionRequest, ChatMessage, StreamDelta, Usage,
};
use crate::pipeline::agent_guard::AgentGuardState;
use crate::pipeline::model_rescue::{
    build_loop_recovery_prompt, rescue_text_tool_calls, LoopBreaker,
};
use crate::pipeline::tool_firewall::{
    build_tool_repair_prompt, CompiledToolRegistry, ToolGroundingContext,
};
use crate::pipeline::PipelineTelemetry;
use crate::proxy::{record_live_event, ForegroundGuard, LiveRouteEvent, ProxyState};
use crate::proxy_z100::{
    resolve_internal_z100_for_dag, resolve_internal_z100_tool_calls, strip_internal_calls,
    z100_loop_session,
};
use crate::schema::{CallParams, FrameCatalog, StrategyManifest};
use crate::sse::{live_sse_with_guard, ChunkMeta, StreamFinal, StreamTask};
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use chrono::Utc;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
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
        extra: BTreeMap::new(),
    }
}

/// Preserves provider cache/reasoning usage metadata (`prompt_tokens_details.cached_tokens`,
/// `cache_read_input_tokens`, `cache_creation_input_tokens`, etc.) from a `CallOutcome`.
pub(crate) fn usage_of_outcome(out: &CallOutcome) -> Usage {
    Usage {
        prompt_tokens: out.prompt_tokens,
        completion_tokens: out.completion_tokens,
        total_tokens: out.prompt_tokens + out.completion_tokens,
        extra: out.usage_extra.clone(),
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

/// Enforces Wave-2B `AgentGuardState` (`Z113`, `A15`, `Z97`, `Z114`) inside a live streaming task
/// right after `Z22b` validates `tool_calls`, BEFORE emitting `StreamDelta::ToolCalls` to the client!
#[allow(clippy::too_many_arguments)]
async fn enforce_stream_agent_guard(
    state: &ProxyState,
    session_key: Option<&str>,
    ephemeral_guard: &mut Option<AgentGuardState>,
    tool_calls: &mut Option<Value>,
    content: &mut String,
    finish_reason: &mut String,
    client_tx: &UnboundedSender<StreamDelta>,
) -> Option<String> {
    if tool_calls.is_none() {
        return None;
    }
    let rep = if let Some(sid) = session_key {
        state
            .pipeline_sessions
            .enforce_session_guard(sid, tool_calls)
            .await
    } else if let Some(ref mut g) = ephemeral_guard {
        g.enforce_tool_calls(tool_calls)
    } else {
        return None;
    };
    if rep.blocked {
        *tool_calls = None;
        *finish_reason = "stop".into();
        let notice = format!(
            "[LocalDyno Agent Guard blocked tool call: {}]",
            rep.violations.join("; ")
        );
        let _ = client_tx.send(StreamDelta::Content(notice.clone()));
        if content.trim().is_empty() {
            *content = notice;
        }
        return Some("blocked".into());
    }
    if rep.secrets_materialized > 0 {
        Some("materialized_trusted".into())
    } else {
        Some("pass".into())
    }
}

/// Shared streaming Z22b Tool-Contract Schema Firewall + Wave-2B Agent Guard finalizer:
/// Runs after upstream completes (text/reasoning deltas already streamed live, raw `tool_calls`
/// deltas were withheld). Validates/repairs `tool_calls`, executes at most 1 bounded repair retry
/// on invalid schemas, enforces `Z113`+`A15`+`Z97`+`Z114`, and **fails closed** on any violation.
#[allow(clippy::too_many_arguments)]
async fn finalize_streamed_tool_firewall(
    state: &ProxyState,
    rig_index: usize,
    req: &ChatCompletionRequest,
    fw: &CompiledToolRegistry,
    grounding_context: Option<&ToolGroundingContext>,
    session_key: Option<&str>,
    ephemeral_guard: &mut Option<AgentGuardState>,
    tool_calls: &mut Option<Value>,
    content: &mut String,
    finish_reason: &mut String,
    prompt_tokens: &mut u32,
    completion_tokens: &mut u32,
    wall_ms: &mut u64,
    client_tx: &UnboundedSender<StreamDelta>,
    cancel: &CancellationToken,
    strip_z100: bool,
) -> (String, Option<String>) {
    // Run Qwen/Inkling XML tool-call rescue + DeepSeek CJK key repair + GLM tool_choice=none BEFORE Z22b!
    let rescue_rep = rescue_text_tool_calls(
        content,
        tool_calls,
        req.tools.as_ref(),
        req.tool_choice.as_ref(),
    );
    if rescue_rep.rescued_count > 0 {
        *finish_reason = "tool_calls".into();
    } else if rescue_rep.stripped_for_tool_choice_none {
        *finish_reason = "stop".into();
    }

    let rep = fw.audit_and_repair_with_grounding(tool_calls, grounding_context);
    if rep.status != "invalid" {
        let guard_st = enforce_stream_agent_guard(
            state,
            session_key,
            ephemeral_guard,
            tool_calls,
            content,
            finish_reason,
            client_tx,
        )
        .await;
        if let Some(ref calls) = tool_calls {
            let _ = client_tx.send(StreamDelta::ToolCalls(indexed_tool_calls(calls)));
        }
        return (rep.status, guard_st);
    }

    // Bounded 1-shot corrective retry with exact schema/grounding diagnostics.
    let mut retry_msgs = req.messages.clone();
    retry_msgs.push(ChatMessage::text("user", build_tool_repair_prompt(&rep.violations)));
    if let Ok(retry_out) = state
        .upstream
        .call_chat_streaming_on(
            state.upstream.endpoint_at(rig_index),
            Some(&req.model),
            retry_msgs,
            &passthrough_params(req),
            req.tools.as_ref(),
            req.tool_choice.as_ref(),
            None,
            cancel.clone(),
            None,
        )
        .await
    {
        *prompt_tokens = prompt_tokens.saturating_add(retry_out.prompt_tokens);
        *completion_tokens = completion_tokens.saturating_add(retry_out.completion_tokens);
        *wall_ms = wall_ms.saturating_add(retry_out.wall_ms);
        let mut retry_calls = retry_out.tool_calls;
        let rep2 = fw.audit_and_repair_with_grounding(&mut retry_calls, grounding_context);
        if rep2.violations.is_empty() {
            *tool_calls = retry_calls;
            // The retry does not see the Z100 loop's answers and may re-ask for the synthetic tool.
            if strip_z100 {
                strip_internal_calls(content, tool_calls, finish_reason, Some(client_tx));
            }
            let guard_st = enforce_stream_agent_guard(
                state,
                session_key,
                ephemeral_guard,
                tool_calls,
                content,
                finish_reason,
                client_tx,
            )
            .await;
            if let Some(ref calls) = tool_calls {
                let _ = client_tx.send(StreamDelta::ToolCalls(indexed_tool_calls(calls)));
                *finish_reason = "tool_calls".into();
                return ("retried_pass".into(), guard_st);
            }
            if guard_st.as_deref() == Some("blocked") {
                return ("retried_pass".into(), guard_st);
            }
            // Retry turned into a clean text refusal — preserve it!
            if !retry_out.content.is_empty() {
                let _ = client_tx.send(StreamDelta::Content(retry_out.content.clone()));
                *content = retry_out.content;
            }
            *finish_reason = "stop".into();
            return ("refusal_preserved".into(), guard_st);
        }

        // Fail closed after retry still invalid.
        *tool_calls = None;
        *finish_reason = "stop".into();
        let notice = format!(
            "[LocalDyno Z22b Tool Firewall blocked invalid tool call after bounded retry: {}]",
            rep2.violations.join("; ")
        );
        let _ = client_tx.send(StreamDelta::Content(notice.clone()));
        if content.trim().is_empty() {
            *content = notice;
        }
        return ("blocked_invalid".into(), None);
    }

    // Fail closed if corrective retry call itself failed.
    *tool_calls = None;
    *finish_reason = "stop".into();
    let notice = format!(
        "[LocalDyno Z22b Tool Firewall blocked invalid tool call (repair retry failed): {}]",
        rep.violations.join("; ")
    );
    let _ = client_tx.send(StreamDelta::Content(notice.clone()));
    if content.trim().is_empty() {
        *content = notice;
    }
    ("blocked_invalid".into(), None)
}

struct StreamGuardResult {
    loop_reason: Option<String>,
    content_emitted: bool,
}

/// Applies shared anti-loop recovery parameters across streaming and non-streaming loop retries:
/// disables `chat_template_kwargs.thinking` / `enable_thinking` when explicitly enabled (omitting
/// conflicting `reasoning_effort` so TensorFold never returns HTTP 400), otherwise lowers
/// `reasoning_effort` to `"low"`, and ensures `presence_penalty` is at least `0.3`.
pub(crate) fn apply_loop_recovery_params(params: &mut CallParams) {
    let mut disabled_ctk_thinking = false;
    if let Some(Value::Object(map)) = params.extra.get_mut("chat_template_kwargs") {
        if map.get("thinking") == Some(&Value::Bool(true)) {
            map.insert("thinking".into(), Value::Bool(false));
            disabled_ctk_thinking = true;
        }
        if map.get("enable_thinking") == Some(&Value::Bool(true)) {
            map.insert("enable_thinking".into(), Value::Bool(false));
            disabled_ctk_thinking = true;
        }
        if map.get("thinking") == Some(&Value::Bool(false))
            || map.get("enable_thinking") == Some(&Value::Bool(false))
        {
            disabled_ctk_thinking = true;
        }
    }
    if disabled_ctk_thinking {
        params.reasoning_effort = None;
    } else {
        params.reasoning_effort = Some("low".into());
    }
    let needs_penalty = params
        .extra
        .get("presence_penalty")
        .and_then(|v| v.as_f64())
        .map(|v| v <= 0.0)
        .unwrap_or(true);
    if needs_penalty {
        params.extra.insert("presence_penalty".into(), json!(0.3));
    }
}

/// Spawns a lightweight filter that forwards `Reasoning` and `Content` deltas immediately for live
/// TTFT while:
/// 1. Monitoring live deltas with `LoopBreaker` (DeepSeek procedural thinking loops, GLM char runs,
///    and optional reasoning-token cap) — cancelling `upstream_cancel` immediately on loop detection!
/// 2. Withholding raw `ToolCalls` deltas when `hold_tools == true` until `Z22b` + Agent Guard
///    validate & release them atomically.
fn spawn_stream_guard_filter(
    client_tx: UnboundedSender<StreamDelta>,
    upstream_cancel: CancellationToken,
    hold_tools: bool,
    max_reasoning_tokens: Option<u32>,
) -> (
    UnboundedSender<StreamDelta>,
    tokio::task::JoinHandle<StreamGuardResult>,
) {
    let (up_tx, mut up_rx) = mpsc::unbounded_channel();
    let pump = tokio::spawn(async move {
        let mut breaker = LoopBreaker::new(max_reasoning_tokens);
        let mut loop_reason: Option<String> = None;
        let mut content_emitted = false;
        while let Some(delta) = up_rx.recv().await {
            match delta {
                StreamDelta::Reasoning(ref s) => {
                    if let Some(reason) = breaker.push_delta(s, true) {
                        loop_reason = Some(reason);
                        upstream_cancel.cancel();
                        break;
                    }
                    if client_tx.send(delta).is_err() {
                        break;
                    }
                }
                StreamDelta::Content(ref s) => {
                    if let Some(reason) = breaker.push_delta(s, false) {
                        loop_reason = Some(reason);
                        upstream_cancel.cancel();
                        break;
                    }
                    let has_text = !s.is_empty();
                    if client_tx.send(delta).is_err() {
                        break;
                    }
                    if has_text {
                        content_emitted = true;
                    }
                }
                StreamDelta::ToolCalls(_) => {
                    if !hold_tools && client_tx.send(delta).is_err() {
                        break;
                    }
                }
            }
        }
        StreamGuardResult {
            loop_reason,
            content_emitted,
        }
    });
    (up_tx, pump)
}

/// Runs 1 bounded detoxed retry when `LoopBreaker` aborts a runaway DeepSeek/GLM thinking loop.
async fn run_stream_loop_recovery(
    state: &ProxyState,
    rig_index: usize,
    req: &ChatCompletionRequest,
    reason: &str,
    cancel: CancellationToken,
) -> Option<CallOutcome> {
    let mut retry_msgs = req.messages.clone();
    retry_msgs.push(ChatMessage::text("user", build_loop_recovery_prompt(reason)));
    let mut params = passthrough_params(req);
    apply_loop_recovery_params(&mut params);
    state
        .upstream
        .call_chat_streaming_on(
            state.upstream.endpoint_at(rig_index),
            Some(&req.model),
            retry_msgs,
            &params,
            req.tools.as_ref(),
            req.tool_choice.as_ref(),
            None,
            cancel,
            None,
        )
        .await
        .ok()
}

/// True incremental passthrough to rig `rig_index` (0 = primary): every upstream text/reasoning
/// delta is forwarded the moment it arrives. When `bypass == true`, all proxy stream guards
/// (`LoopBreaker`, `Z22b`, `AgentGuard`, `Z100`) are bypassed so baseline A/B controls stay clean.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn stream_passthrough_live(
    state: ProxyState,
    req: ChatCompletionRequest,
    mut ctx: RouteCtx,
    fg_guard: ForegroundGuard,
    rig_index: usize,
    bypass: bool,
    tool_firewall: Option<CompiledToolRegistry>,
    grounding_context: Option<ToolGroundingContext>,
    guard_session_key: Option<String>,
    mut ephemeral_guard: Option<AgentGuardState>,
    max_reasoning_tokens: Option<u32>,
) -> Response {
    let cancel = CancellationToken::new();
    let cancel_on_drop = cancel.clone().drop_guard();
    let (client_tx, client_rx) = mpsc::unbounded_channel();
    let meta = ctx.meta.clone();
    let fw_armed = !bypass && tool_firewall.is_some();
    let guard_armed = !bypass && (fw_armed || guard_session_key.is_some() || ephemeral_guard.is_some());
    let task = tokio::spawn(async move {
        if bypass {
            let mut out = state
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
                    Some(&client_tx),
                )
                .await
                .map_err(|e| e.to_string())?;
            drop(client_tx);
            record_passthrough_run(&state, &ctx, &out).await;
            return Ok(StreamFinal {
                usage: usage_of_outcome(&out),
                finish_reason: std::mem::take(&mut out.finish_reason),
            });
        }

        let up_cancel = cancel.child_token();
        let (up_tx, pump) = spawn_stream_guard_filter(
            client_tx.clone(),
            up_cancel.clone(),
            guard_armed,
            max_reasoning_tokens,
        );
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
                up_cancel,
                Some(&up_tx),
            )
            .await;
        drop(up_tx);
        let guard_res = pump.await.ok().unwrap_or(StreamGuardResult {
            loop_reason: None,
            content_emitted: false,
        });
        let mut out = outcome.map_err(|e| e.to_string())?;

        // If a runaway repetition loop tripped BEFORE any Content delta was streamed to the client
        // (e.g. during Reasoning), recover cleanly with 1 bounded detoxed retry.
        // If Content was already streamed, abort cleanly without splicing a second answer onto it!
        if let Some(ref reason) = guard_res.loop_reason {
            if !guard_res.content_emitted {
                if let Some(rec) =
                    run_stream_loop_recovery(&state, rig_index, &req, reason, cancel.clone()).await
                {
                    out.prompt_tokens = out.prompt_tokens.saturating_add(rec.prompt_tokens);
                    out.completion_tokens = out.completion_tokens.saturating_add(rec.completion_tokens);
                    out.wall_ms = out.wall_ms.saturating_add(rec.wall_ms);
                    out.content = rec.content;
                    out.tool_calls = rec.tool_calls;
                    out.finish_reason = rec.finish_reason;
                    if !out.content.is_empty() {
                        let _ = client_tx.send(StreamDelta::Content(out.content.clone()));
                    }
                    if let Some(ref mut tel) = ctx.pipeline {
                        tel.model_rescue_status = Some("loop_broken_retried".into());
                    }
                }
            } else {
                out.finish_reason = "stop".into();
                if let Some(ref mut tel) = ctx.pipeline {
                    tel.model_rescue_status = Some("loop_broken_aborted".into());
                }
            }
        }

        // Transparent Z100 loop: synthetic tool deltas stay held; follow-up text streams live, and
        // the loop breaker can cancel a runaway follow-up round.
        let z100_sid = ctx.pipeline.as_ref().and_then(z100_loop_session);
        if let Some(ref sid) = z100_sid {
            let z_cancel = cancel.child_token();
            let (z_tx, z_pump) =
                spawn_stream_guard_filter(client_tx.clone(), z_cancel.clone(), true, max_reasoning_tokens);
            let rep = resolve_internal_z100_tool_calls(
                &state,
                rig_index,
                &req,
                sid,
                &mut out,
                Some(&z_tx),
                &z_cancel,
            )
            .await;
            drop(z_tx);
            let _ = z_pump.await;
            if let Some(ref mut tel) = ctx.pipeline {
                rep.apply(tel);
            }
        }

        if let Some(ref fw) = tool_firewall {
            let (status, guard_st) = finalize_streamed_tool_firewall(
                &state,
                rig_index,
                &req,
                fw,
                grounding_context.as_ref(),
                guard_session_key.as_deref(),
                &mut ephemeral_guard,
                &mut out.tool_calls,
                &mut out.content,
                &mut out.finish_reason,
                &mut out.prompt_tokens,
                &mut out.completion_tokens,
                &mut out.wall_ms,
                &client_tx,
                &cancel,
                z100_sid.is_some(),
            )
            .await;
            if let Some(ref mut tel) = ctx.pipeline {
                tel.tool_firewall_status = Some(status);
                if guard_st.is_some() {
                    tel.agent_guard_status = guard_st;
                }
            }
        } else if guard_armed && out.tool_calls.is_some() {
            let guard_st = enforce_stream_agent_guard(
                &state,
                guard_session_key.as_deref(),
                &mut ephemeral_guard,
                &mut out.tool_calls,
                &mut out.content,
                &mut out.finish_reason,
                &client_tx,
            )
            .await;
            if let Some(ref calls) = out.tool_calls {
                let _ = client_tx.send(StreamDelta::ToolCalls(indexed_tool_calls(calls)));
            }
            if let Some(ref mut tel) = ctx.pipeline {
                if guard_st.is_some() {
                    tel.agent_guard_status = guard_st;
                }
            }
        } else if req.tool_choice.as_ref().and_then(|v| v.as_str()) == Some("none") {
            let _ = rescue_text_tool_calls(
                &mut out.content,
                &mut out.tool_calls,
                req.tools.as_ref(),
                req.tool_choice.as_ref(),
            );
        }
        drop(client_tx);
        record_passthrough_run(&state, &ctx, &out).await;
        Ok(StreamFinal {
            usage: usage_of_outcome(&out),
            finish_reason: std::mem::take(&mut out.finish_reason),
        })
    });
    let mut resp = live_response(
        meta,
        client_rx,
        task,
        cancel_on_drop,
        fg_guard,
        "passthrough",
        "upstream_error",
    )
    .await;
    if fw_armed {
        resp.headers_mut().insert(
            "x-localdyno-tool-firewall",
            HeaderValue::from_static("streaming_guarded"),
        );
    }
    resp
}

/// True incremental streaming for a strategy whose output is one terminal `chat_call`.
/// Also enforces fail-closed streaming `Z22b` Tool Schema Firewall whenever `tool_firewall` is armed.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn stream_strategy_live(
    state: ProxyState,
    manifest: StrategyManifest,
    frames: Arc<FrameCatalog>,
    manifests: Arc<BTreeMap<String, StrategyManifest>>,
    req: ChatCompletionRequest,
    mut ctx: RouteCtx,
    fg_guard: ForegroundGuard,
    tool_firewall: Option<CompiledToolRegistry>,
    grounding_context: Option<ToolGroundingContext>,
    guard_session_key: Option<String>,
    mut ephemeral_guard: Option<AgentGuardState>,
) -> Response {
    let cancel = CancellationToken::new();
    let cancel_on_drop = cancel.clone().drop_guard();
    let (client_tx, client_rx) = mpsc::unbounded_channel();
    let meta = ctx.meta.clone();
    let strategy_id = manifest.id.clone();
    let fw_armed = tool_firewall.is_some();
    let guard_armed = fw_armed || guard_session_key.is_some() || ephemeral_guard.is_some();
    let task = tokio::spawn(async move {
        let mut res = if guard_armed {
            let up_cancel = cancel.child_token();
            let (up_tx, pump) = spawn_stream_guard_filter(
                client_tx.clone(),
                up_cancel.clone(),
                true,
                None,
            );
            let mut res = execute_strategy_dag_streaming(
                &manifest,
                frames,
                manifests,
                state.upstream.clone(),
                &req,
                up_tx,
                up_cancel,
            )
            .await
            .map_err(|e| e.to_string())?;
            let _ = pump.await;
            let z100_sid = ctx.pipeline.as_ref().and_then(z100_loop_session);
            if let Some(ref sid) = z100_sid {
                let z_cancel = cancel.child_token();
                let (z_tx, z_pump) =
                    spawn_stream_guard_filter(client_tx.clone(), z_cancel.clone(), true, None);
                let rep =
                    resolve_internal_z100_for_dag(&state, &req, sid, &mut res, Some(&z_tx), &z_cancel)
                        .await;
                drop(z_tx);
                let _ = z_pump.await;
                if let Some(ref mut tel) = ctx.pipeline {
                    rep.apply(tel);
                }
            }
            if let Some(ref fw) = tool_firewall {
                let (status, guard_st) = finalize_streamed_tool_firewall(
                    &state,
                    0,
                    &req,
                    fw,
                    grounding_context.as_ref(),
                    guard_session_key.as_deref(),
                    &mut ephemeral_guard,
                    &mut res.tool_calls,
                    &mut res.content,
                    &mut res.finish_reason,
                    &mut res.total_prompt_tokens,
                    &mut res.total_completion_tokens,
                    &mut res.wall_ms,
                    &client_tx,
                    &cancel,
                    z100_sid.is_some(),
                )
                .await;
                if let Some(ref mut tel) = ctx.pipeline {
                    tel.tool_firewall_status = Some(status);
                    if guard_st.is_some() {
                        tel.agent_guard_status = guard_st;
                    }
                }
            } else if res.tool_calls.is_some() {
                let guard_st = enforce_stream_agent_guard(
                    &state,
                    guard_session_key.as_deref(),
                    &mut ephemeral_guard,
                    &mut res.tool_calls,
                    &mut res.content,
                    &mut res.finish_reason,
                    &client_tx,
                )
                .await;
                if let Some(ref calls) = res.tool_calls {
                    let _ = client_tx.send(StreamDelta::ToolCalls(indexed_tool_calls(calls)));
                }
                if let Some(ref mut tel) = ctx.pipeline {
                    if guard_st.is_some() {
                        tel.agent_guard_status = guard_st;
                    }
                }
            }
            drop(client_tx);
            res
        } else {
            execute_strategy_dag_streaming(
                &manifest,
                frames,
                manifests,
                state.upstream.clone(),
                &req,
                client_tx,
                cancel,
            )
            .await
            .map_err(|e| e.to_string())?
        };
        record_strategy_run(&state, &ctx, &res).await;
        Ok(StreamFinal {
            usage: usage_of(res.total_prompt_tokens, res.total_completion_tokens),
            finish_reason: std::mem::take(&mut res.finish_reason),
        })
    });
    let mut resp = live_response(
        meta,
        client_rx,
        task,
        cancel_on_drop,
        fg_guard,
        &strategy_id,
        "dyno_dag_error",
    )
    .await;
    if fw_armed {
        resp.headers_mut().insert(
            "x-localdyno-tool-firewall",
            HeaderValue::from_static("streaming_guarded"),
        );
    }
    resp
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
