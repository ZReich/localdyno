//! Per-request response plumbing for the smart proxy's chat route: the shared routing context,
//! live-event recording, and the two live (incremental) SSE responders.

use crate::dag::{
    execute_strategy_dag_streaming_with_policy, terminal_chat_call_routing, DagExecutionResult,
};
use crate::openai::{
    extract_upstream_cached_tokens, extract_upstream_reasoning_tokens, indexed_tool_calls,
    merge_usage_extra, CallOutcome, ChatCompletionRequest, ChatMessage, StreamDelta,
    UpstreamApiError, Usage,
};
use crate::pipeline::agent_guard::AgentGuardState;
use crate::pipeline::empty_tool_rescue::{
    build_t4_continuation_messages, evaluate_empty_tool_rescue, has_non_empty_tool_calls,
    EmptyToolRescueContext, EmptyToolRescuePlan,
};
use crate::pipeline::exec_feedback::{
    audit_assistant_response, build_exec_feedback_repair_prompt, build_exec_feedback_stream_warning,
    ToolExecObservation,
};
use crate::pipeline::model_rescue::{
    build_loop_recovery_messages, rescue_text_tool_calls, LoopBreaker,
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
use std::time::Instant;
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio_util::sync::{CancellationToken, DropGuard};

/// Per-request routing facts shared by the JSON, buffered-SSE, and live-SSE response paths.
pub(crate) struct RouteCtx {
    /// Live-event id, taken from the request counter when the request was admitted.
    pub(crate) seq: u64,
    /// Monotonic request start timestamp for `proxy_overhead_ms` measurement.
    pub(crate) req_started_at: Instant,
    /// Count of bounded Z22b corrective retries executed for this request.
    pub(crate) z22b_retry_count: u8,
    /// `true` when `Z22b` deterministically repaired an OMP `edit` `@@:` DSL payload (duplicate
    /// `"input"` join or unambiguous single-file `@@:open <path>` prepend).
    pub(crate) dsl_repaired: bool,
    /// Bounded sticky failed-test escalation turn (`1` = immediate failure turn, `2` = sticky 2nd
    /// turn, `0` = not sticky-escalated).
    pub(crate) sticky_escalation_turns: u8,
    pub(crate) meta: ChunkMeta,
    pub(crate) domain: String,
    pub(crate) match_reason: String,
    pub(crate) rig_label: String,
    pub(crate) prompt_preview: String,
    pub(crate) effort_action: Option<String>,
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
    passthrough_params_with_bypass(req, false)
}

pub(crate) fn passthrough_params_with_bypass(
    req: &ChatCompletionRequest,
    bypass_provider_routing: bool,
) -> CallParams {
    CallParams {
        reasoning_effort: req.reasoning_effort.clone(),
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_tokens,
        seed: req.seed,
        extra: req.extra.clone(),
        bypass_provider_routing,
    }
}

pub(crate) fn gateway_error(message: &str, kind: &str) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        Json(json!({ "error": { "message": message, "type": kind } })),
    )
        .into_response()
}

pub(crate) fn gateway_error_from(err: &UpstreamApiError, fallback_kind: &str) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        Json(err.to_error_json(fallback_kind)),
    )
        .into_response()
}

pub(crate) fn gateway_error_anyhow(err: &anyhow::Error, fallback_kind: &str) -> Response {
    gateway_error_from(&UpstreamApiError::from_anyhow(err), fallback_kind)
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
    let ts_now = Utc::now().to_rfc3339();
    let effort_escalated = ctx
        .effort_action
        .as_deref()
        .is_some_and(|a| a.starts_with("escalated="));
    let total_tok = res
        .total_prompt_tokens
        .saturating_add(res.total_completion_tokens);
    record_live_event(
        state,
        LiveRouteEvent {
            seq: ctx.seq,
            timestamp: ts_now.clone(),
            ts: ts_now,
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
            effort_escalated,
            branches_cancelled: res.branches_cancelled,
            total_tokens: res.total_completion_tokens,
            tokens: if total_tok > 0 {
                total_tok
            } else {
                res.total_completion_tokens
            },
            upstream_prompt_tokens: res.total_prompt_tokens,
            upstream_cached_tokens: res.total_cached_tokens,
            upstream_completion_tokens: res.total_completion_tokens,
            upstream_reasoning_tokens: res.total_reasoning_tokens,
            upstream_cache_hit: res.total_cached_tokens > 0,
            wall_ms: res.wall_ms,
            proxy_overhead_ms: (ctx.req_started_at.elapsed().as_millis() as u64)
                .saturating_sub(res.wall_ms),
            z22b_retry_count: ctx.z22b_retry_count,
            dsl_repaired: ctx.dsl_repaired,
            sticky_escalation_turns: ctx.sticky_escalation_turns,
            prompt_preview: ctx.prompt_preview.clone(),
            answer_preview: res.content.chars().take(90).collect(),
            effort_action: ctx.effort_action.clone(),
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
    let ts_now = Utc::now().to_rfc3339();
    let effort_escalated = ctx
        .effort_action
        .as_deref()
        .is_some_and(|a| a.starts_with("escalated="));
    let cached_tok = extract_upstream_cached_tokens(&out.usage_extra);
    let reasoning_tok = extract_upstream_reasoning_tokens(&out.usage_extra)
        .unwrap_or(out.reasoning_tokens);
    let total_tok = out.prompt_tokens.saturating_add(out.completion_tokens);
    record_live_event(
        state,
        LiveRouteEvent {
            seq: ctx.seq,
            timestamp: ts_now.clone(),
            ts: ts_now,
            domain: ctx.domain.clone(),
            strategy_id: "passthrough".into(),
            match_reason: ctx.match_reason.clone(),
            nodes_run: vec!["passthrough".into()],
            escalated: false,
            effort_escalated,
            branches_cancelled: 0,
            total_tokens: out.completion_tokens,
            tokens: if total_tok > 0 {
                total_tok
            } else {
                out.completion_tokens
            },
            upstream_prompt_tokens: out.prompt_tokens,
            upstream_cached_tokens: cached_tok,
            upstream_completion_tokens: out.completion_tokens,
            upstream_reasoning_tokens: reasoning_tok,
            upstream_cache_hit: cached_tok > 0,
            wall_ms: out.wall_ms,
            proxy_overhead_ms: (ctx.req_started_at.elapsed().as_millis() as u64)
                .saturating_sub(out.wall_ms),
            z22b_retry_count: ctx.z22b_retry_count,
            dsl_repaired: ctx.dsl_repaired,
            sticky_escalation_turns: ctx.sticky_escalation_turns,
            prompt_preview: ctx.prompt_preview.clone(),
            answer_preview: out.content.chars().take(90).collect(),
            effort_action: ctx.effort_action.clone(),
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
    reasoning: &mut String,
    finish_reason: &mut String,
    prompt_tokens: &mut u32,
    completion_tokens: &mut u32,
    reasoning_tokens: &mut u32,
    wall_ms: &mut u64,
    usage_extra: &mut BTreeMap<String, Value>,
    z22b_retry_count: &mut u8,
    dsl_repaired: &mut bool,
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
            *dsl_repaired = rep.dsl_repaired;
            let _ = client_tx.send(StreamDelta::ToolCalls(indexed_tool_calls(calls)));
        } else {
            *dsl_repaired = false;
        }
        return (rep.status, guard_st);
    }

    // Bounded 1-shot corrective retry with exact schema/grounding diagnostics.
    *z22b_retry_count = z22b_retry_count.saturating_add(1);
    let mut retry_msgs = req.messages.clone();
    retry_msgs.push(ChatMessage::text("user", build_tool_repair_prompt(&rep.violations)));
    let retry_t0 = Instant::now();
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
        *reasoning_tokens = reasoning_tokens.saturating_add(retry_out.reasoning_tokens);
        *wall_ms = wall_ms.saturating_add(retry_out.wall_ms);
        merge_usage_extra(usage_extra, &retry_out.usage_extra);
        let mut retry_calls = retry_out.tool_calls;
        let rep2 = fw.audit_and_repair_with_grounding(&mut retry_calls, grounding_context);
        if rep2.violations.is_empty() {
            *tool_calls = retry_calls;
            *reasoning = retry_out.reasoning;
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
                *dsl_repaired = rep2.dsl_repaired;
                let _ = client_tx.send(StreamDelta::ToolCalls(indexed_tool_calls(calls)));
                *finish_reason = "tool_calls".into();
                return ("retried_pass".into(), guard_st);
            }
            *dsl_repaired = false;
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

        // v0.6.10 (P0): Never kill headless agent loops (`omp -p`, Claude Code, Codex) with a
        // terminal `finish_reason: "stop"` on non-destructive tool schema errors. Always enforce
        // AgentGuard (initializing a stateless guard even when `--chain` is off!) before passing through.
        let fallback_calls = if fw.can_passthrough_invalid_nondestructive(retry_calls.as_ref(), &rep2) {
            *reasoning = retry_out.reasoning;
            Some((retry_calls, rep2.dsl_repaired))
        } else if fw.can_passthrough_invalid_nondestructive(tool_calls.as_ref(), &rep) {
            Some((tool_calls.clone(), rep.dsl_repaired))
        } else {
            None
        };
        if let Some((passthrough_calls, selected_dsl_repaired)) = fallback_calls {
            *tool_calls = passthrough_calls;
            if strip_z100 {
                strip_internal_calls(content, tool_calls, finish_reason, Some(client_tx));
            }
            let mut stateless_guard = (session_key.is_none() && ephemeral_guard.is_none())
                .then(AgentGuardState::default);
            let guard_ref = if ephemeral_guard.is_some() {
                ephemeral_guard
            } else {
                &mut stateless_guard
            };
            let guard_st = enforce_stream_agent_guard(
                state,
                session_key,
                guard_ref,
                tool_calls,
                content,
                finish_reason,
                client_tx,
            )
            .await;
            if let Some(ref calls) = tool_calls {
                *dsl_repaired = selected_dsl_repaired;
                let _ = client_tx.send(StreamDelta::ToolCalls(indexed_tool_calls(calls)));
                *finish_reason = "tool_calls".into();
                return ("passthrough_invalid_nondestructive".into(), guard_st);
            }
            *dsl_repaired = false;
            return ("blocked_invalid".into(), guard_st);
        }

        // Fail closed after retry still invalid (unknown/external/mutating/grounding/corrupt JSON).
        *dsl_repaired = false;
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
    // Account for failed upstream retry elapsed time so it never inflates `proxy_overhead_ms`.
    *wall_ms = wall_ms.saturating_add(retry_t0.elapsed().as_millis() as u64);

    // Retry transport error: still allow non-terminal passthrough for strictly non-destructive calls.
    if fw.can_passthrough_invalid_nondestructive(tool_calls.as_ref(), &rep) {
        if strip_z100 {
            strip_internal_calls(content, tool_calls, finish_reason, Some(client_tx));
        }
        let mut stateless_guard = (session_key.is_none() && ephemeral_guard.is_none())
            .then(AgentGuardState::default);
        let guard_ref = if ephemeral_guard.is_some() {
            ephemeral_guard
        } else {
            &mut stateless_guard
        };
        let guard_st = enforce_stream_agent_guard(
            state,
            session_key,
            guard_ref,
            tool_calls,
            content,
            finish_reason,
            client_tx,
        )
        .await;
        if let Some(ref calls) = tool_calls {
            *dsl_repaired = rep.dsl_repaired;
            let _ = client_tx.send(StreamDelta::ToolCalls(indexed_tool_calls(calls)));
            *finish_reason = "tool_calls".into();
            return ("passthrough_invalid_nondestructive".into(), guard_st);
        }
        *dsl_repaired = false;
        return ("blocked_invalid".into(), guard_st);
    }

    // Fail closed if corrective retry call itself failed.
    *dsl_repaired = false;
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
    any_delta_emitted: bool,
    content_emitted: bool,
    held_content: String,
    reasoning_tail: String,
}

fn truncate_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

pub(crate) fn extract_user_prompt_for_breaker(req: &ChatCompletionRequest) -> Option<String> {
    // Match `PROMPT_EXCLUSION_CAP_BYTES = 24_576` in `model_rescue.rs`: reserve space for the
    // latest `user` prompt FIRST (up to 8 KiB) so a large 24 KiB `read_file` tool output can
    // never crowd out the user prompt or older tool output, then distribute the remaining
    // budget evenly across up to the 2 most recent `role == "tool"` outputs.
    const TOTAL_BUDGET: usize = 24_576;
    const USER_RESERVE: usize = 8_192;

    let mut parts: Vec<&str> = Vec::new();
    let user_text = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content_as_str())
        .filter(|s| !s.trim().is_empty());
    let tool_texts: Vec<String> = req
        .messages
        .iter()
        .rev()
        .filter(|m| m.role == "tool")
        .take(2)
        .map(|m| m.content_as_str())
        .filter(|s| !s.trim().is_empty())
        .collect();

    let mut used = 0usize;
    if let Some(ref u) = user_text {
        let cap = if tool_texts.is_empty() {
            TOTAL_BUDGET
        } else {
            USER_RESERVE
        };
        let slice = truncate_utf8_prefix(u, cap);
        used = used.saturating_add(slice.len());
        parts.push(slice);
    }
    if !tool_texts.is_empty() {
        let remaining = TOTAL_BUDGET.saturating_sub(used);
        let per_tool = (remaining / tool_texts.len()).max(1);
        for t in &tool_texts {
            parts.push(truncate_utf8_prefix(t, per_tool));
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

/// Returns `true` when an upstream error explicitly indicates the backend (e.g. TensorFold CUDA)
/// does not support `presence_penalty` or `frequency_penalty` (never matches generic 400 value-range
/// errors so a valid backend is never falsely marked unsupported).
pub(crate) fn is_unsupported_penalty_error(err_msg: &str) -> bool {
    let lower = err_msg.to_ascii_lowercase();
    let mentions_penalty =
        lower.contains("presence_penalty") || lower.contains("frequency_penalty");
    if !mentions_penalty {
        return false;
    }
    lower.contains("not supported")
        || lower.contains("unsupported")
        || lower.contains("send 0")
        || lower.contains("leave them out")
        || lower.contains("unknown")
        || lower.contains("unrecognized")
        || lower.contains("extra_forbidden")
        || lower.contains("unexpected")
}

/// Resolves the caller's effective token cap across `max_tokens` and `extra.max_completion_tokens`.
pub(crate) fn effective_max_tokens(req: &ChatCompletionRequest) -> Option<u32> {
    req.max_tokens.or_else(|| {
        req.extra
            .get("max_completion_tokens")
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
    })
}

/// Caps whichever token-budget field the caller used (`max_completion_tokens` vs `max_tokens`)
/// without ever sending both conflicting fields to OpenAI/Z.AI providers!
pub(crate) fn cap_params_max_tokens(params: &mut CallParams, cap: u32) {
    if params.max_tokens.is_none() {
        if let Some(mct) = params
            .extra
            .get("max_completion_tokens")
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
        {
            params
                .extra
                .insert("max_completion_tokens".into(), json!(mct.min(cap)));
            return;
        }
    }
    params.extra.remove("max_completion_tokens");
    params.max_tokens = Some(params.max_tokens.unwrap_or(cap).min(cap));
}

/// Sets whichever token-budget field the caller used (`max_completion_tokens` vs `max_tokens`)
/// to `new_cap` without ever sending both conflicting fields.
pub(crate) fn set_params_max_tokens(params: &mut CallParams, new_cap: u32) {
    if params.max_tokens.is_none() && params.extra.contains_key("max_completion_tokens") {
        params
            .extra
            .insert("max_completion_tokens".into(), json!(new_cap));
    } else {
        params.extra.remove("max_completion_tokens");
        params.max_tokens = Some(new_cap);
    }
}

fn soft_landing_cap_for_req(req: &ChatCompletionRequest) -> Option<u32> {
    // Enable 75% reasoning-budget soft-landing on non-tool reasoning requests with effective budget >= 1024
    // (never cuts off coding-agent tool calls prematurely).
    if req.tools.is_some() {
        None
    } else {
        effective_max_tokens(req)
    }
}

/// Applies shared anti-loop recovery parameters across streaming and non-streaming loop retries:
/// disables `chat_template_kwargs.thinking` / `enable_thinking` when explicitly enabled (omitting
/// conflicting `reasoning_effort` so TensorFold never returns HTTP 400), otherwise lowers
/// `reasoning_effort` to `"low"`, bounds `max_tokens`/`max_completion_tokens` so recovery cannot
/// spiral, and only adds `presence_penalty: 0.3` when `allow_presence_penalty == true` (stripping
/// unsupported penalty params on backends like TensorFold CUDA that reject them with HTTP 400).
pub(crate) fn apply_loop_recovery_params(params: &mut CallParams, allow_presence_penalty: bool) {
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
    cap_params_max_tokens(params, 1_536);
    if allow_presence_penalty {
        let needs_penalty = params
            .extra
            .get("presence_penalty")
            .and_then(|v| v.as_f64())
            .map(|v| v <= 0.0)
            .unwrap_or(true);
        if needs_penalty {
            params.extra.insert("presence_penalty".into(), json!(0.3));
        }
    } else {
        params.extra.remove("presence_penalty");
        params.extra.remove("frequency_penalty");
    }
}

/// Spawns a lightweight filter that forwards `Reasoning` and `Content` deltas immediately for live
/// TTFT while:
/// 1. Monitoring live deltas with `LoopBreaker` (DeepSeek procedural thinking loops, GLM char runs,
///    GLM-5.4 backtrack spirals, 75% reasoning-budget soft-landing, and optional reasoning-token cap)
///    — cancelling `upstream_cancel` immediately on detection!
/// 2. Withholding raw `ToolCalls` deltas when `hold_tools == true` until `Z22b` + Agent Guard
///    validate & release them atomically.
#[allow(clippy::too_many_arguments)]
fn spawn_stream_guard_filter(
    client_tx: UnboundedSender<StreamDelta>,
    upstream_cancel: CancellationToken,
    hold_tools: bool,
    hold_content: bool,
    tools_turn: bool,
    max_reasoning_tokens: Option<u32>,
    soft_landing_max_tokens: Option<u32>,
    user_prompt: Option<String>,
) -> (
    UnboundedSender<StreamDelta>,
    tokio::task::JoinHandle<StreamGuardResult>,
) {
    let (up_tx, mut up_rx) = mpsc::unbounded_channel();
    let pump = tokio::spawn(async move {
        let mut breaker = LoopBreaker::with_context(
            max_reasoning_tokens,
            soft_landing_max_tokens,
            user_prompt.as_deref(),
        )
        .with_tools_turn(tools_turn);
        let mut loop_reason: Option<String> = None;
        let mut any_delta_emitted = false;
        let mut content_emitted = false;
        let mut held_content = String::new();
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
                    any_delta_emitted = true;
                }
                StreamDelta::Content(ref s) => {
                    if let Some(reason) = breaker.push_delta(s, false) {
                        loop_reason = Some(reason);
                        upstream_cancel.cancel();
                        break;
                    }
                    if hold_content {
                        held_content.push_str(s);
                    } else {
                        let has_text = !s.trim().is_empty();
                        if client_tx.send(delta).is_err() {
                            break;
                        }
                        any_delta_emitted = true;
                        if has_text {
                            content_emitted = true;
                        }
                    }
                }
                StreamDelta::ToolCalls(_) => {
                    if !hold_tools {
                        if client_tx.send(delta).is_err() {
                            break;
                        }
                        any_delta_emitted = true;
                    }
                }
            }
        }
        StreamGuardResult {
            loop_reason,
            any_delta_emitted,
            content_emitted,
            held_content,
            reasoning_tail: breaker.reasoning_tail().to_string(),
        }
    });
    (up_tx, pump)
}

struct RecoveryAttempt {
    accepted: Option<CallOutcome>,
    prompt_tokens: u32,
    completion_tokens: u32,
    reasoning_tokens: u32,
    wall_ms: u64,
    usage_extra: BTreeMap<String, Value>,
}

/// Runs 1 bounded detoxed retry / soft-landing finalizer when `LoopBreaker` aborts a runaway
/// thinking loop, backtracking spiral, or 75% reasoning-budget soft-landing.
/// Attaches a secondary `LoopBreaker` (`max_reasoning_tokens = Some(512)`) and caps `max_tokens`
/// so recovery can never spiral. Rejects any secondary-tripped, cancelled, or incomplete recovery
/// before publishing content or tool calls while still preserving incurred token/wall usage.
async fn run_stream_loop_recovery(
    state: &ProxyState,
    rig_index: usize,
    req: &ChatCompletionRequest,
    fresh_kv_only: bool,
    reason: &str,
    reasoning_tail: Option<&str>,
    cancel: CancellationToken,
) -> RecoveryAttempt {
    let mut retry_msgs = if fresh_kv_only {
        req.messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .cloned()
            .into_iter()
            .collect::<Vec<_>>()
    } else {
        req.messages.clone()
    };
    retry_msgs.extend(build_loop_recovery_messages(reason, reasoning_tail));
    let endpoint = state.upstream.endpoint_at(rig_index);
    let mut params = passthrough_params(req);
    let allow_penalties = state.rig_supports_penalties(&endpoint.base_url);
    apply_loop_recovery_params(&mut params, allow_penalties);
    let user_prompt = extract_user_prompt_for_breaker(req);
    let has_tools = has_non_empty_tool_calls(req.tools.as_ref());

    async fn run_one_recovery_call(
        state: &ProxyState,
        rig_index: usize,
        req: &ChatCompletionRequest,
        retry_msgs: Vec<ChatMessage>,
        params: &CallParams,
        user_prompt: Option<String>,
        has_tools: bool,
        cancel: &CancellationToken,
    ) -> (anyhow::Result<CallOutcome>, bool) {
        let rec_cancel = cancel.child_token();
        let (sink_tx, mut sink_rx) = mpsc::unbounded_channel();
        let rec_cancel_watch = rec_cancel.clone();
        let watcher = tokio::spawn(async move {
            let mut secondary_breaker =
                LoopBreaker::with_context(Some(512), None, user_prompt.as_deref())
                    .with_tools_turn(has_tools);
            let mut tripped = false;
            while let Some(delta) = sink_rx.recv().await {
                let hit = match delta {
                    StreamDelta::Reasoning(ref s) => secondary_breaker.push_delta(s, true).is_some(),
                    StreamDelta::Content(ref s) => secondary_breaker.push_delta(s, false).is_some(),
                    StreamDelta::ToolCalls(_) => false,
                };
                if hit {
                    tripped = true;
                    rec_cancel_watch.cancel();
                    break;
                }
            }
            tripped
        });
        let res = state
            .upstream
            .call_chat_streaming_on(
                state.upstream.endpoint_at(rig_index),
                Some(&req.model),
                retry_msgs,
                params,
                req.tools.as_ref(),
                req.tool_choice.as_ref(),
                None,
                rec_cancel,
                Some(&sink_tx),
            )
            .await;
        drop(sink_tx);
        let secondary_tripped = watcher.await.unwrap_or(false);
        (res, secondary_tripped)
    }

    let (mut res, mut secondary_tripped) = run_one_recovery_call(
        state,
        rig_index,
        req,
        retry_msgs.clone(),
        &params,
        user_prompt.clone(),
        has_tools,
        &cancel,
    )
    .await;

    if let Err(ref err) = res {
        let had_penalty = params.extra.contains_key("presence_penalty")
            || params.extra.contains_key("frequency_penalty");
        if had_penalty && !cancel.is_cancelled() && is_unsupported_penalty_error(&err.to_string()) {
            tracing::warn!(
                endpoint = %endpoint.base_url,
                reason = %reason,
                "loop recovery rejected presence/frequency_penalty; remembering rig capability and retrying cleanly"
            );
            state.mark_rig_penalties_unsupported(&endpoint.base_url);
            params.extra.remove("presence_penalty");
            params.extra.remove("frequency_penalty");
            (res, secondary_tripped) = run_one_recovery_call(
                state,
                rig_index,
                req,
                retry_msgs,
                &params,
                user_prompt,
                has_tools,
                &cancel,
            )
            .await;
        }
    }

    let mut rec = match res {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(
                endpoint = %endpoint.base_url,
                reason = %reason,
                error = %err,
                "loop recovery retry failed"
            );
            return RecoveryAttempt {
                accepted: None,
                prompt_tokens: 0,
                completion_tokens: 0,
                reasoning_tokens: 0,
                wall_ms: 0,
                usage_extra: BTreeMap::new(),
            };
        }
    };
    let ptok = rec.prompt_tokens;
    let ctok = rec.completion_tokens;
    let rtok = rec.reasoning_tokens;
    let wall = rec.wall_ms;
    let extra = rec.usage_extra.clone();
    let rejected = secondary_tripped
        || rec.cancelled
        || matches!(rec.finish_reason.as_str(), "cancelled" | "incomplete");
    if rejected {
        rec.tool_calls = None;
        RecoveryAttempt {
            accepted: None,
            prompt_tokens: ptok,
            completion_tokens: ctok,
            reasoning_tokens: rtok,
            wall_ms: wall,
            usage_extra: extra,
        }
    } else {
        RecoveryAttempt {
            accepted: Some(rec),
            prompt_tokens: ptok,
            completion_tokens: ctok,
            reasoning_tokens: rtok,
            wall_ms: wall,
            usage_extra: extra,
        }
    }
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
    record_thinking_cache: bool,
    thinking_session_scope: Option<String>,
    empty_tool_rescue: Option<EmptyToolRescueContext>,
    tool_firewall: Option<CompiledToolRegistry>,
    grounding_context: Option<ToolGroundingContext>,
    guard_session_key: Option<String>,
    mut ephemeral_guard: Option<AgentGuardState>,
    max_reasoning_tokens: Option<u32>,
    r29_fallback_cost: (u32, u32, u64),
    exec_observation: Option<ToolExecObservation>,
) -> Response {
    let cancel = CancellationToken::new();
    let cancel_on_drop = cancel.clone().drop_guard();
    let (client_tx, client_rx) = mpsc::unbounded_channel();
    let meta = ctx.meta.clone();
    let fw_armed = !bypass && tool_firewall.is_some();
    let empty_rescue_armed = !bypass && empty_tool_rescue.is_some();
    let hold_content_for_rescue =
        !bypass && empty_tool_rescue.as_ref().is_some_and(|c| c.t4_eligible);
    let guard_armed = !bypass && (fw_armed || guard_session_key.is_some() || ephemeral_guard.is_some());
    let task = tokio::spawn(async move {
        if bypass {
            let mut out = state
                .upstream
                .call_chat_streaming_on(
                    state.upstream.endpoint_at(rig_index),
                    Some(&req.model),
                    req.messages.clone(),
                    &passthrough_params_with_bypass(&req, true),
                    req.tools.as_ref(),
                    req.tool_choice.as_ref(),
                    None,
                    cancel,
                    Some(&client_tx),
                )
                .await
                .map_err(|e| UpstreamApiError::from_anyhow(&e))?;
            drop(client_tx);
            record_passthrough_run(&state, &ctx, &out).await;
            return Ok(StreamFinal {
                usage: usage_of_outcome(&out),
                finish_reason: std::mem::take(&mut out.finish_reason),
            });
        }

        let up_cancel = cancel.child_token();
        let user_prompt = extract_user_prompt_for_breaker(&req);
        let soft_cap = soft_landing_cap_for_req(&req);
        let is_tools_turn = has_non_empty_tool_calls(req.tools.as_ref());
        let (up_tx, pump) = spawn_stream_guard_filter(
            client_tx.clone(),
            up_cancel.clone(),
            guard_armed,
            hold_content_for_rescue,
            is_tools_turn,
            max_reasoning_tokens,
            soft_cap,
            user_prompt.clone(),
        );
        let mut outcome = state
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
        let mut guard_res = pump.await.ok().unwrap_or(StreamGuardResult {
            loop_reason: None,
            any_delta_emitted: true,
            content_emitted: false,
            held_content: String::new(),
            reasoning_tail: String::new(),
        });
        // v0.6.13: If upstream failed with `invalid_tool_output` (e.g. `muse-inference`
        // `ToolOutputError`) BEFORE any delta reached the client, retry ONCE transparently on a
        // fresh stream; if any delta was already emitted or the retry also fails, preserve the exact
        // upstream `type` (`server_error`) and `code` (`invalid_tool_output`) so clients like `omp`
        // apply their native retry loop without duplicating reasoning.
        if let Err(ref err) = outcome {
            let api_err = UpstreamApiError::from_anyhow(err);
            if api_err.is_invalid_tool_output()
                && !cancel.is_cancelled()
                && !guard_res.any_delta_emitted
            {
                tracing::warn!(
                    model = %req.model,
                    error = %api_err,
                    "upstream returned invalid_tool_output before any delta emitted; retrying once cleanly"
                );
                let retry_cancel = cancel.child_token();
                let (retry_tx, retry_pump) = spawn_stream_guard_filter(
                    client_tx.clone(),
                    retry_cancel.clone(),
                    guard_armed,
                    hold_content_for_rescue,
                    is_tools_turn,
                    max_reasoning_tokens,
                    soft_cap,
                    user_prompt.clone(),
                );
                outcome = state
                    .upstream
                    .call_chat_streaming_on(
                        state.upstream.endpoint_at(rig_index),
                        Some(&req.model),
                        req.messages.clone(),
                        &passthrough_params(&req),
                        req.tools.as_ref(),
                        req.tool_choice.as_ref(),
                        None,
                        retry_cancel,
                        Some(&retry_tx),
                    )
                    .await;
                drop(retry_tx);
                guard_res = retry_pump.await.ok().unwrap_or(StreamGuardResult {
                    loop_reason: None,
                    any_delta_emitted: true,
                    content_emitted: false,
                    held_content: String::new(),
                    reasoning_tail: String::new(),
                });
            }
        }
        let mut out = outcome.map_err(|e| UpstreamApiError::from_anyhow(&e))?;
        out.prompt_tokens = out.prompt_tokens.saturating_add(r29_fallback_cost.0);
        out.completion_tokens = out.completion_tokens.saturating_add(r29_fallback_cost.1);
        out.wall_ms = out.wall_ms.saturating_add(r29_fallback_cost.2);

        // If a runaway repetition loop, backtrack spiral, or 75% soft-landing tripped BEFORE any
        // meaningful Content delta was streamed to the client (e.g. during Reasoning), recover
        // cleanly with 1 bounded detoxed / soft-landing finalizer retry!
        // If Content was already streamed, abort honestly with `finish_reason = "length"` and
        // discard any unverified tool calls without splicing a second answer onto it!
        let mut generation_rejected = false;
        if let Some(ref reason) = guard_res.loop_reason {
            tracing::warn!(
                model = %req.model,
                reason = %reason,
                content_emitted = guard_res.content_emitted,
                "LoopBreaker triggered on live stream"
            );
            if !guard_res.content_emitted {
                let attempt = run_stream_loop_recovery(
                    &state,
                    rig_index,
                    &req,
                    false,
                    reason,
                    Some(guard_res.reasoning_tail.as_str()),
                    cancel.clone(),
                )
                .await;
                out.prompt_tokens = out.prompt_tokens.saturating_add(attempt.prompt_tokens);
                out.completion_tokens =
                    out.completion_tokens.saturating_add(attempt.completion_tokens);
                out.reasoning_tokens =
                    out.reasoning_tokens.saturating_add(attempt.reasoning_tokens);
                out.wall_ms = out.wall_ms.saturating_add(attempt.wall_ms);
                merge_usage_extra(&mut out.usage_extra, &attempt.usage_extra);
                if let Some(rec) = attempt.accepted {
                    out.content = rec.content;
                    out.reasoning = rec.reasoning;
                    out.tool_calls = rec.tool_calls;
                    out.finish_reason = rec.finish_reason;
                    if !out.content.is_empty() {
                        let _ = client_tx.send(StreamDelta::Content(out.content.clone()));
                    }
                    if let Some(ref mut tel) = ctx.pipeline {
                        tel.model_rescue_status = Some("loop_broken_retried".into());
                    }
                } else {
                    generation_rejected = true;
                    out.tool_calls = None;
                    out.finish_reason = "length".into();
                    if let Some(ref mut tel) = ctx.pipeline {
                        tel.model_rescue_status = Some("loop_broken_aborted".into());
                    }
                }
            } else {
                generation_rejected = true;
                out.tool_calls = None;
                out.finish_reason = "length".into();
                if let Some(ref mut tel) = ctx.pipeline {
                    tel.model_rescue_status = Some("loop_broken_aborted".into());
                }
            }
        }

        // BLOCK10-T4/T8 (v0.6.0): Empty-Tool-Turn & Thinking-Truncation Cap-Escalation Rescue.
        // Skip entirely when LoopBreaker already ran (`guard_res.loop_reason.is_some()`), and
        // extract textual/XML tool calls BEFORE evaluating empty-tool rescue so valid XML calls
        // are never replaced or flushed as raw XML.
        let mut flush_held = guard_res.loop_reason.is_none() && !guard_res.held_content.is_empty();
        let mut cleaned_content_for_flush: Option<String> = None;
        if !generation_rejected && guard_res.loop_reason.is_none() && !guard_res.content_emitted {
            if let Some(ref rc_ctx) = empty_tool_rescue {
                if !has_non_empty_tool_calls(out.tool_calls.as_ref()) && !out.content.is_empty() {
                    let pre_xml = rescue_text_tool_calls(
                        &mut out.content,
                        &mut out.tool_calls,
                        req.tools.as_ref(),
                        req.tool_choice.as_ref(),
                    );
                    if pre_xml.rescued_count > 0 {
                        out.finish_reason = "tool_calls".into();
                        cleaned_content_for_flush = Some(out.content.clone());
                    }
                }
                if let Some(plan) = evaluate_empty_tool_rescue(
                    rc_ctx,
                    out.tool_calls.as_ref(),
                    &out.finish_reason,
                    out.completion_tokens,
                ) {
                    if state
                        .empty_tool_rescue_tracker
                        .try_consume_slot(&rc_ctx.convo_key)
                    {
                        let (retry_msgs, new_cap) = match plan {
                            EmptyToolRescuePlan::T8CapEscalation { new_max_tokens } => {
                                (req.messages.clone(), new_max_tokens)
                            }
                            EmptyToolRescuePlan::T8CapAndNudge { new_max_tokens }
                            | EmptyToolRescuePlan::T4ProseNudge { new_max_tokens } => (
                                build_t4_continuation_messages(
                                    &req.messages,
                                    &out.content,
                                    &out.reasoning,
                                    &rc_ctx.model_id,
                                    &rc_ctx.upstream_url,
                                ),
                                new_max_tokens,
                            ),
                        };
                        let mut retry_params = passthrough_params(&req);
                        set_params_max_tokens(&mut retry_params, new_cap);
                        if let Ok(rec) = state
                            .upstream
                            .call_chat_streaming_on(
                                state.upstream.endpoint_at(rig_index),
                                Some(&req.model),
                                retry_msgs,
                                &retry_params,
                                req.tools.as_ref(),
                                req.tool_choice.as_ref(),
                                None,
                                cancel.clone(),
                                None,
                            )
                            .await
                        {
                            out.prompt_tokens = out.prompt_tokens.saturating_add(rec.prompt_tokens);
                            out.completion_tokens =
                                out.completion_tokens.saturating_add(rec.completion_tokens);
                            out.wall_ms = out.wall_ms.saturating_add(rec.wall_ms);
                            merge_usage_extra(&mut out.usage_extra, &rec.usage_extra);
                            if !rec.cancelled
                                && !rec.aborted_early
                                && !rec.finish_reason.eq_ignore_ascii_case("length")
                                && !rec.finish_reason.eq_ignore_ascii_case("content_filter")
                                && has_non_empty_tool_calls(rec.tool_calls.as_ref())
                            {
                                out.content = rec.content;
                                // Preserve the already-streamed Turn-1 reasoning trace on T4
                                // continuations, append any new continuation reasoning, and emit
                                // ONLY the newly appended segment downstream so client SSE and T1
                                // Thinking Cache stay 100% consistent.
                                if matches!(
                                    plan,
                                    EmptyToolRescuePlan::T4ProseNudge { .. }
                                        | EmptyToolRescuePlan::T8CapAndNudge { .. }
                                ) {
                                    if !rec.reasoning.is_empty() {
                                        let appended = if out.reasoning.is_empty() {
                                            rec.reasoning.clone()
                                        } else {
                                            format!("\n{}", rec.reasoning)
                                        };
                                        out.reasoning.push_str(&appended);
                                        let _ = client_tx.send(StreamDelta::Reasoning(appended));
                                    }
                                } else if !rec.reasoning.is_empty() {
                                    let _ = client_tx
                                        .send(StreamDelta::Reasoning(rec.reasoning.clone()));
                                    out.reasoning = rec.reasoning;
                                }
                                out.tool_calls = rec.tool_calls;
                                out.finish_reason = rec.finish_reason;
                                flush_held = false;
                                if !out.content.is_empty() {
                                    let _ = client_tx.send(StreamDelta::Content(out.content.clone()));
                                }
                                if let Some(ref mut tel) = ctx.pipeline {
                                    tel.model_rescue_status = Some(plan.header_status().into());
                                }
                            }
                        }
                    }
                }
            }
        }
        if flush_held && !generation_rejected {
            let to_emit = cleaned_content_for_flush.unwrap_or(guard_res.held_content);
            if !to_emit.is_empty() {
                let _ = client_tx.send(StreamDelta::Content(to_emit));
            }
        }

        // Transparent Z100 loop: synthetic tool deltas stay held; follow-up text streams live, and
        // the loop breaker can cancel a runaway follow-up round.
        let z100_sid = (!generation_rejected)
            .then(|| ctx.pipeline.as_ref().and_then(z100_loop_session))
            .flatten();
        if let Some(ref sid) = z100_sid {
            let z_cancel = cancel.child_token();
            let (z_tx, z_pump) = spawn_stream_guard_filter(
                client_tx.clone(),
                z_cancel.clone(),
                true,
                false,
                is_tools_turn,
                max_reasoning_tokens,
                soft_cap,
                user_prompt,
            );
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
            let z_guard = z_pump.await.ok();
            if z_guard.as_ref().and_then(|g| g.loop_reason.as_ref()).is_some() {
                generation_rejected = true;
                out.tool_calls = None;
                out.finish_reason = "length".into();
                if let Some(ref mut tel) = ctx.pipeline {
                    tel.model_rescue_status = Some("loop_broken_aborted".into());
                }
            }
            if let Some(ref mut tel) = ctx.pipeline {
                rep.apply(tel);
            }
        }

        if !generation_rejected {
            // v0.3.0 Pure-Rust Cross-Turn Execution-Feedback & False-Completion Guard:
            // Runs STRICTLY BEFORE held `tool_calls` are validated/released by `Z22b` + `AgentGuard`!
            if let Some(ref obs) = exec_observation {
                let audit = audit_assistant_response(obs, &out.content, out.tool_calls.as_ref());
                if audit.triggered {
                    if audit.status == "repeat_failed_tool" {
                        let mut repaired = false;
                        if !guard_res.content_emitted {
                            let repair_prompt = build_exec_feedback_repair_prompt(&audit);
                            if !repair_prompt.is_empty() {
                                let mut retry_msgs = req.messages.clone();
                                retry_msgs.push(ChatMessage::text("user", repair_prompt));
                                let mut params = passthrough_params(&req);
                                cap_params_max_tokens(&mut params, 2_048);
                                if let Ok(rec) = state
                                    .upstream
                                    .call_chat_streaming_on(
                                        state.upstream.endpoint_at(rig_index),
                                        Some(&req.model),
                                        retry_msgs,
                                        &params,
                                        req.tools.as_ref(),
                                        req.tool_choice.as_ref(),
                                        None,
                                        cancel.clone(),
                                        None,
                                    )
                                    .await
                                {
                                    out.prompt_tokens =
                                        out.prompt_tokens.saturating_add(rec.prompt_tokens);
                                    out.completion_tokens =
                                        out.completion_tokens.saturating_add(rec.completion_tokens);
                                    out.wall_ms = out.wall_ms.saturating_add(rec.wall_ms);
                                    merge_usage_extra(&mut out.usage_extra, &rec.usage_extra);
                                    let audit2 = audit_assistant_response(
                                        obs,
                                        &rec.content,
                                        rec.tool_calls.as_ref(),
                                    );
                                    let valid_replacement = (rec.finish_reason == "tool_calls"
                                        && rec
                                            .tool_calls
                                            .as_ref()
                                            .and_then(|v| v.as_array())
                                            .is_some_and(|a| !a.is_empty()))
                                        || (rec.finish_reason == "stop"
                                            && rec.tool_calls.is_none()
                                            && !rec.content.trim().is_empty());
                                    if !audit2.triggered
                                        && !rec.cancelled
                                        && !rec.aborted_early
                                        && valid_replacement
                                    {
                                        out.content = rec.content;
                                        out.reasoning = rec.reasoning;
                                        out.tool_calls = rec.tool_calls;
                                        out.finish_reason = rec.finish_reason;
                                        if !out.content.is_empty() {
                                            let _ = client_tx
                                                .send(StreamDelta::Content(out.content.clone()));
                                        }
                                        if let Some(ref mut tel) = ctx.pipeline {
                                            tel.exec_guard_status =
                                                Some("repeat_tool_repaired".into());
                                        }
                                        repaired = true;
                                    }
                                }
                            }
                        }
                        if !repaired {
                            // P1-01: ALWAYS quarantine an identified repeat-failed tool call even
                            // when partial content was already emitted or the bounded retry failed.
                            out.tool_calls = None;
                            out.finish_reason = "stop".into();
                            let warn = build_exec_feedback_stream_warning(&audit);
                            if !warn.is_empty() {
                                out.content.push_str(&warn);
                                let _ = client_tx.send(StreamDelta::Content(warn));
                            }
                            if let Some(ref mut tel) = ctx.pipeline {
                                tel.exec_guard_status = Some("repeat_tool_blocked".into());
                            }
                        }
                    } else if audit.status == "false_completion" {
                        let note = build_exec_feedback_stream_warning(&audit);
                        if !note.is_empty() {
                            out.content.push_str(&note);
                            let _ = client_tx.send(StreamDelta::Content(note));
                        }
                        if let Some(ref mut tel) = ctx.pipeline {
                            tel.exec_guard_status = Some("false_completion_warned".into());
                        }
                    }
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
                    &mut out.reasoning,
                    &mut out.finish_reason,
                    &mut out.prompt_tokens,
                    &mut out.completion_tokens,
                    &mut out.reasoning_tokens,
                    &mut out.wall_ms,
                    &mut out.usage_extra,
                    &mut ctx.z22b_retry_count,
                    &mut ctx.dsl_repaired,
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
        }
        // Record interleaved thinking BEFORE dropping `client_tx` so a fast client receiving
        // `data: [DONE]` never races with the cache write on Turn t+1.
        if record_thinking_cache
            && !generation_rejected
            && !out.reasoning.is_empty()
            && out.tool_calls.is_some()
        {
            state.thinking_cache.record(
                thinking_session_scope.as_deref(),
                &out.reasoning,
                out.tool_calls.as_ref(),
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
    if empty_rescue_armed {
        resp.headers_mut().insert(
            "x-localdyno-empty-rescue",
            HeaderValue::from_static("streaming_armed"),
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
    record_thinking_cache: bool,
    thinking_session_scope: Option<String>,
    tool_firewall: Option<CompiledToolRegistry>,
    grounding_context: Option<ToolGroundingContext>,
    guard_session_key: Option<String>,
    mut ephemeral_guard: Option<AgentGuardState>,
    max_reasoning_tokens: Option<u32>,
    r29_fallback_cost: (u32, u32, u64),
) -> Response {
    let cancel = CancellationToken::new();
    let cancel_on_drop = cancel.clone().drop_guard();
    let (client_tx, client_rx) = mpsc::unbounded_channel();
    let meta = ctx.meta.clone();
    let strategy_id = manifest.id.clone();
    let fw_armed = tool_firewall.is_some();
    let guard_armed = fw_armed || guard_session_key.is_some() || ephemeral_guard.is_some();
    let (terminal_rig_index, terminal_fresh_kv) =
        terminal_chat_call_routing(&manifest, &state.upstream);
    let task = tokio::spawn(async move {
        let up_cancel = cancel.child_token();
        let user_prompt = extract_user_prompt_for_breaker(&req);
        let soft_cap = soft_landing_cap_for_req(&req);
        let is_tools_turn = has_non_empty_tool_calls(req.tools.as_ref());
        let (up_tx, pump) = spawn_stream_guard_filter(
            client_tx.clone(),
            up_cancel.clone(),
            guard_armed,
            false,
            is_tools_turn,
            max_reasoning_tokens,
            soft_cap,
            user_prompt.clone(),
        );
        let mut res = execute_strategy_dag_streaming_with_policy(
            &manifest,
            frames,
            manifests,
            state.upstream.clone(),
            &req,
            up_tx,
            up_cancel,
            !state.disable_python_sandbox && !crate::sandbox::is_python_sandbox_disabled(),
        )
        .await
        .map_err(|e| UpstreamApiError::from_anyhow(&e))?;
        res.total_prompt_tokens = res.total_prompt_tokens.saturating_add(r29_fallback_cost.0);
        res.total_completion_tokens =
            res.total_completion_tokens.saturating_add(r29_fallback_cost.1);
        res.wall_ms = res.wall_ms.saturating_add(r29_fallback_cost.2);
        let mut usage_extra: BTreeMap<String, Value> = BTreeMap::new();
        let guard_res = pump.await.ok().unwrap_or(StreamGuardResult {
            loop_reason: None,
            any_delta_emitted: true,
            content_emitted: false,
            held_content: String::new(),
            reasoning_tail: String::new(),
        });

        // Recover cleanly whenever LoopBreaker trips during a live streamed strategy (keeping
        // recovery on the terminal node's actual rig & respecting `fresh_kv` isolation!).
        let mut generation_rejected = false;
        if let Some(ref reason) = guard_res.loop_reason {
            tracing::warn!(
                model = %req.model,
                reason = %reason,
                content_emitted = guard_res.content_emitted,
                "LoopBreaker triggered on live stream"
            );
            if !guard_res.content_emitted {
                let attempt = run_stream_loop_recovery(
                    &state,
                    terminal_rig_index,
                    &req,
                    terminal_fresh_kv,
                    reason,
                    Some(guard_res.reasoning_tail.as_str()),
                    cancel.clone(),
                )
                .await;
                res.total_prompt_tokens =
                    res.total_prompt_tokens.saturating_add(attempt.prompt_tokens);
                res.total_completion_tokens =
                    res.total_completion_tokens.saturating_add(attempt.completion_tokens);
                res.total_reasoning_tokens =
                    res.total_reasoning_tokens.saturating_add(attempt.reasoning_tokens);
                res.wall_ms = res.wall_ms.saturating_add(attempt.wall_ms);
                merge_usage_extra(&mut usage_extra, &attempt.usage_extra);
                if let Some(rec) = attempt.accepted {
                    res.content = rec.content;
                    res.reasoning = rec.reasoning;
                    res.tool_calls = rec.tool_calls;
                    res.finish_reason = rec.finish_reason;
                    if !res.content.is_empty() {
                        let _ = client_tx.send(StreamDelta::Content(res.content.clone()));
                    }
                    if let Some(ref mut tel) = ctx.pipeline {
                        tel.model_rescue_status = Some("loop_broken_retried".into());
                    }
                } else {
                    generation_rejected = true;
                    res.tool_calls = None;
                    res.finish_reason = "length".into();
                    if let Some(ref mut tel) = ctx.pipeline {
                        tel.model_rescue_status = Some("loop_broken_aborted".into());
                    }
                }
            } else {
                generation_rejected = true;
                res.tool_calls = None;
                res.finish_reason = "length".into();
                if let Some(ref mut tel) = ctx.pipeline {
                    tel.model_rescue_status = Some("loop_broken_aborted".into());
                }
            }
        }

        if guard_armed && !generation_rejected {
            let z100_sid = ctx.pipeline.as_ref().and_then(z100_loop_session);
            if let Some(ref sid) = z100_sid {
                let z_cancel = cancel.child_token();
                let (z_tx, z_pump) = spawn_stream_guard_filter(
                    client_tx.clone(),
                    z_cancel.clone(),
                    true,
                    false,
                    is_tools_turn,
                    max_reasoning_tokens,
                    soft_cap,
                    user_prompt,
                );
                let rep =
                    resolve_internal_z100_for_dag(&state, &req, sid, &mut res, Some(&z_tx), &z_cancel)
                        .await;
                drop(z_tx);
                let z_guard = z_pump.await.ok();
                if z_guard.as_ref().and_then(|g| g.loop_reason.as_ref()).is_some() {
                    generation_rejected = true;
                    res.tool_calls = None;
                    res.finish_reason = "length".into();
                    if let Some(ref mut tel) = ctx.pipeline {
                        tel.model_rescue_status = Some("loop_broken_aborted".into());
                    }
                }
                if let Some(ref mut tel) = ctx.pipeline {
                    rep.apply(tel);
                }
            }
            if !generation_rejected {
                if let Some(ref fw) = tool_firewall {
                    let (status, guard_st) = finalize_streamed_tool_firewall(
                        &state,
                        terminal_rig_index,
                        &req,
                        fw,
                        grounding_context.as_ref(),
                        guard_session_key.as_deref(),
                        &mut ephemeral_guard,
                        &mut res.tool_calls,
                        &mut res.content,
                        &mut res.reasoning,
                        &mut res.finish_reason,
                        &mut res.total_prompt_tokens,
                        &mut res.total_completion_tokens,
                        &mut res.total_reasoning_tokens,
                        &mut res.wall_ms,
                        &mut usage_extra,
                        &mut ctx.z22b_retry_count,
                        &mut ctx.dsl_repaired,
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
            }
        }
        // Record interleaved thinking BEFORE dropping `client_tx` so a fast client receiving
        // `data: [DONE]` never races with the cache write on Turn t+1.
        if record_thinking_cache
            && !generation_rejected
            && !res.reasoning.is_empty()
            && res.tool_calls.is_some()
        {
            state.thinking_cache.record(
                thinking_session_scope.as_deref(),
                &res.reasoning,
                res.tool_calls.as_ref(),
            );
        }
        drop(client_tx);
        let retry_cached = extract_upstream_cached_tokens(&usage_extra);
        res.total_cached_tokens = res.total_cached_tokens.saturating_add(retry_cached);
        record_strategy_run(&state, &ctx, &res).await;
        if res.total_cached_tokens > retry_cached {
            let entry = usage_extra
                .entry("prompt_tokens_details".into())
                .or_insert_with(|| json!({}));
            if let Some(m) = entry.as_object_mut() {
                m.insert("cached_tokens".into(), json!(res.total_cached_tokens));
            }
        }
        let mut final_usage = usage_of(res.total_prompt_tokens, res.total_completion_tokens);
        final_usage.extra = usage_extra;
        Ok(StreamFinal {
            usage: final_usage,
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
        Err(err) => gateway_error_from(&err, error_kind),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_tensorfold_and_generic_unsupported_penalty_errors() {
        assert!(is_unsupported_penalty_error(
            "HTTP 400: presence_penalty and frequency_penalty are not supported by backend 'cuda': send 0 or leave them out"
        ));
        assert!(is_unsupported_penalty_error(
            "400 Bad Request: unknown field `presence_penalty`"
        ));
        assert!(!is_unsupported_penalty_error(
            "400 Bad Request: presence_penalty must be between -2.0 and 2.0"
        ));
        assert!(!is_unsupported_penalty_error(
            "HTTP 503 Service Unavailable: upstream overloaded"
        ));
        assert!(!is_unsupported_penalty_error(
            "HTTP 429 Too Many Requests: rate limit exceeded"
        ));
    }

    #[test]
    fn apply_loop_recovery_params_respects_rig_penalty_capability() {
        let mut p_ok = CallParams::default();
        apply_loop_recovery_params(&mut p_ok, true);
        assert_eq!(p_ok.extra.get("presence_penalty"), Some(&json!(0.3)));

        let mut p_no = CallParams::default();
        p_no.extra.insert("presence_penalty".into(), json!(0.5));
        p_no.extra.insert("frequency_penalty".into(), json!(0.2));
        apply_loop_recovery_params(&mut p_no, false);
        assert!(!p_no.extra.contains_key("presence_penalty"));
        assert!(!p_no.extra.contains_key("frequency_penalty"));
    }
}
