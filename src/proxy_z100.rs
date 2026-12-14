//! `WILD-Z100` transparent internal tool loop.
//!
//! When Z100 materializes an oversized `role: "tool"` payload into a `$LD_H...` handle, the pipeline
//! exposes the synthetic `dyno_slice_handle` tool to the model. Unmodified clients (Claude Code,
//! Codex, OpenAI SDKs) cannot execute it, so the proxy answers those calls itself from session RAM
//! and re-asks the upstream, bounded by `MAX_Z100_INTERNAL_ROUNDS`. The client only ever receives
//! tool calls it owns; Z22b and the Agent Guard still run on that final batch.

use crate::dag::DagExecutionResult;
use crate::openai::{CallOutcome, ChatCompletionRequest, ChatMessage, DeltaSink, StreamDelta};
use crate::pipeline::lazy_handle::{HandleQuery, HandleQueryResult};
use crate::pipeline::model_rescue::rescue_text_tool_calls;
use crate::pipeline::PipelineTelemetry;
use crate::proxy::ProxyState;
use crate::proxy_stream::passthrough_params;
use serde_json::{json, Value};
use std::collections::HashMap;
use tokio_util::sync::CancellationToken;

/// Hard cap on proxy-internal upstream rounds per request, so a model can never loop forever.
pub(crate) const MAX_Z100_INTERNAL_ROUNDS: usize = 2;
const Z100_TOOL_NAME: &str = "dyno_slice_handle";
/// Each internal tool result sent back to the GPU stays at or under this many bytes of JSON.
const Z100_RESULT_CAP_BYTES: usize = 4096;
const Z100_CAP_NOTICE: &str = "[LocalDyno Z100: internal handle-query budget reached]";

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Z100LoopReport {
    /// Internal upstream rounds fired after answering `dyno_slice_handle` calls locally.
    pub rounds: usize,
    /// True when the model still asked for handle queries after the round cap.
    pub capped: bool,
    /// Synthetic calls removed from the client-facing batch (mixed batches, cap, failed round).
    pub stripped: usize,
    /// Set when an internal upstream follow-up round failed (propagates cleanly instead of fake stop).
    pub upstream_error: Option<String>,
}

impl Z100LoopReport {
    fn status(&self) -> Option<String> {
        if self.capped {
            Some(format!("capped({}_rounds)", self.rounds))
        } else if self.rounds > 0 {
            Some(format!("resolved({}_rounds)", self.rounds))
        } else if self.stripped > 0 {
            Some(format!("stripped({}_calls)", self.stripped))
        } else {
            None
        }
    }

    /// Records the loop outcome on the request telemetry (drives `X-LocalDyno-Z100-Loop`).
    pub(crate) fn apply(&self, tel: &mut PipelineTelemetry) {
        let Some(status) = self.status() else { return };
        tel.z100_internal_rounds = self.rounds;
        tel.z100_loop_status = Some(status);
        tel.build_header();
    }
}

/// The session id when the loop applies: a stateful session whose turn materialized handles.
pub(crate) fn z100_loop_session(tel: &PipelineTelemetry) -> Option<String> {
    (tel.stateful_session && !tel.lazy_handles.is_empty()).then(|| tel.session_id.clone())
}

fn is_internal_call(call: &Value) -> bool {
    call.pointer("/function/name").and_then(Value::as_str) == Some(Z100_TOOL_NAME)
}

fn has_internal_calls(tool_calls: &Option<Value>) -> bool {
    matches!(tool_calls, Some(Value::Array(calls)) if calls.iter().any(is_internal_call))
}

/// Answers `dyno_slice_handle` calls from session RAM and keeps re-asking the upstream while the
/// model only wants handle queries (at most `MAX_Z100_INTERNAL_ROUNDS` rounds). Token counts and
/// wall time accumulate on `out`; `sink` receives the follow-up rounds' live deltas.
pub(crate) async fn resolve_internal_z100_tool_calls(
    state: &ProxyState,
    rig_index: usize,
    req: &ChatCompletionRequest,
    session_id: &str,
    out: &mut CallOutcome,
    sink: Option<&DeltaSink>,
    cancel: &CancellationToken,
) -> Z100LoopReport {
    let mut rep = Z100LoopReport::default();
    let mut convo = req.messages.clone();
    loop {
        // Never execute internal tool calls from a truncated, incomplete, or cancelled stream!
        if matches!(out.finish_reason.as_str(), "length" | "incomplete" | "cancelled") {
            let dropped = strip_internal_calls(
                &mut out.content,
                &mut out.tool_calls,
                &mut out.finish_reason,
                sink,
            );
            rep.stripped += dropped;
            break;
        }
        // Qwen/Inkling may emit the synthetic call as XML text; normalize before classifying.
        let rescued = rescue_text_tool_calls(
            &mut out.content,
            &mut out.tool_calls,
            req.tools.as_ref(),
            req.tool_choice.as_ref(),
        );
        if rescued.rescued_count > 0 {
            out.finish_reason = "tool_calls".into();
        }
        let Some(Value::Array(calls)) = out.tool_calls.take() else {
            break;
        };
        let (internal, external): (Vec<Value>, Vec<Value>) =
            calls.into_iter().partition(is_internal_call);
        if internal.is_empty() {
            out.tool_calls = Some(Value::Array(external));
            break;
        }
        // A mixed batch cannot be resumed without the client's own tool results, and past the cap
        // we stop asking: either way the client gets only the tools it can run.
        if !external.is_empty() || rep.rounds >= MAX_Z100_INTERNAL_ROUNDS {
            rep.stripped += internal.len();
            rep.capped = external.is_empty();
            keep_external_calls(&mut out.content, &mut out.tool_calls, &mut out.finish_reason, external, sink);
            break;
        }

        let internal = with_call_ids(internal, rep.rounds);
        let results = answer_handle_queries(state, session_id, &internal).await;
        let mut assistant_extra = std::collections::BTreeMap::new();
        let ep = state.upstream.endpoint_at(rig_index);
        let target_model = ep.model.as_deref().unwrap_or(&req.model);
        if !out.reasoning.is_empty() {
            assistant_extra.insert(
                "reasoning_content".to_string(),
                Value::String(out.reasoning.clone()),
            );
        } else if crate::pipeline::thinking_cache::is_deepseek_thinking_target(
            target_model,
            &ep.base_url,
        ) {
            assistant_extra.insert(
                "reasoning_content".to_string(),
                Value::String(String::new()),
            );
        }
        convo.push(ChatMessage {
            role: "assistant".into(),
            content: if out.content.is_empty() {
                Value::Null
            } else {
                Value::String(std::mem::take(&mut out.content))
            },
            name: None,
            tool_calls: Some(Value::Array(internal.clone())),
            tool_call_id: None,
            extra: assistant_extra,
        });
        for (call_id, result) in results {
            convo.push(ChatMessage {
                role: "tool".into(),
                content: Value::String(result),
                name: Some(Z100_TOOL_NAME.into()),
                tool_calls: None,
                tool_call_id: Some(call_id),
                extra: Default::default(),
            });
        }

        let next = state
            .upstream
            .call_chat_streaming_on(
                state.upstream.endpoint_at(rig_index),
                Some(&req.model),
                convo.clone(),
                &passthrough_params(req),
                req.tools.as_ref(),
                req.tool_choice.as_ref(),
                None,
                cancel.clone(),
                sink,
            )
            .await;
        match next {
            Ok(next) => {
                rep.rounds += 1;
                merge_round(out, next);
            }
            Err(err) => {
                tracing::warn!("Z100 internal round failed: {err}");
                rep.stripped += internal.len();
                rep.upstream_error = Some(err.to_string());
                out.tool_calls = None;
                out.finish_reason = "incomplete".into();
                break;
            }
        }
    }
    rep
}

/// `resolve_internal_z100_tool_calls` for a strategy DAG result (always on the primary rig).
pub(crate) async fn resolve_internal_z100_for_dag(
    state: &ProxyState,
    req: &ChatCompletionRequest,
    session_id: &str,
    res: &mut DagExecutionResult,
    sink: Option<&DeltaSink>,
    cancel: &CancellationToken,
) -> Z100LoopReport {
    // Rescue XML-emitted synthetic calls BEFORE checking eligibility so live DAG never leaks them!
    let rescued = rescue_text_tool_calls(
        &mut res.content,
        &mut res.tool_calls,
        req.tools.as_ref(),
        req.tool_choice.as_ref(),
    );
    if rescued.rescued_count > 0 {
        res.finish_reason = "tool_calls".into();
    }
    if !has_internal_calls(&res.tool_calls) {
        return Z100LoopReport::default();
    }
    let mut out = CallOutcome {
        content: std::mem::take(&mut res.content),
        reasoning: std::mem::take(&mut res.reasoning),
        tool_calls: res.tool_calls.take(),
        prompt_tokens: res.total_prompt_tokens,
        completion_tokens: res.total_completion_tokens,
        reasoning_tokens: res.total_reasoning_tokens,
        finish_reason: std::mem::take(&mut res.finish_reason),
        threshold_exceeded: false,
        aborted_early: false,
        cancelled: false,
        wall_ms: res.wall_ms,
        model_used: std::mem::take(&mut res.model_used),
        usage_extra: Default::default(),
    };
    let rep = resolve_internal_z100_tool_calls(state, 0, req, session_id, &mut out, sink, cancel).await;
    res.content = out.content;
    res.reasoning = out.reasoning;
    res.tool_calls = out.tool_calls;
    res.total_prompt_tokens = out.prompt_tokens;
    res.total_completion_tokens = out.completion_tokens;
    res.total_reasoning_tokens = out.reasoning_tokens;
    res.finish_reason = out.finish_reason;
    res.wall_ms = out.wall_ms;
    res.model_used = out.model_used;
    rep
}

/// Drops synthetic `dyno_slice_handle` calls from a client-bound batch produced outside the loop
/// (a Z22b repair retry can re-ask for one). Returns how many were dropped.
pub(crate) fn strip_internal_calls(
    content: &mut String,
    tool_calls: &mut Option<Value>,
    finish_reason: &mut String,
    sink: Option<&DeltaSink>,
) -> usize {
    let calls = match tool_calls.take() {
        Some(Value::Array(calls)) => calls,
        other => {
            *tool_calls = other;
            return 0;
        }
    };
    let (internal, external): (Vec<Value>, Vec<Value>) = calls.into_iter().partition(is_internal_call);
    keep_external_calls(content, tool_calls, finish_reason, external, sink);
    internal.len()
}

/// Leaves only client-owned tool calls. With none left the turn ends as plain text.
fn keep_external_calls(
    content: &mut String,
    tool_calls: &mut Option<Value>,
    finish_reason: &mut String,
    external: Vec<Value>,
    sink: Option<&DeltaSink>,
) {
    if !external.is_empty() {
        *tool_calls = Some(Value::Array(external));
        return;
    }
    *tool_calls = None;
    if finish_reason == "tool_calls" {
        *finish_reason = "stop".into();
    }
    if content.trim().is_empty() {
        *content = Z100_CAP_NOTICE.into();
        if let Some(tx) = sink {
            let _ = tx.send(StreamDelta::Content(Z100_CAP_NOTICE.into()));
        }
    }
}

/// Folds a follow-up round into the running outcome: the latest answer wins, usage accumulates.
/// Rounds run back to back, so summed wall time is the real elapsed time.
fn merge_round(out: &mut CallOutcome, next: CallOutcome) {
    out.prompt_tokens = out.prompt_tokens.saturating_add(next.prompt_tokens);
    out.completion_tokens = out.completion_tokens.saturating_add(next.completion_tokens);
    out.reasoning_tokens = out.reasoning_tokens.saturating_add(next.reasoning_tokens);
    out.wall_ms = out.wall_ms.saturating_add(next.wall_ms);
    crate::openai::merge_usage_extra(&mut out.usage_extra, &next.usage_extra);
    out.content = next.content;
    out.reasoning = next.reasoning;
    out.tool_calls = next.tool_calls;
    out.finish_reason = next.finish_reason;
    out.cancelled = next.cancelled;
    if !next.model_used.is_empty() {
        out.model_used = next.model_used;
    }
}

/// Gives every synthetic call a stable id so the `role: "tool"` replies can reference it.
fn with_call_ids(calls: Vec<Value>, round: usize) -> Vec<Value> {
    calls
        .into_iter()
        .enumerate()
        .map(|(i, mut call)| {
            let has_id = call.get("id").and_then(Value::as_str).is_some_and(|s| !s.is_empty());
            if !has_id {
                call["id"] = json!(format!("z100_r{round}_{i}"));
            }
            call
        })
        .collect()
}

/// Runs each handle query once (identical `(handle, op, args)` repeats reuse the first answer)
/// and returns `(tool_call_id, capped JSON result)` in call order.
async fn answer_handle_queries(
    state: &ProxyState,
    session_id: &str,
    calls: &[Value],
) -> Vec<(String, String)> {
    let mut memo: HashMap<String, String> = HashMap::new();
    let mut results = Vec::with_capacity(calls.len());
    for call in calls {
        let call_id = call.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
        let args = match call.pointer("/function/arguments") {
            Some(Value::String(raw)) => serde_json::from_str(raw).unwrap_or(Value::Null),
            Some(other) => other.clone(),
            None => Value::Null,
        };
        // serde_json maps are key-sorted, so this is a canonical dedup key.
        let key = args.to_string();
        let result = match memo.get(&key) {
            Some(hit) => hit.clone(),
            None => {
                let res = match serde_json::from_value::<HandleQuery>(args) {
                    Ok(q) => state.pipeline_sessions.query_lazy_handle(session_id, &q).await,
                    Err(err) => HandleQueryResult {
                        ok: false,
                        handle: String::new(),
                        op: String::new(),
                        matched_count: 0,
                        total_records: 0,
                        data: Value::Null,
                        error: Some(format!("invalid {Z100_TOOL_NAME} arguments: {err}")),
                    },
                };
                // Re-seal decoded JSON handle query output through session A15 Information Diode
                // BEFORE returning to the GPU so structured secrets can NEVER leak via Z100!
                let raw_text = cap_result_json(&res);
                let text = state
                    .pipeline_sessions
                    .with_session_mut(session_id, |sess| sess.guard.diode.seal_text(&raw_text).0)
                    .await;
                memo.insert(key, text.clone());
                text
            }
        };
        results.push((call_id, result));
    }
    results
}

/// Serializes a query result, shrinking `data` to a preview when the JSON would exceed the cap.
fn cap_result_json(res: &HandleQueryResult) -> String {
    let full = serde_json::to_string(res).unwrap_or_else(|_| "{}".into());
    if full.len() <= Z100_RESULT_CAP_BYTES {
        return full;
    }
    let data = res.data.to_string();
    let mut keep = Z100_RESULT_CAP_BYTES / 2;
    loop {
        let mut end = keep.min(data.len());
        while !data.is_char_boundary(end) {
            end -= 1;
        }
        let capped = json!({
            "ok": res.ok,
            "handle": res.handle.chars().take(64).collect::<String>(),
            "op": res.op.chars().take(32).collect::<String>(),
            "matched_count": res.matched_count,
            "total_records": res.total_records,
            "truncated": true,
            "data_preview": &data[..end],
            "hint": "narrow the query (smaller limit, fields, or a filter) to see the rest",
        })
        .to_string();
        if capped.len() <= Z100_RESULT_CAP_BYTES || keep == 0 {
            return capped;
        }
        keep /= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(name: &str, args: &str) -> Value {
        json!({ "id": "c1", "type": "function", "function": { "name": name, "arguments": args } })
    }

    #[test]
    fn classifies_only_the_synthetic_tool_as_internal() {
        assert!(is_internal_call(&call("dyno_slice_handle", "{}")));
        assert!(!is_internal_call(&call("get_weather", "{}")));
        assert!(has_internal_calls(&Some(json!([call("get_weather", "{}"), call("dyno_slice_handle", "{}")]))));
        assert!(!has_internal_calls(&None));
    }

    #[test]
    fn oversized_results_are_capped_to_valid_json() {
        let res = HandleQueryResult {
            ok: true,
            handle: "$LD_Habcdef12".into(),
            op: "slice".into(),
            matched_count: 500,
            total_records: 500,
            data: json!((0..500).map(|i| json!({ "row": i, "memo": "padding text \"quoted\"" })).collect::<Vec<_>>()),
            error: None,
        };
        let text = cap_result_json(&res);
        assert!(text.len() <= Z100_RESULT_CAP_BYTES, "{}", text.len());
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["truncated"], true);
        assert_eq!(parsed["matched_count"], 500);
    }

    #[test]
    fn report_status_distinguishes_resolved_capped_and_stripped() {
        let resolved = Z100LoopReport { rounds: 1, ..Default::default() };
        assert_eq!(resolved.status().as_deref(), Some("resolved(1_rounds)"));
        let capped = Z100LoopReport { rounds: 2, capped: true, stripped: 1, upstream_error: None };
        assert_eq!(capped.status().as_deref(), Some("capped(2_rounds)"));
        let stripped = Z100LoopReport { stripped: 2, ..Default::default() };
        assert_eq!(stripped.status().as_deref(), Some("stripped(2_calls)"));
        assert_eq!(Z100LoopReport::default().status(), None);
    }

    #[test]
    fn strip_keeps_client_tools_and_ends_synthetic_only_turns_as_text() {
        let (mut content, mut finish) = (String::new(), "tool_calls".to_string());
        let mut calls = Some(json!([call("dyno_slice_handle", "{}"), call("get_weather", "{}")]));
        assert_eq!(strip_internal_calls(&mut content, &mut calls, &mut finish, None), 1);
        assert_eq!(calls.as_ref().unwrap().as_array().unwrap().len(), 1);
        assert_eq!(finish, "tool_calls");

        let mut calls = Some(json!([call("dyno_slice_handle", "{}")]));
        assert_eq!(strip_internal_calls(&mut content, &mut calls, &mut finish, None), 1);
        assert!(calls.is_none());
        assert_eq!(finish, "stop");
        assert_eq!(content, Z100_CAP_NOTICE);

        let mut untouched = None;
        assert_eq!(strip_internal_calls(&mut content, &mut untouched, &mut finish, None), 0);
    }

    #[test]
    fn missing_call_ids_are_filled_in() {
        let calls = with_call_ids(vec![json!({ "function": { "name": "dyno_slice_handle" } })], 1);
        assert_eq!(calls[0]["id"], "z100_r1_0");
    }
}
