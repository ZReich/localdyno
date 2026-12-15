//! Native Agent Protocol Adapters for LocalDyno (`POST /v1/messages` + `POST /v1/responses`).
//!
//! Translates:
//! 1. **Anthropic Messages API (`POST /v1/messages`)** — native Claude Code & Anthropic SDK wire format
//!    (text, `thinking`, `tool_use`, `tool_result`, `input_schema`, both JSON and live Anthropic SSE).
//! 2. **OpenAI Responses API (`POST /v1/responses`)** — native Codex & OpenAI Responses SDK wire format
//!    (`instructions`, string/item `input`, `function_call`, `function_call_output`, both JSON and live SSE).
//!
//! Both adapters delegate directly to `chat_completions_handler`, so every client automatically gets
//! `--chain`, `Z93` prefix layout, `Z100` Lazy Materialization on oversized tool outputs, fail-closed
//! streaming `Z22b` Tool Schema Firewall, multi-rig routing, and Lifetime Token Odometer tracking!

use crate::openai::{
    is_truncated_finish, merge_tool_call_delta, upstream_error_message, ChatCompletionRequest,
    ChatCompletionResponse, ChatMessage,
};
use crate::proxy::{chat_completions_handler, ProxyState};
use axum::body::to_bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use chrono::Utc;
use futures_util::{stream, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::convert::Infallible;

const MAX_INTERNAL_BODY_BYTES: usize = 16 * 1024 * 1024;

fn rx_to_sse_stream(
    rx: tokio::sync::mpsc::UnboundedReceiver<Result<Event, Infallible>>,
) -> impl futures_util::Stream<Item = Result<Event, Infallible>> + Send + 'static {
    stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    })
}

fn copy_dyno_headers(src: &HeaderMap, dst: &mut HeaderMap) {
    for (k, v) in src {
        let name = k.as_str();
        if name.starts_with("x-dyno-") || name.starts_with("x-localdyno-") {
            if let Ok(hn) = HeaderName::from_bytes(name.as_bytes()) {
                dst.insert(hn, v.clone());
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. ANTHROPIC MESSAGES API (`POST /v1/messages`)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct AnthropicMessagesRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    #[serde(default)]
    pub system: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
    #[serde(default)]
    pub cache_control: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: Value,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub input_schema: Option<Value>,
    #[serde(default)]
    pub cache_control: Option<Value>,
}

fn blocks_have_cache_control(blocks: &[Value]) -> bool {
    blocks
        .iter()
        .any(|b| b.get("cache_control").is_some_and(|v| !v.is_null()))
}

fn extract_anthropic_text_blocks(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|b| {
                if b.get("type").and_then(|t| t.as_str()) == Some("text") || b.get("type").is_none() {
                    b.get("text").and_then(|t| t.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

pub fn anthropic_to_chat_request(req: AnthropicMessagesRequest) -> ChatCompletionRequest {
    let mut messages = Vec::new();
    if let Some(sys) = req.system {
        match sys {
            Value::Array(blocks) if blocks_have_cache_control(&blocks) => {
                // Preserve structured system blocks with `cache_control` breakpoints intact!
                if !blocks.is_empty() {
                    messages.push(ChatMessage {
                        role: "system".into(),
                        content: Value::Array(blocks),
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                        extra: BTreeMap::new(),
                    });
                }
            }
            other => {
                let sys_txt = extract_anthropic_text_blocks(&other);
                if !sys_txt.trim().is_empty() {
                    messages.push(ChatMessage::text("system", sys_txt));
                }
            }
        }
    }

    for msg in req.messages {
        match msg.content {
            Value::String(s) => {
                messages.push(ChatMessage::text(msg.role, s));
            }
            Value::Array(blocks) => {
                let only_text_blocks = blocks.iter().all(|b| {
                    matches!(b.get("type").and_then(|v| v.as_str()), Some("text") | None)
                });
                if only_text_blocks && blocks_have_cache_control(&blocks) {
                    // Preserve Anthropic `cache_control` breakpoints on pure text-block turns!
                    messages.push(ChatMessage {
                        role: msg.role,
                        content: Value::Array(blocks),
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                        extra: BTreeMap::new(),
                    });
                    continue;
                }
                let mut text_parts = Vec::new();
                let mut assistant_tool_calls = Vec::new();
                let mut pending_tool_results: Vec<(String, String, Option<Value>)> = Vec::new();

                for block in blocks {
                    let btype = block.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                    match btype {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                                text_parts.push(t.to_string());
                            }
                        }
                        "tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("call_0")
                                .to_string();
                            let name = block
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                            assistant_tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": serde_json::to_string(&input).unwrap_or_else(|_| "{}".into())
                                }
                            }));
                        }
                        "tool_result" => {
                            let call_id = block
                                .get("tool_use_id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("call_0")
                                .to_string();
                            let content_str = block
                                .get("content")
                                .map(extract_anthropic_text_blocks)
                                .unwrap_or_default();
                            let cc = block.get("cache_control").filter(|v| !v.is_null()).cloned();
                            pending_tool_results.push((call_id, content_str, cc));
                        }
                        _ => {}
                    }
                }

                // Emit tool results as OpenAI `role: "tool"` turns so Z100 Lazy Materialization
                // & multi-turn history preservation engage natively!
                for (call_id, content_str, cc) in pending_tool_results {
                    let mut extra = BTreeMap::new();
                    if let Some(cache_ctrl) = cc {
                        extra.insert("cache_control".into(), cache_ctrl);
                    }
                    messages.push(ChatMessage {
                        role: "tool".into(),
                        content: Value::String(content_str),
                        name: None,
                        tool_calls: None,
                        tool_call_id: Some(call_id),
                        extra,
                    });
                }

                if !assistant_tool_calls.is_empty() {
                    messages.push(ChatMessage {
                        role: "assistant".into(),
                        content: if text_parts.is_empty() {
                            Value::Null
                        } else {
                            Value::String(text_parts.join("\n"))
                        },
                        name: None,
                        tool_calls: Some(Value::Array(assistant_tool_calls)),
                        tool_call_id: None,
                        extra: BTreeMap::new(),
                    });
                } else if !text_parts.is_empty() {
                    messages.push(ChatMessage::text(msg.role, text_parts.join("\n")));
                }
            }
            other => {
                messages.push(ChatMessage::text(msg.role, other.to_string()));
            }
        }
    }

    let tools = req.tools.map(|list| {
        Value::Array(
            list.into_iter()
                .map(|t| {
                    let mut obj = json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description.unwrap_or_default(),
                            "parameters": t.input_schema.unwrap_or_else(|| json!({ "type": "object", "properties": {} }))
                        }
                    });
                    if let Some(cc) = t.cache_control.filter(|v| !v.is_null()) {
                        if let Some(map) = obj.as_object_mut() {
                            map.insert("cache_control".into(), cc);
                        }
                    }
                    obj
                })
                .collect(),
        )
    });

    let tool_choice = req.tool_choice.and_then(|tc| {
        let ttype = tc.get("type").and_then(|v| v.as_str())?;
        match ttype {
            "auto" => Some(json!("auto")),
            "any" => Some(json!("required")),
            "none" => Some(json!("none")),
            "tool" => tc
                .get("name")
                .and_then(|v| v.as_str())
                .map(|name| json!({ "type": "function", "function": { "name": name } })),
            _ => None,
        }
    });

    let mut extra = BTreeMap::new();
    if let Some(stops) = req.stop_sequences {
        if !stops.is_empty() {
            extra.insert("stop".into(), json!(stops));
        }
    }
    if let Some(cc) = req.cache_control.filter(|v| !v.is_null()) {
        extra.insert("cache_control".into(), cc);
    }
    let reasoning_effort = req.thinking.as_ref().and_then(|t| {
        match t.get("type").and_then(|v| v.as_str()) {
            Some("enabled") => Some("high".to_string()),
            Some("disabled") => Some("none".to_string()),
            _ => None,
        }
    });
    if reasoning_effort.is_none() {
        if let Some(t) = req.thinking.filter(|v| !v.is_null()) {
            extra.insert("thinking".into(), t);
        }
    }

    ChatCompletionRequest {
        model: req.model,
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_tokens,
        stream: req.stream,
        seed: None,
        reasoning_effort,
        tools,
        tool_choice,
        extra,
    }
}

fn openai_finish_to_anthropic_stop(reason: Option<&str>, has_tools: bool) -> &'static str {
    // Truncation wins over tools: a cut-off reply must never look like a finished tool turn.
    if reason.is_some_and(is_truncated_finish) {
        return "max_tokens";
    }
    if has_tools {
        return "tool_use";
    }
    match reason.unwrap_or("stop") {
        "tool_calls" => "tool_use",
        _ => "end_turn",
    }
}

/// Anthropic streaming `error` event (sent instead of `message_stop` when the upstream fails).
fn anthropic_error_event(message: &str) -> Event {
    Event::default().event("error").data(
        json!({ "type": "error", "error": { "type": "api_error", "message": message } }).to_string(),
    )
}


fn chat_resp_to_anthropic_json(resp: &ChatCompletionResponse) -> Value {
    let choice = resp.choices.first();
    let mut content_blocks = Vec::new();
    let mut has_tools = false;

    if let Some(c) = choice {
        if let Some(ref reasoning) = c.message.reasoning_content {
            if !reasoning.is_empty() {
                content_blocks.push(json!({
                    "type": "thinking",
                    "thinking": reasoning
                }));
            }
        }
        if let Some(ref text) = c.message.content {
            if !text.is_empty() {
                content_blocks.push(json!({
                    "type": "text",
                    "text": text
                }));
            }
        }
        if let Some(Value::Array(ref calls)) = c.message.tool_calls {
            for (idx, call) in calls.iter().enumerate() {
                has_tools = true;
                let id = call
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| format!("toolu_{idx}"));
                let name = call
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let args_raw = call
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                let input: Value = serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
                content_blocks.push(json!({
                    "type": "tool_use",
                    "id": id,
                    "name": name,
                    "input": input
                }));
            }
        }
    }

    let stop_reason = openai_finish_to_anthropic_stop(
        choice.and_then(|c| c.finish_reason.as_deref()),
        has_tools,
    );
    let msg_id = format!("msg_{}", resp.id.trim_start_matches("chatcmpl-"));
    let cr = resp.usage.cached_input_tokens();
    let cc = resp.usage.cache_creation_tokens();
    let uncached_input = if resp.usage.is_inclusive_prompt_accounting() {
        let cached_total = cr.unwrap_or(0).saturating_add(cc.unwrap_or(0));
        (resp.usage.prompt_tokens as u64).saturating_sub(cached_total)
    } else {
        resp.usage.prompt_tokens as u64
    };
    let mut usage_obj = json!({
        "input_tokens": uncached_input,
        "output_tokens": resp.usage.completion_tokens
    });
    if let Some(m) = usage_obj.as_object_mut() {
        if let Some(v) = cr {
            m.insert("cache_read_input_tokens".into(), json!(v));
        }
        if let Some(v) = cc {
            m.insert("cache_creation_input_tokens".into(), json!(v));
        }
    }
    json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": resp.model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": usage_obj
    })
}

/// Native Anthropic Messages endpoint (`POST /v1/messages`).
pub async fn anthropic_messages_handler(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(body): Json<AnthropicMessagesRequest>,
) -> Response {
    let want_stream = body.stream.unwrap_or(false);
    let req_model = body.model.clone();
    let chat_req = anthropic_to_chat_request(body);
    let inner_resp = chat_completions_handler(State(state), headers, Json(chat_req)).await;
    let status = inner_resp.status();
    let inner_headers = inner_resp.headers().clone();

    if !status.is_success() {
        return inner_resp;
    }

    if !want_stream {
        let bytes = match to_bytes(inner_resp.into_body(), MAX_INTERNAL_BODY_BYTES).await {
            Ok(b) => b,
            Err(e) => {
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "type": "error", "error": { "type": "api_error", "message": e.to_string() } })),
                )
                    .into_response();
            }
        };
        let parsed: ChatCompletionResponse = match serde_json::from_slice(&bytes) {
            Ok(p) => p,
            Err(e) => {
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "type": "error", "error": { "type": "api_error", "message": e.to_string() } })),
                )
                    .into_response();
            }
        };
        let mut resp = Json(chat_resp_to_anthropic_json(&parsed)).into_response();
        copy_dyno_headers(&inner_headers, resp.headers_mut());
        return resp;
    }

    // Live incremental Anthropic SSE translation (preserves instant TTFT + fail-closed Z22b tool release!)
    let body_stream = inner_resp.into_body().into_data_stream();
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let msg_id = format!("msg_dyno_{}", Utc::now().timestamp_nanos_opt().unwrap_or(0));
        let _ = tx.send(Ok(Event::default().event("message_start").data(
            json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": req_model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": { "input_tokens": 0, "output_tokens": 0 }
                }
            })
            .to_string(),
        )));

        let mut buf = String::new();
        let mut next_block_idx: usize = 0;
        let mut open_block: Option<(usize, &'static str)> = None; // (index, "thinking" | "text")
        let mut tool_calls: Vec<Value> = Vec::new();
        let mut finish_reason: Option<String> = None;
        let mut in_tokens: Option<u32> = None;
        let mut out_tokens: u32 = 0;
        let mut cache_read_tokens: Option<u64> = None;
        let mut cache_creation_tokens: Option<u64> = None;
        let mut inclusive_prompt_accounting = false;

        let mut stream = body_stream;
        while let Some(chunk_res) = stream.next().await {
            let bytes = match chunk_res {
                Ok(b) => b,
                Err(e) => {
                    let _ = tx.send(Ok(anthropic_error_event(&e.to_string())));
                    return;
                }
            };
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                    continue;
                };
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                // Upstream failure mid-stream: surface it as an Anthropic `error` event, never as
                // a normal `message_stop`.
                if let Some(message) = upstream_error_message(&val) {
                    let _ = tx.send(Ok(anthropic_error_event(&message)));
                    return;
                }
                if let Some(u) = val.get("usage") {
                    if u.get("prompt_tokens_details").is_some()
                        || u.get("input_tokens_details").is_some()
                        || u.get("prompt_cache_hit_tokens").is_some()
                    {
                        inclusive_prompt_accounting = true;
                    }
                    if let Some(pt) = u.get("prompt_tokens").and_then(|v| v.as_u64()) {
                        in_tokens = Some(pt as u32);
                    }
                    if let Some(ct) = u.get("completion_tokens").and_then(|v| v.as_u64()) {
                        out_tokens = ct as u32;
                    }
                    if let Some(cr) = u
                        .get("prompt_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(|v| v.as_u64())
                        .or_else(|| u.get("cache_read_input_tokens").and_then(|v| v.as_u64()))
                        .or_else(|| u.get("prompt_cache_hit_tokens").and_then(|v| v.as_u64()))
                    {
                        cache_read_tokens = Some(cr);
                    }
                    if let Some(cc) = u
                        .get("cache_creation_input_tokens")
                        .and_then(|v| v.as_u64())
                        .or_else(|| {
                            u.get("prompt_tokens_details")
                                .and_then(|d| d.get("cache_creation_tokens"))
                                .and_then(|v| v.as_u64())
                        })
                    {
                        cache_creation_tokens = Some(cc);
                    }
                }
                let Some(choice) = val.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first()) else {
                    continue;
                };
                if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                    finish_reason = Some(fr.to_string());
                }
                let Some(delta) = choice.get("delta") else { continue };

                if let Some(rc) = delta.get("reasoning_content").and_then(|v| v.as_str()) {
                    if !rc.is_empty() {
                        if open_block.map(|(_, k)| k) != Some("thinking") {
                            if let Some((idx, _)) = open_block.take() {
                                let _ = tx.send(Ok(Event::default().event("content_block_stop").data(
                                    json!({ "type": "content_block_stop", "index": idx }).to_string(),
                                )));
                            }
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            open_block = Some((idx, "thinking"));
                            let _ = tx.send(Ok(Event::default().event("content_block_start").data(
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": { "type": "thinking", "thinking": "" }
                                })
                                .to_string(),
                            )));
                        }
                        if let Some((idx, _)) = open_block {
                            let _ = tx.send(Ok(Event::default().event("content_block_delta").data(
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": { "type": "thinking_delta", "thinking": rc }
                                })
                                .to_string(),
                            )));
                        }
                    }
                }

                if let Some(txt) = delta.get("content").and_then(|v| v.as_str()) {
                    if !txt.is_empty() {
                        if open_block.map(|(_, k)| k) != Some("text") {
                            if let Some((idx, _)) = open_block.take() {
                                let _ = tx.send(Ok(Event::default().event("content_block_stop").data(
                                    json!({ "type": "content_block_stop", "index": idx }).to_string(),
                                )));
                            }
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            open_block = Some((idx, "text"));
                            let _ = tx.send(Ok(Event::default().event("content_block_start").data(
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": { "type": "text", "text": "" }
                                })
                                .to_string(),
                            )));
                        }
                        if let Some((idx, _)) = open_block {
                            let _ = tx.send(Ok(Event::default().event("content_block_delta").data(
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": { "type": "text_delta", "text": txt }
                                })
                                .to_string(),
                            )));
                        }
                    }
                }

                if let Some(tc_frag) = delta.get("tool_calls") {
                    merge_tool_call_delta(&mut tool_calls, tc_frag);
                }
            }
        }

        if let Some((idx, _)) = open_block.take() {
            let _ = tx.send(Ok(Event::default().event("content_block_stop").data(
                json!({ "type": "content_block_stop", "index": idx }).to_string(),
            )));
        }

        // Emit validated tool_use blocks atomically!
        let has_tools = !tool_calls.is_empty();
        for (i, call) in tool_calls.iter().enumerate() {
            let idx = next_block_idx;
            next_block_idx += 1;
            let id = call
                .get("id")
                .and_then(|v| v.as_str())
                .map(String::from)
                .unwrap_or_else(|| format!("toolu_{i}"));
            let name = call
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args_raw = call
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|v| v.as_str())
                .unwrap_or("{}");
            let _ = tx.send(Ok(Event::default().event("content_block_start").data(
                json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": { "type": "tool_use", "id": id, "name": name, "input": {} }
                })
                .to_string(),
            )));
            let _ = tx.send(Ok(Event::default().event("content_block_delta").data(
                json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "input_json_delta", "partial_json": args_raw }
                })
                .to_string(),
            )));
            let _ = tx.send(Ok(Event::default().event("content_block_stop").data(
                json!({ "type": "content_block_stop", "index": idx }).to_string(),
            )));
        }

        let stop_reason = openai_finish_to_anthropic_stop(finish_reason.as_deref(), has_tools);
        let mut delta_usage = json!({ "output_tokens": out_tokens });
        if let Some(m) = delta_usage.as_object_mut() {
            if let Some(pt) = in_tokens {
                let uncached = if inclusive_prompt_accounting {
                    let cached_sum = cache_read_tokens
                        .unwrap_or(0)
                        .saturating_add(cache_creation_tokens.unwrap_or(0));
                    (pt as u64).saturating_sub(cached_sum)
                } else {
                    pt as u64
                };
                m.insert("input_tokens".into(), json!(uncached));
            }
            if let Some(cr) = cache_read_tokens {
                m.insert("cache_read_input_tokens".into(), json!(cr));
            }
            if let Some(cc) = cache_creation_tokens {
                m.insert("cache_creation_input_tokens".into(), json!(cc));
            }
        }
        let _ = tx.send(Ok(Event::default().event("message_delta").data(
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
                "usage": delta_usage
            })
            .to_string(),
        )));
        let _ = tx.send(Ok(Event::default().event("message_stop").data(
            json!({ "type": "message_stop" }).to_string(),
        )));
    });

    let mut resp = Sse::new(rx_to_sse_stream(rx))
        .keep_alive(KeepAlive::default())
        .into_response();
    copy_dyno_headers(&inner_headers, resp.headers_mut());
    resp
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. OPENAI RESPONSES API (`POST /v1/responses`)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct OpenAiResponsesRequest {
    pub model: String,
    pub input: Value,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
}

fn extract_responses_content(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                p.get("text")
                    .and_then(|t| t.as_str())
                    .or_else(|| p.as_str())
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

pub fn responses_to_chat_request(req: OpenAiResponsesRequest) -> ChatCompletionRequest {
    let mut messages = Vec::new();
    if let Some(inst) = req.instructions {
        if !inst.trim().is_empty() {
            messages.push(ChatMessage::text("system", inst));
        }
    }

    match req.input {
        Value::String(s) => {
            messages.push(ChatMessage::text("user", s));
        }
        Value::Array(items) => {
            for item in items {
                let itype = item.get("type").and_then(|v| v.as_str()).unwrap_or("message");
                match itype {
                    "function_call" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let arguments = item
                            .get("arguments")
                            .and_then(|v| v.as_str())
                            .map(String::from)
                            .unwrap_or_else(|| {
                                item.get("arguments")
                                    .map(|v| v.to_string())
                                    .unwrap_or_else(|| "{}".into())
                            });
                        messages.push(ChatMessage {
                            role: "assistant".into(),
                            content: Value::Null,
                            name: None,
                            tool_calls: Some(json!([{
                                "id": call_id,
                                "type": "function",
                                "function": { "name": name, "arguments": arguments }
                            }])),
                            tool_call_id: None,
                            extra: BTreeMap::new(),
                        });
                    }
                    "function_call_output" => {
                        let call_id = item
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0")
                            .to_string();
                        let output = item
                            .get("output")
                            .map(extract_responses_content)
                            .unwrap_or_default();
                        messages.push(ChatMessage {
                            role: "tool".into(),
                            content: Value::String(output),
                            name: None,
                            tool_calls: None,
                            tool_call_id: Some(call_id),
                            extra: BTreeMap::new(),
                        });
                    }
                    _ => {
                        let role = item
                            .get("role")
                            .and_then(|v| v.as_str())
                            .unwrap_or("user");
                        let text = item
                            .get("content")
                            .map(extract_responses_content)
                            .unwrap_or_default();
                        if !text.is_empty() {
                            messages.push(ChatMessage::text(role, text));
                        }
                    }
                }
            }
        }
        other => {
            messages.push(ChatMessage::text("user", other.to_string()));
        }
    }

    let tools = req.tools.map(|list| {
        Value::Array(
            list.into_iter()
                .filter_map(|t| {
                    if t.get("function").is_some() {
                        return Some(t);
                    }
                    let name = t.get("name").and_then(|v| v.as_str())?;
                    Some(json!({
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": t.get("description").and_then(|v| v.as_str()).unwrap_or(""),
                            "parameters": t.get("parameters").cloned().unwrap_or_else(|| json!({ "type": "object", "properties": {} }))
                        }
                    }))
                })
                .collect(),
        )
    });

    let reasoning_effort = req
        .reasoning
        .as_ref()
        .and_then(|r| r.get("effort"))
        .and_then(|v| v.as_str())
        .map(String::from);

    let mut extra = BTreeMap::new();
    if reasoning_effort.is_none() {
        if let Some(r) = req.reasoning.filter(|v| !v.is_null()) {
            extra.insert("reasoning".into(), r);
        }
    }
    if let Some(pck) = req.prompt_cache_key.filter(|s| !s.trim().is_empty()) {
        extra.insert("prompt_cache_key".into(), json!(pck));
    }

    ChatCompletionRequest {
        model: req.model,
        messages,
        temperature: req.temperature,
        top_p: req.top_p,
        max_tokens: req.max_output_tokens,
        stream: req.stream,
        seed: None,
        reasoning_effort,
        tools,
        tool_choice: req.tool_choice,
        extra,
    }
}

/// Responses API `status` (+ `incomplete_details`) for an inner chat `finish_reason`.
fn responses_status(finish_reason: Option<&str>) -> (&'static str, Value) {
    match finish_reason {
        Some("content_filter") => ("incomplete", json!({ "reason": "content_filter" })),
        Some(fr) if is_truncated_finish(fr) => {
            ("incomplete", json!({ "reason": "max_output_tokens" }))
        }
        _ => ("completed", Value::Null),
    }
}

fn chat_resp_to_responses_json(resp: &ChatCompletionResponse) -> Value {
    let choice = resp.choices.first();
    let (status, incomplete_details) =
        responses_status(choice.and_then(|c| c.finish_reason.as_deref()));
    let mut output_items = Vec::new();
    let mut output_text = String::new();

    if let Some(c) = choice {
        if let Some(ref text) = c.message.content {
            if !text.is_empty() {
                output_text = text.clone();
                output_items.push(json!({
                    "id": format!("msg_{}", resp.id.trim_start_matches("chatcmpl-")),
                    "type": "message",
                    "status": status,
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": text,
                        "annotations": []
                    }]
                }));
            }
        }
        if let Some(Value::Array(ref calls)) = c.message.tool_calls {
            for (idx, call) in calls.iter().enumerate() {
                let call_id = call
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| format!("call_{idx}"));
                let name = call
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let arguments = call
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                output_items.push(json!({
                    "id": format!("fc_{idx}"),
                    "type": "function_call",
                    "status": "completed",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments
                }));
            }
        }
    }

    let resp_id = format!("resp_{}", resp.id.trim_start_matches("chatcmpl-"));
    let mut usage_obj = json!({
        "input_tokens": resp.usage.prompt_tokens,
        "output_tokens": resp.usage.completion_tokens,
        "total_tokens": resp.usage.total_tokens
    });
    if let Some(cached) = resp.usage.cached_input_tokens() {
        if let Some(m) = usage_obj.as_object_mut() {
            m.insert(
                "input_tokens_details".into(),
                json!({ "cached_tokens": cached }),
            );
        }
    }
    json!({
        "id": resp_id,
        "object": "response",
        "created_at": resp.created,
        "status": status,
        "incomplete_details": incomplete_details,
        "model": resp.model,
        "output": output_items,
        "output_text": output_text,
        "usage": usage_obj
    })
}

/// Native OpenAI Responses endpoint (`POST /v1/responses`).
pub async fn openai_responses_handler(
    State(state): State<ProxyState>,
    headers: HeaderMap,
    Json(body): Json<OpenAiResponsesRequest>,
) -> Response {
    let want_stream = body.stream.unwrap_or(false);
    let req_model = body.model.clone();
    let chat_req = responses_to_chat_request(body);
    let inner_resp = chat_completions_handler(State(state), headers, Json(chat_req)).await;
    let status = inner_resp.status();
    let inner_headers = inner_resp.headers().clone();

    if !status.is_success() {
        return inner_resp;
    }

    if !want_stream {
        let bytes = match to_bytes(inner_resp.into_body(), MAX_INTERNAL_BODY_BYTES).await {
            Ok(b) => b,
            Err(e) => {
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": { "message": e.to_string(), "type": "api_error" } })),
                )
                    .into_response();
            }
        };
        let parsed: ChatCompletionResponse = match serde_json::from_slice(&bytes) {
            Ok(p) => p,
            Err(e) => {
                return (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({ "error": { "message": e.to_string(), "type": "api_error" } })),
                )
                    .into_response();
            }
        };
        let mut resp = Json(chat_resp_to_responses_json(&parsed)).into_response();
        copy_dyno_headers(&inner_headers, resp.headers_mut());
        return resp;
    }

    // Live incremental OpenAI Responses SSE stream
    let body_stream = inner_resp.into_body().into_data_stream();
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let resp_id = format!("resp_dyno_{}", Utc::now().timestamp_nanos_opt().unwrap_or(0));
        let created_at = Utc::now().timestamp();
        let _ = tx.send(Ok(Event::default().event("response.created").data(
            json!({
                "type": "response.created",
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created_at,
                    "status": "in_progress",
                    "model": req_model,
                    "output": []
                }
            })
            .to_string(),
        )));

        let mut buf = String::new();
        let mut full_text = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        let mut in_tok: u32 = 0;
        let mut out_tok: u32 = 0;
        let mut cached_tok: Option<u64> = None;
        let mut finish_reason: Option<String> = None;
        let failed_event = |message: &str| {
            Event::default().event("response.failed").data(
                json!({
                    "type": "response.failed",
                    "response": {
                        "id": resp_id,
                        "object": "response",
                        "created_at": created_at,
                        "status": "failed",
                        "error": { "code": "server_error", "message": message },
                        "model": req_model,
                        "output": []
                    }
                })
                .to_string(),
            )
        };

        let mut stream = body_stream;
        while let Some(chunk_res) = stream.next().await {
            let bytes = match chunk_res {
                Ok(b) => b,
                Err(e) => {
                    let _ = tx.send(Ok(failed_event(&e.to_string())));
                    return;
                }
            };
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = buf.find('\n') {
                let line = buf[..nl].trim().to_string();
                buf.drain(..=nl);
                let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                    continue;
                };
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(message) = upstream_error_message(&val) {
                    let _ = tx.send(Ok(failed_event(&message)));
                    return;
                }
                if let Some(u) = val.get("usage") {
                    if let Some(pt) = u.get("prompt_tokens").and_then(|v| v.as_u64()) {
                        in_tok = pt as u32;
                    }
                    if let Some(ct) = u.get("completion_tokens").and_then(|v| v.as_u64()) {
                        out_tok = ct as u32;
                    }
                    if let Some(c) = u
                        .get("prompt_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(|v| v.as_u64())
                        .or_else(|| u.get("cache_read_input_tokens").and_then(|v| v.as_u64()))
                        .or_else(|| u.get("prompt_cache_hit_tokens").and_then(|v| v.as_u64()))
                    {
                        cached_tok = Some(c);
                    }
                }
                let Some(choice) = val.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first()) else {
                    continue;
                };
                if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                    finish_reason = Some(fr.to_string());
                }
                let Some(delta) = choice.get("delta") else {
                    continue;
                };
                if let Some(txt) = delta.get("content").and_then(|v| v.as_str()) {
                    if !txt.is_empty() {
                        full_text.push_str(txt);
                        let _ = tx.send(Ok(Event::default().event("response.output_text.delta").data(
                            json!({
                                "type": "response.output_text.delta",
                                "delta": txt
                            })
                            .to_string(),
                        )));
                    }
                }
                if let Some(tc_frag) = delta.get("tool_calls") {
                    merge_tool_call_delta(&mut tool_calls, tc_frag);
                }
            }
        }

        let (status, incomplete_details) = responses_status(finish_reason.as_deref());
        let mut output_items = Vec::new();
        if !full_text.is_empty() {
            let msg_item = json!({
                "id": format!("msg_{resp_id}"),
                "type": "message",
                "status": status,
                "role": "assistant",
                "content": [{ "type": "output_text", "text": full_text, "annotations": [] }]
            });
            let _ = tx.send(Ok(Event::default().event("response.output_item.done").data(
                json!({ "type": "response.output_item.done", "item": msg_item }).to_string(),
            )));
            output_items.push(msg_item);
        }
        for (idx, call) in tool_calls.iter().enumerate() {
            let call_id = call
                .get("id")
                .and_then(|v| v.as_str())
                .map(String::from)
                .unwrap_or_else(|| format!("call_{idx}"));
            let name = call
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let arguments = call
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|v| v.as_str())
                .unwrap_or("{}");
            let fc_item = json!({
                "id": format!("fc_{idx}"),
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": name,
                "arguments": arguments
            });
            let _ = tx.send(Ok(Event::default().event("response.output_item.done").data(
                json!({ "type": "response.output_item.done", "item": fc_item }).to_string(),
            )));
            output_items.push(fc_item);
        }

        let terminal = if status == "completed" {
            "response.completed"
        } else {
            "response.incomplete"
        };
        let mut usage_obj = json!({
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok
        });
        if let Some(c) = cached_tok {
            if let Some(m) = usage_obj.as_object_mut() {
                m.insert("input_tokens_details".into(), json!({ "cached_tokens": c }));
            }
        }
        let _ = tx.send(Ok(Event::default().event(terminal).data(
            json!({
                "type": terminal,
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created_at,
                    "status": status,
                    "incomplete_details": incomplete_details,
                    "model": req_model,
                    "output": output_items,
                    "output_text": full_text,
                    "usage": usage_obj
                }
            })
            .to_string(),
        )));
    });

    let mut resp = Sse::new(rx_to_sse_stream(rx))
        .keep_alive(KeepAlive::default())
        .into_response();
    copy_dyno_headers(&inner_headers, resp.headers_mut());
    resp
}
