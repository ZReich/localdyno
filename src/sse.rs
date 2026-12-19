//! OpenAI-compatible SSE encoding for proxy responses.
//!
//! Two modes:
//! - **live**: upstream deltas are forwarded the moment they arrive (passthrough and single-call
//!   terminal strategies). Dropping the response stream cancels the upstream request.
//! - **buffered**: multi-branch / judged strategies emit their chunks only after a winner is selected.

use crate::openai::{indexed_tool_calls, merge_tool_call_delta, StreamDelta, UpstreamApiError, Usage};
use anyhow::{anyhow, Result};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::{stream, StreamExt};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::task::JoinHandle;
use tokio_util::sync::DropGuard;

/// Identity fields repeated on every `chat.completion.chunk`.
#[derive(Debug, Clone)]
pub struct ChunkMeta {
    pub id: String,
    pub created: i64,
    pub model: String,
}

impl ChunkMeta {
    fn chunk(&self, delta: Value, finish_reason: Option<&str>) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }]
        })
    }

    fn event(&self, delta: Value, finish_reason: Option<&str>) -> Event {
        Event::default().data(self.chunk(delta, finish_reason).to_string())
    }
}

/// What a finished live stream reports in its closing chunk.
#[derive(Debug, Clone)]
pub struct StreamFinal {
    pub finish_reason: String,
    pub usage: Usage,
}

/// The task driving the upstream call. `Err` carries a structured upstream/DAG error (preserving
/// upstream `type` and `code` such as `server_error` / `invalid_tool_output` when present).
pub type StreamTask = JoinHandle<Result<StreamFinal, UpstreamApiError>>;

fn done_event() -> Event {
    Event::default().data("[DONE]")
}

fn sse_response(events: impl stream::Stream<Item = Result<Event, Infallible>> + Send + 'static) -> Response {
    Sse::new(events)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// Buffered SSE for strategies that must pick a winner before anything is shown:
/// one chunk each for reasoning, content, and tool calls, then the finish chunk (carrying `usage`
/// when any tokens were spent, matching the live path).
pub fn buffered_sse(
    meta: &ChunkMeta,
    content: String,
    reasoning: String,
    tool_calls: Option<&Value>,
    finish_reason: &str,
    usage: Option<&Usage>,
) -> Response {
    let mut events = Vec::new();
    if !reasoning.is_empty() {
        events.push(meta.event(
            json!({ "role": "assistant", "reasoning_content": reasoning }),
            None,
        ));
    }
    events.push(meta.event(json!({ "role": "assistant", "content": content }), None));
    if let Some(calls) = tool_calls {
        events.push(meta.event(json!({ "tool_calls": indexed_tool_calls(calls) }), None));
    }
    let mut fin = meta.chunk(json!({}), Some(finish_reason));
    if let Some(u) = usage.filter(|u| u.total_tokens > 0) {
        fin["usage"] = json!(u);
    }
    events.push(Event::default().data(fin.to_string()));
    events.push(done_event());
    sse_response(stream::iter(events.into_iter().map(Ok)))
}

struct LiveState<G = ()> {
    meta: ChunkMeta,
    rx: UnboundedReceiver<StreamDelta>,
    task: Option<StreamTask>,
    queue: VecDeque<Event>,
    role_sent: bool,
    /// Cancels the upstream request when the downstream client drops this stream.
    _cancel_on_drop: DropGuard,
    /// Optional RAII foreground guard held until downstream EOF or client drop.
    _stream_guard: G,
}

impl<G> LiveState<G> {
    fn push_delta(&mut self, delta: StreamDelta) {
        let (key, value) = match delta {
            StreamDelta::Reasoning(text) => ("reasoning_content", Value::String(text)),
            StreamDelta::Content(text) => ("content", Value::String(text)),
            StreamDelta::ToolCalls(fragment) => ("tool_calls", fragment),
        };
        let mut body = serde_json::Map::new();
        if !self.role_sent {
            body.insert("role".into(), json!("assistant"));
            self.role_sent = true;
        }
        body.insert(key.into(), value);
        self.queue.push_back(self.meta.event(Value::Object(body), None));
    }

    /// A clean finish closes with the finish chunk and `[DONE]`; a fatal upstream error closes with
    /// only the error envelope (preserving upstream `type`/`code`/`param` when present), so clients
    /// never mistake a failed stream for a completed one and can apply native retry policies.
    fn push_final(&mut self, outcome: Result<StreamFinal, UpstreamApiError>) {
        match outcome {
            Ok(fin) => {
                let mut chunk = self.meta.chunk(json!({}), Some(&fin.finish_reason));
                chunk["usage"] = json!(fin.usage);
                self.queue.push_back(Event::default().data(chunk.to_string()));
                self.queue.push_back(done_event());
            }
            Err(err) => self.queue.push_back(Event::default().data(
                err.to_error_json("upstream_error").to_string(),
            )),
        }
    }
}

/// Live SSE: waits for the first upstream delta (so an upstream that fails before producing anything
/// still surfaces as `Err` for a proper HTTP error), then streams every later delta as it arrives.
/// `cancel_on_drop` fires when the client disconnects, at any point from this call onward.
pub async fn live_sse(
    meta: ChunkMeta,
    rx: UnboundedReceiver<StreamDelta>,
    task: StreamTask,
    cancel_on_drop: DropGuard,
) -> Result<Response, UpstreamApiError> {
    live_sse_with_guard(meta, rx, task, cancel_on_drop, ()).await
}

/// Live SSE variant that retains an RAII guard until the downstream HTTP response stream
/// finishes draining `[DONE]` or the client drops the connection.
pub async fn live_sse_with_guard<G: Send + 'static>(
    meta: ChunkMeta,
    mut rx: UnboundedReceiver<StreamDelta>,
    task: StreamTask,
    cancel_on_drop: DropGuard,
    stream_guard: G,
) -> Result<Response, UpstreamApiError> {
    let first = rx.recv().await;
    let mut state = LiveState {
        meta,
        rx,
        task: Some(task),
        queue: VecDeque::new(),
        role_sent: false,
        _cancel_on_drop: cancel_on_drop,
        _stream_guard: stream_guard,
    };
    match first {
        Some(delta) => state.push_delta(delta),
        // The call ended without a single delta: an empty completion, or a failure before first byte.
        None => {
            let outcome = join_task(state.task.take()).await?;
            state.push_final(Ok(outcome));
        }
    }
    Ok(sse_response(stream::unfold(state, next_live_event)))
}

async fn join_task(task: Option<StreamTask>) -> Result<StreamFinal, UpstreamApiError> {
    match task {
        Some(handle) => handle
            .await
            .unwrap_or_else(|e| Err(UpstreamApiError::plain(format!("stream task failed: {e}")))),
        None => Err(UpstreamApiError::plain("stream task already consumed")),
    }
}

async fn next_live_event<G>(
    mut state: LiveState<G>,
) -> Option<(Result<Event, Infallible>, LiveState<G>)> {
    loop {
        if let Some(event) = state.queue.pop_front() {
            return Some((Ok(event), state));
        }
        match state.rx.recv().await {
            Some(delta) => state.push_delta(delta),
            // Every sender is gone: the upstream call finished. Emit the closing chunks once.
            None => {
                let task = state.task.take()?;
                let outcome = join_task(Some(task)).await;
                state.push_final(outcome);
            }
        }
    }
}

/// When each marker of a two-part SSE body reached the client (used by `self-test` and the streaming tests).
#[derive(Debug, Clone)]
pub struct SseTiming {
    pub first_marker: Duration,
    pub total: Duration,
    pub body: String,
}

/// Reads an SSE response chunk by chunk and proves it was incremental: `first` must reach the client
/// before `second` has been sent at all. `started` is the instant the request was issued.
pub async fn probe_sse_timing(
    resp: reqwest::Response,
    started: Instant,
    first: &str,
    second: &str,
) -> Result<SseTiming> {
    let mut chunks = resp.bytes_stream();
    let mut body = String::new();
    let mut first_marker = None;
    while let Some(chunk) = chunks.next().await {
        body.push_str(&String::from_utf8_lossy(&chunk?));
        if first_marker.is_none() && body.contains(first) {
            if body.contains(second) {
                return Err(anyhow!(
                    "'{first}' and '{second}' arrived together: the stream was buffered, not incremental"
                ));
            }
            first_marker = Some(started.elapsed());
        }
    }
    let first_marker = first_marker.ok_or_else(|| anyhow!("'{first}' never arrived: {body}"))?;
    if !body.contains(second) || !body.contains("[DONE]") {
        return Err(anyhow!("stream ended without '{second}' and [DONE]: {body}"));
    }
    Ok(SseTiming {
        first_marker,
        total: started.elapsed(),
        body,
    })
}

/// Reassembles complete tool calls from the `delta.tool_calls` fragments of an SSE body.
pub fn tool_calls_from_sse(body: &str) -> Vec<Value> {
    let mut calls = Vec::new();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        if let Ok(chunk) = serde_json::from_str::<Value>(data.trim()) {
            if let Some(fragment) = chunk["choices"][0]["delta"].get("tool_calls") {
                merge_tool_call_delta(&mut calls, fragment);
            }
        }
    }
    calls
}
