//! Wave 4 end-to-end tests ("Zero-Latency, Zero-Friction, Zero-Silent-Failure Shim"):
//! 1. Transparent `WILD-Z100` internal loop: `dyno_slice_handle` answered in RAM, never shown to clients.
//! 2. Coalesced token odometer: in-memory request path, deterministic `flush()`, flush on drop.
//! 3. Staged 2-first `WILD-Z106` escrow: the third vote fires only as a tiebreaker.
//! 4. Strict truncation / error propagation across Chat Completions, Anthropic Messages, Responses.
//! 5. DAG single-flight: a parent shared by parallel branches executes exactly once.

use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use futures_util::stream;
use localdyno::dag::execute_strategy_dag;
use localdyno::odometer::TokenOdometer;
use localdyno::openai::{ChatCompletionRequest, UpstreamClient, UpstreamEndpoint, Usage};
use localdyno::proxy::{build_router, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::schema::{ComputeTier, FrameCatalog, StrategyManifest};
use localdyno::sse::{buffered_sse, tool_calls_from_sse, ChunkMeta};
use regex::Regex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::Mutex;

const MODEL: &str = "GLM-5.3-Flash";

/// Per-marker call counts and every request body the scripted upstream received.
#[derive(Clone, Default)]
struct Upstream {
    calls: Arc<Mutex<HashMap<&'static str, usize>>>,
    bodies: Arc<Mutex<Vec<Value>>>,
}

impl Upstream {
    async fn calls(&self, marker: &'static str) -> usize {
        self.calls.lock().await.get(marker).copied().unwrap_or(0)
    }

    async fn last_body_with(&self, marker: &str) -> Value {
        self.bodies
            .lock()
            .await
            .iter()
            .rev()
            .find(|b| b.to_string().contains(marker))
            .cloned()
            .expect("upstream saw a request with the marker")
    }
}

fn completion(content: &str, tool_calls: Option<Value>, finish: &str, pt: u32, ct: u32) -> Response {
    Json(json!({
        "id": "chatcmpl-w4",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content, "tool_calls": tool_calls },
            "finish_reason": finish
        }],
        "usage": { "prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct }
    }))
    .into_response()
}

fn chunk(delta: Value, finish: Option<&str>) -> Value {
    json!({
        "id": "w4-stream", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }]
    })
}

/// SSE body with the given `data:` payloads and NO `[DONE]` terminator.
fn sse(payloads: Vec<Value>) -> Response {
    let events = payloads
        .into_iter()
        .map(|v| Ok::<Event, Infallible>(Event::default().data(v.to_string())));
    Sse::new(stream::iter(events)).into_response()
}

fn slice_call(id: &str, args: Value) -> Value {
    json!({ "id": id, "type": "function", "function": { "name": "dyno_slice_handle", "arguments": args.to_string() } })
}

fn weather_call() -> Value {
    json!({ "id": "call_weather", "type": "function", "function": { "name": "get_weather", "arguments": r#"{"city":"Denver"}"# } })
}

async fn scripted(up: Upstream, body: Value) -> Response {
    up.bodies.lock().await.push(body.clone());
    let text = body.to_string();
    let markers = [
        "Z100_LOOP_TEST", "Z100_STREAM_TEST", "Z100_CAP_TEST", "Z100_MIXED_TEST", "Z100_RETRY_TEST",
        "ESCROW_AGREE", "ESCROW_SPLIT", "TRUNC_JSON", "TRUNC_SSE", "ERROR_SSE", "EOF_SSE",
        "PARENT_NODE_MARKER", "PARENT_FAIL_MARKER", "RELAY_MARKER",
    ];
    let Some(marker) = markers.into_iter().find(|m| text.contains(m)) else {
        return completion("OK", None, "stop", 10, 2);
    };
    let n = {
        let mut calls = up.calls.lock().await;
        let c = calls.entry(marker).or_insert(0);
        *c += 1;
        *c - 1
    };
    let handle = Regex::new(r"\$LD_H[0-9a-f]{8}")
        .unwrap()
        .find(&text)
        .map(|m| m.as_str().to_string())
        .unwrap_or_default();
    let failed_sum = json!({
        "handle": handle, "op": "aggregate", "where_field": "status", "where_op": "eq",
        "where_value": "failed", "agg_op": "sum", "agg_field": "amount"
    });

    match marker {
        "Z100_LOOP_TEST" | "Z100_STREAM_TEST" if n == 0 => completion(
            "",
            // Two identical queries: answered once, replied to twice.
            Some(json!([slice_call("call_z1", failed_sum.clone()), slice_call("call_z2", failed_sum)])),
            "tool_calls",
            100,
            20,
        ),
        "Z100_LOOP_TEST" | "Z100_STREAM_TEST" => {
            completion("Failed invoices total 32500.", None, "stop", 150, 10)
        }
        "Z100_CAP_TEST" => completion(
            "",
            Some(json!([slice_call(&format!("call_cap_{n}"), json!({ "handle": handle, "op": "slice", "limit": 2 }))])),
            "tool_calls",
            50,
            5,
        ),
        // Round 2 emits an invalid client tool; the Z22b repair retry then re-asks for a handle query.
        "Z100_RETRY_TEST" => match n {
            0 => completion("", Some(json!([slice_call("call_r0", failed_sum)])), "tool_calls", 40, 5),
            1 => completion(
                "",
                Some(json!([{ "id": "call_bad", "type": "function",
                    "function": { "name": "get_weather", "arguments": r#"{"town":"Denver"}"# } }])),
                "tool_calls",
                40,
                5,
            ),
            _ => completion("", Some(json!([slice_call("call_r2", failed_sum)])), "tool_calls", 40, 5),
        },
        "Z100_MIXED_TEST" => completion(
            "Checking both.",
            Some(json!([slice_call("call_mix", failed_sum), weather_call()])),
            "tool_calls",
            60,
            8,
        ),
        "ESCROW_AGREE" | "ESCROW_SPLIT" if n == 0 => {
            completion("Let me analyze the Hamiltonian...", None, "length", 30, 100)
        }
        "ESCROW_AGREE" | "ESCROW_SPLIT" => {
            tokio::time::sleep(Duration::from_millis(150)).await;
            let ans = match (marker, n) {
                ("ESCROW_AGREE", _) => "B",
                (_, 1) => "A",
                _ => "C",
            };
            completion(&format!("Verified vote {n}. ANSWER: {ans}"), None, "stop", 35, 15)
        }
        "TRUNC_JSON" => completion("The derivation continues past the budg", None, "length", 40, 64),
        "TRUNC_SSE" => sse(vec![
            chunk(json!({ "role": "assistant", "content": "Cut off mid-sent" }), None),
            json!({
                "id": "w4-stream", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "length" }],
                "usage": { "prompt_tokens": 12, "completion_tokens": 64, "total_tokens": 76 }
            }),
        ]),
        "ERROR_SSE" => sse(vec![
            chunk(json!({ "role": "assistant", "content": "Partial " }), None),
            json!({ "error": { "message": "boom: upstream OOM" } }),
        ]),
        // The connection ends after a half-written tool call: no finish_reason, no [DONE].
        "EOF_SSE" => sse(vec![
            chunk(json!({ "role": "assistant", "content": "Let me call " }), None),
            chunk(
                json!({ "tool_calls": [{ "index": 0, "id": "call_cut", "type": "function",
                    "function": { "name": "get_weather", "arguments": "{\"ci" } }] }),
                None,
            ),
        ]),
        "PARENT_NODE_MARKER" => {
            tokio::time::sleep(Duration::from_millis(100)).await;
            completion("Parent draft: the answer is \\boxed{42}.", None, "stop", 20, 30)
        }
        "PARENT_FAIL_MARKER" => {
            tokio::time::sleep(Duration::from_millis(100)).await;
            (StatusCode::INTERNAL_SERVER_ERROR, "parent exploded").into_response()
        }
        _ => completion("Relay verified \\boxed{42}.", None, "stop", 20, 10),
    }
}

async fn spawn_upstream() -> (String, Upstream) {
    let up = Upstream::default();
    let up_c = up.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| scripted(up_c.clone(), body)),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}/v1"), up)
}

fn upstream_client(base_url: &str) -> UpstreamClient {
    UpstreamClient::new(
        UpstreamEndpoint {
            base_url: base_url.to_string(),
            model: Some(MODEL.into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap()
}

/// Chained proxy (`--chain`) in front of the scripted upstream.
async fn spawn_proxy() -> (String, Upstream, reqwest::Client) {
    let (base_url, up) = spawn_upstream().await;
    let (loaded, report) = validate_and_load(Path::new(".")).unwrap();
    assert!(report.is_ok(), "{:?}", report.errors);
    let mut state = ProxyState::new(
        Arc::new(loaded),
        Arc::new(upstream_client(&base_url)),
        None,
        ComputeTier::SingleLow,
    );
    state.chain_enabled = true;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    (format!("http://{addr}"), up, reqwest::Client::new())
}

/// A ~25KB tool output (250 orders, 25 failed worth 32,500 in total).
fn giant_orders_json() -> String {
    let rows: Vec<Value> = (1..=250)
        .map(|i| {
            json!({
                "id": i,
                "region": if i % 2 == 0 { "west" } else { "east" },
                "status": if i % 10 == 0 { "failed" } else { "ok" },
                "amount": (i as f64) * 10.0,
                "memo": format!("Enterprise invoice record #{i} with audit trail padding text")
            })
        })
        .collect();
    let raw = serde_json::to_string(&rows).unwrap();
    assert!(raw.len() >= 4096);
    raw
}

fn z100_request(marker: &str, stream: bool) -> Value {
    json!({
        "model": MODEL,
        "stream": stream,
        "messages": [
            { "role": "user", "content": format!("{marker}: what is the total amount of failed orders?") },
            { "role": "assistant", "content": null, "tool_calls": [{
                "id": "call_dump", "type": "function", "function": { "name": "dump_orders", "arguments": "{}" }
            }] },
            { "role": "tool", "tool_call_id": "call_dump", "content": giant_orders_json() }
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather by city",
                "parameters": { "type": "object", "required": ["city"], "properties": { "city": { "type": "string" } } }
            }
        }]
    })
}

fn header<'a>(resp: &'a reqwest::Response, name: &str) -> Option<&'a str> {
    resp.headers().get(name).and_then(|v| v.to_str().ok())
}

// ── 1. Transparent Z100 internal loop ────────────────────────────────────────

#[tokio::test]
async fn wave4_z100_loop_resolves_handle_queries_without_client_round_trip() {
    let (proxy, up, http) = spawn_proxy().await;
    let resp = http
        .post(format!("{proxy}/v1/chat/completions"))
        .header("x-dyno-session", "w4-z100-loop")
        .json(&z100_request("Z100_LOOP_TEST", false))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(header(&resp, "x-localdyno-z100-loop"), Some("resolved(1_rounds)"));
    assert!(header(&resp, "x-localdyno-lazy-handles").is_some_and(|h| h.starts_with("$LD_H")));
    let body: Value = resp.json().await.unwrap();
    assert!(!body.to_string().contains("dyno_slice_handle"), "client saw the synthetic tool: {body}");
    let choice = &body["choices"][0];
    assert_eq!(choice["message"]["content"], "Failed invoices total 32500.");
    assert!(choice["message"]["tool_calls"].is_null());
    assert_eq!(choice["finish_reason"], "stop");
    // Usage accumulates honestly across both upstream rounds.
    assert_eq!(body["usage"]["prompt_tokens"], 250);
    assert_eq!(body["usage"]["completion_tokens"], 30);
    assert_eq!(up.calls("Z100_LOOP_TEST").await, 2);

    // Round 2 carried the synthetic assistant turn plus one compact RAM answer per call id.
    let round2 = up.last_body_with("Z100_LOOP_TEST").await;
    let msgs = round2["messages"].as_array().unwrap();
    let tool_turns: Vec<&Value> = msgs.iter().filter(|m| m["name"] == "dyno_slice_handle").collect();
    assert_eq!(tool_turns.len(), 2);
    let ids: Vec<&str> = tool_turns.iter().map(|m| m["tool_call_id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["call_z1", "call_z2"]);
    for turn in &tool_turns {
        let raw = turn["content"].as_str().unwrap();
        assert!(raw.len() <= 4096, "tool result must stay <= 4KB, got {}", raw.len());
        let res: Value = serde_json::from_str(raw).unwrap();
        assert_eq!(res["ok"], true);
        assert_eq!(res["data"]["value"].as_f64(), Some(32500.0));
    }
    let assistant = &msgs[msgs.len() - 3];
    assert_eq!(assistant["role"], "assistant");
    assert_eq!(assistant["tool_calls"][0]["function"]["name"], "dyno_slice_handle");
}

#[tokio::test]
async fn wave4_z100_loop_streams_final_answer_and_hides_synthetic_calls() {
    let (proxy, up, http) = spawn_proxy().await;
    let body = http
        .post(format!("{proxy}/v1/chat/completions"))
        .header("x-dyno-session", "w4-z100-stream")
        .json(&z100_request("Z100_STREAM_TEST", true))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(body.contains("Failed invoices total 32500."), "{body}");
    assert!(body.contains("[DONE]"), "{body}");
    assert!(!body.contains("dyno_slice_handle"), "{body}");
    assert!(tool_calls_from_sse(&body).is_empty());
    assert_eq!(up.calls("Z100_STREAM_TEST").await, 2);
}

#[tokio::test]
async fn wave4_z100_loop_hard_caps_rounds_and_strips_mixed_batches() {
    let (proxy, up, http) = spawn_proxy().await;

    // A model that never stops asking: 1 call + 2 internal rounds, then the loop stops.
    let resp = http
        .post(format!("{proxy}/v1/chat/completions"))
        .header("x-dyno-session", "w4-z100-cap")
        .json(&z100_request("Z100_CAP_TEST", false))
        .send()
        .await
        .unwrap();
    assert_eq!(header(&resp, "x-localdyno-z100-loop"), Some("capped(2_rounds)"));
    let body: Value = resp.json().await.unwrap();
    assert!(!body.to_string().contains("dyno_slice_handle"), "{body}");
    assert!(body["choices"][0]["message"]["tool_calls"].is_null());
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(up.calls("Z100_CAP_TEST").await, 3, "MAX_Z100_INTERNAL_ROUNDS = 2");

    // Mixed batch: only the client-owned tool survives; no extra upstream round.
    let resp = http
        .post(format!("{proxy}/v1/chat/completions"))
        .header("x-dyno-session", "w4-z100-mixed")
        .json(&z100_request("Z100_MIXED_TEST", false))
        .send()
        .await
        .unwrap();
    assert_eq!(header(&resp, "x-localdyno-z100-loop"), Some("stripped(1_calls)"));
    let body: Value = resp.json().await.unwrap();
    let calls = body["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(up.calls("Z100_MIXED_TEST").await, 1);
}

#[tokio::test]
async fn wave4_z100_synthetic_tool_never_escapes_through_firewall_repair_retry() {
    let (proxy, up, http) = spawn_proxy().await;
    for stream in [false, true] {
        let session = format!("w4-z100-retry-{stream}");
        let resp = http
            .post(format!("{proxy}/v1/chat/completions"))
            .header("x-dyno-session", session)
            .json(&z100_request("Z100_RETRY_TEST", stream))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let body = resp.text().await.unwrap();
        assert!(!body.contains("dyno_slice_handle"), "stream={stream}: {body}");
        assert!(!body.contains("call_r2"), "stream={stream}: {body}");
        if stream {
            assert!(tool_calls_from_sse(&body).is_empty(), "{body}");
        } else {
            let json: Value = serde_json::from_str(&body).unwrap();
            assert!(json["choices"][0]["message"]["tool_calls"].is_null(), "{json}");
            assert_eq!(json["choices"][0]["finish_reason"], "stop");
        }
    }
    // Per request: 1 call + 1 internal round + 1 Z22b repair retry.
    assert_eq!(up.calls("Z100_RETRY_TEST").await, 6);
}

// ── 2. Coalesced token odometer ──────────────────────────────────────────────

fn fresh_state_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "localdyno-w4-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[tokio::test]
async fn wave4_odometer_records_in_memory_and_flushes_atomically() {
    let dir = fresh_state_dir("odo");
    let file = dir.join(localdyno::odometer::ODOMETER_FILENAME);

    let odo = TokenOdometer::load_for_state_dir(Some(&dir));
    let t0 = Instant::now();
    for _ in 0..1000 {
        odo.record(10, 5, "GLM-5.3-Flash", "server-1", Some("wild-z41"));
    }
    odo.record_pipeline_metrics(1, 400, 25, 60);
    assert!(t0.elapsed() < Duration::from_secs(1), "request path must not block on disk");
    assert!(!file.exists(), "no file I/O on the request path");
    assert!(odo.is_dirty());

    odo.flush().unwrap();
    assert!(file.exists());
    assert!(!odo.is_dirty());
    let reloaded = TokenOdometer::load_for_state_dir(Some(&dir)).snapshot();
    assert_eq!(reloaded.requests, 1000);
    assert_eq!(reloaded.total_tokens, 15_000);
    assert_eq!(reloaded.by_strategy["wild-z41"].requests, 1000);
    assert_eq!(reloaded.prompt_tokens_trimmed, 25);

    // The background flusher persists without an explicit flush...
    odo.record(1, 1, "GLM-5.3-Flash", "server-1", None);
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(TokenOdometer::load_for_state_dir(Some(&dir)).snapshot().requests, 1001);

    // ...and dropping the owner flushes whatever is still pending.
    odo.record(1, 1, "GLM-5.3-Flash", "server-1", None);
    drop(odo);
    assert_eq!(TokenOdometer::load_for_state_dir(Some(&dir)).snapshot().requests, 1002);
    let _ = std::fs::remove_dir_all(&dir);

    // In-memory odometers never become dirty, never spawn a flusher, never touch disk.
    let mem = TokenOdometer::in_memory();
    mem.record(100, 50, "mock", "primary", None);
    assert!(!mem.is_persistent());
    assert!(!mem.is_dirty());
    assert!(!mem.start_background_flusher());
    mem.flush().unwrap();
    assert_eq!(mem.snapshot().total_tokens, 150);
}

// ── 3. Staged 2-first Z106 escrow ────────────────────────────────────────────

async fn escrow(proxy: &str, http: &reqwest::Client, marker: &str) -> reqwest::Response {
    http.post(format!("{proxy}/v1/chat/completions"))
        .header("x-dyno-escrow", "1")
        .json(&json!({
            "model": MODEL,
            "stream": false,
            "messages": [{ "role": "user", "content": format!("{marker}\nA) x\nB) y\nC) z\nD) w\nFinish with ANSWER: X.") }]
        }))
        .send()
        .await
        .unwrap()
}

#[tokio::test]
async fn wave4_escrow_skips_third_vote_when_first_two_agree() {
    let (proxy, up, http) = spawn_proxy().await;
    let resp = escrow(&proxy, &http, "ESCROW_AGREE").await;
    assert_eq!(header(&resp, "x-localdyno-escrow"), Some("escalated_2way_agree"));
    assert_eq!(header(&resp, "x-dyno-escalated"), Some("true"));
    // Both 150ms votes ran in parallel: wall time is the critical path, not their sum.
    let wall: u64 = header(&resp, "x-dyno-wall-ms").unwrap().parse().unwrap();
    assert!(wall < 290, "critical-path wall time expected, got {wall}ms");
    let body: Value = resp.json().await.unwrap();
    assert!(body["choices"][0]["message"]["content"].as_str().unwrap().contains("ANSWER: B"));
    assert_eq!(body["usage"]["prompt_tokens"], 30 + 35 * 2);
    assert_eq!(body["usage"]["completion_tokens"], 100 + 15 * 2);
    assert_eq!(up.calls("ESCROW_AGREE").await, 3, "1 probe + 2 agreeing votes, branch 3 skipped");
}

#[tokio::test]
async fn wave4_escrow_runs_tiebreak_branch_on_disagreement() {
    let (proxy, up, http) = spawn_proxy().await;
    let resp = escrow(&proxy, &http, "ESCROW_SPLIT").await;
    assert_eq!(header(&resp, "x-localdyno-escrow"), Some("escalated_3way"));
    let body: Value = resp.json().await.unwrap();
    assert!(body["choices"][0]["message"]["content"].as_str().unwrap().contains("ANSWER: C"));
    assert_eq!(body["usage"]["prompt_tokens"], 30 + 35 * 3);
    assert_eq!(up.calls("ESCROW_SPLIT").await, 4, "1 probe + 2 split votes + 1 tiebreak");
}

// ── 4. Strict truncation & error propagation ─────────────────────────────────

#[tokio::test]
async fn wave4_responses_and_anthropic_report_truncation_honestly() {
    let (proxy, _up, http) = spawn_proxy().await;

    let responses: Value = http
        .post(format!("{proxy}/v1/responses"))
        .json(&json!({ "model": MODEL, "input": "TRUNC_JSON derive it" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(responses["status"], "incomplete");
    assert_eq!(responses["incomplete_details"]["reason"], "max_output_tokens");

    let responses_sse = http
        .post(format!("{proxy}/v1/responses"))
        .json(&json!({ "model": MODEL, "input": "TRUNC_SSE derive it", "stream": true }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(responses_sse.contains("event: response.incomplete"), "{responses_sse}");
    assert!(responses_sse.contains("max_output_tokens"));
    assert!(!responses_sse.contains("response.completed"), "{responses_sse}");

    let anthropic: Value = http
        .post(format!("{proxy}/v1/messages"))
        .json(&json!({ "model": MODEL, "max_tokens": 64, "messages": [{ "role": "user", "content": "TRUNC_JSON derive it" }] }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(anthropic["stop_reason"], "max_tokens");

    let anthropic_sse = http
        .post(format!("{proxy}/v1/messages"))
        .json(&json!({ "model": MODEL, "max_tokens": 64, "stream": true,
            "messages": [{ "role": "user", "content": "TRUNC_SSE derive it" }] }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(anthropic_sse.contains(r#""stop_reason":"max_tokens""#), "{anthropic_sse}");
}

#[tokio::test]
async fn wave4_upstream_stream_errors_never_look_like_clean_completions() {
    let (proxy, _up, http) = spawn_proxy().await;

    let anthropic_sse = http
        .post(format!("{proxy}/v1/messages"))
        .json(&json!({ "model": MODEL, "max_tokens": 64, "stream": true,
            "messages": [{ "role": "user", "content": "ERROR_SSE say hi" }] }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(anthropic_sse.contains("event: error"), "{anthropic_sse}");
    assert!(anthropic_sse.contains("boom: upstream OOM"), "{anthropic_sse}");
    assert!(!anthropic_sse.contains("message_stop"), "{anthropic_sse}");

    let chat_sse = http
        .post(format!("{proxy}/v1/chat/completions"))
        .json(&json!({ "model": MODEL, "stream": true, "messages": [{ "role": "user", "content": "ERROR_SSE say hi" }] }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(chat_sse.contains("upstream_error"), "{chat_sse}");
    assert!(!chat_sse.contains("[DONE]"), "a failed stream must not end with [DONE]: {chat_sse}");
    assert!(!chat_sse.contains(r#""finish_reason":"stop""#), "{chat_sse}");

    let responses_sse = http
        .post(format!("{proxy}/v1/responses"))
        .json(&json!({ "model": MODEL, "input": "ERROR_SSE say hi", "stream": true }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(responses_sse.contains("event: response.failed"), "{responses_sse}");
    assert!(!responses_sse.contains("response.completed"), "{responses_sse}");
}

#[tokio::test]
async fn wave4_premature_eof_is_incomplete_and_drops_partial_tool_calls() {
    let (proxy, _up, http) = spawn_proxy().await;
    let req = json!({
        "model": MODEL,
        "stream": false,
        "messages": [{ "role": "user", "content": "EOF_SSE weather in Denver?" }],
        "tools": [{ "type": "function", "function": {
            "name": "get_weather",
            "parameters": { "type": "object", "required": ["city"], "properties": { "city": { "type": "string" } } }
        } }]
    });
    let body: Value = http
        .post(format!("{proxy}/v1/chat/completions"))
        .json(&req)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(body["choices"][0]["finish_reason"], "incomplete", "{body}");
    assert!(body["choices"][0]["message"]["tool_calls"].is_null(), "{body}");

    let responses: Value = http
        .post(format!("{proxy}/v1/responses"))
        .json(&json!({ "model": MODEL, "input": "EOF_SSE weather in Denver?" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(responses["status"], "incomplete");
    assert!(!responses.to_string().contains("call_cut"));
}

#[tokio::test]
async fn wave4_buffered_sse_carries_usage_on_terminal_chunk() {
    let meta = ChunkMeta { id: "chatcmpl-w4".into(), created: 1, model: MODEL.into() };
    let usage = Usage { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18, extra: Default::default() };
    let resp = buffered_sse(&meta, "hi".into(), String::new(), None, "stop", Some(&usage));
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let body = String::from_utf8_lossy(&bytes);
    let terminal = body
        .lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .filter_map(|d| serde_json::from_str::<Value>(d.trim()).ok())
        .find(|v| v["choices"][0]["finish_reason"] == "stop")
        .expect("terminal chunk");
    assert_eq!(terminal["usage"]["total_tokens"], 18);
    assert!(body.contains("[DONE]"));
}

// ── 5. DAG single-flight ─────────────────────────────────────────────────────

fn shared_parent_manifest(parent_marker: &str) -> StrategyManifest {
    serde_yaml::from_str(&format!(
        r#"
schema_version: localdyno-strategy-v1
id: w4-single-flight
version: 1.0.0
title: Shared parent
plain_summary: p
engineer_summary: e
slot: {{ layer: proxy_dag, model_class: universal, task_domain: olympiad_math, compute_tier: two_to_three_x }}
authors: [{{ name: T, github: t }}]
dag:
  output: fan
  nodes:
    - {{ id: parent, op: chat_call, system_prompt: "{parent_marker}", extract: {{ kind: boxed }} }}
    - {{ id: relay_a, op: detox_relay, input: parent, system_prompt: "RELAY_MARKER A", extract: {{ kind: boxed }} }}
    - {{ id: relay_b, op: detox_relay, input: parent, system_prompt: "RELAY_MARKER B", extract: {{ kind: boxed }} }}
    - {{ id: fan, op: parallel, branches: [relay_a, relay_b] }}
"#
    ))
    .unwrap()
}

fn dag_request() -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": "Compute 6 * 7." }]
    }))
    .unwrap()
}

#[tokio::test]
async fn wave4_dag_shared_parent_executes_exactly_once() {
    let (base_url, up) = spawn_upstream().await;
    let client = Arc::new(upstream_client(&base_url));

    let res = execute_strategy_dag(
        &shared_parent_manifest("PARENT_NODE_MARKER"),
        Arc::new(FrameCatalog::default()),
        client.clone(),
        &dag_request(),
    )
    .await
    .unwrap();
    assert_eq!(up.calls("PARENT_NODE_MARKER").await, 1, "single-flight: parent must run once");
    assert_eq!(up.calls("RELAY_MARKER").await, 2);
    assert_eq!(res.extracted_answer.as_deref(), Some("42"));
    assert_eq!(res.nodes.iter().filter(|n| n.node_id == "parent").count(), 1);

    // A failing leader propagates its error to every waiter without a duplicate retry.
    let err = execute_strategy_dag(
        &shared_parent_manifest("PARENT_FAIL_MARKER"),
        Arc::new(FrameCatalog::default()),
        client,
        &dag_request(),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("parent exploded"), "{err}");
    assert_eq!(up.calls("PARENT_FAIL_MARKER").await, 1);
}
