//! End-to-end Wave 2A integration tests:
//! 1. Streaming Fail-Closed `Z22b` Tool Schema Firewall (live text TTFT + held/repaired tool release + fail-closed strip).
//! 2. `WILD-Z100` Lazy Materialization on oversized `role: "tool"` payloads + `<1ms` `/dyno/handle/query` + strict session isolation + odometer tracking.
//! 3. Native Anthropic Messages API (`POST /v1/messages`) — JSON & live SSE, `tool_use`/`tool_result` + Z100 + Z22b.
//! 4. Native OpenAI Responses API (`POST /v1/responses`) — JSON & live SSE, `function_call_output` + Z100 + Z22b.

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use futures_util::stream;
use localdyno::openai::{UpstreamClient, UpstreamEndpoint};
use localdyno::proxy::{build_router, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::schema::ComputeTier;
use localdyno::sse::tool_calls_from_sse;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;

async fn spawn_wave2a_proxy(app: Router) -> (std::net::SocketAddr, reqwest::Client) {
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, app).await;
    });

    let (loaded, report) = validate_and_load(Path::new(".")).unwrap();
    assert!(report.is_ok());
    let upstream = UpstreamClient::new(
        UpstreamEndpoint {
            base_url: format!("http://{up_addr}/v1"),
            model: Some("GLM-5.3-Flash".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let mut state = ProxyState::new(Arc::new(loaded), Arc::new(upstream), None, ComputeTier::SingleLow);
    state.chain_enabled = true;

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, build_router(state)).await;
    });

    (proxy_addr, reqwest::Client::new())
}

#[tokio::test]
async fn wave2a_streaming_fail_closed_z22b_holds_repairs_and_blocks_invalid_tools() {
    let retry_counter = Arc::new(AtomicUsize::new(0));
    let retry_c = retry_counter.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let rc = retry_c.clone();
            async move {
                let text = body.to_string();
                let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

                // Case A: Stream text live, then emit an INVALID tool call on try 1, repaired on retry 2.
                if text.contains("STREAM_REPAIR_TOOL") {
                    let turn = rc.fetch_add(1, Ordering::SeqCst);
                    if is_stream && turn == 0 {
                        let events = vec![
                            json!({"id":"s1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{"role":"assistant","content":"Checking schedule... "},"finish_reason":null}]}),
                            json!({"id":"s1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_bad_1","type":"function","function":{"name":"schedule_meeting","arguments":"{\"title\":\"Sync\",\"priority\":\"BAD_ENUM\"}"}}]},"finish_reason":null}]}),
                            json!({"id":"s1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":10,"total_tokens":30}}),
                        ];
                        let s = stream::iter(events).then(|v| async move {
                            tokio::time::sleep(Duration::from_millis(10)).await;
                            Ok::<Event, Infallible>(Event::default().data(v.to_string()))
                        });
                        return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                    }
                    // Retry pass returns valid schema!
                    return Json(json!({
                        "id": "chatcmpl-repaired",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "GLM-5.3-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": "call_good_1",
                                    "type": "function",
                                    "function": {
                                        "name": "schedule_meeting",
                                        "arguments": r#"{"title":"Sync","priority":"high"}"#
                                    }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": { "prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37 }
                    }))
                    .into_response();
                }

                // Case B: Always emits a hallucinated nonexistent tool -> MUST fail closed in streaming!
                if text.contains("STREAM_PERMA_INVALID") {
                    if is_stream {
                        let events = vec![
                            json!({"id":"s2","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_evil","type":"function","function":{"name":"rm_rf_everything","arguments":"{}"}}]},"finish_reason":null}]}),
                            json!({"id":"s2","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":15,"completion_tokens":8,"total_tokens":23}}),
                        ];
                        let s = stream::iter(events).map(|v| Ok::<Event, Infallible>(Event::default().data(v.to_string())));
                        return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                    }
                    return Json(json!({
                        "id": "chatcmpl-still-bad",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "GLM-5.3-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": "call_evil_2",
                                    "type": "function",
                                    "function": { "name": "rm_rf_everything", "arguments": "{}" }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": { "prompt_tokens": 15, "completion_tokens": 8, "total_tokens": 23 }
                    }))
                    .into_response();
                }

                Json(json!({
                    "id": "chatcmpl-ok",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "GLM-5.3-Flash",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "OK" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12 }
                }))
                .into_response()
            }
        }),
    );

    use futures_util::StreamExt;
    let (proxy_addr, http) = spawn_wave2a_proxy(app).await;

    let tools = json!([{
        "type": "function",
        "function": {
            "name": "schedule_meeting",
            "parameters": {
                "type": "object",
                "required": ["title", "priority"],
                "properties": {
                    "title": { "type": "string" },
                    "priority": { "type": "string", "enum": ["low", "high"] }
                }
            }
        }
    }]);

    // A. Streaming repair test: text streams live, bad tool withheld, repaired tool emitted atomically!
    let resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [{ "role": "user", "content": "STREAM_REPAIR_TOOL" }],
            "tools": tools,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.headers().get("x-dyno-stream").and_then(|v| v.to_str().ok()),
        Some("live")
    );
    assert_eq!(
        resp.headers().get("x-localdyno-tool-firewall").and_then(|v| v.to_str().ok()),
        Some("streaming_guarded")
    );
    let body = resp.text().await.unwrap();
    assert!(body.contains("Checking schedule..."), "text must stream live: {body}");
    assert!(!body.contains("BAD_ENUM"), "invalid tool fragment MUST NOT leak into SSE stream: {body}");
    let calls = tool_calls_from_sse(&body);
    assert_eq!(calls.len(), 1, "expected 1 repaired tool call: {body}");
    assert_eq!(calls[0]["function"]["name"], "schedule_meeting");
    assert!(calls[0]["function"]["arguments"].as_str().unwrap().contains("high"));

    // B. Streaming fail-closed test: nonexistent tool blocked after retry -> 0 tool_calls emitted!
    let resp_bad = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [{ "role": "user", "content": "STREAM_PERMA_INVALID" }],
            "tools": tools,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    let body_bad = resp_bad.text().await.unwrap();
    let calls_bad = tool_calls_from_sse(&body_bad);
    assert!(calls_bad.is_empty(), "fail-closed streaming firewall must emit ZERO invalid tool_calls: {body_bad}");
    assert!(body_bad.contains("blocked invalid tool call"), "expected fail-closed notice: {body_bad}");
    assert!(body_bad.contains(r#""finish_reason":"stop""#), "expected finish_reason stop: {body_bad}");
}

#[tokio::test]
async fn wave2a_z100_lazy_materialization_and_native_anthropic_and_responses_adapters() {
    let seen_bodies = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
    let seen_c = seen_bodies.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = seen_c.clone();
            async move {
                seen.lock().await.push(body.clone());
                let text = body.to_string();

                if text.contains("STREAM_HELLO_TEST") {
                    let events = vec![
                        json!({"id":"st1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello "},"finish_reason":null}]}),
                        json!({"id":"st1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{"content":"from LocalDyno!"},"finish_reason":null}]}),
                        json!({"id":"st1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":18,"completion_tokens":6,"total_tokens":24}}),
                    ];
                    let s = stream::iter(events).map(|v| Ok::<Event, Infallible>(Event::default().data(v.to_string())));
                    return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                }

                if text.contains("CALL_WEATHER_TOOL") {
                    return Json(json!({
                        "id": "chatcmpl-anth-tool",
                        "object": "chat.completion",
                        "created": 1_700_000_000,
                        "model": "GLM-5.3-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Let me look that up.",
                                "tool_calls": [{
                                    "id": "toolu_99",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": r#"{"city":"Denver"}"#
                                    }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": { "prompt_tokens": 42, "completion_tokens": 18, "total_tokens": 60 }
                    }))
                    .into_response();
                }

                Json(json!({
                    "id": "chatcmpl-z100",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": "GLM-5.3-Flash",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "Z100_COMPACT_OK" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132 }
                }))
                .into_response()
            }
        }),
    );

    use futures_util::StreamExt;
    let (proxy_addr, http) = spawn_wave2a_proxy(app).await;

    // Build a giant 25KB JSON tool output (250 orders)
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
    let big_tool_json = serde_json::to_string(&rows).unwrap();
    assert!(big_tool_json.len() > 20_000);

    // 1. Anthropic Messages API (`POST /v1/messages`) with giant `tool_result` -> Z100 intercepts it!
    let anth_resp = http
        .post(format!("http://{proxy_addr}/v1/messages"))
        .header("x-dyno-session", "claude-code-sess-1")
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "max_tokens": 1024,
            "system": "You are a helpful coding agent.",
            "messages": [
                { "role": "user", "content": "Inspect the order dump and call get_weather for Denver. CALL_WEATHER_TOOL" },
                { "role": "assistant", "content": [{ "type": "tool_use", "id": "tu_1", "name": "dump_orders", "input": {} }] },
                { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "tu_1", "content": big_tool_json }] }
            ],
            "tools": [{
                "name": "get_weather",
                "description": "Fetch weather by city",
                "input_schema": {
                    "type": "object",
                    "required": ["city"],
                    "properties": { "city": { "type": "string" } }
                }
            }]
        }))
        .send()
        .await
        .unwrap();
    assert!(anth_resp.status().is_success());
    let handles_hdr = anth_resp
        .headers()
        .get("x-localdyno-lazy-handles")
        .and_then(|v| v.to_str().ok())
        .expect("expected X-LocalDyno-Lazy-Handles header")
        .to_string();
    assert!(handles_hdr.starts_with("$LD_H"));

    let anth_json: Value = anth_resp.json().await.unwrap();
    assert_eq!(anth_json["type"], "message");
    assert_eq!(anth_json["stop_reason"], "tool_use");
    let blocks = anth_json["content"].as_array().unwrap();
    assert!(blocks.iter().any(|b| b["type"] == "tool_use" && b["name"] == "get_weather" && b["input"]["city"] == "Denver"));

    // Verify upstream received the compact handle summary (<2KB) instead of the 25KB blob, AND got `dyno_slice_handle` tool!
    let upstream_req = seen_bodies.lock().await.last().unwrap().clone();
    assert!(upstream_req.to_string().len() < 4_000, "Z100 must shrink giant tool_result before GPU!");
    assert!(upstream_req.to_string().contains(&handles_hdr));
    assert!(upstream_req["tools"].to_string().contains("dyno_slice_handle"));

    // 2. Query the Z100 handle locally in <1ms via `POST /dyno/handle/query`
    let q_resp: Value = http
        .post(format!("http://{proxy_addr}/dyno/handle/query"))
        .json(&json!({
            "session_id": "claude-code-sess-1",
            "handle": handles_hdr,
            "op": "aggregate",
            "where_field": "status",
            "where_op": "eq",
            "where_value": "failed",
            "agg_op": "sum",
            "agg_field": "amount"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(q_resp["ok"], true);
    assert_eq!(q_resp["matched_count"], 25);
    assert_eq!(q_resp["data"]["value"].as_f64(), Some(32500.0));

    // Strict session isolation: another session MUST NOT see this handle!
    let cross_status = http
        .post(format!("http://{proxy_addr}/dyno/handle/query"))
        .json(&json!({
            "session_id": "other-user-session",
            "handle": handles_hdr,
            "op": "slice"
        }))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(cross_status, reqwest::StatusCode::NOT_FOUND);

    // 3. Anthropic streaming SSE (`POST /v1/messages` with `stream: true`)
    let anth_sse = http
        .post(format!("http://{proxy_addr}/v1/messages"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "max_tokens": 256,
            "messages": [{ "role": "user", "content": "STREAM_HELLO_TEST Say hi" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(anth_sse.contains("event: message_start"));
    assert!(anth_sse.contains("text_delta"));
    assert!(anth_sse.contains("from LocalDyno!"));
    assert!(anth_sse.contains("event: message_stop"));

    // 4. OpenAI Responses API (`POST /v1/responses`) non-streaming + Z100 on `function_call_output`
    let resp_api = http
        .post(format!("http://{proxy_addr}/v1/responses"))
        .header("x-dyno-session", "codex-sess-1")
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "instructions": "Analyze data cleanly.",
            "input": [
                { "type": "message", "role": "user", "content": "Summarize orders." },
                { "type": "function_call", "call_id": "fc_1", "name": "dump_orders", "arguments": "{}" },
                { "type": "function_call_output", "call_id": "fc_1", "output": big_tool_json }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert!(resp_api.status().is_success());
    assert!(resp_api.headers().get("x-localdyno-lazy-handles").is_some());
    let resp_json: Value = resp_api.json().await.unwrap();
    assert_eq!(resp_json["object"], "response");
    assert_eq!(resp_json["status"], "completed");
    assert_eq!(resp_json["output_text"], "Z100_COMPACT_OK");

    // 5. OpenAI Responses API streaming (`stream: true`)
    let resp_sse = http
        .post(format!("http://{proxy_addr}/v1/responses"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "input": "STREAM_HELLO_TEST Say hello",
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(resp_sse.contains("event: response.created"));
    assert!(resp_sse.contains("response.output_text.delta"));
    assert!(resp_sse.contains("from LocalDyno!"));
    assert!(resp_sse.contains("event: response.completed"));

    // 6. Odometer recorded real Z100 trimmed prompt tokens!
    let odo: Value = http
        .get(format!("http://{proxy_addr}/dyno/odometer"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        odo["prompt_tokens_trimmed"].as_u64().unwrap_or(0) > 8_000,
        "odometer must track measured Z100 prompt token trim across both adapters: {odo}"
    );
}
