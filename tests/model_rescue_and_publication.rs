//! Integration tests for:
//! 1. Real-World Model Rescue Engine (DeepSeek streaming & non-streaming Loop Breaker, Qwen4/Inkling
//!    XML `<tool_call>` / `<invoke>` text rescue, DeepSeek CJK `文件` key repair, GLM `tool_choice: none`).
//! 2. Zero-Drift Publication Engine (`src/publication.rs`: deterministic 4 obsidian SVGs + README
//!    AUTO-STATS marker sync & drift detection).

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use futures_util::{stream, StreamExt};
use localdyno::openai::{UpstreamClient, UpstreamEndpoint};
use localdyno::proxy::{build_router, ProxyState};
use localdyno::publication::{check_publication_sync, render_publication_artifacts};
use localdyno::registry::validate_and_load;
use localdyno::schema::ComputeTier;
use localdyno::sse::tool_calls_from_sse;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::net::TcpListener;

async fn spawn_rescue_proxy(app: Router) -> (std::net::SocketAddr, reqwest::Client) {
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
            model: Some("DeepSeek-V4.1-Flash".into()),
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
async fn model_rescue_breaks_deepseek_loops_rescues_qwen_xml_and_repairs_cjk_keys() {
    let loop_turn = Arc::new(AtomicUsize::new(0));
    let lt_c = loop_turn.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let lt = lt_c.clone();
            async move {
                let text = body.to_string();

                // 1. DeepSeek procedural thinking loop on try 1 -> recovered on retry 2!
                if text.contains("TRIGGER_DEEPSEEK_LOOP") {
                    let n = lt.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        let events = vec![
                            json!({"id":"l1","object":"chat.completion.chunk","created":1,"model":"DeepSeek-V4.1-Flash","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Writing. Let me output. Go. OK. Writing. Let me output. Go. OK. "},"finish_reason":null}]}),
                            json!({"id":"l1","object":"chat.completion.chunk","created":1,"model":"DeepSeek-V4.1-Flash","choices":[{"index":0,"delta":{"reasoning_content":"Writing. Let me output. Go. OK. Writing. Let me output. Go. OK. Writing. Let me output. Go. OK. "},"finish_reason":null}]}),
                            json!({"id":"l1","object":"chat.completion.chunk","created":1,"model":"DeepSeek-V4.1-Flash","choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":30,"completion_tokens":40,"total_tokens":70}}),
                        ];
                        let s = stream::iter(events).map(|v| Ok::<Event, Infallible>(Event::default().data(v.to_string())));
                        return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                    }
                    return Json(json!({
                        "id": "loop-recovered",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "RECOVERED_CLEAN_FIX" },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 35, "completion_tokens": 6, "total_tokens": 41 }
                    }))
                    .into_response();
                }

                // 2. Qwen4 leaks `<tool_call>` JSON inside plain text!
                if text.contains("TRIGGER_QWEN_XML_LEAK") {
                    return Json(json!({
                        "id": "qwen-xml",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "Qwen4-35B-A3B",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Applying fix now.\n<tool_call>\n{\"name\":\"edit_file\",\"arguments\":{\"path\":\"src/app.py\",\"file_text\":\"return 42\"}}\n</tool_call>"
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 25, "completion_tokens": 22, "total_tokens": 47 }
                    }))
                    .into_response();
                }

                // 3. DeepSeek emits Chinese `文件` key instead of `file_text`!
                if text.contains("TRIGGER_DEEPSEEK_CJK_KEY") {
                    return Json(json!({
                        "id": "ds-cjk",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": "call_cjk",
                                    "type": "function",
                                    "function": { "name": "edit_file", "arguments": r#"{"path":"main.py","文件":"print(1)"}"# }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": { "prompt_tokens": 25, "completion_tokens": 18, "total_tokens": 43 }
                    }))
                    .into_response();
                }

                // 4. GLM ignores `tool_choice: "none"` and emits a tool call anyway!
                Json(json!({
                    "id": "glm-none",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "GLM-5.3-Flash",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Here is the explanation.",
                            "tool_calls": [{
                                "id": "call_rogue",
                                "type": "function",
                                "function": { "name": "edit_file", "arguments": r#"{"path":"x","file_text":"y"}"# }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": { "prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32 }
                }))
                .into_response()
            }
        }),
    );

    let (proxy_addr, http) = spawn_rescue_proxy(app).await;
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "edit_file",
            "parameters": {
                "type": "object",
                "required": ["path", "file_text"],
                "properties": {
                    "path": { "type": "string" },
                    "file_text": { "type": "string" }
                }
            }
        }
    }]);

    // 1. Streaming DeepSeek Loop Breaker recovers cleanly!
    let loop_sse = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{ "role": "user", "content": "TRIGGER_DEEPSEEK_LOOP fix bug" }],
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        loop_sse.contains("RECOVERED_CLEAN_FIX"),
        "streaming LoopBreaker must cancel runaway loop and recover cleanly: {loop_sse}"
    );

    // 2. Qwen4 XML `<tool_call>` leaked in text -> rescued into real OpenAI `tool_calls` + validated by Z22b!
    let qwen_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen4-35B-A3B",
            "messages": [{ "role": "user", "content": "TRIGGER_QWEN_XML_LEAK" }],
            "tools": tools,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        qwen_resp
            .headers()
            .get("x-localdyno-model-rescue")
            .and_then(|v| v.to_str().ok()),
        Some("rescued_xml_tool_call")
    );
    let qwen_json: Value = qwen_resp.json().await.unwrap();
    assert_eq!(qwen_json["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        qwen_json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "edit_file"
    );

    // 3. DeepSeek CJK `文件` key repaired -> passes Z22b without triggering a delete/recreate loop!
    let cjk_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{ "role": "user", "content": "TRIGGER_DEEPSEEK_CJK_KEY" }],
            "tools": tools,
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let calls = tool_calls_from_sse(&cjk_resp);
    assert_eq!(calls.len(), 1);
    assert!(
        calls[0]["function"]["arguments"]
            .as_str()
            .unwrap()
            .contains("\"file_text\":\"print(1)\""),
        "DeepSeek CJK key must be repaired before Z22b: {calls:?}"
    );

    // 4. GLM `tool_choice: "none"` strips rogue tool calls!
    let none_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [{ "role": "user", "content": "TRIGGER_GLM_TOOL_CHOICE_NONE" }],
            "tools": tools,
            "tool_choice": "none",
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        none_resp
            .headers()
            .get("x-localdyno-model-rescue")
            .and_then(|v| v.to_str().ok()),
        Some("tool_choice_none_enforced")
    );
    let none_json: Value = none_resp.json().await.unwrap();
    assert!(none_json["choices"][0]["message"]["tool_calls"].is_null());
}

#[test]
fn publication_engine_renders_four_deterministic_obsidian_svgs_and_passes_sync_check() {
    let (loaded, report) = validate_and_load(Path::new(".")).unwrap();
    assert!(report.is_ok());

    let a1 = render_publication_artifacts(&loaded.hub);
    let a2 = render_publication_artifacts(&loaded.hub);
    assert_eq!(a1.registry_sha12, a2.registry_sha12);
    assert_eq!(a1.auto_stats_markdown, a2.auto_stats_markdown);
    assert_eq!(a1.svgs, a2.svgs, "SVG output must be 100% deterministic across calls");
    assert_eq!(a1.svgs.len(), 4);
    for (name, svg) in &a1.svgs {
        assert!(svg.starts_with("<svg ") && svg.trim_end().ends_with("</svg>"), "bad svg {name}");
        assert!(svg.contains(&a1.registry_sha12), "missing registry digest in {name}");
    }

    // Verify on-disk artifacts match generated artifacts cleanly once synced!
    let drifts = check_publication_sync(Path::new("."), &loaded.hub).unwrap();
    assert!(drifts.is_empty(), "publication artifacts out of sync: {drifts:?}");
}
