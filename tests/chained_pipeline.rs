//! End-to-end integration tests for LocalDyno's 4-stage Chained Multi-Stage Pipeline:
//! Stage 1 (Z93 Prefix Thermodynamics) -> Stage 2 (Z65 + Z72 + Z92 Memory/Phantom) ->
//! Stage 3 (Z82 Dialect + Z79 Checkmate + Z57b Carbon Paper + Z74b Rosetta) ->
//! Stage 4 (Z89 Asymptote Exchange + Z71 Grain Laser).

use axum::routing::{get, post};
use axum::{Json, Router};
use localdyno::dag::execute_strategy_dag_in_registry;
use localdyno::openai::{ChatCompletionRequest, ChatMessage, UpstreamClient, UpstreamEndpoint};
use localdyno::pipeline::memory_ledger::WatchPredicate;
use localdyno::proxy::{build_router, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::schema::{ComputeTier, StrategyManifest};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::net::TcpListener;

async fn spawn_scripted_upstream(
    reply_fn: impl Fn(&Value) -> (String, u64) + Send + Sync + 'static,
) -> (SocketAddr, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_c = calls.clone();
    let f = Arc::new(reply_fn);

    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{ "id": "DeepSeek-V4.1-Flash-EXL3", "object": "model" }]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let calls = calls_c.clone();
                let f = f.clone();
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    let (content, delay_ms) = f(&body);
                    if delay_ms > 0 {
                        tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                    }
                    Json(json!({
                        "id": "chatcmpl-scripted",
                        "object": "chat.completion",
                        "created": 1_700_000_000,
                        "model": "DeepSeek-V4.1-Flash-EXL3",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": content },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165 }
                    }))
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (addr, calls)
}

#[tokio::test]
async fn live_chained_http_request_runs_all_4_stages_and_z92_cache_hit() {
    let (up_addr, up_calls) = spawn_scripted_upstream(|body| {
        let joined = body.to_string();
        if joined.contains("EMIT_Z89_IR") {
            (
                r#"{"eligible":true,"family":"window_stride","objective":"max","stride":2,"window_steps":3}"#
                    .into(),
                0,
            )
        } else if joined.contains("EMIT_BAD_SQL") {
            (
                "SELECT SUM(o.shipping_fee), SUM(ol.line_total) FROM orders o JOIN order_lines ol ON o.order_id = ol.order_id".into(),
                0,
            )
        } else {
            ("OK".into(), 0)
        }
    })
    .await;

    let (loaded, report) = validate_and_load(Path::new(".")).unwrap();
    assert!(report.is_ok());

    let upstream = UpstreamClient::new(
        UpstreamEndpoint {
            base_url: format!("http://{up_addr}/v1"),
            model: Some("DeepSeek-V4.1-Flash-EXL3".into()),
            api_key: None,
            label: Some("server-1".into()),
        },
        None,
    )
    .unwrap();
    let mut state = ProxyState::new(
        Arc::new(loaded),
        Arc::new(upstream),
        None,
        ComputeTier::SingleLow,
    );
    state.chain_enabled = true;

    // Seed a Z92 Phantom Dependency watch node for zero-GPU cache-hit test
    state
        .pipeline_sessions
        .with_session_mut("chain-test", |sess| {
            sess.memory.phantom.record_node(
                "cached_audit",
                vec![WatchPredicate::FileExact {
                    path: "config/late.toml".into(),
                    was_absent: true,
                }],
                vec![],
                "PHANTOM_ZERO_MS_HIT",
            );
        })
        .await;

    let app = build_router(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let http = reqwest::Client::new();

    // 1. Live 4-Stage Chained Request: Z93 + Z65 + Z82 + Z89 Recurrence-IR compiler lowering!
    let r1 = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-session", "chain-test")
        .header("x-dyno-spec-k", "7")
        .header("x-dyno-engine", "TensorFold DSpark")
        .header("x-dyno-domain", "hard_coding")
        .header("x-dyno-strategy", "passthrough") // exercise chained stages cleanly over 1 upstream call
        .header("x-dyno-trace", "1")
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash-EXL3",
            "messages": [{
                "role": "user",
                "content": "<context_block id=\"scratch\" volatile=\"true\">v1</context_block>\n<context_block id=\"spec\">STATIC_SPEC_CONTENT_ABCDEF0123456789</context_block>\n<dyno_memory>{\"intent_commits\":[{\"turn\":1,\"op\":\"set\",\"key\":\"target\",\"value\":\"O(N)\"}]}</dyno_memory>\nEMIT_Z89_IR"
            }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();

    assert!(r1.status().is_success());
    let pipe_hdr = r1
        .headers()
        .get("x-localdyno-pipeline")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    assert!(pipe_hdr.contains("s1:z93=on"), "got {pipe_hdr}");
    assert!(pipe_hdr.contains("s2:z65+z72+z92=on"), "got {pipe_hdr}");
    assert!(pipe_hdr.contains("compiler_lowered=1"), "got {pipe_hdr}");
    assert_eq!(
        r1.headers()
            .get("x-localdyno-compiler-lowered")
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
    let body1: Value = r1.json().await.unwrap();
    let content1 = body1["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        content1.contains("solve_window_stride"),
        "expected lowered Z89 kernel in output: {content1}"
    );
    assert_eq!(up_calls.load(Ordering::SeqCst), 1);

    // 2. Stage 2 Z92 Phantom Dependency 0ms cache hit -> ZERO upstream GPU calls!
    let r2 = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-session", "chain-test")
        .header("x-dyno-trace", "1")
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash-EXL3",
            "messages": [{
                "role": "user",
                "content": "<dyno_memory>{\"phantom_mutations\":[{\"kind\":\"file_write\",\"path\":\"README.md\",\"created\":false}],\"cache_node_id\":\"cached_audit\"}</dyno_memory>Audit now"
            }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert!(r2.status().is_success());
    assert_eq!(
        r2.headers()
            .get("x-localdyno-cache-hit")
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
    let body2: Value = r2.json().await.unwrap();
    assert_eq!(
        body2["choices"][0]["message"]["content"].as_str(),
        Some("PHANTOM_ZERO_MS_HIT")
    );
    assert_eq!(
        up_calls.load(Ordering::SeqCst),
        1,
        "Z92 cache hit must NOT call upstream GPU"
    );

    // 3. Stage 4 Z71 Grain Laser catches 1:N fanout hazard on direct SQL join!
    let r3 = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-session", "chain-test")
        .header("x-dyno-domain", "hard_coding")
        .header("x-dyno-strategy", "passthrough")
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash-EXL3",
            "messages": [{
                "role": "user",
                "content": "<grain_schema>{\"tables\":[{\"table\":\"orders\",\"join_key\":\"order_id\",\"total_rows\":100,\"distinct_keys\":100},{\"table\":\"order_lines\",\"join_key\":\"order_id\",\"total_rows\":350,\"distinct_keys\":100}]}</grain_schema>\nEMIT_BAD_SQL"
            }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert!(r3.status().is_success());
    let body3: Value = r3.json().await.unwrap();
    let content3 = body3["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        content3.contains("Z71 GRAIN LASER FANOUT GUARD"),
        "expected Z71 fanout guard annotation: {content3}"
    );

    // 4. Odometer recorded pipeline token savings cleanly
    let odo: Value = http
        .get(format!("http://{proxy_addr}/dyno/odometer"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        odo["tokens_saved"].as_u64().unwrap_or(0) >= 2600,
        "expected >= 2600 saved tokens in odometer: {odo}"
    );
}

#[tokio::test]
async fn z79_checkmate_hamming6_vote_cancels_slow_6th_probe_early() {
    // 5 fast probes return "0" (matching codeword 0 = 000000), 6th probe sleeps 5s.
    // Z79 CHECKMATE must lock irrevocable winner A (class 0) and cancel the 6th probe immediately!
    let (up_addr, _calls) = spawn_scripted_upstream(|body| {
        let s = body.to_string();
        if s.contains("PROBE_SLOW_6") {
            ("1".into(), 5_000)
        } else {
            ("0".into(), 5)
        }
    })
    .await;

    let upstream = Arc::new(
        UpstreamClient::new(
            UpstreamEndpoint {
                base_url: format!("http://{up_addr}/v1"),
                model: Some("DeepSeek-V4.1-Flash-EXL3".into()),
                api_key: None,
                label: None,
            },
            None,
        )
        .unwrap(),
    );

    let manifest: StrategyManifest = serde_json::from_value(json!({
        "id": "test-z79-hamming6",
        "version": "1.0.0",
        "title": "Test Z79 Checkmate Hamming-6",
        "plain_summary": "test",
        "engineer_summary": "test",
        "slot": {
            "layer": "proxy_dag",
            "model_class": "universal",
            "task_domain": "science_mcq",
            "compute_tier": "two_to_three_x"
        },
        "authors": [],
        "dag": {
            "output": "hamming_vote",
            "nodes": [
                { "id": "p0", "op": "chat_call", "fresh_kv": true, "upstream": "primary", "user_template": "PROBE_0 {{user_prompt}}", "extract": { "kind": "raw" } },
                { "id": "p1", "op": "chat_call", "fresh_kv": true, "upstream": "primary", "user_template": "PROBE_1 {{user_prompt}}", "extract": { "kind": "raw" } },
                { "id": "p2", "op": "chat_call", "fresh_kv": true, "upstream": "primary", "user_template": "PROBE_2 {{user_prompt}}", "extract": { "kind": "raw" } },
                { "id": "p3", "op": "chat_call", "fresh_kv": true, "upstream": "primary", "user_template": "PROBE_3 {{user_prompt}}", "extract": { "kind": "raw" } },
                { "id": "p4", "op": "chat_call", "fresh_kv": true, "upstream": "primary", "user_template": "PROBE_4 {{user_prompt}}", "extract": { "kind": "raw" } },
                { "id": "p5", "op": "chat_call", "fresh_kv": true, "upstream": "primary", "user_template": "PROBE_SLOW_6 {{user_prompt}}", "extract": { "kind": "raw" } },
                { "id": "hamming_vote", "op": "vote", "candidates": ["p0", "p1", "p2", "p3", "p4", "p5"], "fallback": "p0" }
            ]
        }
    }))
    .unwrap();

    let req = ChatCompletionRequest {
        model: "DeepSeek-V4.1-Flash-EXL3".into(),
        messages: vec![ChatMessage::text("user", "Hamming-6 checkmate test")],
        temperature: Some(0.0),
        top_p: None,
        max_tokens: Some(32),
        stream: Some(false),
        seed: Some(42),
        reasoning_effort: None,
        tools: None,
        tool_choice: None,
        extra: BTreeMap::new(),
    };

    let t0 = std::time::Instant::now();
    let res = execute_strategy_dag_in_registry(
        &manifest,
        Arc::new(localdyno::schema::FrameCatalog {
            frames: BTreeMap::new(),
        }),
        Arc::new(BTreeMap::new()),
        upstream,
        &req,
        0,
    )
    .await
    .unwrap();
    let elapsed_ms = t0.elapsed().as_millis();

    assert_eq!(res.extracted_answer.as_deref(), Some("A"));
    assert!(
        res.branches_cancelled >= 1,
        "Checkmate must cancel the slow 6th probe; got cancelled={}",
        res.branches_cancelled
    );
    assert!(
        elapsed_ms < 2500,
        "Checkmate early stop should finish well before 5s slow probe; took {elapsed_ms}ms"
    );
}

#[tokio::test]
async fn forwards_vendor_extra_fields_like_chat_template_kwargs_and_response_format() {
    let seen_bodies = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
    let seen_c = seen_bodies.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = seen_c.clone();
            async move {
                seen.lock().await.push(body);
                Json(json!({
                    "id": "chatcmpl-extra",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": "DeepSeek-V4.1-Flash-EXL3",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "OK" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
                }))
            }
        }),
    );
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
            model: Some("DeepSeek-V4.1-Flash-EXL3".into()),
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

    let http = reqwest::Client::new();
    let resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-strategy", "passthrough")
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash-EXL3",
            "messages": [{ "role": "user", "content": "ping" }],
            "chat_template_kwargs": { "thinking": false },
            "response_format": { "type": "json_object" },
            "stop": ["END"],
            "top_k": 20,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success());

    let captured = seen_bodies.lock().await;
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0]["chat_template_kwargs"]["thinking"], false);
    assert_eq!(captured[0]["response_format"]["type"], "json_object");
    assert_eq!(captured[0]["stop"], json!(["END"]));
    assert_eq!(captured[0]["top_k"], 20);
}
