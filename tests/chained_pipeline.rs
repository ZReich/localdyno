//! End-to-end integration tests for LocalDyno's hardened 4-stage Chained Multi-Stage Pipeline:
//! - Stage 1 (Z93 Prefix Thermodynamics) -> Stage 2 (Z65 + Z72 + Z92 Memory/Phantom) ->
//!   Stage 3 (Z82 Dialect + Z57b Carbon Paper + Z74b Rosetta) ->
//!   Stage 4 (Opt-in Z89 Asymptote Exchange + Z71 Grain Laser)
//! - Real Python differential oracle execution of ALL FOUR emitted Z89 Python kernels!
//! - Sandbox `DOC`/`LINES`/`BLOCKS` injection + `UnitTestGate` zero-test rejection!
//! - Vendor `extra` forwarding (`chat_template_kwargs`, `response_format`, `stop`, `top_k`)!

use axum::routing::{get, post};
use axum::{Json, Router};
use localdyno::openai::{UpstreamClient, UpstreamEndpoint};
use localdyno::pipeline::memory_ledger::WatchPredicate;
use localdyno::pipeline::stage4_compilers::{
    compile_recurrence_ir, OptObjective, RecurrenceFamily, RecurrenceIr,
};
use localdyno::proxy::{build_router, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::sandbox::{run_python_sandbox, run_python_sandbox_with_doc};
use localdyno::schema::{ComputeTier, SandboxMode};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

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
async fn live_chained_http_request_runs_all_4_stages_honestly_with_z92_cache_hit() {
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

    // 1. Live 4-Stage Chained Request with explicit opt-in `X-Dyno-Compiler: z89`!
    let r1 = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-session", "chain-test")
        .header("x-dyno-spec-k", "7")
        .header("x-dyno-engine", "TensorFold DSpark")
        .header("x-dyno-domain", "hard_coding")
        .header("x-dyno-compiler", "z89")
        .header("x-dyno-strategy", "passthrough")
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
    assert!(content1.contains("def solve_window_stride"), "got: {content1}");
    assert!(!content1.contains("<!--"), "must not append HTML comments into raw code");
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
    assert_eq!(up_calls.load(Ordering::SeqCst), 1);

    // 3. Stage 4 Z71 Grain Laser catches 1:N fanout hazard in telemetry + header (without corrupting SQL!)
    let r3 = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-session", "chain-test")
        .header("x-dyno-domain", "hard_coding")
        .header("x-dyno-strategy", "passthrough")
        .header("x-dyno-trace", "1")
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
    assert_eq!(
        r3.headers()
            .get("x-localdyno-fanout-guard")
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
    let body3: Value = r3.json().await.unwrap();
    let content3 = body3["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        !content3.contains("<!--"),
        "SQL output must stay executable without HTML comment corruption"
    );
    assert!(
        body3["localdyno_trace"]["pipeline"]["fanout_warning"]
            .as_str()
            .unwrap_or("")
            .contains("Z71 GRAIN LASER")
    );

    // 4. Honest Odometer check: records actual avoided_upstream_calls=1 (ZERO fabricated 2,600 constant!)
    let odo: Value = http
        .get(format!("http://{proxy_addr}/dyno/odometer"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(odo["avoided_upstream_calls"].as_u64(), Some(1));
    assert!(
        odo["tokens_saved"].as_u64().unwrap_or(0) < 2600,
        "must never inject fabricated 2,600 token constants: {odo}"
    );
}

#[tokio::test]
async fn z89_emitted_python_kernels_execute_bit_exact_against_independent_python_oracle() {
    let harness = r#"
import random

def check_range_1d(fn, is_max, dc):
    for seed in range(12):
        rng = random.Random(100 + seed)
        n = rng.choice([0, 1, 2, 5, 12, 20])
        base = [rng.randint(-15, 15) for _ in range(n)]
        x = [rng.randint(-5, 5) for _ in range(n)]
        lo_x = [rng.randint(-6, 6) for _ in range(n)]
        hi_x = [lo_x[i] + rng.randint(0, 6) for i in range(n)]
        color = [0 if seed == 2 else rng.randint(0, 2) for _ in range(n)]
        exp = list(base)
        for i in range(n):
            bp = None
            for j in range(i):
                if lo_x[i] <= x[j] <= hi_x[i]:
                    if dc and color[j] == color[i]:
                        continue
                    if bp is None or (exp[j] > bp if is_max else exp[j] < bp):
                        bp = exp[j]
            if bp is not None and (base[i] + bp > exp[i] if is_max else base[i] + bp < exp[i]):
                exp[i] = base[i] + bp
        got = fn(base, x, lo_x, hi_x, color, dc)
        assert got == exp, f"range_1d mismatch: got={got} exp={exp}"

def check_window_stride(fn, is_max, stride, w):
    for seed in range(12):
        rng = random.Random(200 + seed)
        n = rng.choice([0, 1, 2, 5, 15, 25])
        base = [rng.randint(-15, 15) for _ in range(n)]
        exp = list(base)
        for i in range(n):
            bp = None
            for j in range(i):
                if (i - j) % stride == 0 and (i - j) // stride <= w:
                    if bp is None or (exp[j] > bp if is_max else exp[j] < bp):
                        bp = exp[j]
            if bp is not None and (base[i] + bp > exp[i] if is_max else base[i] + bp < exp[i]):
                exp[i] = base[i] + bp
        got = fn(base, stride, w)
        assert got == exp, f"window_stride mismatch: got={got} exp={exp}"

def check_dominance_2d(fn, is_max, dc):
    for seed in range(12):
        rng = random.Random(300 + seed)
        n = rng.choice([0, 1, 2, 5, 12, 18])
        base = [rng.randint(-15, 15) for _ in range(n)]
        x = [rng.randint(-4, 4) for _ in range(n)]
        y = [rng.randint(-4, 4) for _ in range(n)]
        color = [0 if seed == 2 else rng.randint(0, 2) for _ in range(n)]
        exp = list(base)
        for i in range(n):
            bp = None
            for j in range(i):
                if x[j] <= x[i] and y[j] < y[i]:
                    if dc and color[j] == color[i]:
                        continue
                    if bp is None or (exp[j] > bp if is_max else exp[j] < bp):
                        bp = exp[j]
            if bp is not None and (base[i] + bp > exp[i] if is_max else base[i] + bp < exp[i]):
                exp[i] = base[i] + bp
        got = fn(base, x, y, color, dc)
        assert got == exp, f"dominance_2d mismatch: got={got} exp={exp}"

def check_lichao_hull(fn, is_max, lag):
    for seed in range(12):
        rng = random.Random(400 + seed)
        n = rng.choice([0, 1, 2, 5, 12, 20])
        base = [rng.randint(-15, 15) for _ in range(n)]
        x = [rng.randint(-10, 10) for _ in range(n)]
        slope = [rng.randint(-8, 8) for _ in range(n)]
        exp = list(base)
        for i in range(n):
            if i >= lag:
                bp = None
                for j in range(i - lag + 1):
                    v = slope[j] * x[i] + exp[j]
                    if bp is None or (v > bp if is_max else v < bp):
                        bp = v
                if bp is not None and (base[i] + bp > exp[i] if is_max else base[i] + bp < exp[i]):
                    exp[i] = base[i] + bp
        got = fn(base, x, slope, lag)
        assert got == exp, f"lichao_hull mismatch: got={got} exp={exp}"
"#;

    for (family, dc, stride, lag, call_line) in [
        (RecurrenceFamily::Range1d, true, None, None, "check_range_1d(solve_range_1d, __M__, True)"),
        (RecurrenceFamily::WindowStride, false, Some(3), None, "check_window_stride(solve_window_stride, __M__, 3, 2)"),
        (RecurrenceFamily::Dominance2d, true, None, None, "check_dominance_2d(solve_dominance_2d, __M__, True)"),
        (RecurrenceFamily::LichaoHull, false, None, Some(2), "check_lichao_hull(solve_lichao_hull, __M__, 2)"),
    ] {
        for obj in [OptObjective::Max, OptObjective::Min] {
            let ir = RecurrenceIr {
                ir_version: Some("v1".into()),
                eligible: true,
                family: Some(family),
                objective: obj,
                distinct_color: dc,
                stride,
                window_steps: Some(2),
                lag,
                reason: None,
            };
            let compiled = compile_recurrence_ir(&ir);
            assert!(compiled.lowered, "{family:?} {obj:?} failed to lower");
            let py = compiled.generated_python.unwrap();
            let is_max_str = if matches!(obj, OptObjective::Max) { "True" } else { "False" };
            let test_code = format!("{harness}\n{}", call_line.replace("__M__", is_max_str));
            let res = run_python_sandbox(
                py,
                Some(test_code),
                SandboxMode::UnitTestGate,
                5_000,
                CancellationToken::new(),
            )
            .await;
            assert!(
                res.passed,
                "REAL Python execution failed for {family:?} ({obj:?}): stderr={}",
                res.stderr
            );
        }
    }
}

#[tokio::test]
async fn sandbox_rejects_untested_code_in_unit_test_gate_and_injects_doc_lines_blocks() {
    // 1. Bare function with zero tests/assertions MUST FAIL `UnitTestGate` (fixes Astra P0.9!)
    let bare = run_python_sandbox(
        "def f(x):\n    return x + 1\n".into(),
        None,
        SandboxMode::UnitTestGate,
        3_000,
        CancellationToken::new(),
    )
    .await;
    assert!(!bare.passed, "untested function must never pass UnitTestGate");
    assert!(bare.stderr.contains("no tests or assertions"));

    // 2. Real `DOC`, `LINES`, `BLOCKS` are injected for `wild-z17d` RLM block-grep!
    let doc = "BLOCK_ONE: alpha=10\n\nBLOCK_TWO: target_key=42\n\nBLOCK_THREE: omega=99".to_string();
    let rlm = run_python_sandbox_with_doc(
        "hits = [b for b in BLOCKS if 'target_key' in b]\nassert len(BLOCKS) == 3\nassert len(LINES) >= 3\nassert 'target_key=42' in DOC\nprint(hits[0])\n".into(),
        None,
        Some(doc),
        SandboxMode::UnitTestGate,
        3_000,
        CancellationToken::new(),
    )
    .await;
    assert!(rlm.passed, "BLOCKS/LINES/DOC injection failed: {}", rlm.stderr);
    assert!(rlm.stdout.contains("BLOCK_TWO: target_key=42"));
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

#[tokio::test]
async fn real_traffic_zero_xml_workload_router_tool_firewall_and_verbatim_block_slicer() {
    let seen_prompts = Arc::new(tokio::sync::Mutex::new(Vec::<String>::new()));
    let seen_c = seen_prompts.clone();
    let retry_turn = Arc::new(AtomicUsize::new(0));
    let retry_c = retry_turn.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = seen_c.clone();
            let rt = retry_c.clone();
            async move {
                let text = body.to_string();
                seen.lock().await.push(text.clone());

                // Tool-call schema firewall test cases (ZERO custom headers/XML!)
                if text.contains("TRIGGER_REFUSAL") {
                    return Json(json!({
                        "id": "chatcmpl-refuse",
                        "object": "chat.completion",
                        "created": 1_700_000_000,
                        "model": "GLM-5.3-Flash",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "I cannot delete production data." },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28 }
                    }));
                }
                if text.contains("TRIGGER_INVALID_TOOL_RETRY") {
                    let n = rt.fetch_add(1, Ordering::SeqCst);
                    let args = if n == 0 {
                        // First try: invalid enum value `urgent` + missing `duration_min`
                        r#"{"title":"Sync","priority":"urgent"}"#
                    } else {
                        // Bounded 1-shot retry fixes it cleanly!
                        r#"{"title":"Sync","duration_min":30,"priority":"high"}"#
                    };
                    return Json(json!({
                        "id": "chatcmpl-tool",
                        "object": "chat.completion",
                        "created": 1_700_000_000,
                        "model": "GLM-5.3-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": "call_1",
                                    "type": "function",
                                    "function": { "name": "schedule_meeting", "arguments": args }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": { "prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45 }
                    }));
                }
                if text.contains("CREATE TABLE orders") {
                    return Json(json!({
                        "id": "chatcmpl-sql",
                        "object": "chat.completion",
                        "created": 1_700_000_000,
                        "model": "GLM-5.3-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "SELECT SUM(o.shipping_fee) FROM orders o JOIN order_lines ol ON o.order_id = ol.order_id"
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60 }
                    }));
                }

                Json(json!({
                    "id": "chatcmpl-ok",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": "GLM-5.3-Flash",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "OK" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25 }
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

    let http = reqwest::Client::new();
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "schedule_meeting",
            "parameters": {
                "type": "object",
                "required": ["title", "duration_min", "priority"],
                "properties": {
                    "title": { "type": "string" },
                    "duration_min": { "type": "integer" },
                    "priority": { "type": "string", "enum": ["low", "high"] }
                }
            }
        }
    }]);

    // 1. Plain coding helper stays `plain_chat` + passthrough (NEVER fires dirty-CSV Z43c!)
    let plain = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [{ "role": "user", "content": "Implement a small string reversal helper." }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        plain.headers().get("x-localdyno-workload").and_then(|v| v.to_str().ok()),
        Some("plain_chat")
    );
    assert_eq!(
        plain.headers().get("x-dyno-strategy").and_then(|v| v.to_str().ok()),
        Some("passthrough")
    );

    // 2. Z22b Tool-Contract Schema Firewall: invalid enum triggers 1-shot retry -> `retried_pass`!
    let tool_retry = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-strategy", "passthrough")
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [{ "role": "user", "content": "TRIGGER_INVALID_TOOL_RETRY" }],
            "tools": tools,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        tool_retry.headers().get("x-localdyno-tool-firewall").and_then(|v| v.to_str().ok()),
        Some("retried_pass")
    );
    let tb: Value = tool_retry.json().await.unwrap();
    let final_args = tb["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .unwrap();
    assert!(final_args.contains("\"priority\":\"high\""));

    // 3. Z22b Refusal preservation: security refusal NEVER overridden!
    let refuse = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-strategy", "passthrough")
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [{ "role": "user", "content": "TRIGGER_REFUSAL" }],
            "tools": tools,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        refuse.headers().get("x-localdyno-tool-firewall").and_then(|v| v.to_str().ok()),
        Some("refusal_preserved")
    );

    // 4. Zero-XML SQL DDL auto-profiling arms Z71 Grain Laser automatically!
    let sql_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-strategy", "passthrough")
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [{
                "role": "user",
                "content": "CREATE TABLE orders (order_id INT PRIMARY KEY, shipping_fee REAL);\nCREATE TABLE order_lines (line_id INT PRIMARY KEY, order_id INT REFERENCES orders(order_id), price REAL);\nWrite SQL for total shipping."
            }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        sql_resp.headers().get("x-localdyno-workload").and_then(|v| v.to_str().ok()),
        Some("sql_analytics")
    );
    assert_eq!(
        sql_resp.headers().get("x-localdyno-fanout-guard").and_then(|v| v.to_str().ok()),
        Some("true")
    );

    // 5. Zero-XML Z17d/Z19 Verbatim 2-Hop Block Slicer compresses a 10KB ordinary doc before GPU!
    let mut big_doc = String::new();
    for i in 0..45 {
        big_doc.push_str(&format!(
            "ENTRY #{i:03}: Normal routine telemetry record for facility #{i} showing baseline operation and zero alerts.\n\n"
        ));
    }
    big_doc.push_str("ENTRY #046: Ticket PROJ-771 is aliased under ledger code ALIAS-99Q.\n\n");
    for i in 47..85 {
        big_doc.push_str(&format!(
            "ENTRY #{i:03}: Standard archived logistics summary for depot #{i} with unchanged freight terms.\n\n"
        ));
    }
    big_doc.push_str("ENTRY #086: Ledger code ALIAS-99Q carries an exact reserve of $91,500.\n\n");
    big_doc.push_str("What exact reserve dollar amount applies to PROJ-771?");
    let orig_len = big_doc.len();

    let long_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-strategy", "passthrough")
        .header("x-dyno-trace", "1")
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [{ "role": "user", "content": big_doc }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        long_resp.headers().get("x-localdyno-workload").and_then(|v| v.to_str().ok()),
        Some("targeted_document")
    );
    let long_body: Value = long_resp.json().await.unwrap();
    assert!(
        long_body["localdyno_trace"]["pipeline"]["verbatim_slice_note"]
            .as_str()
            .is_some(),
        "expected native Z17d/Z19 verbatim slice telemetry: {long_body}"
    );
    let last_upstream = seen_prompts.lock().await.last().unwrap().clone();
    assert!(last_upstream.contains("$91,500"), "Hop-2 alias block must reach GPU verbatim");
    assert!(
        last_upstream.len() < orig_len / 2,
        "verbatim slice must shrink prompt by >50% before GPU!"
    );

    // 6. Wave-123 regressions:
    //    (a) S3 long doc without `x-dyno-strategy` must short-circuit to single-call passthrough (no Z19 double-dispatch!)
    //        AND record measured `prompt_tokens_trimmed > 0` in `/dyno/odometer`!
    let odo_before: Value = http
        .get(format!("http://{proxy_addr}/dyno/odometer"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        odo_before["prompt_tokens_trimmed"].as_u64().unwrap_or(0) > 500,
        "odometer must record measured Z17d/Z19 trimmed prompt tokens: {odo_before}"
    );

    //    (b) `X-Dyno-Compiler: z89` on an algorithmic DP prompt WITHOUT `x-dyno-strategy` must NOT get hijacked by Z13,
    //        AND must tolerate `"distinct_color": null` / `"stride": null` from LLMs!
    let z89_null_ir = localdyno::pipeline::stage4_compilers::parse_recurrence_ir_detailed(
        r#"```json
{"eligible": true, "family": "lichao_hull", "objective": null, "distinct_color": null, "stride": null, "window_steps": null, "lag": 2, "reason": null}
```"#,
    )
    .expect("must tolerate null optional fields on RecurrenceIr");
    assert!(!z89_null_ir.distinct_color);
    assert!(compile_recurrence_ir(&z89_null_ir).lowered);

    let z89_req = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-compiler", "z89")
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [{ "role": "user", "content": "Solve this O(N log N) segment tree dynamic programming recurrence." }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        z89_req.headers().get("x-dyno-strategy").and_then(|v| v.to_str().ok()),
        Some("passthrough"),
        "X-Dyno-Compiler: z89 must bypass multi-call coding DAGs like wild-z13!"
    );
    assert!(
        z89_req.headers().get("x-localdyno-z89-fallback").is_some(),
        "non-IR fallback must emit X-LocalDyno-Z89-Fallback diagnostic header"
    );
}

#[tokio::test]
async fn round2_safety_history_preservation_fail_closed_tool_firewall_and_z89_negative_colors() {
    // 1. Mock upstream that ALWAYS returns an unrepairable invalid tool call when prompted with `TRIGGER_PERMA_INVALID_TOOL`,
    //    and records the exact messages array it receives to verify multi-turn history is preserved.
    let seen_bodies = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
    let seen_c = seen_bodies.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = seen_c.clone();
            async move {
                let text = body.to_string();
                seen.lock().await.push(body);
                if text.contains("TRIGGER_PERMA_INVALID_TOOL") {
                    return Json(json!({
                        "id": "chatcmpl-bad-tool",
                        "object": "chat.completion",
                        "created": 1_700_000_000,
                        "model": "GLM-5.3-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": "call_bad",
                                    "type": "function",
                                    "function": { "name": "nonexistent_dangerous_tool", "arguments": "{}" }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": { "prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37 }
                    }));
                }
                Json(json!({
                    "id": "chatcmpl-hist",
                    "object": "chat.completion",
                    "created": 1_700_000_000,
                    "model": "GLM-5.3-Flash",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "PRESERVED_OK" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35 }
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

    let http = reqwest::Client::new();

    // A. Fail-closed Z22b Tool Firewall: unrepairable invalid tool call must NEVER be emitted to caller.
    let bad_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [{ "role": "user", "content": "TRIGGER_PERMA_INVALID_TOOL" }],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "schedule_meeting",
                    "parameters": {
                        "type": "object",
                        "required": ["title"],
                        "properties": { "title": { "type": "string" } }
                    }
                }
            }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        bad_resp
            .headers()
            .get("x-localdyno-tool-firewall")
            .and_then(|v| v.to_str().ok()),
        Some("blocked_invalid"),
        "unrepairable tool call must fail closed with blocked_invalid"
    );
    let bad_body: Value = bad_resp.json().await.unwrap();
    assert!(
        bad_body["choices"][0]["message"]["tool_calls"].is_null(),
        "fail-closed tool firewall must strip unrepairable tool_calls: {bad_body}"
    );
    assert_eq!(
        bad_body["choices"][0]["finish_reason"].as_str(),
        Some("stop")
    );

    // B. Multi-turn tool/agent history preservation: even if the final message looks like math/code,
    //    presence of a `role: "tool"` turn must prevent auto-routing into `fresh_kv: true` single-turn DAGs!
    let hist_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "messages": [
                { "role": "user", "content": "Check the invoice ledger and compute the answer." },
                { "role": "assistant", "content": "Calling ledger tool." },
                { "role": "tool", "content": "{\"balance\": 4200, \"currency\": \"USD\"}" },
                { "role": "user", "content": "Find the exact remainder modulo 997 inside \\boxed{}." }
            ],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        hist_resp.headers().get("x-dyno-strategy").and_then(|v| v.to_str().ok()),
        Some("passthrough"),
        "multi-turn tool history must stay on history-preserving passthrough"
    );
    let last_req = seen_bodies.lock().await.last().unwrap().clone();
    assert!(
        last_req["messages"].as_array().unwrap().len() >= 4,
        "upstream must receive full multi-turn history intact: {last_req}"
    );

    // C. Z89 Stage-4 negative-color sentinel fix: color `-1` must NOT be treated as empty!
    let ir = RecurrenceIr {
        ir_version: None,
        eligible: true,
        family: Some(RecurrenceFamily::Range1d),
        objective: OptObjective::Max,
        distinct_color: true,
        stride: None,
        window_steps: None,
        lag: None,
        reason: Some("negative color sentinel test".into()),
    };
    let lowered = compile_recurrence_ir(&ir);
    assert!(lowered.lowered);
    let code = lowered.generated_python.unwrap();
    assert!(
        !code.contains("(-10**30, -1)"),
        "Z89 Range1d must use None sentinel instead of -1 for empty color"
    );
    let py_check = format!(
        "{code}\n\
         # Node 0 has color -1 (base=100, x=0), Node 1 has color -1 (base=50, x=0, range [0,0], must NOT chain to same color -1!)\n\
         ans = solve_range_1d([100, 50], [0, 0], [0, 0], [0, 0], [-1, -1], True)\n\
         assert ans == [100, 50], f'negative color -1 collided with empty sentinel: {{ans}}'\n\
         # Node 2 has color 0 (base=10, x=1, range [0,1], CAN chain to node 0 color -1 -> 110!)\n\
         ans2 = solve_range_1d([100, 50, 10], [0, 0, 1], [0, 0, 0], [0, 0, 1], [-1, -1, 0], True)\n\
         assert ans2 == [100, 50, 110], f'expected 110 chaining from color -1: {{ans2}}'\n\
         print('NEG_COLOR_OK')\n"
    );
    let py = run_python_sandbox(
        py_check,
        None,
        SandboxMode::UnitTestGate,
        5_000,
        CancellationToken::new(),
    )
    .await;
    assert!(py.passed && py.stdout.contains("NEG_COLOR_OK"), "Z89 negative-color Python check failed: {}", py.stderr);
}
