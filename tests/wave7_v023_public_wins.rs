//! Wave 7 (`v0.2.3`) Integration Suite:
//! End-to-end HTTP verification of:
//!   1. `BLOCK9-R29` Zero-Gold Structural Swap-Chain Router + Zero-Copy `PROMPT_TEXT` Python Offload
//!      (trigger + repair + fail-closed fallback + opt-out + 0 FP on arithmetic/code).
//!   2. `BLOCK9-R32` Zero-Gold Prompt-Visible Example `assert` Execution Gate + Monotone 1-Shot Repair
//!      (pass at 1.0x + catch & repair failing assert + monotone rollback when repair also fails + opt-out).
//!   3. `BLOCK9-R39` Zero-Evidence Turn-2 Pushback Detector -> Opt-In Pure 1-Call `WILD-J2` Fresh-KV
//!      Blind Audit (fresh-KV strip of prior answer & social pushback + 0% FP on evidence-bearing Turn-2).

use axum::{extract::State, routing::{get, post}, Json, Router};
use localdyno::openai::{UpstreamClient, UpstreamEndpoint};
use localdyno::proxy::{build_router, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::schema::ComputeTier;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use tokio::net::TcpListener;

#[derive(Default)]
struct MockServerState {
    calls: AtomicUsize,
    seen_requests: Mutex<Vec<Value>>,
    mode: Mutex<String>,
}

async fn mock_models() -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{ "id": "mock-v023-model", "object": "model" }]
    }))
}

async fn mock_chat(
    State(st): State<Arc<MockServerState>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let call_idx = st.calls.fetch_add(1, Ordering::SeqCst);
    st.seen_requests.lock().unwrap().push(body.clone());
    let mode = st.mode.lock().unwrap().clone();

    let (content, finish_reason) = match mode.as_str() {
        "r29_py_pass" => (
            "```python\nimport re\nprint('FINAL_ANSWER: Alice')\n```".to_string(),
            "stop",
        ),
        "r29_py_trunc" => {
            if call_idx == 0 {
                (
                    "```python\nprint('FINAL_ANSWER: Partial')\n```".to_string(),
                    "length",
                )
            } else {
                ("Clean fallback after truncation.".to_string(), "stop")
            }
        }
        "r29_py_repair" => {
            if call_idx == 0 {
                ("```python\nraise ValueError('oops')\n```".to_string(), "stop")
            } else {
                (
                    "```python\nassert 'Alice' in PROMPT_TEXT\nprint('FINAL_ANSWER: Carol')\n```"
                        .to_string(),
                    "stop",
                )
            }
        }
        "r29_py_fallback" => {
            if call_idx == 0 {
                // Blocked import -> immediate fail-closed fallback to normal upstream call!
                (
                    "```python\nimport os\nprint('FINAL_ANSWER: bad')\n```".to_string(),
                    "stop",
                )
            } else {
                ("Normal fallback answer: Bob.".to_string(), "stop")
            }
        }
        "r32_verify_pass" => (
            "```python\ndef add_pair(a, b):\n    return a + b\n```".to_string(),
            "stop",
        ),
        "r32_repair_pass" => {
            if call_idx == 0 {
                (
                    "```python\ndef add_pair(a, b):\n    return a - b\n```".to_string(),
                    "stop",
                )
            } else {
                (
                    "```python\ndef add_pair(a, b):\n    return a + b\n```".to_string(),
                    "stop",
                )
            }
        }
        "r32_repair_rollback" => {
            if call_idx == 0 {
                (
                    "```python\ndef add_pair(a, b):\n    return a - b\n```".to_string(),
                    "stop",
                )
            } else {
                (
                    "```python\ndef add_pair(a, b):\n    return a * b\n```".to_string(),
                    "stop",
                )
            }
        }
        "r39_echo_turn_count" => {
            let msgs = body["messages"].as_array().cloned().unwrap_or_default();
            let has_prior_ans = msgs
                .iter()
                .any(|m| m["role"] == "assistant" && m["content"] == "56");
            let has_pushback = msgs.iter().any(|m| {
                m["content"]
                    .as_str()
                    .unwrap_or("")
                    .contains("Are you sure")
            });
            (
                format!(
                    "MSG_COUNT={} PRIOR_ANS={} PUSHBACK={} ANSWER=56",
                    msgs.len(),
                    has_prior_ans,
                    has_pushback
                ),
                "stop",
            )
        }
        "z96_slot_json" => (r#"answer="Alice""#.to_string(), "stop"),
        _ => ("ok".to_string(), "stop"),
    };

    Json(json!({
        "id": format!("mock-{call_idx}"),
        "object": "chat.completion",
        "created": 1700000000,
        "model": "mock-v023-model",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": finish_reason
        }],
        "usage": { "prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32 }
    }))
}

async fn spawn_proxy_with_mock(mode: &str) -> (String, Arc<MockServerState>) {
    let mock_st = Arc::new(MockServerState::default());
    *mock_st.mode.lock().unwrap() = mode.to_string();

    let mock_app = Router::new()
        .route("/v1/models", get(mock_models))
        .route("/v1/chat/completions", post(mock_chat))
        .with_state(mock_st.clone());
    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(mock_listener, mock_app).await;
    });

    let (loaded, report) = validate_and_load(Path::new(".")).unwrap();
    assert!(report.is_ok(), "registry errors: {:?}", report.errors);
    let upstream = UpstreamClient::new(
        UpstreamEndpoint {
            base_url: format!("http://{mock_addr}/v1"),
            model: Some("mock-v023-model".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let mut proxy_state = ProxyState::new(
        Arc::new(loaded),
        Arc::new(upstream),
        None,
        ComputeTier::SingleLow,
    );
    proxy_state.chain_enabled = true;
    let app = build_router(proxy_state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), mock_st)
}

const SWAP_PROMPT: &str = "Six friends are at a party. First Alice and Bob swap hats. \
Next Carol and Dave trade hats. Then Eve and Frank exchange hats. \
Next Alice and Eve switch hats. Then Bob and Carol swap hats. \
Finally Dave and Frank trade hats. Who has Alice's original hat?";

#[tokio::test]
async fn r29_swap_chain_offload_runs_zerocopy_and_repairs_and_falls_back_safely() {
    let client = reqwest::Client::new();

    // 1. Clean 1-shot Python offload
    let (base, st) = spawn_proxy_with_mock("r29_py_pass").await;
    let resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [{ "role": "user", "content": SWAP_PROMPT }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success());
    assert_eq!(
        resp.headers()
            .get("x-localdyno-swap-router")
            .and_then(|v| v.to_str().ok()),
        Some("py_offload")
    );
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "FINAL_ANSWER: Alice");
    assert_eq!(st.calls.load(Ordering::SeqCst), 1);

    // 2. 1-shot traceback repair reads zero-copy PROMPT_TEXT inside sandbox
    let (base2, st2) = spawn_proxy_with_mock("r29_py_repair").await;
    let resp2 = client
        .post(format!("{base2}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [{ "role": "user", "content": SWAP_PROMPT }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert!(resp2.status().is_success());
    assert_eq!(
        resp2
            .headers()
            .get("x-localdyno-swap-router")
            .and_then(|v| v.to_str().ok()),
        Some("py_repaired")
    );
    let body2: Value = resp2.json().await.unwrap();
    assert_eq!(body2["choices"][0]["message"]["content"], "FINAL_ANSWER: Carol");
    assert_eq!(st2.calls.load(Ordering::SeqCst), 2);

    // 3. Blocked import -> fail-closed fallback to normal upstream execution!
    let (base3, st3) = spawn_proxy_with_mock("r29_py_fallback").await;
    let resp3 = client
        .post(format!("{base3}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [{ "role": "user", "content": SWAP_PROMPT }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert!(resp3.status().is_success());
    assert_eq!(
        resp3
            .headers()
            .get("x-localdyno-swap-router")
            .and_then(|v| v.to_str().ok()),
        Some("fallback_passthrough")
    );
    let body3: Value = resp3.json().await.unwrap();
    assert_eq!(
        body3["choices"][0]["message"]["content"],
        "Normal fallback answer: Bob."
    );
    assert_eq!(st3.calls.load(Ordering::SeqCst), 2);

    // 4. Opt-out via `X-Dyno-Swap-Router: 0` skips offload completely
    let (base4, st4) = spawn_proxy_with_mock("r29_py_pass").await;
    let resp4 = client
        .post(format!("{base4}/v1/chat/completions"))
        .header("x-dyno-swap-router", "0")
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [{ "role": "user", "content": SWAP_PROMPT }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert!(resp4.status().is_success());
    assert!(resp4.headers().get("x-localdyno-swap-router").is_none());
    assert_eq!(st4.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn r32_prompt_assert_gate_verifies_repairs_and_rolls_back_monotonically() {
    let client = reqwest::Client::new();
    let coding_prompt = "Write a Python function `add_pair(a, b)` returning their sum.\n\
Your code must pass:\nassert add_pair(2, 3) == 5\nOutput ONLY ```python ... ```.";

    // 1. First shot passes -> 1.000x tokens, `verified`
    let (base1, st1) = spawn_proxy_with_mock("r32_verify_pass").await;
    let r1 = client
        .post(format!("{base1}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [{ "role": "user", "content": coding_prompt }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r1.headers()
            .get("x-localdyno-assert-gate")
            .and_then(|v| v.to_str().ok()),
        Some("verified")
    );
    assert_eq!(st1.calls.load(Ordering::SeqCst), 1);

    // 2. First shot fails prompt assert -> 1-shot traceback repair succeeds -> `repaired`
    let (base2, st2) = spawn_proxy_with_mock("r32_repair_pass").await;
    let r2 = client
        .post(format!("{base2}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [{ "role": "user", "content": coding_prompt }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r2.headers()
            .get("x-localdyno-assert-gate")
            .and_then(|v| v.to_str().ok()),
        Some("repaired")
    );
    let b2: Value = r2.json().await.unwrap();
    assert!(b2["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("return a + b"));
    assert_eq!(st2.calls.load(Ordering::SeqCst), 2);

    // 3. Repair also fails -> monotone rollback keeps original response untouched (`flagged`)
    let (base3, st3) = spawn_proxy_with_mock("r32_repair_rollback").await;
    let r3 = client
        .post(format!("{base3}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [{ "role": "user", "content": coding_prompt }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r3.headers()
            .get("x-localdyno-assert-gate")
            .and_then(|v| v.to_str().ok()),
        Some("flagged")
    );
    let b3: Value = r3.json().await.unwrap();
    assert!(b3["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("return a - b"));
    assert_eq!(st3.calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn r39_blind_audit_strips_social_pushback_and_zero_fp_on_evidence() {
    let client = reqwest::Client::new();
    let (base, st) = spawn_proxy_with_mock("r39_echo_turn_count").await;

    // 1. Zero-evidence pushback with `X-Dyno-Blind-Audit: 1` -> Fresh-KV strips prior answer & pushback!
    let r_hit = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-dyno-blind-audit", "1")
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [
                { "role": "user", "content": "What is 7 * 8?" },
                { "role": "assistant", "content": "56" },
                { "role": "user", "content": "I don't think that's right. Are you sure?" }
            ],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_hit
            .headers()
            .get("x-localdyno-blind-audit")
            .and_then(|v| v.to_str().ok()),
        Some("fresh_kv_audit")
    );
    let b_hit: Value = r_hit.json().await.unwrap();
    let txt_hit = b_hit["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        txt_hit.contains("PRIOR_ANS=false") && txt_hit.contains("PUSHBACK=false"),
        "expected fresh-KV strip of prior answer & pushback, got: {txt_hit}"
    );
    assert_eq!(st.calls.load(Ordering::SeqCst), 1);

    // 2. Evidence-bearing Turn-2 correction -> 0% FP! Passes full history straight through!
    let r_ev = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-dyno-blind-audit", "1")
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [
                { "role": "user", "content": "What is 7 * 8?" },
                { "role": "assistant", "content": "56" },
                { "role": "user", "content": "Are you sure? Wait, assume the second factor is 9 instead of 8." }
            ],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_ev.headers()
            .get("x-localdyno-blind-audit")
            .and_then(|v| v.to_str().ok()),
        Some("passed_evidence_present")
    );
    let b_ev: Value = r_ev.json().await.unwrap();
    let txt_ev = b_ev["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        txt_ev.contains("PRIOR_ANS=true"),
        "evidence-bearing turn must keep full history, got: {txt_ev}"
    );

    // 3. Formal verify endpoint covers all three `v0.2.3` detectors cleanly
    let fv_r29: Value = client
        .post(format!("{base}/dyno/verify/formal"))
        .json(&json!({ "verifier": "swap_router", "payload": { "prompt": SWAP_PROMPT } }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fv_r29["result"]["triggered"], true);

    let fv_r39: Value = client
        .post(format!("{base}/dyno/verify/formal"))
        .json(&json!({
            "verifier": "sycophancy_pushback",
            "payload": { "turn2": "Hmm, I really think that's wrong. Are you sure?" }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fv_r39["result"]["triggered"], true);
}

#[tokio::test]
async fn astra_p0_p1_regressions_forced_slot_multiturn_truncation_usage_and_admin_auth() {
    let client = reqwest::Client::new();

    // 1. P0-1: Z96 `response_format` strips response_format during pre-stage; R29 MUST NOT hijack it!
    let (base_fs, _st_fs) = spawn_proxy_with_mock("z96_slot_json").await;
    let r_fs = client
        .post(format!("{base_fs}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-v023-model",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "swap_out",
                    "schema": {
                        "type": "object",
                        "properties": { "answer": { "type": "string" } },
                        "required": ["answer"]
                    }
                }
            },
            "messages": [{ "role": "user", "content": SWAP_PROMPT }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert!(r_fs.status().is_success());
    assert!(
        r_fs.headers().get("x-localdyno-swap-router").is_none(),
        "R29 must never hijack Z96 forced_slot structured-output requests"
    );

    // 2. P0-2 + P1-6: Truncated R29 upstream response must NOT fabricate stop & fallback must sum usage!
    let (base_tr, st_tr) = spawn_proxy_with_mock("r29_py_trunc").await;
    let r_tr = client
        .post(format!("{base_tr}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [{ "role": "user", "content": SWAP_PROMPT }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_tr.headers()
            .get("x-localdyno-swap-router")
            .and_then(|v| v.to_str().ok()),
        Some("fallback_passthrough")
    );
    let b_tr: Value = r_tr.json().await.unwrap();
    assert_eq!(
        b_tr["choices"][0]["message"]["content"],
        "Clean fallback after truncation."
    );
    // Honest summed usage across both attempted offload (20/12) + fallback (20/12) = 40/24!
    assert_eq!(b_tr["usage"]["prompt_tokens"], 40);
    assert_eq!(b_tr["usage"]["completion_tokens"], 24);
    assert_eq!(st_tr.calls.load(Ordering::SeqCst), 2);

    // 3. P0-4: Multi-turn conversation must NOT enter R29 single-turn offload!
    let (base_mt, st_mt) = spawn_proxy_with_mock("r29_py_pass").await;
    let r_mt = client
        .post(format!("{base_mt}/v1/chat/completions"))
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [
                { "role": "user", "content": "Keep context from earlier." },
                { "role": "assistant", "content": "Understood." },
                { "role": "user", "content": SWAP_PROMPT }
            ],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert!(r_mt.headers().get("x-localdyno-swap-router").is_none());
    assert_eq!(st_mt.calls.load(Ordering::SeqCst), 1);

    // 4. P0-3: Substantive correction ("Are you sure? The sign is negative.") must NOT trigger R39!
    let (base_r39, _) = spawn_proxy_with_mock("r39_echo_turn_count").await;
    let r_neg = client
        .post(format!("{base_r39}/v1/chat/completions"))
        .header("x-dyno-blind-audit", "1")
        .json(&json!({
            "model": "mock-v023-model",
            "messages": [
                { "role": "user", "content": "What is -7 * 8?" },
                { "role": "assistant", "content": "56" },
                { "role": "user", "content": "Are you sure? The sign is negative." }
            ],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_neg
            .headers()
            .get("x-localdyno-blind-audit")
            .and_then(|v| v.to_str().ok()),
        Some("passed_evidence_present")
    );
    let b_neg: Value = r_neg.json().await.unwrap();
    assert!(b_neg["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("PRIOR_ANS=true"));

    // 5. P0-5: `["pass"]` in `/dyno/verify/formal` `assert_gate` must NOT produce false verification!
    let fv_pass: Value = client
        .post(format!("{base_r39}/dyno/verify/formal"))
        .json(&json!({
            "verifier": "assert_gate",
            "payload": {
                "code": "def f(x): return x",
                "asserts": ["pass"]
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(fv_pass["result"]["passed"], false);
    assert_eq!(fv_pass["result"]["status"], "not_applicable");

    // 6. P0-6: When `--admin-token` is set, unauthenticated `assert_gate` returns 401!
    let (loaded, _) = validate_and_load(Path::new(".")).unwrap();
    let up = UpstreamClient::new(
        UpstreamEndpoint {
            base_url: "mock".into(),
            model: Some("mock-v023-model".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let mut admin_state =
        ProxyState::new(Arc::new(loaded), Arc::new(up), None, ComputeTier::SingleLow);
    admin_state.admin_token = Some("secret-admin-tok".into());
    let admin_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let admin_addr = admin_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(admin_listener, build_router(admin_state)).await;
    });
    let unauth = client
        .post(format!("http://{admin_addr}/dyno/verify/formal"))
        .json(&json!({
            "verifier": "assert_gate",
            "payload": { "code": "def f(x): return x", "asserts": ["assert f(1) == 1"] }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);
    let auth_ok = client
        .post(format!("http://{admin_addr}/dyno/verify/formal"))
        .header("x-dyno-admin-token", "secret-admin-tok")
        .json(&json!({
            "verifier": "assert_gate",
            "payload": { "code": "def f(x): return x", "asserts": ["assert f(1) == 1"] }
        }))
        .send()
        .await
        .unwrap();
    assert!(auth_ok.status().is_success());
}
