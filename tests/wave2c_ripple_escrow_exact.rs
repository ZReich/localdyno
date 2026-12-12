//! End-to-end Wave 2C integration tests over real HTTP:
//! 1. `WILD-Z101` Type Ripple: auto-scans refactored function diffs, injects broken-caller checklist
//!    before GPU, sets `X-LocalDyno-Type-Ripple`, and exposes `POST /dyno/ripple/scan`.
//! 2. `WILD-Z106` Adaptive Science Escrow: accepts clean concise probe at 1× cost (`probe_accepted`),
//!    and escalates to 3-way parallel majority vote (`escalated_3way`) on `length` truncation or
//!    missing answer extraction!
//! 3. `WILD-Z98`/`Z111`/`Z112` Exact Operators: `POST /dyno/exact/solve` returns exact `UNIQUE` /
//!    `AMBIGUOUS` / `IMPOSSIBLE` results AND `--chain` auto-injects `Z111` date-ambiguity grounding!

use axum::routing::post;
use axum::{Json, Router};
use localdyno::openai::{UpstreamClient, UpstreamEndpoint};
use localdyno::proxy::{build_router, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::schema::ComputeTier;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::net::TcpListener;

async fn spawn_wave2c_proxy(app: Router) -> (std::net::SocketAddr, reqwest::Client) {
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
async fn wave2c_type_ripple_science_escrow_and_exact_operators_end_to_end() {
    let seen_prompts = Arc::new(tokio::sync::Mutex::new(Vec::<String>::new()));
    let seen_c = seen_prompts.clone();
    let esc_calls = Arc::new(AtomicUsize::new(0));
    let esc_c = esc_calls.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = seen_c.clone();
            let ec = esc_c.clone();
            async move {
                let text = body.to_string();
                seen.lock().await.push(text.clone());

                // 1. Z106 Escrow probe-accepted (clean try #1 -> stops at 1 call!)
                if text.contains("ESCROW_CLEAN_PROBE") {
                    return Json(json!({
                        "id": "e-clean",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "3'->5' exonuclease proofreads. ANSWER: B" },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42 }
                    }));
                }

                // 2. Z106 Escrow truncated probe -> escalates to 3-way vote (2 votes C, 1 vote A -> wins C!)
                if text.contains("ESCROW_TRUNCATED_PROBE") {
                    let n = ec.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        // Probe truncated (`finish_reason: "length"`) with no ANSWER: X
                        return Json(json!({
                            "id": "e-trunc",
                            "object": "chat.completion",
                            "created": 1,
                            "model": "DeepSeek-V4.1-Flash",
                            "choices": [{
                                "index": 0,
                                "message": { "role": "assistant", "content": "Let me analyze the Hamiltonian..." },
                                "finish_reason": "length"
                            }],
                            "usage": { "prompt_tokens": 30, "completion_tokens": 100, "total_tokens": 130 }
                        }));
                    }
                    let ans = if n == 1 { "A" } else { "C" };
                    return Json(json!({
                        "id": format!("e-vote-{n}"),
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": format!("Verified branch {n}. ANSWER: {ans}") },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 35, "completion_tokens": 15, "total_tokens": 50 }
                    }));
                }

                Json(json!({
                    "id": "w2c-ok",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "DeepSeek-V4.1-Flash",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "FIXED_OK" },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48 }
                }))
            }
        }),
    );

    let (proxy_addr, http) = spawn_wave2c_proxy(app).await;

    // A. Z101 Type Ripple injects broken-caller checklist before GPU!
    let diff_prompt = "Refactor diff:\n\
        -def create_invoice(user_id: int, amount: int):\n\
        +def create_invoice(account_id: int, amount: int, currency: str):\n\
        Callers:\n\
        inv1 = create_invoice(42, 1000)\n\
        inv2 = create_invoice(user_id=9, amount=50, currency='USD')";
    let ripple_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{ "role": "user", "content": diff_prompt }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        ripple_resp
            .headers()
            .get("x-localdyno-type-ripple")
            .and_then(|v| v.to_str().ok()),
        Some("1 sig(s), 2/2 broken caller(s)")
    );
    let sent_ripple = seen_prompts.lock().await.last().unwrap().clone();
    assert!(sent_ripple.contains("[Z101 TYPE RIPPLE]"));
    assert!(sent_ripple.contains("removed keyword arg `user_id`"));

    // B. Z106 Adaptive Science Escrow — clean probe accepted at 1x cost!
    let clean_esc = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-escrow", "1")
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{ "role": "user", "content": "ESCROW_CLEAN_PROBE\nA) x\nB) y\nC) z\nD) w\nFinish with ANSWER: X." }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        clean_esc
            .headers()
            .get("x-localdyno-escrow")
            .and_then(|v| v.to_str().ok()),
        Some("probe_accepted")
    );
    assert_eq!(
        clean_esc
            .headers()
            .get("x-dyno-escalated")
            .and_then(|v| v.to_str().ok()),
        Some("false")
    );

    // C. Z106 Adaptive Science Escrow — truncated probe escalates to 3-way vote & picks majority C!
    let esc_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-escrow", "1")
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{ "role": "user", "content": "ESCROW_TRUNCATED_PROBE\nA) x\nB) y\nC) z\nD) w\nFinish with ANSWER: X." }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        esc_resp
            .headers()
            .get("x-localdyno-escrow")
            .and_then(|v| v.to_str().ok()),
        Some("escalated_3way")
    );
    assert_eq!(
        esc_resp
            .headers()
            .get("x-dyno-escalated")
            .and_then(|v| v.to_str().ok()),
        Some("true")
    );
    let esc_body: Value = esc_resp.json().await.unwrap();
    assert!(
        esc_body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("ANSWER: C"),
        "3-way majority vote must select C: {esc_body}"
    );
    assert_eq!(esc_calls.load(Ordering::SeqCst), 4, "1 probe + 3 vote branches = 4 calls");

    // D. Z98 / Z111 / Z112 Exact Operators via `/dyno/exact/solve` + live Z111 prompt grounding!
    let z98: Value = http
        .post(format!("http://{proxy_addr}/dyno/exact/solve"))
        .json(&json!({
            "op": "interval_scissors",
            "payload": { "window_start": 540, "window_end": 720, "busy": [[540, 600], [660, 720]], "duration": 60 }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(z98["result"]["status"], "UNIQUE");
    assert_eq!(z98["result"]["earliest_slot"], json!([600, 660]));

    let z112: Value = http
        .post(format!("http://{proxy_addr}/dyno/exact/solve"))
        .json(&json!({
            "op": "penny_polytope",
            "payload": { "total_cents": 100, "weights": [1, 1, 1], "allow_tie_break_first": false }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(z112["result"]["status"], "AMBIGUOUS");

    let loc_resp = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{ "role": "user", "content": "Parse 04/07/2026 and 05/08/2026 cleanly." }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        loc_resp
            .headers()
            .get("x-localdyno-exact-ops")
            .and_then(|v| v.to_str().ok()),
        Some("active")
    );
    let sent_loc = seen_prompts.lock().await.last().unwrap().clone();
    assert!(sent_loc.contains("[Z111 LOCALE TOMOGRAPHY] AMBIGUOUS"));
}
