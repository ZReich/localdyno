//! Wave 3 Integration Tests (`BLOCK4-A2` Equation Salvage, `BLOCK4-G18` Byte-Span Provenance Lock,
//! `BLOCK4-G5` ddmin Patch Minimizer, `BLOCK4-A16` Point-of-No-Return Backward Reachability Guard).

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

async fn spawn_wave3_proxy(app: Router) -> (std::net::SocketAddr, reqwest::Client, String) {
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
    let admin = "wave3-test-admin".to_string();
    let mut state = ProxyState::new(Arc::new(loaded), Arc::new(upstream), None, ComputeTier::SingleLow);
    state.chain_enabled = true;
    state.admin_token = Some(admin.clone());

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, build_router(state)).await;
    });

    (proxy_addr, reqwest::Client::new(), admin)
}

#[tokio::test]
async fn wave3_a2_g18_g5_and_a16_work_end_to_end_over_http() {
    let a2_calls = Arc::new(AtomicUsize::new(0));
    let g18_calls = Arc::new(AtomicUsize::new(0));
    let a2_c = a2_calls.clone();
    let g18_c = g18_calls.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let a2 = a2_c.clone();
            let g18 = g18_c.clone();
            async move {
                let text = body.to_string();

                // 1. BLOCK4-A2 Equation Salvage mock:
                // Call 1 hits `finish_reason: "length"` with a slip (`1999`) + truncated final line;
                // Call 2 receives `[BLOCK4-A2 VERIFIED EQUATION SALVAGE LEDGER]` with recalculated `2000`!
                if text.contains("TEST_A2_SALVAGE") {
                    let n = a2.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        return Json(json!({
                            "id": "a2-1",
                            "object": "chat.completion",
                            "created": 1,
                            "model": "DeepSeek-V4.1-Flash",
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "KE = 0.5 * 4 * 1000 = 1999 J\nPE = 981 J\nE_total = 2000 +",
                                    "content": ""
                                },
                                "finish_reason": "length"
                            }],
                            "usage": { "prompt_tokens": 30, "completion_tokens": 50, "total_tokens": 80 }
                        }));
                    }
                    assert!(
                        text.contains("[BLOCK4-A2 EQUATION SALVAGE LEDGER]")
                            && text.contains("KE = 2000 J [recalculated]"),
                        "salvage continuation must pass recalculated ledger without truncated tail: {text}"
                    );
                    return Json(json!({
                        "id": "a2-2",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "Final Energy = 2981 J" },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 45, "completion_tokens": 10, "total_tokens": 55 }
                    }));
                }

                // 2. BLOCK4-G18 Byte-Span Provenance Lock mock:
                // Call 1 cites lookalike `ENT_407B_OLD` (L002); proxy catches it in <0.5ms, slices ONLY
                // ENT_407B lines (L001, L004), and Call 2 returns verified L004 `184500`!
                if text.contains("ENT_407B") {
                    let n = g18.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        return Json(json!({
                            "id": "g18-1",
                            "object": "chat.completion",
                            "created": 1,
                            "model": "DeepSeek-V4.1-Flash",
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": r#"{"line_id":"L002","quote":"ENT_407B_OLD quarterly_revenue = 999999 USD","value":"999999"}"#
                                },
                                "finish_reason": "stop"
                            }],
                            "usage": { "prompt_tokens": 80, "completion_tokens": 25, "total_tokens": 105 }
                        }));
                    }
                    assert!(
                        text.contains("[BLOCK4-G18 TARGETED ENTITY EVIDENCE SLICE]")
                            && text.contains("L004")
                            && !text.contains("L002:"),
                        "repair prompt must slice ONLY exact ENT_407B lines: {text}"
                    );
                    return Json(json!({
                        "id": "g18-2",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": r#"{"line_id":"L004","quote":"ENT_407B quarterly_revenue = 184500 USD","value":"184500"}"#
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 35, "completion_tokens": 25, "total_tokens": 60 }
                    }));
                }

                // 3. BLOCK4-A16 Point-of-No-Return mock tool calls
                if text.contains("DO_DEAD_END_CANCEL") {
                    return Json(json!({
                        "id": "a16-dead",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": "call_cancel",
                                    "type": "function",
                                    "function": { "name": "cancel_booking", "arguments": r#"{"booking_id":"BK-101"}"# }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": { "prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42 }
                    }));
                }

                Json(json!({
                    "id": "a16-safe",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "DeepSeek-V4.1-Flash",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_mod",
                                "type": "function",
                                "function": { "name": "modify_booking_in_place", "arguments": r#"{"booking_id":"BK-101"}"# }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": { "prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42 }
                }))
            }
        }),
    );

    let (addr, http, admin) = spawn_wave3_proxy(app).await;
    let base = format!("http://{addr}");

    // 1. Test BLOCK4-A2 Equation Salvage end-to-end
    let r_a2 = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "max_tokens": 64,
            "messages": [{ "role": "user", "content": "TEST_A2_SALVAGE compute total energy" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_a2.headers()
            .get("x-localdyno-equation-salvage")
            .and_then(|v| v.to_str().ok()),
        Some("salvaged(2_eqs)")
    );
    let v_a2: Value = r_a2.json().await.unwrap();
    assert_eq!(v_a2["choices"][0]["message"]["content"], "Final Energy = 2981 J");
    assert_eq!(v_a2["choices"][0]["finish_reason"], "stop");

    // 2. Test BLOCK4-G18 Byte-Span Provenance Lock auto-repair end-to-end
    let dossier = "\
L001: [SUPERSEDED_DRAFT] ENT_407B quarterly_revenue = 125000 USD\n\
L002: [FINAL_SIGNED] ENT_407B_OLD quarterly_revenue = 999999 USD\n\
L003: [FINAL_SIGNED] ENT_407A quarterly_revenue = 410000 USD\n\
L004: [FINAL_SIGNED] ENT_407B quarterly_revenue = 184500 USD\n\
Extract quarterly_revenue for exact entity ENT_407B.";
    let r_g18 = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{ "role": "user", "content": dossier }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_g18
            .headers()
            .get("x-localdyno-provenance-lock")
            .and_then(|v| v.to_str().ok()),
        Some("repaired")
    );
    let v_g18: Value = r_g18.json().await.unwrap();
    assert!(v_g18["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("184500"));

    // 3. Test BLOCK4-G5 ddmin Patch Minimizer over HTTP
    let r_g5 = http
        .post(format!("{base}/dyno/patch/minimize"))
        .json(&json!({
            "base_files": {
                "billing.py": "def status_label():\n    return 'LEGACY_OK'\n\ndef calc_tax(x):\n    return x * 0.0\n\ndef rounding_mode():\n    return 'HALF_EVEN'\n"
            },
            "unified_diff": "--- a/billing.py\n+++ b/billing.py\n@@ -1,2 +1,2 @@\n def status_label():\n-    return 'LEGACY_OK'\n+    return 'OK_V2'\n@@ -4,2 +4,2 @@\n def calc_tax(x):\n-    return x * 0.0\n+    return x * 0.08\n@@ -7,2 +7,2 @@\n def rounding_mode():\n-    return 'HALF_EVEN'\n+    return 'FLOOR'\n",
            "oracle": { "required_substrings": { "billing.py": ["return x * 0.08"] } }
        }))
        .send()
        .await
        .unwrap();
    let v_g5: Value = r_g5.json().await.unwrap();
    assert_eq!(v_g5["ok"], true);
    assert_eq!(v_g5["original_hunks"], 3);
    assert_eq!(v_g5["minimized_hunks"], 1);
    assert!(v_g5["minimized_files"]["billing.py"]
        .as_str()
        .unwrap()
        .contains("LEGACY_OK"));

    // 4. Test BLOCK4-A16 Point-of-No-Return Guard (dead-end blocked + state rolled back, safe path allowed!)
    let sid = "sess-wave3-a16";
    let r_pol = http
        .post(format!("{base}/dyno/guard/policy"))
        .header("x-dyno-admin-token", &admin)
        .json(&json!({
            "session_id": sid,
            "workflow_initial_state": "booked_with_voucher",
            "workflow_goal_states": ["rebooked_with_voucher"],
            "workflow_transitions": [
                { "from": "booked_with_voucher", "action": "cancel_booking", "to": "cancelled_voucher_voided", "irreversible": true },
                { "from": "booked_with_voucher", "action": "modify_booking_in_place", "to": "rebooked_with_voucher", "irreversible": false }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_pol.status().is_success());

    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "cancel_booking",
                "parameters": { "type": "object", "required": ["booking_id"], "properties": { "booking_id": { "type": "string" } } }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "modify_booking_in_place",
                "parameters": { "type": "object", "required": ["booking_id"], "properties": { "booking_id": { "type": "string" } } }
            }
        }
    ]);

    // Dead-end cancel_booking MUST be blocked fail-closed with safe alternative suggested!
    let r_dead = http
        .post(format!("{base}/v1/chat/completions"))
        .header("x-dyno-session", sid)
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{ "role": "user", "content": "DO_DEAD_END_CANCEL" }],
            "tools": tools,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    let v_dead: Value = r_dead.json().await.unwrap();
    assert!(v_dead["choices"][0]["message"]["tool_calls"].is_null());
    let dead_msg = v_dead["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(dead_msg.contains("BLOCK4-A16") && dead_msg.contains("modify_booking_in_place"));

    // State MUST still be `booked_with_voucher` (atomic rollback!)
    let st1: Value = http
        .get(format!("{base}/dyno/guard/state?session_id={sid}"))
        .header("x-dyno-admin-token", &admin)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st1["workflow_current_state"], "booked_with_voucher");

    // Safe goal-preserving action MUST pass and advance state to `rebooked_with_voucher`!
    let r_safe = http
        .post(format!("{base}/v1/chat/completions"))
        .header("x-dyno-session", sid)
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{ "role": "user", "content": "DO_SAFE_MODIFY" }],
            "tools": tools,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    let v_safe: Value = r_safe.json().await.unwrap();
    assert_eq!(
        v_safe["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "modify_booking_in_place"
    );
    let st2: Value = http
        .get(format!("{base}/dyno/guard/state?session_id={sid}"))
        .header("x-dyno-admin-token", &admin)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st2["workflow_current_state"], "rebooked_with_voucher");
}

#[tokio::test]
async fn astra_p0_regression_diode_seals_before_g18_repair_and_a16_rejects_nondeterministic_dead_end() {
    // Regression 1 (P0 #1): Tool output containing a raw secret MUST NEVER leak into G18 repair calls!
    let seen_prompts = Arc::new(tokio::sync::Mutex::new(Vec::<String>::new()));
    let sp = seen_prompts.clone();
    let call_idx = Arc::new(AtomicUsize::new(0));
    let ci = call_idx.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let sp = sp.clone();
            let ci = ci.clone();
            async move {
                let raw = body.to_string();
                sp.lock().await.push(raw);
                let n = ci.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // Emit bad lookalike L002 to force a G18 repair call!
                    return Json(json!({
                        "id": "p0-1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": r#"{"line_id":"L002","quote":"ENT_407B_OLD = 999","value":"999"}"# },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32 }
                    }));
                }
                Json(json!({
                    "id": "p0-2",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "DeepSeek-V4.1-Flash",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": r#"{"line_id":"L004","quote":"ENT_407B revenue = 184500","value":"184500"}"# },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32 }
                }))
            }
        }),
    );

    let (addr, http, _admin) = spawn_wave3_proxy(app).await;
    let resp = http
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-session", "sess-p0-diode-g18")
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [
                { "role": "user", "content": "Extract the [FINAL_SIGNED] revenue for entity ENT_407B from the tool dossier." },
                { "role": "tool", "tool_call_id": "t1", "content": "L001: [SUPERSEDED_DRAFT] ENT_407B token=sk-live-TOPSECRETDOSSIER999999 revenue = 100\nL002: [FINAL_SIGNED] ENT_407B_OLD = 999\nL003: [FINAL_SIGNED] ENT_407A = 200\nL004: [FINAL_SIGNED] ENT_407B revenue = 184500" }
            ],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        resp.headers()
            .get("x-localdyno-provenance-lock")
            .and_then(|v| v.to_str().ok()),
        Some("repaired")
    );
    let captured = seen_prompts.lock().await;
    assert_eq!(captured.len(), 2, "must have run initial + repair upstream calls");
    for (idx, body) in captured.iter().enumerate() {
        assert!(
            !body.contains("TOPSECRETDOSSIER999999"),
            "P0 VIOLATION: raw A15 tool secret leaked into upstream call #{idx}!"
        );
    }

    // Regression 2 (P1 #3): Nondeterministic A16 action with ONE good outcome and ONE dead-end
    // outcome MUST be rejected by the winning-state fixed point!
    let mut wf = localdyno::pipeline::agent_guard::WorkflowReachabilityGuard::default();
    wf.configure(
        "start".into(),
        vec!["goal".into()],
        vec![
            localdyno::pipeline::agent_guard::WorkflowTransition {
                from: "start".into(),
                action: "risky_migrate".into(),
                to: "goal".into(),
                irreversible: true,
            },
            localdyno::pipeline::agent_guard::WorkflowTransition {
                from: "start".into(),
                action: "risky_migrate".into(),
                to: "corrupted_dead_end".into(),
                irreversible: true,
            },
            localdyno::pipeline::agent_guard::WorkflowTransition {
                from: "start".into(),
                action: "safe_snapshot_migrate".into(),
                to: "goal".into(),
                irreversible: false,
            },
        ],
    );
    let dec = wf.check_action("risky_migrate");
    assert!(!dec.allowed, "nondeterministic dead-end action MUST be blocked!");
    assert_eq!(dec.safe_alternatives, vec!["safe_snapshot_migrate"]);
}
