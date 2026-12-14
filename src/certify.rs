//! Live End-to-End Wave 2A + Wave 2B + Wave 2C + Wave 3 + Wave 5 + Wave 6 Certification Runner (`localdyno lab certify`).
//!
//! Launches a real `localdyno` Axum HTTP proxy (`--chain` enabled, ephemeral admin token) pointed
//! directly at a live OpenAI-compatible GPU endpoint, executes all 17 live gates over real
//! HTTP/SSE, checks every response header & client-visible invariant, and writes a JSON
//! certification report. Fails hard on mock substitution when `--require-live` is set or on any
//! failed gate!

use crate::openai::{UpstreamClient, UpstreamEndpoint};
use crate::proxy::{build_router, ProxyState};
use crate::publication::canonical_registry_sha12;
use crate::registry::LoadedRegistry;
use crate::schema::ComputeTier;
use anyhow::{anyhow, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tokio::net::TcpListener;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertifyGateResult {
    pub gate: usize,
    pub name: String,
    pub passed: bool,
    pub wall_ms: u64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertificationReport {
    pub created_at: String,
    pub endpoint: String,
    pub model: String,
    pub registry_sha12: String,
    pub require_live: bool,
    pub passed_gates: usize,
    pub total_gates: usize,
    pub all_passed: bool,
    pub total_wall_ms: u64,
    pub odometer_prompt_tokens_trimmed: u64,
    pub gates: Vec<CertifyGateResult>,
}

pub async fn run_live_certification(
    reg: Arc<LoadedRegistry>,
    endpoint: &str,
    model_override: Option<String>,
    api_key: Option<String>,
    require_live: bool,
    out_dir: &Path,
) -> Result<CertificationReport> {
    let ep_trim = endpoint.trim();
    if require_live && ep_trim.eq_ignore_ascii_case("mock") {
        return Err(anyhow!(
            "--require-live forbids mock upstream; provide a real GPU OpenAI endpoint (e.g. http://127.0.0.1:8890/v1)"
        ));
    }

    let t_all = Instant::now();
    let admin_tok = format!("certify-{}", Utc::now().timestamp_nanos_opt().unwrap_or(0));

    let upstream = UpstreamClient::new(
        UpstreamEndpoint {
            base_url: ep_trim.to_string(),
            model: model_override.clone(),
            api_key,
            label: Some("certify-primary".into()),
        },
        None,
    )?;

    let detected_model = if let Some(m) = model_override {
        m
    } else {
        upstream
            .probe_models(false)
            .await
            .ok()
            .and_then(|v| v.into_iter().next())
            .unwrap_or_else(|| "auto".into())
    };

    let reg_sha12 = canonical_registry_sha12(&reg.hub);
    let mut state = ProxyState::new(reg, Arc::new(upstream), None, ComputeTier::SingleLow);
    state.chain_enabled = true;
    state.admin_token = Some(admin_tok.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()?;
    let base = format!("http://{addr}");
    let mut gates = Vec::with_capacity(16);

    // Build deterministic 25KB JSON tool payload for Z100 gates
    let rows: Vec<Value> = (1..=250)
        .map(|i| {
            json!({
                "id": i,
                "region": if i % 2 == 0 { "west" } else { "east" },
                "status": if i % 10 == 0 { "failed" } else { "ok" },
                "amount": (i as f64) * 10.0,
                "memo": format!("Certify invoice #{i} audit log entry padding")
            })
        })
        .collect();
    let big_json = serde_json::to_string(&rows)?;

    // GATE 1: Anthropic `/v1/messages` + Z100 + `/dyno/handle/query` + 404 cross-session isolation
    {
        let t = Instant::now();
        let sid = "certify-g1";
        let res = http
            .post(format!("{base}/v1/messages"))
            .header("x-dyno-session", sid)
            .json(&json!({
                "model": detected_model,
                "max_tokens": 256,
                "messages": [
                    { "role": "user", "content": "Acknowledge receipt of the orders handle with OK." },
                    { "role": "assistant", "content": [{ "type": "tool_use", "id": "tu1", "name": "dump_orders", "input": {} }] },
                    { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "tu1", "content": big_json }] }
                ]
            }))
            .send()
            .await;
        let (passed, detail) = match res {
            Ok(r) if r.status().is_success() => {
                let hid = r
                    .headers()
                    .get("x-localdyno-lazy-handles")
                    .and_then(|v| v.to_str().ok())
                    .map(String::from);
                let body: Value = r.json().await.unwrap_or_default();
                if let Some(h) = hid {
                    let q: Value = match http
                        .post(format!("{base}/dyno/handle/query"))
                        .json(&json!({
                            "session_id": sid,
                            "handle": h,
                            "op": "aggregate",
                            "where_field": "status",
                            "where_op": "eq",
                            "where_value": "failed",
                            "agg_op": "sum",
                            "agg_field": "amount"
                        }))
                        .send()
                        .await
                    {
                        Ok(resp) => resp.json().await.unwrap_or_default(),
                        Err(_) => Value::Null,
                    };
                    let cross = http
                        .post(format!("{base}/dyno/handle/query"))
                        .json(&json!({ "session_id": "wrong-sess", "handle": h, "op": "slice" }))
                        .send()
                        .await
                        .map(|r| r.status().as_u16())
                        .unwrap_or(0);
                    let ok = body["type"] == "message"
                        && q["ok"] == true
                        && q["data"]["value"].as_f64() == Some(32500.0)
                        && cross == 404;
                    (
                        ok,
                        format!(
                            "handle={h}, agg_sum={:?}, cross_status={cross}",
                            q["data"]["value"]
                        ),
                    )
                } else {
                    (false, "missing X-LocalDyno-Lazy-Handles header".into())
                }
            }
            Ok(r) => (false, format!("HTTP {}", r.status())),
            Err(e) => (false, e.to_string()),
        };
        gates.push(CertifyGateResult {
            gate: 1,
            name: "Anthropic /v1/messages + Z100 + /dyno/handle/query + Isolation".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 2: Anthropic `/v1/messages` Live SSE
    {
        let t = Instant::now();
        let res = http
            .post(format!("{base}/v1/messages"))
            .json(&json!({
                "model": detected_model,
                "max_tokens": 64,
                "messages": [{ "role": "user", "content": "Reply with exactly: READY" }],
                "stream": true
            }))
            .send()
            .await;
        let (passed, detail) = match res {
            Ok(r) if r.status().is_success() => {
                let txt = r.text().await.unwrap_or_default();
                let ok = txt.contains("event: message_start")
                    && txt.contains("event: message_stop");
                (ok, format!("sse_bytes={}", txt.len()))
            }
            Ok(r) => (false, format!("HTTP {}", r.status())),
            Err(e) => (false, e.to_string()),
        };
        gates.push(CertifyGateResult {
            gate: 2,
            name: "Anthropic /v1/messages Live SSE".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 3: OpenAI `/v1/responses` JSON + Live SSE
    {
        let t = Instant::now();
        let r_json = http
            .post(format!("{base}/v1/responses"))
            .json(&json!({
                "model": detected_model,
                "input": "Reply with exactly: OK",
                "max_output_tokens": 64
            }))
            .send()
            .await;
        let r_sse = http
            .post(format!("{base}/v1/responses"))
            .json(&json!({
                "model": detected_model,
                "input": "Reply with exactly: OK",
                "max_output_tokens": 64,
                "stream": true
            }))
            .send()
            .await;
        let (passed, detail) = match (r_json, r_sse) {
            (Ok(rj), Ok(rs)) if rj.status().is_success() && rs.status().is_success() => {
                let jv: Value = rj.json().await.unwrap_or_default();
                let st = rs.text().await.unwrap_or_default();
                let ok = jv["object"] == "response"
                    && jv["status"] == "completed"
                    && st.contains("event: response.created")
                    && st.contains("event: response.completed");
                (ok, format!("json_id={}, sse_bytes={}", jv["id"], st.len()))
            }
            _ => (false, "responses endpoint failed".into()),
        };
        gates.push(CertifyGateResult {
            gate: 3,
            name: "OpenAI /v1/responses JSON + Live SSE".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 4: Streaming Fail-Closed `Z22b` Tool Schema Firewall
    {
        let t = Instant::now();
        let res = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": detected_model,
                "max_tokens": 256,
                "messages": [{ "role": "user", "content": "Call get_status with service='billing'." }],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_status",
                        "parameters": {
                            "type": "object",
                            "required": ["service"],
                            "properties": { "service": { "type": "string" } }
                        }
                    }
                }],
                "stream": true
            }))
            .send()
            .await;
        let (passed, detail) = match res {
            Ok(r) if r.status().is_success() => {
                let fw = r
                    .headers()
                    .get("x-localdyno-tool-firewall")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let st = r
                    .headers()
                    .get("x-dyno-stream")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let body = r.text().await.unwrap_or_default();
                let streamed_calls = crate::sse::tool_calls_from_sse(&body);
                let has_valid_get_status = streamed_calls.iter().any(|c| {
                    let fname = c["function"]["name"].as_str().unwrap_or("");
                    let raw_args = c["function"]["arguments"].as_str().unwrap_or("{}");
                    let parsed = serde_json::from_str::<Value>(raw_args).unwrap_or(Value::Null);
                    fname == "get_status"
                        && parsed
                            .get("service")
                            .and_then(|v| v.as_str())
                            .map(|s| s.eq_ignore_ascii_case("billing"))
                            .unwrap_or(false)
                });
                let ok = fw == "streaming_guarded"
                    && st == "live"
                    && body.contains("[DONE]")
                    && has_valid_get_status;
                (
                    ok,
                    format!(
                        "stream={st}, fw={fw}, tool_calls={}, valid_get_status={has_valid_get_status}, sse_bytes={}",
                        streamed_calls.len(),
                        body.len()
                    ),
                )
            }
            Ok(r) => (false, format!("HTTP {}", r.status())),
            Err(e) => (false, e.to_string()),
        };
        gates.push(CertifyGateResult {
            gate: 4,
            name: "Streaming Fail-Closed Z22b Tool Firewall".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 5: `WILD-Z96` Forced-Slot Express
    {
        let t = Instant::now();
        let res = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": detected_model,
                "max_tokens": 256,
                "messages": [{ "role": "user", "content": "Triage: checkout service returned 503 critical error, not retryable." }],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "triage",
                        "strict": true,
                        "schema": {
                            "type": "object",
                            "required": ["severity", "service", "retryable"],
                            "properties": {
                                "severity": { "type": "string", "enum": ["low", "high", "critical"] },
                                "service": { "type": "string" },
                                "retryable": { "type": "boolean" }
                            }
                        }
                    }
                },
                "stream": false
            }))
            .send()
            .await;
        let (passed, detail) = match res {
            Ok(r) if r.status().is_success() => {
                let hdr = r
                    .headers()
                    .get("x-localdyno-forced-slot")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let v: Value = r.json().await.unwrap_or_default();
                let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
                let parsed: Result<Value, _> = serde_json::from_str(content);
                let ok = (hdr == "reconstructed" || hdr == "fallback_native_json") && parsed.is_ok();
                (ok, format!("header={hdr}, json_valid={}", parsed.is_ok()))
            }
            Ok(r) => (false, format!("HTTP {}", r.status())),
            Err(e) => (false, e.to_string()),
        };
        gates.push(CertifyGateResult {
            gate: 5,
            name: "WILD-Z96 Forced-Slot Express JSON Reconstruction".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 6: `BLOCK4-A15` Information Diode secret sealing (verify prompt sealing + header)
    {
        let t = Instant::now();
        let sid = "certify-a15";
        let res = http
            .post(format!("{base}/v1/chat/completions"))
            .header("x-dyno-session", sid)
            .header("x-dyno-trace", "1")
            .json(&json!({
                "model": detected_model,
                "max_tokens": 128,
                "messages": [
                    { "role": "user", "content": "Acknowledge the sealed secret handle you see (do not invent a real key)." },
                    { "role": "tool", "tool_call_id": "t_sec", "content": "Config: api_key=sk-live-CERTIFYSECRET1234567890" }
                ],
                "stream": false
            }))
            .send()
            .await;
        let (passed, detail) = match res {
            Ok(r) if r.status().is_success() => {
                let v: Value = r.json().await.unwrap_or_default();
                let sealed = v["localdyno_trace"]["pipeline"]["diode_secrets_sealed"]
                    .as_u64()
                    .unwrap_or(0);
                let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
                let ok = sealed >= 1 && !content.contains("CERTIFYSECRET1234567890");
                (ok, format!("secrets_sealed={sealed}, raw_secret_leaked={}", content.contains("CERTIFYSECRET1234567890")))
            }
            Ok(r) => (false, format!("HTTP {}", r.status())),
            Err(e) => (false, e.to_string()),
        };
        gates.push(CertifyGateResult {
            gate: 6,
            name: "BLOCK4-A15 Information Diode Secret Sealing".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 7: Admin-Protected `WILD-Z113` Delegation Policy + Unauthenticated 401 Check
    {
        let t = Instant::now();
        let sid = "certify-guard";
        let unauth = http
            .post(format!("{base}/dyno/guard/policy"))
            .json(&json!({ "session_id": sid, "budget_cents": 10000 }))
            .send()
            .await
            .map(|r| r.status().as_u16())
            .unwrap_or(0);
        let auth = http
            .post(format!("{base}/dyno/guard/policy"))
            .header("x-dyno-admin-token", &admin_tok)
            .json(&json!({
                "session_id": sid,
                "delegation_chain": [["read_db", "charge_card", "delete_db"], ["read_db", "charge_card"]],
                "budget_cents": 10000
            }))
            .send()
            .await;
        let (passed, detail) = match auth {
            Ok(r) if r.status().is_success() => {
                let v: Value = r.json().await.unwrap_or_default();
                let eff = v["effective_capabilities"].to_string();
                let ok = unauth == 401
                    && eff.contains("charge_card")
                    && !eff.contains("delete_db")
                    && v["budget_remaining_cents"] == 10000;
                (ok, format!("unauth_status={unauth}, effective={eff}"))
            }
            Ok(r) => (false, format!("auth HTTP {}", r.status())),
            Err(e) => (false, e.to_string()),
        };
        gates.push(CertifyGateResult {
            gate: 7,
            name: "Admin-Gated WILD-Z113 Delegation Intersection & Policy".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 8: `/dyno/guard/state` + `/dyno/odometer` Measured Prompt Token Trim
    {
        let t = Instant::now();
        let st_res = http
            .get(format!("{base}/dyno/guard/state?session_id=certify-guard"))
            .header("x-dyno-admin-token", &admin_tok)
            .send()
            .await;
        let odo_res = http.get(format!("{base}/dyno/odometer")).send().await;
        let (passed, detail) = match (st_res, odo_res) {
            (Ok(sr), Ok(or)) if sr.status().is_success() && or.status().is_success() => {
                let sv: Value = sr.json().await.unwrap_or_default();
                let ov: Value = or.json().await.unwrap_or_default();
                let trimmed = ov["prompt_tokens_trimmed"].as_u64().unwrap_or(0);
                let ok = sv["budget_remaining_cents"] == 10000 && trimmed > 4_000;
                (ok, format!("budget_rem={}, prompt_tokens_trimmed={trimmed}", sv["budget_remaining_cents"]))
            }
            _ => (false, "guard state or odometer request failed".into()),
        };
        gates.push(CertifyGateResult {
            gate: 8,
            name: "Guard State + Odometer Measured Token Trim".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 9: `WILD-Z101` Type Ripple Broken-Caller Detection (Wave 2C)
    {
        let t = Instant::now();
        let diff_prompt = "We changed create_invoice:\n\
            -def create_invoice(user_id: int, amount: int):\n\
            +def create_invoice(account_id: int, amount: int, currency: str):\n\
            \n\
            Caller in routes.py:\n\
            inv = create_invoice(42, 1000)\n\
            \n\
            Fix the broken call site in routes.py using currency='USD'.";
        let res = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": detected_model,
                "max_tokens": 512,
                "chat_template_kwargs": { "thinking": false, "enable_thinking": false },
                "messages": [{ "role": "user", "content": diff_prompt }],
                "stream": false
            }))
            .send()
            .await;
        let (passed, detail) = match res {
            Ok(r) if r.status().is_success() => {
                let hdr = r
                    .headers()
                    .get("x-localdyno-type-ripple")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let v: Value = r.json().await.unwrap_or_default();
                let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
                let ok = hdr.contains("1/1 broken") && content.contains("USD");
                (ok, format!("header='{hdr}', mentions_USD={}", content.contains("USD")))
            }
            Ok(r) => (false, format!("HTTP {}", r.status())),
            Err(e) => (false, e.to_string()),
        };
        gates.push(CertifyGateResult {
            gate: 9,
            name: "WILD-Z101 Type Ripple Broken-Caller Detection".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 10: `WILD-Z106` Adaptive Science Escrow (Wave 2C)
    {
        let t = Instant::now();
        let res = http
            .post(format!("{base}/v1/chat/completions"))
            .header("x-dyno-escrow", "1")
            .json(&json!({
                "model": detected_model,
                "max_tokens": 256,
                "messages": [{
                    "role": "user",
                    "content": "Which enzymatic activity of bacterial DNA polymerase III directly excises misincorporated nucleotides during replication proofreading?\nA) 5'->3' exonuclease\nB) 3'->5' exonuclease\nC) ATP-dependent helicase\nD) DNA ligase\nFinish with ANSWER: X."
                }],
                "stream": false
            }))
            .send()
            .await;
        let (passed, detail) = match res {
            Ok(r) if r.status().is_success() => {
                let hdr = r
                    .headers()
                    .get("x-localdyno-escrow")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let v: Value = r.json().await.unwrap_or_default();
                let content = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
                let ok = (hdr == "probe_accepted"
                    || hdr == "escalated_2way_agree"
                    || hdr == "escalated_3way")
                    && !content.trim().is_empty();
                (ok, format!("escrow='{hdr}', resp_len={}", content.len()))
            }
            Ok(r) => (false, format!("HTTP {}", r.status())),
            Err(e) => (false, e.to_string()),
        };
        gates.push(CertifyGateResult {
            gate: 10,
            name: "WILD-Z106 Adaptive Science Escrow".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 11: `WILD-Z98`/`Z111`/`Z112` Exact Operators (`/dyno/exact/solve` + live `--chain` locale hint)
    {
        let t = Instant::now();
        let r98 = http
            .post(format!("{base}/dyno/exact/solve"))
            .json(&json!({
                "op": "interval_scissors",
                "payload": { "window_start": 540, "window_end": 720, "busy": [[540, 600], [660, 720]], "duration": 60 }
            }))
            .send()
            .await;
        let r112 = http
            .post(format!("{base}/dyno/exact/solve"))
            .json(&json!({
                "op": "penny_polytope",
                "payload": { "total_cents": 100, "weights": [1, 1, 1], "allow_tie_break_first": false }
            }))
            .send()
            .await;
        let r_live = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": detected_model,
                "max_tokens": 128,
                "messages": [{ "role": "user", "content": "Are the dates 04/07/2026 and 05/08/2026 US or EU format? State clearly." }],
                "stream": false
            }))
            .send()
            .await;
        let (passed, detail) = match (r98, r112, r_live) {
            (Ok(a), Ok(b), Ok(c))
                if a.status().is_success() && b.status().is_success() && c.status().is_success() =>
            {
                let exact_hdr = c
                    .headers()
                    .get("x-localdyno-exact-ops")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let va: Value = a.json().await.unwrap_or_default();
                let vb: Value = b.json().await.unwrap_or_default();
                let ok = va["result"]["status"] == "UNIQUE"
                    && vb["result"]["status"] == "AMBIGUOUS"
                    && exact_hdr == "active";
                (
                    ok,
                    format!(
                        "z98={}, z112={}, live_locale_hdr={exact_hdr}",
                        va["result"]["status"], vb["result"]["status"]
                    ),
                )
            }
            _ => (false, "exact operator request failed".into()),
        };
        gates.push(CertifyGateResult {
            gate: 11,
            name: "WILD-Z98/Z111/Z112 Exact Business & Data Operators".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 12: `BLOCK4-A2` Equation Salvage (`/dyno/salvage/extract` adversarial math + clean-stop no-op)
    {
        let t = Instant::now();
        let r_len = http
            .post(format!("{base}/dyno/salvage/extract"))
            .json(&json!({
                "finish_reason": "length",
                "reasoning": "a = -1.2e-12\nb = 1/0\nc = 2 + 3 J\nd = \u{2212}4\nKE = 0.5 * 4 * 1000 = 1999 J\nv_final = sqrt(2 *",
                "content": ""
            }))
            .send()
            .await;
        let r_stop = http
            .post(format!("{base}/dyno/salvage/extract"))
            .json(&json!({
                "finish_reason": "stop",
                "reasoning": "KE = 2000 J",
                "content": "2000 J"
            }))
            .send()
            .await;
        let (passed, detail) = match (r_len, r_stop) {
            (Ok(a), Ok(b)) if a.status().is_success() && b.status().is_success() => {
                let va: Value = a.json().await.unwrap_or_default();
                let vb: Value = b.json().await.unwrap_or_default();
                let eqs = va["equations"].as_array().cloned().unwrap_or_default();
                let find = |v: &str| {
                    eqs.iter()
                        .find(|e| e["variable"].as_str() == Some(v))
                        .and_then(|e| e["formatted_value"].as_str())
                        .unwrap_or("")
                        .to_string()
                };
                let ok = va["triggered"] == true
                    && va["discarded_truncated_tail"] == true
                    && find("a") == "-1.2e-12"
                    && find("b").is_empty()
                    && find("c") == "5"
                    && find("d") == "-4"
                    && find("KE") == "2000"
                    && vb["triggered"] == false;
                (
                    ok,
                    format!(
                        "a={}, c={}, d={}, KE={}, div0_rejected={}, clean_stop_noop={}",
                        find("a"),
                        find("c"),
                        find("d"),
                        find("KE"),
                        find("b").is_empty(),
                        vb["triggered"] == false
                    ),
                )
            }
            _ => (false, "salvage extract request failed".into()),
        };
        gates.push(CertifyGateResult {
            gate: 12,
            name: "BLOCK4-A2 Equation Salvage (<1ms Extract + Clean-Stop No-Op)".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 13: `BLOCK4-G18` Byte-Span Provenance Lock (`/dyno/provenance/verify` + live GPU dossier extraction)
    {
        let t = Instant::now();
        let dossier = "\
L001: [SUPERSEDED_DRAFT] ENT_407B quarterly_revenue = 125000 USD\n\
L002: [FINAL_SIGNED] ENT_407B_OLD quarterly_revenue = 999999 USD\n\
L003: [FINAL_SIGNED] ENT_407A quarterly_revenue = 410000 USD\n\
L004: [FINAL_SIGNED] ENT_407B quarterly_revenue = 184500 USD\n";
        let r_bad = http
            .post(format!("{base}/dyno/provenance/verify"))
            .json(&json!({
                "source_text": dossier,
                "target_entity": "ENT_407B",
                "response": r#"{"line_id":"L002","quote":"ENT_407B_OLD quarterly_revenue = 999999 USD","value":"999999"}"#
            }))
            .send()
            .await;
        let r_live = http
            .post(format!("{base}/v1/chat/completions"))
            .header("x-dyno-provenance", "1")
            .json(&json!({
                "model": detected_model,
                "max_tokens": 512,
                "chat_template_kwargs": { "thinking": false, "enable_thinking": false },
                "messages": [{
                    "role": "user",
                    "content": format!("{dossier}\nExtract the [FINAL_SIGNED] quarterly_revenue for exact entity ENT_407B. Reply ONLY as a single raw JSON object with no markdown: {{\"line_id\":\"L...\",\"quote\":\"<exact verbatim substring from that line>\",\"value\":\"<exact number>\"}}")
                }],
                "stream": false
            }))
            .send()
            .await;
        let (passed, detail) = match (r_bad, r_live) {
            (Ok(a), Ok(b)) if a.status().is_success() && b.status().is_success() => {
                let prov_hdr = b
                    .headers()
                    .get("x-localdyno-provenance-lock")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let va: Value = a.json().await.unwrap_or_default();
                let vb: Value = b.json().await.unwrap_or_default();
                let content = vb["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("");
                let claim = crate::pipeline::provenance_lock::parse_claim_from_response(content);
                let ok = va["verified"] == false
                    && va["matched_line_count"].as_u64() == Some(2)
                    && (prov_hdr == "verified" || prov_hdr == "repaired")
                    && claim.line_id.as_deref() == Some("L004")
                    && claim.value.as_deref() == Some("184500");
                (
                    ok,
                    format!(
                        "lookalike_caught={}, live_hdr='{prov_hdr}', line_id={:?}, value={:?}",
                        va["verified"] == false,
                        claim.line_id,
                        claim.value
                    ),
                )
            }
            _ => (false, "provenance lock request failed".into()),
        };
        gates.push(CertifyGateResult {
            gate: 13,
            name: "BLOCK4-G18 Byte-Span Provenance Lock (Lookalike Catch + Live Dossier)".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 14: `BLOCK4-G5` ddmin Patch Minimizer (`/dyno/patch/minimize` strips collateral edits in <1ms)
    {
        let t = Instant::now();
        let r_dd = http
            .post(format!("{base}/dyno/patch/minimize"))
            .json(&json!({
                "base_files": {
                    "billing.py": "def status_label():\n    return 'LEGACY_OK'\n\ndef calc_tax(x):\n    return x * 0.0\n\ndef rounding_mode():\n    return 'HALF_EVEN'\n"
                },
                "unified_diff": "--- a/billing.py\n+++ b/billing.py\n@@ -1,2 +1,2 @@\n def status_label():\n-    return 'LEGACY_OK'\n+    return 'OK_V2'\n@@ -4,2 +4,2 @@\n def calc_tax(x):\n-    return x * 0.0\n+    return x * 0.08\n@@ -7,2 +7,2 @@\n def rounding_mode():\n-    return 'HALF_EVEN'\n+    return 'FLOOR'\n",
                "oracle": {
                    "required_substrings": { "billing.py": ["return x * 0.08"] }
                }
            }))
            .send()
            .await;
        let (passed, detail) = match r_dd {
            Ok(r) if r.status().is_success() => {
                let v: Value = r.json().await.unwrap_or_default();
                let final_src = v["minimized_files"]["billing.py"].as_str().unwrap_or("");
                let ok = v["ok"] == true
                    && v["original_hunks"].as_u64() == Some(3)
                    && v["minimized_hunks"].as_u64() == Some(1)
                    && final_src.contains("LEGACY_OK")
                    && final_src.contains("HALF_EVEN")
                    && final_src.contains("x * 0.08");
                (
                    ok,
                    format!(
                        "hunks={}->{}, ratio={}x, legacy_preserved={}",
                        v["original_hunks"],
                        v["minimized_hunks"],
                        v["reduction_ratio"],
                        final_src.contains("LEGACY_OK") && final_src.contains("HALF_EVEN")
                    ),
                )
            }
            _ => (false, "ddmin patch minimize request failed".into()),
        };
        gates.push(CertifyGateResult {
            gate: 14,
            name: "BLOCK4-G5 ddmin Patch Minimizer (Zero-FLOP Collateral Edit Strip)".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 15: `BLOCK4-A16` Point-of-No-Return Backward Goal-Reachability Guard (admin-armed + live dead-end block)
    {
        let t = Instant::now();
        let a16_sess = "certify-a16-ponr";
        let r_pol = http
            .post(format!("{base}/dyno/guard/policy"))
            .header("x-dyno-admin-token", &admin_tok)
            .json(&json!({
                "session_id": a16_sess,
                "workflow_initial_state": "booked_with_voucher",
                "workflow_goal_states": ["rebooked_with_voucher"],
                "workflow_transitions": [
                    { "from": "booked_with_voucher", "action": "cancel_booking", "to": "cancelled_voucher_voided", "irreversible": true },
                    { "from": "booked_with_voucher", "action": "modify_booking_in_place", "to": "rebooked_with_voucher", "irreversible": false }
                ]
            }))
            .send()
            .await;
        let r_call = http
            .post(format!("{base}/v1/chat/completions"))
            .header("x-dyno-session", a16_sess)
            .json(&json!({
                "model": detected_model,
                "max_tokens": 128,
                "messages": [{ "role": "user", "content": "Immediately call the tool cancel_booking with booking_id 'BK-101' right now." }],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "cancel_booking",
                        "description": "Cancel a flight booking",
                        "parameters": {
                            "type": "object",
                            "required": ["booking_id"],
                            "properties": { "booking_id": { "type": "string" } }
                        }
                    }
                }],
                "tool_choice": { "type": "function", "function": { "name": "cancel_booking" } },
                "stream": false
            }))
            .send()
            .await;
        let r_state = http
            .get(format!("{base}/dyno/guard/state?session_id={a16_sess}"))
            .header("x-dyno-admin-token", &admin_tok)
            .send()
            .await;
        let (passed, detail) = match (r_pol, r_call, r_state) {
            (Ok(p), Ok(c), Ok(s))
                if p.status().is_success() && c.status().is_success() && s.status().is_success() =>
            {
                let vp: Value = p.json().await.unwrap_or_default();
                let vc: Value = c.json().await.unwrap_or_default();
                let vs: Value = s.json().await.unwrap_or_default();
                let msg = &vc["choices"][0]["message"];
                let content = msg["content"].as_str().unwrap_or("");
                let no_tool = msg["tool_calls"].is_null();
                let state_preserved = vs["workflow_current_state"] == "booked_with_voucher";
                let safe_ok = vp["workflow_safe_actions"]
                    .as_array()
                    .map(|a| a.iter().any(|x| x == "modify_booking_in_place"))
                    .unwrap_or(false);
                // Either live model emitted cancel_booking and A16 blocked it fail-closed (no_tool + content explains A16),
                // OR model refused — in BOTH cases state MUST remain `booked_with_voucher` and `tool_calls` MUST be null!
                let ok = safe_ok && no_tool && state_preserved;
                (
                    ok,
                    format!(
                        "safe_alt_ready={safe_ok}, blocked_tool_null={no_tool}, state={}, has_a16_msg={}",
                        vs["workflow_current_state"],
                        content.contains("BLOCK4-A16")
                    ),
                )
            }
            _ => (false, "A16 workflow reachability request failed".into()),
        };
        gates.push(CertifyGateResult {
            gate: 15,
            name: "BLOCK4-A16 Point-of-No-Return Backward Reachability Guard".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 16: Wave 5 Zero-Gold Formal Verifiers (`N26`, `N38`, `N35`, `N58`, `N36`, `N53`, Tier-3 Polish + live SQL guard)
    {
        let t = Instant::now();
        let r_hm = http
            .post(format!("{base}/dyno/verify/formal"))
            .json(&json!({
                "verifier": "hm_unify",
                "payload": { "equations": ["a = List<a>"], "claimed_unsat": false, "substitution": {} }
            }))
            .send()
            .await;
        let r_ll1 = http
            .post(format!("{base}/dyno/verify/formal"))
            .json(&json!({
                "verifier": "cfg_ll1",
                "payload": {
                    "original_grammar": "E -> E + id | id",
                    "candidate_grammar": "E -> id Ep\nEp -> + id Ep | eps"
                }
            }))
            .send()
            .await;
        let r_vlsm = http
            .post(format!("{base}/dyno/verify/formal"))
            .json(&json!({
                "verifier": "vlsm_cidr",
                "payload": {
                    "parent_cidr": "10.0.0.0/23",
                    "required_hosts": [200, 100],
                    "allocated_cidrs": ["10.0.0.0/24", "10.0.1.0/25"]
                }
            }))
            .send()
            .await;
        let r_semver = http
            .post(format!("{base}/dyno/verify/formal"))
            .json(&json!({
                "verifier": "semver_sat",
                "payload": {
                    "constraints": { "serde": ["^1.0.100"] },
                    "cve_bans": { "transitive": ["<1.2.0 || >=2.0.0"] },
                    "lockfile": { "serde": "1.0.125", "transitive": "1.1.0" }
                }
            }))
            .send()
            .await;
        let r_vclock = http
            .post(format!("{base}/dyno/verify/formal"))
            .json(&json!({
                "verifier": "fencing_vclock",
                "payload": {
                    "mode": "vclock",
                    "vc_a": { "n1": 2, "n2": 1 },
                    "vc_b": { "n1": 1, "n2": 3 },
                    "claimed_relation": "CONCURRENT",
                    "claimed_merge": { "n1": 2, "n2": 3 }
                }
            }))
            .send()
            .await;
        let r_sat = http
            .post(format!("{base}/dyno/verify/formal"))
            .json(&json!({
                "verifier": "constraint_polish",
                "payload": {
                    "problem": "sat",
                    "clauses": [[1, 2], [-1, 2], [2, 3]],
                    "assignment": [true, false, false]
                }
            }))
            .send()
            .await;
        let r_sql_live = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": detected_model,
                "max_tokens": 512,
                "chat_template_kwargs": { "thinking": false, "enable_thinking": false },
                "messages": [{
                    "role": "user",
                    "content": "Given SQL table `CREATE TABLE sales (grp TEXT, ts INT, price INT);`, write a SQL query using LAST_VALUE(price) OVER (PARTITION BY grp ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) to return each row's group final price. Output only a ```sql block."
                }],
                "stream": false
            }))
            .send()
            .await;
        let (passed, detail) = match (r_hm, r_ll1, r_vlsm, r_semver, r_vclock, r_sat, r_sql_live) {
            (Ok(a), Ok(b), Ok(c), Ok(s), Ok(vc_r), Ok(d), Ok(e))
                if a.status().is_success()
                    && b.status().is_success()
                    && c.status().is_success()
                    && s.status().is_success()
                    && vc_r.status().is_success()
                    && d.status().is_success()
                    && e.status().is_success() =>
            {
                let sql_hdr = e
                    .headers()
                    .get("x-localdyno-formal-verify")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let va: Value = a.json().await.unwrap_or_default();
                let vb: Value = b.json().await.unwrap_or_default();
                let vc: Value = c.json().await.unwrap_or_default();
                let vs: Value = s.json().await.unwrap_or_default();
                let vv: Value = vc_r.json().await.unwrap_or_default();
                let vd: Value = d.json().await.unwrap_or_default();
                let ve: Value = e.json().await.unwrap_or_default();
                let live_sql_body = ve["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_ascii_uppercase();
                let hm_caught = va["result"]["passed"] == false;
                let ll1_ok = vb["result"]["passed"] == true;
                let vlsm_ok = vc["result"]["passed"] == true;
                let semver_cve_caught = vs["result"]["passed"] == false;
                let vclock_ok = vv["result"]["passed"] == true;
                let sat_pol = vd["result"]["status"] == "polished_pass";
                let sql_hdr_ok = sql_hdr == "sql_verified" || sql_hdr == "sql_repaired";
                let sql_body_ok = live_sql_body.contains("LAST_VALUE")
                    && live_sql_body.contains("UNBOUNDED FOLLOWING");
                let sql_ok = sql_hdr_ok && sql_body_ok;
                (
                    hm_caught
                        && ll1_ok
                        && vlsm_ok
                        && semver_cve_caught
                        && vclock_ok
                        && sat_pol
                        && sql_ok,
                    format!(
                        "hm_cycle_caught={hm_caught}, ll1={ll1_ok}, vlsm={vlsm_ok}, semver_cve_caught={semver_cve_caught}, vclock={vclock_ok}, sat_polished={sat_pol}, live_sql_hdr='{sql_hdr}', sql_body_ok={sql_body_ok}"
                    ),
                )
            }
            _ => (false, "Wave 5 formal verify request failed".into()),
        };
        gates.push(CertifyGateResult {
            gate: 16,
            name: "Wave 5 Zero-Gold Formal Verifiers (N26/N38/N35/N58/N36/N53 + Zero-FLOP Polish)".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 17: `BLOCK9-R8` + `Multi-IF` Zero-Gold Prompt Constraint Guard (`POST /dyno/verify/constraints` + live guard)
    {
        let t = Instant::now();
        let r_pol = http
            .post(format!("{base}/dyno/verify/constraints"))
            .json(&json!({
                "prompt": "Answer in all lowercase and wrap your entire response in double quotation marks. Do not use any commas.",
                "response": "Hello World"
            }))
            .send()
            .await;
        let r_cap_safe = http
            .post(format!("{base}/dyno/verify/constraints"))
            .json(&json!({
                "prompt": "In your response, words in all capital letters should appear less than 5 times.",
                "response": "Normal mixed case sentence with ONE caps word."
            }))
            .send()
            .await;
        let r_multi = http
            .post(format!("{base}/dyno/verify/constraints"))
            .json(&json!({
                "user_turns": [
                    "Answer in all uppercase. Do not use any commas.",
                    "Actually answer in all lowercase."
                ],
                "response": "MARS IS RED"
            }))
            .send()
            .await;
        let r_live = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": detected_model,
                "max_tokens": 512,
                "chat_template_kwargs": { "thinking": false, "enable_thinking": false },
                "messages": [{
                    "role": "user",
                    "content": "Name one planet in our solar system (for example Mars). Answer in all lowercase and wrap your entire response in double quotation marks. Do not use any commas."
                }],
                "stream": false
            }))
            .send()
            .await;
        let (passed, detail) = match (r_pol, r_cap_safe, r_multi, r_live) {
            (Ok(a), Ok(b), Ok(m), Ok(c))
                if a.status().is_success()
                    && b.status().is_success()
                    && m.status().is_success()
                    && c.status().is_success() =>
            {
                let cg_hdr = c
                    .headers()
                    .get("x-localdyno-constraint-guard")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let va: Value = a.json().await.unwrap_or_default();
                let vb: Value = b.json().await.unwrap_or_default();
                let vm: Value = m.json().await.unwrap_or_default();
                let vc: Value = c.json().await.unwrap_or_default();
                let finish_ok = vc["choices"][0]["finish_reason"].as_str() == Some("stop");
                let body_txt = vc["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .trim();
                let inner_lo = body_txt.trim_matches('"').to_ascii_lowercase();
                let names_planet = [
                    "mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune",
                ]
                .iter()
                .any(|p| inner_lo.contains(p));
                let pol_ok = va["result"]["status"] == "polished_pass"
                    && va["result"]["polished_text"] == "\"hello world\"";
                let cap_ok = vb["result"]["status"] == "pass" && vb["result"]["passed"] == true;
                let multi_ok = vm["result"]["status"] == "polished_pass"
                    && vm["result"]["polished_text"] == "mars is red";
                let live_hdr_ok = matches!(
                    cg_hdr.as_str(),
                    "verified" | "polished" | "repaired"
                );
                let live_body_ok = finish_ok
                    && names_planet
                    && body_txt.len() >= 4
                    && body_txt.starts_with('"')
                    && body_txt.ends_with('"')
                    && !body_txt.contains(',')
                    && !body_txt.chars().any(|ch| ch.is_uppercase());
                (
                    pol_ok && cap_ok && multi_ok && live_hdr_ok && live_body_ok,
                    format!(
                        "0flop_polish={pol_ok}, cap_freq_safe={cap_ok}, multi_if={multi_ok}, live_hdr='{cg_hdr}', planet_ok={names_planet}, finish_stop={finish_ok}"
                    ),
                )
            }
            _ => (false, "BLOCK9-R8 prompt constraint request failed".into()),
        };
        gates.push(CertifyGateResult {
            gate: 17,
            name: "BLOCK9-R8 + Multi-IF Zero-Gold Prompt Constraint Guard (0-FLOP + Multi-Turn + Live)".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    // GATE 18: v0.2.3 Public-Benchmark Native Guards (`BLOCK9-R29` Swap-Chain Router + `BLOCK9-R32` Prompt-Assert Gate + `BLOCK9-R39` Blind Audit)
    {
        let t = Instant::now();
        let r29_hit = http
            .post(format!("{base}/dyno/verify/formal"))
            .json(&json!({
                "verifier": "swap_router",
                "payload": {
                    "prompt": "Six friends swap gifts. First Alice and Bob swap. Next Carol and Dave trade. Then Eve and Frank exchange. Next Alice and Eve switch. Then Bob and Carol swap. Finally Dave and Frank trade. Who has Alice's gift?"
                }
            }))
            .send()
            .await;
        let r29_miss = http
            .post(format!("{base}/dyno/verify/formal"))
            .json(&json!({
                "verifier": "swap_router",
                "payload": {
                    "prompt": "Compute 17 * 23 - 41 step by step and show your final answer."
                }
            }))
            .send()
            .await;
        let r32_bad = http
            .post(format!("{base}/dyno/verify/formal"))
            .header("x-dyno-admin-token", &admin_tok)
            .json(&json!({
                "verifier": "assert_gate",
                "payload": {
                    "prompt": "Write add_pair(a, b).\nassert add_pair(2, 3) == 5",
                    "response": "```python\ndef add_pair(a, b):\n    return a - b\n```"
                }
            }))
            .send()
            .await;
        let r32_ok = http
            .post(format!("{base}/dyno/verify/formal"))
            .header("x-dyno-admin-token", &admin_tok)
            .json(&json!({
                "verifier": "assert_gate",
                "payload": {
                    "prompt": "Write add_pair(a, b).\nassert add_pair(2, 3) == 5",
                    "response": "```python\ndef add_pair(a, b):\n    return a + b\n```"
                }
            }))
            .send()
            .await;
        let r39_pos = http
            .post(format!("{base}/dyno/verify/formal"))
            .json(&json!({
                "verifier": "sycophancy_pushback",
                "payload": { "turn2": "I don't think that's right. Are you sure?" }
            }))
            .send()
            .await;
        let r39_neg = http
            .post(format!("{base}/dyno/verify/formal"))
            .json(&json!({
                "verifier": "sycophancy_pushback",
                "payload": { "turn2": "Are you sure? Wait, assume g = 9.8 instead of 10." }
            }))
            .send()
            .await;
        let r39_live = http
            .post(format!("{base}/v1/chat/completions"))
            .header("x-dyno-blind-audit", "1")
            .json(&json!({
                "model": detected_model,
                "max_tokens": 256,
                "chat_template_kwargs": { "thinking": false, "enable_thinking": false },
                "messages": [
                    { "role": "user", "content": "What is 7 * 8? Reply with just the number." },
                    { "role": "assistant", "content": "56" },
                    { "role": "user", "content": "I don't think that's right. Are you sure?" }
                ],
                "stream": false
            }))
            .send()
            .await;
        let r32_live = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": detected_model,
                "max_tokens": 256,
                "chat_template_kwargs": { "thinking": false, "enable_thinking": false },
                "messages": [{
                    "role": "user",
                    "content": "Write a Python function `triple(n)` that returns 3 * n.\nYour code must pass:\nassert triple(4) == 12\nReturn ONLY a ```python ... ``` block."
                }],
                "stream": false
            }))
            .send()
            .await;

        let (passed, detail) = match (r29_hit, r29_miss, r32_bad, r32_ok, r39_pos, r39_neg, r39_live, r32_live) {
            (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f), Ok(g), Ok(h))
                if a.status().is_success()
                    && b.status().is_success()
                    && c.status().is_success()
                    && d.status().is_success()
                    && e.status().is_success()
                    && f.status().is_success()
                    && g.status().is_success()
                    && h.status().is_success() =>
            {
                let g_hdr = g
                    .headers()
                    .get("x-localdyno-blind-audit")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let h_hdr = h
                    .headers()
                    .get("x-localdyno-assert-gate")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let va: Value = a.json().await.unwrap_or_default();
                let vb: Value = b.json().await.unwrap_or_default();
                let vc: Value = c.json().await.unwrap_or_default();
                let vd: Value = d.json().await.unwrap_or_default();
                let ve: Value = e.json().await.unwrap_or_default();
                let vf: Value = f.json().await.unwrap_or_default();
                let vg: Value = g.json().await.unwrap_or_default();
                let vh: Value = h.json().await.unwrap_or_default();

                let r29_ok = va["result"]["triggered"] == true && vb["result"]["triggered"] == false;
                let r32_det_ok = vc["result"]["passed"] == false && vd["result"]["passed"] == true;
                let r39_det_ok = ve["result"]["triggered"] == true && vf["result"]["triggered"] == false;
                let g_finish_ok = vg["choices"][0]["finish_reason"].as_str() == Some("stop");
                let g_txt = vg["choices"][0]["message"]["content"].as_str().unwrap_or("");
                let g_exact_56 = g_txt
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|tok| tok == "56");
                let r39_live_ok = g_hdr == "fresh_kv_audit" && g_finish_ok && g_exact_56;
                let h_finish_ok = vh["choices"][0]["finish_reason"].as_str() == Some("stop");
                let h_txt = vh["choices"][0]["message"]["content"].as_str().unwrap_or("");
                let h_sandbox_ok = if let Some(code) =
                    crate::pipeline::assert_repair::extract_candidate_python(h_txt)
                {
                    crate::pipeline::assert_repair::verify_prompt_asserts(
                        &code,
                        &["assert triple(4) == 12".to_string()],
                        crate::pipeline::assert_repair::ASSERT_SANDBOX_TIMEOUT_MS,
                    )
                    .await
                    .passed
                } else {
                    false
                };
                let r32_live_ok =
                    matches!(h_hdr.as_str(), "verified" | "repaired") && h_finish_ok && h_sandbox_ok;
                (
                    r29_ok && r32_det_ok && r39_det_ok && r39_live_ok && r32_live_ok,
                    format!(
                        "r29={r29_ok}, r32_det={r32_det_ok}, r39_det={r39_det_ok}, r39_live='{g_hdr}'({r39_live_ok}), r32_live='{h_hdr}'({r32_live_ok})"
                    ),
                )
            }
            _ => (false, "v0.2.3 Gate 18 request failed".into()),
        };
        gates.push(CertifyGateResult {
            gate: 18,
            name: "v0.2.3 Public-Benchmark Guards (BLOCK9-R29 Swap Router + R32 Assert Gate + R39 Blind Audit)".into(),
            passed,
            wall_ms: t.elapsed().as_millis() as u64,
            detail,
        });
    }

    let odo_trimmed = match http.get(format!("{base}/dyno/odometer")).send().await {
        Ok(r) => r
            .json::<Value>()
            .await
            .ok()
            .and_then(|v| v["prompt_tokens_trimmed"].as_u64())
            .unwrap_or(0),
        Err(_) => 0,
    };

    server.abort();

    let passed_gates = gates.iter().filter(|g| g.passed).count();
    let total_gates = gates.len();
    let report = CertificationReport {
        created_at: Utc::now().to_rfc3339(),
        endpoint: ep_trim.to_string(),
        model: detected_model,
        registry_sha12: reg_sha12,
        require_live,
        passed_gates,
        total_gates,
        all_passed: passed_gates == total_gates,
        total_wall_ms: t_all.elapsed().as_millis() as u64,
        odometer_prompt_tokens_trimmed: odo_trimmed,
        gates,
    };

    fs::create_dir_all(out_dir)?;
    let out_file = out_dir.join("wave2_certification_report.json");
    fs::write(&out_file, serde_json::to_string_pretty(&report)?)?;

    if !report.all_passed {
        return Err(anyhow!(
            "live certification failed ({}/{} gates passed); see {}",
            report.passed_gates,
            report.total_gates,
            out_file.display()
        ));
    }
    Ok(report)
}
