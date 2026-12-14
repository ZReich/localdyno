//! Wave 9 (`v0.4.2`) end-to-end integration tests:
//! 1. `BLOCK9-R60` Pure-Rust Production JSON-Schema Guard + Surgical 1-Shot Repair + `/dyno/verify/schema`
//! 2. `BLOCK9-R55/R69` Pure-Rust `SEARCH/REPLACE` Patch Integrity + Syntax + Advisory Undefined-Symbol Guard (`--no-python-sandbox` safe)
//! 3. `BLOCK9-R56b` Opt-In Multi-File AST + Whole-Repo Skeleton Slicer + `NEED_MORE_CONTEXT` Full Fallback
//! 4. `BLOCK9-R1` Sample-I/O + `BLOCK9-R47` Doctest Monotone Repair (Astra A4 strict-superset + `--no-python-sandbox` lock-out)
//! 5. `BLOCK9-R50` Opt-In Closed-Schema Neuro-Symbolic Router (`ObjectPlacements` + `TeamAllocation` + fallback)
//! 6. `BLOCK9-R6` Opt-In Stage-2 Full-Schema Selected-Tool Invocation MicroAudit (`KEEP` vs `ABSTAIN`).

use axum::extract::State;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use localdyno::openai::{UpstreamClient, UpstreamEndpoint};
use localdyno::proxy::{build_router, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::schema::ComputeTier;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

fn sse_reply(id: &str, content: &str, tool_calls: Option<Value>, finish_reason: &str) -> axum::response::Response {
    use axum::response::IntoResponse;
    let mut delta = json!({});
    if !content.is_empty() {
        delta["content"] = json!(content);
    }
    if let Some(tc) = tool_calls {
        delta["tool_calls"] = tc;
    }
    let events: Vec<Result<Event, Infallible>> = vec![
        Ok(Event::default().data(
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "v042-mock",
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": null
                }]
            })
            .to_string(),
        )),
        Ok(Event::default().data(
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "v042-mock",
                "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                "usage": { "prompt_tokens": 90, "completion_tokens": 24, "total_tokens": 114 }
            })
            .to_string(),
        )),
        Ok(Event::default().data("[DONE]")),
    ];
    Sse::new(stream::iter(events)).into_response()
}

async fn boot_proxy(upstream_url: String, disable_python_sandbox: bool) -> String {
    let (reg, report) = validate_and_load(Path::new(".")).expect("registry loads");
    assert!(report.is_ok());
    let client = Arc::new(
        UpstreamClient::new(
            UpstreamEndpoint {
                base_url: upstream_url,
                model: Some("v042-mock".into()),
                api_key: None,
                label: None,
            },
            None,
        )
        .unwrap(),
    );
    let mut state = ProxyState::new(Arc::new(reg), client, None, ComputeTier::SingleLow);
    state.chain_enabled = true;
    state.disable_python_sandbox = disable_python_sandbox;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, build_router(state)).await.unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn v042_schema_guard_and_patch_guard_work_pure_rust_under_no_python_sandbox() {
    #[derive(Default)]
    struct Mock {
        schema_calls: AtomicUsize,
        patch_calls: AtomicUsize,
        seen: Mutex<Vec<Value>>,
    }

    async fn chat(State(st): State<Arc<Mock>>, Json(body): Json<Value>) -> axum::response::Response {
        st.seen.lock().unwrap().push(body.clone());
        let joined: String = body["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| m["content"].as_str())
            .collect::<Vec<_>>()
            .join("\n");

        if body.get("response_format").is_some() {
            let n = st.schema_calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                return sse_reply("s0", r#"{"user":{"id":0,"role":"guest"},"items":[]}"#, None, "stop");
            }
            return sse_reply("s1", r#"{"user":{"id":7,"role":"admin"},"items":["ok"]}"#, None, "stop");
        }
        if joined.contains("case=advisory_undef") {
            return sse_reply(
                "p-adv",
                "<<<<<<< SEARCH\n    return items[key]\n=======\n    raise Http404(key)\n>>>>>>> REPLACE",
                None,
                "stop",
            );
        }
        let n = st.patch_calls.fetch_add(1, Ordering::SeqCst);
        if n == 0 {
            sse_reply(
                "p0",
                "<<<<<<< SEARCH\n    return items.get_missing(key)\n=======\n    return items.get(key, 0)\n>>>>>>> REPLACE",
                None,
                "stop",
            )
        } else {
            sse_reply(
                "p1",
                "<<<<<<< SEARCH\n    return items[key]\n=======\n    return items.get(key, 0)\n>>>>>>> REPLACE",
                None,
                "stop",
            )
        }
    }

    let st = Arc::new(Mock::default());
    let up = Router::new()
        .route("/v1/models", get(|| async { Json(json!({ "data": [{ "id": "v042-mock" }] })) }))
        .route("/v1/chat/completions", post(chat))
        .with_state(st.clone());
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(up_listener, up).await.unwrap() });

    let proxy_url = boot_proxy(format!("http://{up_addr}/v1"), true).await;
    let http = reqwest::Client::new();

    // 1a. Live BLOCK9-R60 JSON-Schema surgical repair
    let schema = json!({
        "type": "object",
        "required": ["user", "items"],
        "additionalProperties": false,
        "properties": {
            "user": {
                "type": "object",
                "required": ["id", "role"],
                "properties": {
                    "id": { "type": "integer", "minimum": 1 },
                    "role": { "type": "string", "enum": ["admin", "member"] }
                }
            },
            "items": {
                "type": "array",
                "minItems": 1,
                "items": { "type": "string" }
            }
        }
    });
    let r1 = http
        .post(format!("{proxy_url}/v1/chat/completions"))
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": "Return a valid user payload." }],
            "response_format": {
                "type": "json_schema",
                "json_schema": { "name": "user_payload", "schema": schema }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), 200);
    assert_eq!(
        r1.headers()
            .get("x-localdyno-schema-guard")
            .and_then(|v| v.to_str().ok()),
        Some("repaired")
    );
    let b1: Value = r1.json().await.unwrap();
    let content1 = b1["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(content1.contains(r#""role":"admin""#));

    // 1b. Deterministic /dyno/verify/schema rejects remote $ref, cyclic $ref, and nested-quantifier ReDoS cleanly
    let r_remote = http
        .post(format!("{proxy_url}/dyno/verify/schema"))
        .json(&json!({
            "schema": { "$ref": "https://example.com/evil.json" },
            "content": "{}"
        }))
        .send()
        .await
        .unwrap();
    let b_remote: Value = r_remote.json().await.unwrap();
    assert_eq!(b_remote["ok"], json!(false));
    assert_eq!(b_remote["report"]["outcome"], json!("unsupported_schema"));

    let r_cycle = http
        .post(format!("{proxy_url}/dyno/verify/schema"))
        .json(&json!({
            "schema": { "$defs": { "node": { "$ref": "#/$defs/node" } }, "$ref": "#/$defs/node" },
            "content": "{}"
        }))
        .send()
        .await
        .unwrap();
    let b_cycle: Value = r_cycle.json().await.unwrap();
    assert_eq!(b_cycle["report"]["outcome"], json!("unsupported_schema"));

    let r_redos = http
        .post(format!("{proxy_url}/dyno/verify/schema"))
        .json(&json!({
            "schema": { "type": "object", "properties": { "s": { "type": "string", "pattern": "^(a+)+$" } } },
            "content": "{\"s\":\"aaa\"}"
        }))
        .send()
        .await
        .unwrap();
    let b_redos: Value = r_redos.json().await.unwrap();
    assert_eq!(b_redos["report"]["outcome"], json!("unsupported_schema"));

    // 2a. Live BLOCK9-R55/R69 SEARCH/REPLACE nearest-verbatim repair under `--no-python-sandbox`!
    let src_prompt = "Fix `get_item` with a SEARCH/REPLACE block:\n```python\nimport os\n\ndef get_item(items, key):\n    if key not in items:\n        return None\n    return items[key]\n```\n";
    let r2 = http
        .post(format!("{proxy_url}/v1/chat/completions"))
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": src_prompt }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), 200);
    assert_eq!(
        r2.headers()
            .get("x-localdyno-patch-guard")
            .and_then(|v| v.to_str().ok()),
        Some("repaired")
    );
    let b2: Value = r2.json().await.unwrap();
    assert!(b2["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("return items.get(key, 0)"));

    // 2b. Live advisory undefined Python symbol (`Http404`) surfaces header without forcing rewrite
    let r3 = http
        .post(format!("{proxy_url}/v1/chat/completions"))
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": format!("case=advisory_undef\n{src_prompt}") }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), 200);
    assert_eq!(
        r3.headers()
            .get("x-localdyno-patch-guard")
            .and_then(|v| v.to_str().ok()),
        Some("advisory_undefined_symbol")
    );

    // 2c. Deterministic /dyno/verify/patch catches lazy placeholders
    let r_lazy = http
        .post(format!("{proxy_url}/dyno/verify/patch"))
        .json(&json!({
            "source": "def f(x):\n    return x + 1\n",
            "patch": "<<<<<<< SEARCH\n    return x + 1\n=======\n    # ... existing code ...\n    return x + 2\n>>>>>>> REPLACE"
        }))
        .send()
        .await
        .unwrap();
    let b_lazy: Value = r_lazy.json().await.unwrap();
    assert_eq!(b_lazy["ok"], json!(false));
    assert_eq!(b_lazy["report"]["status"], json!("invalid_patch"));
}

#[tokio::test]
async fn v042_repo_slicer_neuro_symbolic_and_tool_micro_audit_work_end_to_end() {
    #[derive(Default)]
    struct Mock {
        seen: Mutex<Vec<Value>>,
    }

    async fn chat(State(st): State<Arc<Mock>>, Json(body): Json<Value>) -> axum::response::Response {
        st.seen.lock().unwrap().push(body.clone());
        let sys = body["messages"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");
        let last_user = body["messages"]
            .as_array()
            .and_then(|a| a.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");

        // Tool MicroAudit judge call
        if sys.contains("strict tool-invocation auditor") {
            if last_user.contains("delete_prod_db") {
                return sse_reply("ma-abs", "ABSTAIN: user asked for read-only stats, not database deletion", None, "stop");
            }
            if last_user.contains("case=micro_inconc") {
                return sse_reply("ma-inc", "Hmm, maybe looks fine? Let me think.", None, "stop");
            }
            return sse_reply("ma-keep", "KEEP", None, "stop");
        }
        // Tool caller primary turn
        if body.get("tools").is_some() {
            if last_user.contains("read-only summary") {
                return sse_reply(
                    "tc-bad",
                    "",
                    Some(json!([{
                        "id": "call_1",
                        "type": "function",
                        "function": { "name": "delete_prod_db", "arguments": "{\"confirm\":true}" }
                    }])),
                    "tool_calls",
                );
            }
            return sse_reply(
                "tc-ok",
                "",
                Some(json!([{
                    "id": "call_2",
                    "type": "function",
                    "function": { "name": "get_stats", "arguments": "{\"table\":\"orders\"}" }
                }])),
                "tool_calls",
            );
        }
        // Neuro-Symbolic extraction call
        if sys.contains("Extract ONLY the explicit facts from the story as strict JSON") {
            if last_user.contains("case=ns_ambiguous") {
                return sse_reply("ns-bad", "not json at all", None, "stop");
            }
            return sse_reply(
                "ns-ok",
                r#"{"entities":["Alice","Bob"],"initial_locations":{"keys":"kitchen"},"events":[{"actor":"Alice","object":"keys","destination":"bedroom","observers":["Alice","Bob"]},{"actor":"Bob","object":"keys","destination":"garage","observers":["Bob"]}],"query_entity":"Alice","query_object":"keys","choices":{"A":"kitchen","B":"bedroom","C":"garage"}}"#,
                None,
                "stop",
            );
        }
        // RepoSlicer NEED_MORE_CONTEXT escape test
        if last_user.contains("[WHOLE-REPO SYMBOL SKELETON") {
            return sse_reply("rs-more", "NEED_MORE_CONTEXT", None, "stop");
        }
        if last_user.contains("=== FILE: billing/tax.py ===") {
            return sse_reply("rs-full", "Fixed using full untouched multi-file repository context.", None, "stop");
        }
        sse_reply("fallback", "Normal fallback answer.", None, "stop")
    }

    let st = Arc::new(Mock::default());
    let up = Router::new()
        .route("/v1/models", get(|| async { Json(json!({ "data": [{ "id": "v042-mock" }] })) }))
        .route("/v1/chat/completions", post(chat))
        .with_state(st.clone());
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(up_listener, up).await.unwrap() });

    let proxy_url = boot_proxy(format!("http://{up_addr}/v1"), true).await;
    let http = reqwest::Client::new();

    // 3. Opt-in BLOCK9-R56b Repo Slicer + NEED_MORE_CONTEXT full fallback (> 16 KB repo triggers slicing)
    let big_pad = "    x = 1\n".repeat(1_200);
    let mf_prompt = format!(
        "Fix compute_tax rounding in billing/tax.py\n\
         === FILE: billing/tax.py ===\ndef compute_tax(subtotal, rate):\n    return round(subtotal * rate, 2)\n\n\
         === FILE: auth/session.py ===\ndef verify_token(tok):\n{big_pad}    return bool(tok)\n\n\
         === FILE: ui/banner.py ===\ndef render_banner(name):\n{big_pad}    return name\n"
    );
    let r_slice = http
        .post(format!("{proxy_url}/v1/chat/completions"))
        .header("X-Dyno-Repo-Slice", "1")
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": mf_prompt }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_slice.status(), 200);
    assert_eq!(
        r_slice
            .headers()
            .get("x-localdyno-repo-slice")
            .and_then(|v| v.to_str().ok()),
        Some("sliced_fallback_full")
    );
    let b_slice: Value = r_slice.json().await.unwrap();
    assert!(b_slice["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("full untouched multi-file"));

    // 3b. Deterministic POST /dyno/slice/repo
    let r_slice_ep = http
        .post(format!("{proxy_url}/dyno/slice/repo"))
        .json(&json!({ "prompt": mf_prompt, "char_budget": 1500 }))
        .send()
        .await
        .unwrap();
    let b_slice_ep: Value = r_slice_ep.json().await.unwrap();
    assert_eq!(b_slice_ep["result"]["applied"], json!(true));
    assert_eq!(b_slice_ep["result"]["file_count"], json!(3));

    // 5a. Opt-in BLOCK9-R50 Neuro-Symbolic exact solve
    let story = "Alice and Bob were in the house. The keys started in the kitchen. Alice moved the keys to the bedroom while Bob saw her do it. Later, Alice left the room and Bob moved the keys to the garage; Alice did not see Bob move them. Where would Alice look for the keys? A) kitchen B) bedroom C) garage";
    let r_ns = http
        .post(format!("{proxy_url}/v1/chat/completions"))
        .header("X-Dyno-Neuro-Symbolic", "1")
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": story }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_ns.status(), 200);
    assert_eq!(
        r_ns.headers()
            .get("x-localdyno-neuro-symbolic")
            .and_then(|v| v.to_str().ok()),
        Some("solved_object_placements")
    );
    let b_ns: Value = r_ns.json().await.unwrap();
    let ns_txt = b_ns["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(ns_txt.contains("ANSWER: B") && ns_txt.contains("bedroom"));

    // 5b. Ambiguous / non-JSON extraction falls back cleanly to normal completion
    let r_ns_fb = http
        .post(format!("{proxy_url}/v1/chat/completions"))
        .header("X-Dyno-Neuro-Symbolic", "1")
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": format!("case=ns_ambiguous {story}") }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_ns_fb.status(), 200);
    assert_eq!(
        r_ns_fb
            .headers()
            .get("x-localdyno-neuro-symbolic")
            .and_then(|v| v.to_str().ok()),
        Some("fallback_passthrough")
    );

    // 6a. Opt-in BLOCK9-R6 Stage-2 Tool MicroAudit ABSTAIN clears bad invocation safely
    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "delete_prod_db",
                "description": "Permanently deletes production database. ONLY call on explicit destructive user request.",
                "parameters": {
                    "type": "object",
                    "properties": { "confirm": { "type": "boolean" } },
                    "required": ["confirm"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_stats",
                "description": "Reads summary stats for a table.",
                "parameters": {
                    "type": "object",
                    "properties": { "table": { "type": "string" } },
                    "required": ["table"]
                }
            }
        }
    ]);
    let r_abs = http
        .post(format!("{proxy_url}/v1/chat/completions"))
        .header("X-Dyno-Tool-Micro-Audit", "1")
        .json(&json!({
            "model": "v042-mock",
            "tools": tools,
            "messages": [{ "role": "user", "content": "Give me a read-only summary of orders." }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_abs.status(), 200);
    assert_eq!(
        r_abs
            .headers()
            .get("x-localdyno-tool-firewall")
            .and_then(|v| v.to_str().ok()),
        Some("micro_audit_abstained")
    );
    let b_abs: Value = r_abs.json().await.unwrap();
    assert!(b_abs["choices"][0]["message"]["tool_calls"].is_null());
    assert_eq!(b_abs["choices"][0]["finish_reason"], json!("stop"));

    // 6b. Valid invocation gets KEEP
    let r_keep = http
        .post(format!("{proxy_url}/v1/chat/completions"))
        .header("X-Dyno-Tool-Micro-Audit", "1")
        .json(&json!({
            "model": "v042-mock",
            "tools": tools,
            "messages": [{ "role": "user", "content": "Fetch table stats for orders." }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_keep.status(), 200);
    assert_eq!(
        r_keep
            .headers()
            .get("x-localdyno-tool-firewall")
            .and_then(|v| v.to_str().ok()),
        Some("micro_audit_keep")
    );
    let b_keep: Value = r_keep.json().await.unwrap();
    assert_eq!(
        b_keep["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        json!("get_stats")
    );

    // 6c. Astra P0-05: Inconclusive/ambiguous MicroAudit verdict MUST FAIL CLOSED!
    let r_inc = http
        .post(format!("{proxy_url}/v1/chat/completions"))
        .header("X-Dyno-Tool-Micro-Audit", "1")
        .json(&json!({
            "model": "v042-mock",
            "tools": tools,
            "messages": [{ "role": "user", "content": "case=micro_inconc Fetch table stats for orders." }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_inc.status(), 200);
    assert_eq!(
        r_inc
            .headers()
            .get("x-localdyno-tool-firewall")
            .and_then(|v| v.to_str().ok()),
        Some("micro_audit_inconclusive")
    );
    let b_inc: Value = r_inc.json().await.unwrap();
    assert!(b_inc["choices"][0]["message"]["tool_calls"].is_null());
    assert_eq!(b_inc["choices"][0]["finish_reason"], json!("stop"));
}

#[tokio::test]
async fn v042_sample_io_monotone_repair_and_no_python_sandbox_lockout() {
    #[derive(Default)]
    struct Mock {
        calls: AtomicUsize,
    }

    async fn chat(State(st): State<Arc<Mock>>, Json(body): Json<Value>) -> axum::response::Response {
        let joined: String = body["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| m["content"].as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let n = st.calls.fetch_add(1, Ordering::SeqCst);
        if joined.contains("case=regress") {
            if n == 0 {
                // Passes sample 1 (2+3=5), fails sample 2 (10+20=30)
                return sse_reply("reg0", "```python\na, b = map(int, input().split())\nprint(5)\n```", None, "stop");
            }
            // Flips: fails sample 1, passes sample 2 -> MUST be rejected by Astra A4 strict-superset!
            return sse_reply("reg1", "```python\na, b = map(int, input().split())\nprint(30)\n```", None, "stop");
        }
        if n == 0 {
            sse_reply("io0", "```python\na, b = map(int, input().split())\nprint(a - b)\n```", None, "stop")
        } else {
            sse_reply("io1", "```python\na, b = map(int, input().split())\nprint(a + b)\n```", None, "stop")
        }
    }

    let sample_prompt = "Read two integers and print their sum.\n\nSample Input 1:\n2 3\nSample Output 1:\n5\n\nSample Input 2:\n10 20\nSample Output 2:\n30\n";

    // Case 1: Sandbox enabled -> witness repair succeeds!
    let st1 = Arc::new(Mock::default());
    let up1 = Router::new()
        .route("/v1/models", get(|| async { Json(json!({ "data": [{ "id": "v042-mock" }] })) }))
        .route("/v1/chat/completions", post(chat))
        .with_state(st1);
    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a1 = l1.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l1, up1).await.unwrap() });
    let proxy1 = boot_proxy(format!("http://{a1}/v1"), false).await;

    let http = reqwest::Client::new();
    let r_ok = http
        .post(format!("{proxy1}/v1/chat/completions"))
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": sample_prompt }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_ok.status(), 200);
    assert_eq!(
        r_ok.headers()
            .get("x-localdyno-assert-gate")
            .and_then(|v| v.to_str().ok()),
        Some("sample_io_repaired")
    );
    assert_eq!(
        r_ok.headers()
            .get("x-localdyno-assert-repair")
            .and_then(|v| v.to_str().ok()),
        Some("sample_io_repaired")
    );
    let b_ok: Value = r_ok.json().await.unwrap();
    assert!(b_ok["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("print(a + b)"));

    // Case 2: Astra A4 strict-superset rollback (passes 1 -> passes 2 while breaking 1 -> REJECTED!)
    let st2 = Arc::new(Mock::default());
    let up2 = Router::new()
        .route("/v1/models", get(|| async { Json(json!({ "data": [{ "id": "v042-mock" }] })) }))
        .route("/v1/chat/completions", post(chat))
        .with_state(st2);
    let l2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a2 = l2.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l2, up2).await.unwrap() });
    let proxy2 = boot_proxy(format!("http://{a2}/v1"), false).await;

    let r_reg = http
        .post(format!("{proxy2}/v1/chat/completions"))
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": format!("case=regress\n{sample_prompt}") }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_reg.status(), 200);
    assert_eq!(
        r_reg
            .headers()
            .get("x-localdyno-assert-gate")
            .and_then(|v| v.to_str().ok()),
        Some("sample_io_flagged")
    );
    let b_reg: Value = r_reg.json().await.unwrap();
    assert!(b_reg["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("print(5)"));

    // Case 3: `--no-python-sandbox` locks out Sample-I/O completely (zero repair calls!)
    let st3 = Arc::new(Mock::default());
    let up3 = Router::new()
        .route("/v1/models", get(|| async { Json(json!({ "data": [{ "id": "v042-mock" }] })) }))
        .route("/v1/chat/completions", post(chat))
        .with_state(st3.clone());
    let l3 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a3 = l3.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l3, up3).await.unwrap() });
    let proxy3 = boot_proxy(format!("http://{a3}/v1"), true).await;

    let r_locked = http
        .post(format!("{proxy3}/v1/chat/completions"))
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": sample_prompt }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_locked.status(), 200);
    assert!(r_locked.headers().get("x-localdyno-assert-gate").is_none());
    assert_eq!(st3.calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn v043_live_wire_fixes_multifile_z19_guard_explicit_schema_and_undef_patch_repair() {
    #[derive(Default)]
    struct Mock {
        undef_calls: AtomicUsize,
        seen: Mutex<Vec<Value>>,
    }

    async fn chat(State(st): State<Arc<Mock>>, Json(body): Json<Value>) -> axum::response::Response {
        st.seen.lock().unwrap().push(body.clone());
        let joined: String = body["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| m["content"].as_str())
            .collect::<Vec<_>>()
            .join("\n");

        if body.get("response_format").is_some() {
            return sse_reply("flat-s", r#"{"status":"ok","count":3}"#, None, "stop");
        }
        if joined.contains("case=undef_explicit") {
            let n = st.undef_calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                return sse_reply(
                    "u0",
                    "<<<<<<< SEARCH\n    return items[key]\n=======\n    raise Http404(key)\n>>>>>>> REPLACE",
                    None,
                    "stop",
                );
            }
            return sse_reply(
                "u1",
                "<<<<<<< SEARCH\nimport os\n=======\nimport os\nfrom django.http import Http404\n>>>>>>> REPLACE\n\
                 <<<<<<< SEARCH\n    return items[key]\n=======\n    raise Http404(key)\n>>>>>>> REPLACE",
                None,
                "stop",
            );
        }
        // Echo whether Z19 prose-sliced our 8 KB multi-file repo!
        let last_u = body["messages"]
            .as_array()
            .and_then(|a| a.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");
        if last_u.contains("=== FILE: billing/tax.py ===") && !last_u.contains("EVIDENCE SLICE") {
            sse_reply("mf-clean", "INTACT_MULTIFILE_PROMPT", None, "stop")
        } else {
            sse_reply("mf-mangled", "MANGLED_BY_Z19", None, "stop")
        }
    }

    let st = Arc::new(Mock::default());
    let up = Router::new()
        .route("/v1/models", get(|| async { Json(json!({ "data": [{ "id": "v042-mock" }] })) }))
        .route("/v1/chat/completions", post(chat))
        .with_state(st);
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, up).await.unwrap() });
    let proxy = boot_proxy(format!("http://{a}/v1"), true).await;
    let http = reqwest::Client::new();

    // Fix #1: 8 KB 3-file repo (< 16 KB) with `X-Dyno-Repo-Slice: 1` MUST NOT get mangled by Z19!
    let pad_8kb = "    x = 1\n".repeat(420);
    let repo_8kb = format!(
        "Fix compute_tax rounding in billing/tax.py\n\
         === FILE: billing/tax.py ===\ndef compute_tax(subtotal, rate):\n    return round(subtotal * rate, 2)\n\n\
         === FILE: auth/session.py ===\ndef verify_token(tok):\n{pad_8kb}    return bool(tok)\n\n\
         === FILE: ui/banner.py ===\ndef render_banner(name):\n{pad_8kb}    return name\n"
    );
    let r_mf = http
        .post(format!("{proxy}/v1/chat/completions"))
        .header("X-Dyno-Repo-Slice", "1")
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": repo_8kb }]
        }))
        .send()
        .await
        .unwrap();
    let b_mf: Value = r_mf.json().await.unwrap();
    assert_eq!(
        b_mf["choices"][0]["message"]["content"].as_str(),
        Some("INTACT_MULTIFILE_PROMPT")
    );

    // Fix #2: Explicit `X-Dyno-Schema-Guard: 1` on a FLAT `json_schema` bypasses Z96 preemption!
    let flat_schema = json!({
        "type": "object",
        "required": ["status", "count"],
        "additionalProperties": false,
        "properties": {
            "status": { "type": "string", "enum": ["ok", "err"] },
            "count": { "type": "integer" }
        }
    });
    let r_flat = http
        .post(format!("{proxy}/v1/chat/completions"))
        .header("X-Dyno-Schema-Guard", "1")
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": "Return status and count." }],
            "response_format": {
                "type": "json_schema",
                "json_schema": { "name": "flat_status", "schema": flat_schema }
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_flat
            .headers()
            .get("x-localdyno-schema-guard")
            .and_then(|v| v.to_str().ok()),
        Some("verified")
    );
    assert!(r_flat.headers().get("x-localdyno-forced-slot").is_none());

    // Fix #3: Explicit `X-Dyno-Patch-Guard: 1` repairs missing `Http404` import cleanly!
    let src_prompt = "case=undef_explicit\nFix `get_item`:\n```python\nimport os\n\ndef get_item(items, key):\n    if key not in items:\n        return None\n    return items[key]\n```\n";
    let r_undef = http
        .post(format!("{proxy}/v1/chat/completions"))
        .header("X-Dyno-Patch-Guard", "1")
        .json(&json!({
            "model": "v042-mock",
            "messages": [{ "role": "user", "content": src_prompt }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_undef
            .headers()
            .get("x-localdyno-patch-guard")
            .and_then(|v| v.to_str().ok()),
        Some("repaired_undefined_symbol")
    );
    let b_undef: Value = r_undef.json().await.unwrap();
    assert!(b_undef["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("from django.http import Http404"));
}
