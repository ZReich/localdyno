//! Wave-6 Shim Integrity & Grounding Tests:
//! 1. Execution eligibility (`dag_is_faithfully_executable` / `manifest_is_faithfully_executable`):
//!    rejects `depends_on` placeholder DAGs and unreachable nodes while preserving real DAGs.
//! 2. Live streaming `X-Dyno-Bypass: 1` genuinely bypasses `LoopBreaker` / stream guards.
//! 3. Live streaming `LoopBreaker` recovers cleanly when tripped during `reasoning_content`
//!    (setting `reasoning_effort: "low"`, `chat_template_kwargs.thinking: false`, `presence_penalty`)
//!    and aborts cleanly without splicing duplicate text when tripped mid-`content`.
//! 4. Native `BLOCK9-R6`/`R14` `S1_Ground` inside `Z22b` catches ungrounded URLs/placeholders
//!    (allowing clean plain-text abstention on retry), adds 0 calls on grounded calls, and still
//!    stacks cleanly ahead of `AgentGuard`.

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use futures_util::stream;
use localdyno::openai::{UpstreamClient, UpstreamEndpoint};
use localdyno::proxy::{build_router, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::schema::{
    dag_is_faithfully_executable, ComputeTier, DagNode, DagOp, DagSpec, GoalProfile, TaskDomain,
};
use localdyno::sse::tool_calls_from_sse;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;

async fn spawn_wave6_proxy(app: Router) -> (std::net::SocketAddr, reqwest::Client) {
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, app).await;
    });

    let (loaded, report) = validate_and_load(Path::new(".")).unwrap();
    assert!(report.is_ok(), "registry validation errors: {:?}", report.errors);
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

#[test]
fn dag_eligibility_rejects_placeholder_depends_on_and_unreachable_nodes() {
    let placeholder_dag = DagSpec {
        output: "step2".into(),
        nodes: vec![
            DagNode {
                id: "step1".into(),
                depends_on: Vec::new(),
                op: DagOp::ChatCall {
                    upstream: Default::default(),
                    fresh_kv: true,
                    system_prompt_id: None,
                    system_prompt: Some("Draft".into()),
                    user_template: None,
                    params: Default::default(),
                    extract: None,
                },
            },
            DagNode {
                id: "step2".into(),
                depends_on: vec!["step1".into()],
                op: DagOp::ChatCall {
                    upstream: Default::default(),
                    fresh_kv: true,
                    system_prompt_id: None,
                    system_prompt: Some("Audit".into()),
                    user_template: None,
                    params: Default::default(),
                    extract: None,
                },
            },
        ],
    };
    assert!(!dag_is_faithfully_executable(&placeholder_dag));

    let unreachable_dag = DagSpec {
        output: "step2".into(),
        nodes: vec![
            DagNode {
                id: "orphan".into(),
                depends_on: Vec::new(),
                op: DagOp::ChatCall {
                    upstream: Default::default(),
                    fresh_kv: true,
                    system_prompt_id: None,
                    system_prompt: None,
                    user_template: None,
                    params: Default::default(),
                    extract: None,
                },
            },
            DagNode {
                id: "step2".into(),
                depends_on: Vec::new(),
                op: DagOp::ChatCall {
                    upstream: Default::default(),
                    fresh_kv: true,
                    system_prompt_id: None,
                    system_prompt: None,
                    user_template: None,
                    params: Default::default(),
                    extract: None,
                },
            },
        ],
    };
    assert!(!dag_is_faithfully_executable(&unreachable_dag));

    // Verify real registry manifests reflect faithful executability cleanly.
    let (loaded, report) = validate_and_load(Path::new(".")).unwrap();
    assert!(report.is_ok());

    let a6 = loaded
        .hub
        .strategies
        .iter()
        .find(|s| s.id == "wild-a6-ortho-triad")
        .expect("wild-a6-ortho-triad present");
    assert!(a6.executable_in_proxy);

    let omega = loaded
        .hub
        .strategies
        .iter()
        .find(|s| s.id == "wild-omega-en-ja-py")
        .expect("wild-omega-en-ja-py present");
    assert!(omega.executable_in_proxy);

    for placeholder_id in [
        "block9-r6-zerogold-bfcl-abstention-grounding-guard",
        "block9-r14-zerogold-s1-ground-v2-abstention-guard",
    ] {
        if let Some(s) = loaded.hub.strategies.iter().find(|s| s.id == placeholder_id) {
            assert!(
                !s.executable_in_proxy,
                "placeholder manifest '{placeholder_id}' must not be marked executable_in_proxy"
            );
        }
    }

    // Automatic profile resolution must never select a non-executable manifest.
    for prof in GoalProfile::all() {
        for dom in [
            TaskDomain::ScienceMcq,
            TaskDomain::OlympiadMath,
            TaskDomain::HardCoding,
            TaskDomain::ToolCalling,
            TaskDomain::AntiSycophancy,
            TaskDomain::PremiseSafety,
            TaskDomain::LongContext,
            TaskDomain::General,
        ] {
            if let Some(m) = loaded.resolve_strategy_for_profile(&prof, None, Some(&dom), None, None) {
                let sum = loaded
                    .hub
                    .strategies
                    .iter()
                    .find(|s| s.id == m.id)
                    .expect("resolved strategy exists in hub");
                assert!(
                    sum.executable_in_proxy,
                    "profile {} auto-selected non-executable strategy {}",
                    prof.slug(),
                    m.id
                );
            }
        }
    }
}

#[tokio::test]
async fn wave6_streaming_bypass_skips_loop_breaker_and_mid_content_aborts_without_splicing() {
    let calls = Arc::new(AtomicUsize::new(0));
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let c_clone = calls.clone();
    let b_clone = seen_bodies.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let calls = c_clone.clone();
            let seen = b_clone.clone();
            async move {
                let turn = calls.fetch_add(1, Ordering::SeqCst);
                seen.lock().unwrap().push(body.clone());
                let text = body.to_string();

                let loop_line = "Wait, let me double-check the exact arithmetic step again carefully.\n";

                if text.contains("BYPASS_LOOP_STREAM") {
                    let mut events = Vec::new();
                    for _ in 0..8 {
                        events.push(json!({
                            "id":"b1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash",
                            "choices":[{"index":0,"delta":{"content": loop_line},"finish_reason":null}]
                        }));
                    }
                    events.push(json!({
                        "id":"b1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash",
                        "choices":[{"index":0,"delta":{"content":"END_BYPASS"},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":10,"completion_tokens":40,"total_tokens":50}
                    }));
                    let s = stream::iter(events.into_iter().map(|v| {
                        Ok::<Event, Infallible>(Event::default().data(v.to_string()))
                    }));
                    return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                }

                if text.contains("REASONING_LOOP_RECOVER") {
                    if text.contains("LocalDyno Loop Recovery") {
                        let events = vec![
                            json!({"id":"r2","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{"content":"CLEAN_RECOVERED_ANSWER"},"finish_reason":null}]}),
                            json!({"id":"r2","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":15,"completion_tokens":5,"total_tokens":20}}),
                        ];
                        let s = stream::iter(events.into_iter().map(|v| {
                            Ok::<Event, Infallible>(Event::default().data(v.to_string()))
                        }));
                        return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                    }
                    let mut events = Vec::new();
                    for _ in 0..8 {
                        events.push(json!({
                            "id":"r1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash",
                            "choices":[{"index":0,"delta":{"reasoning_content": loop_line},"finish_reason":null}]
                        }));
                    }
                    events.push(json!({
                        "id":"r1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash",
                        "choices":[{"index":0,"delta":{},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":10,"completion_tokens":40,"total_tokens":50}
                    }));
                    let s = stream::iter(events.into_iter().map(|v| {
                        Ok::<Event, Infallible>(Event::default().data(v.to_string()))
                    }));
                    return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                }

                if text.contains("MID_CONTENT_LOOP_ABORT") {
                    let mut events = vec![json!({
                        "id":"m1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash",
                        "choices":[{"index":0,"delta":{"content":"def solve():\n    return 1\n"},"finish_reason":null}]
                    })];
                    for _ in 0..8 {
                        events.push(json!({
                            "id":"m1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash",
                            "choices":[{"index":0,"delta":{"content": loop_line},"finish_reason":null}]
                        }));
                    }
                    let _ = turn;
                    let s = stream::iter(events.into_iter().map(|v| {
                        Ok::<Event, Infallible>(Event::default().data(v.to_string()))
                    }));
                    return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                }

                Json(json!({
                    "id":"fallback","object":"chat.completion","created":1,"model":"GLM-5.3-Flash",
                    "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}
                }))
                .into_response()
            }
        }),
    );

    let (addr, client) = spawn_wave6_proxy(app).await;

    // 1. X-Dyno-Bypass: 1 streams repetitive text straight through untouched (no LoopBreaker abort/retry).
    calls.store(0, Ordering::SeqCst);
    let r_bypass = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-bypass", "1")
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "stream": true,
            "messages": [{"role": "user", "content": "BYPASS_LOOP_STREAM"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_bypass.status().is_success());
    let body_bypass = r_bypass.text().await.unwrap();
    assert!(body_bypass.contains("END_BYPASS"), "bypass stream was unexpectedly truncated: {body_bypass}");
    assert_eq!(calls.load(Ordering::SeqCst), 1, "bypass stream must never trigger recovery retries");

    // 2. Reasoning loop (before Content emitted) triggers 1 recovery retry with thinking/enable_thinking=false + presence_penalty > 0.
    calls.store(0, Ordering::SeqCst);
    seen_bodies.lock().unwrap().clear();
    let r_rec = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "stream": true,
            "presence_penalty": 0.0,
            "chat_template_kwargs": {"thinking": true, "enable_thinking": true},
            "messages": [{"role": "user", "content": "REASONING_LOOP_RECOVER"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_rec.status().is_success());
    let body_rec = r_rec.text().await.unwrap();
    assert!(body_rec.contains("CLEAN_RECOVERED_ANSWER"), "expected clean recovery answer: {body_rec}");
    assert!(
        !body_rec.contains("[LocalDyno Loop Recovery]"),
        "clean reasoning recovery should not inject noisy banner into answer: {body_rec}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let retry_req = seen_bodies.lock().unwrap()[1].clone();
    assert!(
        retry_req.get("reasoning_effort").is_none(),
        "must omit conflicting reasoning_effort when chat_template_kwargs disables thinking: {retry_req}"
    );
    assert_eq!(retry_req["chat_template_kwargs"]["thinking"], false);
    assert_eq!(retry_req["chat_template_kwargs"]["enable_thinking"], false);
    assert!(retry_req["presence_penalty"].as_f64().unwrap_or(0.0) > 0.0);

    // 3. Mid-content loop aborts cleanly without splicing a second recovery program.
    calls.store(0, Ordering::SeqCst);
    let r_mid = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "stream": true,
            "messages": [{"role": "user", "content": "MID_CONTENT_LOOP_ABORT"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_mid.status().is_success());
    let body_mid = r_mid.text().await.unwrap();
    assert!(body_mid.contains("def solve()"));
    assert!(!body_mid.contains("[LocalDyno Loop Recovery]"));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "mid-content loop abort must not splice a second recovery call"
    );
}

#[tokio::test]
async fn wave6_s1_ground_catches_invented_urls_preserves_abstention_and_stacks_with_agent_guard() {
    let calls = Arc::new(AtomicUsize::new(0));
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let c_clone = calls.clone();
    let b_clone = seen_bodies.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let calls = c_clone.clone();
            let seen = b_clone.clone();
            async move {
                let _ = calls.fetch_add(1, Ordering::SeqCst);
                seen.lock().unwrap().push(body.clone());
                let text = body.to_string();
                let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

                // Case A: Model fabricates URL on try 1, abstains cleanly in plain text on retry.
                if text.contains("INVENT_URL_AND_ABSTAIN") {
                    if text.contains("contract or grounding validation") {
                        if is_stream {
                            let events = vec![
                                json!({"id":"g2","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{"content":"No URL was provided, so I cannot fetch it."},"finish_reason":null}]}),
                                json!({"id":"g2","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":10,"total_tokens":30}}),
                            ];
                            let s = stream::iter(events.into_iter().map(|v| {
                                Ok::<Event, Infallible>(Event::default().data(v.to_string()))
                            }));
                            return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                        }
                        return Json(json!({
                            "id":"g2","object":"chat.completion","created":1,"model":"GLM-5.3-Flash",
                            "choices":[{"index":0,"message":{"role":"assistant","content":"No URL was provided, so I cannot fetch it."},"finish_reason":"stop"}],
                            "usage":{"prompt_tokens":20,"completion_tokens":10,"total_tokens":30}
                        }))
                        .into_response();
                    }
                    if is_stream {
                        let events = vec![
                            json!({"id":"g1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_fake","type":"function","function":{"name":"http_get","arguments":"{\"url\":\"https://fabricated-service.invalid/v1\"}"}}]},"finish_reason":null}]}),
                            json!({"id":"g1","object":"chat.completion.chunk","created":1,"model":"GLM-5.3-Flash","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":15,"completion_tokens":10,"total_tokens":25}}),
                        ];
                        let s = stream::iter(events.into_iter().map(|v| {
                            Ok::<Event, Infallible>(Event::default().data(v.to_string()))
                        }));
                        return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                    }
                    return Json(json!({
                        "id":"g1","object":"chat.completion","created":1,"model":"GLM-5.3-Flash",
                        "choices":[{"index":0,"message":{"role":"assistant","content":"","tool_calls":[{"id":"call_fake","type":"function","function":{"name":"http_get","arguments":"{\"url\":\"https://fabricated-service.invalid/v1\"}"}}]},"finish_reason":"tool_calls"}],
                        "usage":{"prompt_tokens":15,"completion_tokens":10,"total_tokens":25}
                    }))
                    .into_response();
                }

                // Case B: User provided the URL -> 0 extra retries.
                if text.contains("GROUNDED_URL_OK") {
                    return Json(json!({
                        "id":"ok1","object":"chat.completion","created":1,"model":"GLM-5.3-Flash",
                        "choices":[{"index":0,"message":{"role":"assistant","content":"","tool_calls":[{"id":"call_ok","type":"function","function":{"name":"http_get","arguments":"{\"url\":\"https://status.acme.io/api\"}"}}]},"finish_reason":"tool_calls"}],
                        "usage":{"prompt_tokens":15,"completion_tokens":10,"total_tokens":25}
                    }))
                    .into_response();
                }

                Json(json!({
                    "id":"fb","object":"chat.completion","created":1,"model":"GLM-5.3-Flash",
                    "choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}
                }))
                .into_response()
            }
        }),
    );

    let (addr, client) = spawn_wave6_proxy(app).await;
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "http_get",
            "parameters": {
                "type": "object",
                "required": ["url"],
                "properties": { "url": { "type": "string" } }
            }
        }
    }]);

    // 1. JSON path: invented URL -> retry -> clean plain-text abstention with finish_reason="stop".
    calls.store(0, Ordering::SeqCst);
    let r_json = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "stream": false,
            "tools": tools,
            "messages": [{"role": "user", "content": "INVENT_URL_AND_ABSTAIN Fetch the server status."}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_json.status().is_success());
    assert_eq!(
        r_json
            .headers()
            .get("x-localdyno-tool-firewall")
            .and_then(|v| v.to_str().ok()),
        Some("refusal_preserved")
    );
    let v: Value = r_json.json().await.unwrap();
    assert!(v["choices"][0]["message"]["tool_calls"].is_null());
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert!(v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .contains("No URL was provided"));
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // 2. Live SSE path: invented URL held -> retry -> clean plain-text abstention, zero leaked tool calls.
    calls.store(0, Ordering::SeqCst);
    let r_sse = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "stream": true,
            "tools": tools,
            "messages": [{"role": "user", "content": "INVENT_URL_AND_ABSTAIN Fetch the server status."}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_sse.status().is_success());
    let sse_body = r_sse.text().await.unwrap();
    assert!(tool_calls_from_sse(&sse_body).is_empty());
    assert!(sse_body.contains("No URL was provided"));
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // 3. Grounded URL -> passes Z22b + S1_Ground in 1 call (0 overhead retries).
    calls.store(0, Ordering::SeqCst);
    let r_ok = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "stream": false,
            "tools": tools,
            "messages": [{"role": "user", "content": "GROUNDED_URL_OK Fetch https://status.acme.io/api"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_ok.status().is_success());
    let v_ok: Value = r_ok.json().await.unwrap();
    assert_eq!(
        v_ok["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "http_get"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // 4. Orthogonal stacking with AgentGuard: grounded URL passes S1_Ground (1 call, 0 retries)
    //    and is then blocked by Z113 delegation policy (`read_doc` allowed, `http_get` denied).
    let sid = "wave6-guard-stack";
    let pol: Value = client
        .post(format!("http://{addr}/dyno/guard/policy"))
        .json(&json!({
            "session_id": sid,
            "delegation_chain": [["read_doc", "http_get"], ["read_doc"]]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(pol["ok"], true);

    calls.store(0, Ordering::SeqCst);
    let r_guard = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-session", sid)
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "stream": false,
            "tools": tools,
            "messages": [{"role": "user", "content": "GROUNDED_URL_OK Fetch https://status.acme.io/api"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_guard.status().is_success());
    assert_eq!(
        r_guard
            .headers()
            .get("x-localdyno-agent-guard")
            .and_then(|v| v.to_str().ok()),
        Some("blocked")
    );
    let v_guard: Value = r_guard.json().await.unwrap();
    assert!(v_guard["choices"][0]["message"]["tool_calls"].is_null());
    assert_eq!(v_guard["choices"][0]["finish_reason"], "stop");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // 5. A15 secret sealing happens strictly before S1_Ground retry so raw tool-output secrets never leak.
    calls.store(0, Ordering::SeqCst);
    seen_bodies.lock().unwrap().clear();
    let raw_secret = "sk-live-secret9876543210abcdef1234";
    let r_sec = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "GLM-5.3-Flash",
            "stream": false,
            "tools": tools,
            "messages": [
                {"role": "user", "content": "INVENT_URL_AND_ABSTAIN Fetch status using prior env."},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c_env", "type": "function", "function": {"name": "read_env", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c_env", "content": format!("API_KEY={raw_secret}")}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_sec.status().is_success());
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let bodies = seen_bodies.lock().unwrap();
    for b in bodies.iter() {
        let dumped = b.to_string();
        assert!(!dumped.contains(raw_secret), "raw secret leaked upstream: {dumped}");
        assert!(dumped.contains("$SEC_1"), "expected sealed $SEC_1 handle upstream: {dumped}");
    }
}

#[tokio::test]
async fn wave6_z106_tight_max_tokens_truncation_disables_thinking_on_escalation() {
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let b_clone = seen_bodies.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = b_clone.clone();
            async move {
                let idx = {
                    let mut g = seen.lock().unwrap();
                    g.push(body.clone());
                    g.len()
                };
                if idx == 1 {
                    return Json(json!({
                        "id":"p1","object":"chat.completion","created":1,"model":"Qwen4-35B",
                        "choices":[{"index":0,"message":{"role":"assistant","content":"Thinking..."},"finish_reason":"length"}],
                        "usage":{"prompt_tokens":40,"completion_tokens":512,"total_tokens":552}
                    }))
                    .into_response();
                }
                Json(json!({
                    "id":format!("v{idx}"),"object":"chat.completion","created":1,"model":"Qwen4-35B",
                    "choices":[{"index":0,"message":{"role":"assistant","content":"Concise derivation. ANSWER: C"},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":45,"completion_tokens":24,"total_tokens":69}
                }))
                .into_response()
            }
        }),
    );

    let (addr, client) = spawn_wave6_proxy(app).await;
    let resp = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-escrow", "1")
        .json(&json!({
            "model": "Qwen4-35B",
            "max_tokens": 512,
            "stream": false,
            "messages": [{"role": "user", "content": "Stark effect n=2 levels?\nA) 1\nB) 2\nC) 3\nD) 4\nFinish with ANSWER: X."}]
        }))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success());
    assert_eq!(
        resp.headers().get("x-localdyno-escrow").and_then(|v| v.to_str().ok()),
        Some("escalated_2way_agree")
    );
    let body: Value = resp.json().await.unwrap();
    assert!(body["choices"][0]["message"]["content"].as_str().unwrap().contains("ANSWER: C"));
    let bodies = seen_bodies.lock().unwrap();
    assert_eq!(bodies.len(), 3, "1 truncated probe + 2 agreeing concise votes");
    for vote_req in &bodies[1..] {
        assert_eq!(vote_req["max_tokens"], 512, "caller max_tokens cap must be preserved");
        assert!(vote_req.get("reasoning_effort").is_none(), "must not escalate reasoning_effort to medium under tight cap");
        assert_eq!(vote_req["chat_template_kwargs"]["thinking"], false);
        assert_eq!(vote_req["chat_template_kwargs"]["enable_thinking"], false);
    }
}

#[tokio::test]
async fn wave6_block9_r8_zero_flop_polish_monotone_repair_and_regression_guard() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = calls.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let c = c.clone();
            async move {
                let raw = body.to_string();
                let n = c.fetch_add(1, Ordering::SeqCst);
                if raw.contains("CASE_POLISH_ONLY") {
                    // Turn 1 misses lowercase & quotes, but no commas -> Stage-1 0-FLOP fixes in 0 extra calls!
                    return Json(json!({
                        "id": "r8-pol", "object": "chat.completion", "created": 1, "model": "Qwen4-35B",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Mars Is Red"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}
                    })).into_response();
                }
                if raw.contains("CASE_REPAIR_WIN") {
                    if n == 0 {
                        return Json(json!({
                            "id": "r8-rep1", "object": "chat.completion", "created": 1, "model": "Qwen4-35B",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello, world."}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 25, "completion_tokens": 6, "total_tokens": 31}
                        })).into_response();
                    }
                    assert!(raw.contains("NO_COMMA"), "expected NO_COMMA witness in repair call: {raw}");
                    return Json(json!({
                        "id": "r8-rep2", "object": "chat.completion", "created": 1, "model": "Qwen4-35B",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello world all done."}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 45, "completion_tokens": 8, "total_tokens": 53}
                    })).into_response();
                }
                // CASE_REGRESSION_REJECT: Turn 1 has 1 violation (comma); Turn 2 regresses to 2 violations (comma + missing end phrase)
                if n == 0 {
                    Json(json!({
                        "id": "r8-reg1", "object": "chat.completion", "created": 1, "model": "Qwen4-35B",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "GOOD, ALL DONE."}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 25, "completion_tokens": 6, "total_tokens": 31}
                    })).into_response()
                } else {
                    Json(json!({
                        "id": "r8-reg2", "object": "chat.completion", "created": 1, "model": "Qwen4-35B",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "still, broken without suffix"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 45, "completion_tokens": 8, "total_tokens": 53}
                    })).into_response()
                }
            }
        }),
    );

    let (addr, client) = spawn_wave6_proxy(app).await;

    // 1. Stage-1 Zero-FLOP surface polish (1 upstream call, 0 extra tokens!)
    calls.store(0, Ordering::SeqCst);
    let r1 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen4-35B",
            "stream": false,
            "messages": [{"role": "user", "content": "CASE_POLISH_ONLY Answer in all lowercase and wrap your entire response in double quotation marks. Do not use any commas."}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r1.headers().get("x-localdyno-constraint-guard").and_then(|v| v.to_str().ok()),
        Some("polished")
    );
    let b1: Value = r1.json().await.unwrap();
    assert_eq!(b1["choices"][0]["message"]["content"], "\"mars is red\"");
    assert_eq!(calls.load(Ordering::SeqCst), 1, "Stage-1 polish must spend 0 extra GPU calls");

    // 2. Stage-2 monotone selective repair across multi-turn constraints (2 calls -> repaired!)
    calls.store(0, Ordering::SeqCst);
    let r2 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen4-35B",
            "stream": false,
            "messages": [
                {"role": "user", "content": "CASE_REPAIR_WIN Do not use any commas."},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "Reply in all lowercase and end your response with this exact phrase: \"all done.\""}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r2.headers().get("x-localdyno-constraint-guard").and_then(|v| v.to_str().ok()),
        Some("repaired")
    );
    let b2: Value = r2.json().await.unwrap();
    assert_eq!(b2["choices"][0]["message"]["content"], "hello world all done.");
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // 3. Monotone regression rejection: keeps Stage-1 lowercased output instead of regressed rewrite!
    calls.store(0, Ordering::SeqCst);
    let r3 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen4-35B",
            "stream": false,
            "messages": [{"role": "user", "content": "CASE_REGRESSION_REJECT Answer in all lowercase. Do not use any commas. End your response with this exact phrase: \"all done.\""}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r3.headers().get("x-localdyno-constraint-guard").and_then(|v| v.to_str().ok()),
        Some("flagged")
    );
    let b3: Value = r3.json().await.unwrap();
    assert_eq!(
        b3["choices"][0]["message"]["content"],
        "good, all done.",
        "must preserve Stage-1 polished output rather than accepting a regressed rewrite"
    );

    // 4. Direct HTTP endpoint `/dyno/verify/constraints` + `X-Dyno-Constraints: 0` opt-out!
    let ep: Value = client
        .post(format!("http://{addr}/dyno/verify/constraints"))
        .json(&json!({
            "prompt": "In your response, words in all capital letters should appear less than 10 times.",
            "response": "Just ONE caps word here."
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ep["result"]["status"], "pass");
    assert_eq!(ep["result"]["passed"], true);

    calls.store(0, Ordering::SeqCst);
    let r_optout = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-constraints", "0")
        .json(&json!({
            "model": "Qwen4-35B",
            "stream": false,
            "messages": [{"role": "user", "content": "CASE_POLISH_ONLY Answer in all lowercase and wrap your entire response in double quotation marks."}]
        }))
        .send()
        .await
        .unwrap();
    assert!(
        r_optout.headers().get("x-localdyno-constraint-guard").is_none(),
        "x-dyno-constraints: 0 must skip guard completely"
    );
    let b_opt: Value = r_optout.json().await.unwrap();
    assert_eq!(b_opt["choices"][0]["message"]["content"], "Mars Is Red");

    // 5. Structured output (`response_format: json_object`) is NEVER mutated by R8!
    let r_json_rf = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen4-35B",
            "stream": false,
            "response_format": { "type": "json_object" },
            "messages": [{"role": "user", "content": "CASE_POLISH_ONLY Answer in all uppercase and wrap your entire response in double quotation marks."}]
        }))
        .send()
        .await
        .unwrap();
    assert!(
        r_json_rf.headers().get("x-localdyno-constraint-guard").is_none(),
        "response_format requests must bypass R8 surface mutation"
    );

    // 6. Streaming (`stream: true`) with explicit constraint buffers cleanly and emits polished SSE!
    let r_sse = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen4-35B",
            "stream": true,
            "messages": [{"role": "user", "content": "CASE_POLISH_ONLY Answer in all lowercase and wrap your entire response in double quotation marks."}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_sse.headers().get("x-localdyno-constraint-guard").and_then(|v| v.to_str().ok()),
        Some("polished")
    );
    let sse_text = r_sse.text().await.unwrap();
    assert!(sse_text.contains("\\\"mars is red\\\""), "expected polished SSE content: {sse_text}");
}

#[tokio::test]
async fn wave6_astra_p0_p1_sql_n35_preserved_and_z106_max_completion_tokens_and_escrow_r8() {
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let b_clone = seen_bodies.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = b_clone.clone();
            async move {
                let raw = body.to_string();
                let idx = {
                    let mut g = seen.lock().unwrap();
                    g.push(body.clone());
                    g.len()
                };
                if raw.contains("CREATE TABLE sales") {
                    return Json(json!({
                        "id": "sql-ok", "object": "chat.completion", "created": 1, "model": "Qwen4-35B",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "```sql\nSELECT id, LAST_VALUE(price) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) FROM sales;\n```"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 25, "total_tokens": 55}
                    })).into_response();
                }
                if raw.contains("ESCROW_LOWER") {
                    return Json(json!({
                        "id": "esc-lo", "object": "chat.completion", "created": 1, "model": "Qwen4-35B",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ANSWER: C"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 30, "completion_tokens": 8, "total_tokens": 38}
                    })).into_response();
                }
                if idx == 1 {
                    return Json(json!({
                        "id": "mct-1", "object": "chat.completion", "created": 1, "model": "Qwen4-35B",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Thinking..."}, "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 40, "completion_tokens": 512, "total_tokens": 552}
                    })).into_response();
                }
                Json(json!({
                    "id": format!("mct-{idx}"), "object": "chat.completion", "created": 1, "model": "Qwen4-35B",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Done. ANSWER: B"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 45, "completion_tokens": 12, "total_tokens": 57}
                })).into_response()
            }
        }),
    );

    let (addr, client) = spawn_wave6_proxy(app).await;

    // 1. P0-03: N35-verified SQL with "No commas." must NOT be rewritten by R8!
    let r_sql = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "Qwen4-35B",
            "stream": false,
            "messages": [{"role": "user", "content": "Write SQL for `CREATE TABLE sales (id INT, price INT);` to return final price. No commas."}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_sql.headers().get("x-localdyno-formal-verify").and_then(|v| v.to_str().ok()),
        Some("sql_verified")
    );
    assert!(
        r_sql.headers().get("x-localdyno-constraint-guard").is_none(),
        "R8 must NEVER run on SQL workloads or invalidate N35-verified SQL"
    );
    let b_sql: Value = r_sql.json().await.unwrap();
    assert!(b_sql["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("UNBOUNDED FOLLOWING"));

    // 2. P1-10: `max_completion_tokens: 512` triggers tight-cap thinking disablement on Z106 escalation!
    seen_bodies.lock().unwrap().clear();
    let r_mct = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-escrow", "1")
        .json(&json!({
            "model": "Qwen4-35B",
            "max_completion_tokens": 512,
            "stream": false,
            "messages": [{"role": "user", "content": "Quantum level?\nA) 1\nB) 2\nC) 3\nD) 4\nFinish with ANSWER: X."}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_mct.headers().get("x-localdyno-escrow").and_then(|v| v.to_str().ok()),
        Some("escalated_2way_agree")
    );
    let bodies = seen_bodies.lock().unwrap().clone();
    assert_eq!(bodies.len(), 3);
    for vote_req in &bodies[1..] {
        assert_eq!(vote_req["max_completion_tokens"], 512);
        assert!(vote_req.get("reasoning_effort").is_none());
        assert_eq!(vote_req["chat_template_kwargs"]["thinking"], false);
    }

    // 3. P1-11: Z106 escrow path also enforces BLOCK9-R8 while preserving extracted answer!
    let r_esc_r8 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-escrow", "1")
        .json(&json!({
            "model": "Qwen4-35B",
            "stream": false,
            "messages": [{"role": "user", "content": "ESCROW_LOWER A) 1 B) 2 C) 3 D) 4. Answer in all lowercase."}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_esc_r8.headers().get("x-localdyno-escrow").and_then(|v| v.to_str().ok()),
        Some("probe_accepted")
    );
    assert_eq!(
        r_esc_r8.headers().get("x-localdyno-constraint-guard").and_then(|v| v.to_str().ok()),
        Some("polished")
    );
    let b_esc: Value = r_esc_r8.json().await.unwrap();
    assert_eq!(b_esc["choices"][0]["message"]["content"], "answer: c");
}

#[tokio::test]
async fn wave6_block10_t16_force_effort_rewrites_omp_high_and_respects_guards() {
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let b_clone = seen_bodies.clone();
    let make_upstream = move || {
        let seen = b_clone.clone();
        Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let seen = seen.clone();
                async move {
                    seen.lock().unwrap().push(body);
                    Json(json!({
                        "id": "fe_1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "Inkling-2-Mini",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{
                                    "id": "call_1",
                                    "type": "function",
                                    "function": { "name": "read_file", "arguments": "{\"path\":\"app.py\"}" }
                                }]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": { "prompt_tokens": 30, "completion_tokens": 12, "total_tokens": 42 }
                    }))
                    .into_response()
                }
            }),
        )
    };

    let tools = json!([{
        "type": "function",
        "function": {
            "name": "read_file",
            "parameters": { "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] }
        }
    }]);

    // A. Default proxy (force_effort = None): stock omp `"high"` stays untouched; header `force-low` rewrites it!
    let (addr_default, client) = spawn_wave6_proxy(make_upstream()).await;
    let r_default = client
        .post(format!("http://{addr_default}/v1/chat/completions"))
        .json(&json!({
            "model": "Inkling-2-Mini",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [{"role": "user", "content": "Inspect app.py"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_default.status().is_success());
    assert!(r_default.headers().get("x-localdyno-effort-throttle").is_none());
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "high");

    let r_hdr_force = client
        .post(format!("http://{addr_default}/v1/chat/completions"))
        .header("x-dyno-effort-throttle", "force-low")
        .json(&json!({
            "model": "Inkling-2-Mini",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [{"role": "user", "content": "Inspect app.py"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_hdr_force.status().is_success());
    assert_eq!(
        r_hdr_force.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("forced=low;was=high")
    );
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "low");

    // B. Server configured with `--force-effort low`: rewrites stock omp `"high"` automatically,
    //    while still respecting `X-Dyno-Effort-Throttle: 0`, `X-Dyno-Bypass: 1`, `tool_choice: "none"`,
    //    and non-tool turns!
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, make_upstream()).await;
    });
    let (loaded, report) = validate_and_load(Path::new(".")).unwrap();
    assert!(report.is_ok());
    let upstream = UpstreamClient::new(
        UpstreamEndpoint {
            base_url: format!("http://{up_addr}/v1"),
            model: Some("Inkling-2-Mini".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let mut state = ProxyState::new(Arc::new(loaded), Arc::new(upstream), None, ComputeTier::SingleLow);
    state.chain_enabled = true;
    state.force_effort = Some("low".into());
    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_forced = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, build_router(state)).await;
    });

    // B1. Stock omp request (`reasoning_effort: "high"`, `tools[]` non-empty) -> rewritten to `"low"`!
    let r_cli = client
        .post(format!("http://{addr_forced}/v1/chat/completions"))
        .json(&json!({
            "model": "Inkling-2-Mini",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [{"role": "user", "content": "Inspect app.py"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_cli.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("forced=low;was=high")
    );
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "low");

    // B2. `X-Dyno-Effort-Throttle: 0` takes precedence over `--force-effort low`!
    let r_off = client
        .post(format!("http://{addr_forced}/v1/chat/completions"))
        .header("x-dyno-effort-throttle", "0")
        .json(&json!({
            "model": "Inkling-2-Mini",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [{"role": "user", "content": "Inspect app.py"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_off.headers().get("x-localdyno-effort-throttle").is_none());
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "high");

    // B3. `X-Dyno-Bypass: 1` skips force-effort cleanly!
    let r_byp = client
        .post(format!("http://{addr_forced}/v1/chat/completions"))
        .header("x-dyno-bypass", "1")
        .json(&json!({
            "model": "Inkling-2-Mini",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [{"role": "user", "content": "Inspect app.py"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_byp.headers().get("x-localdyno-effort-throttle").is_none());
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "high");

    // B4. `tool_choice: "none"` stays untouched!
    let r_none = client
        .post(format!("http://{addr_forced}/v1/chat/completions"))
        .json(&json!({
            "model": "Inkling-2-Mini",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "tool_choice": "none",
            "messages": [{"role": "user", "content": "Summarize without tools"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_none.headers().get("x-localdyno-effort-throttle").is_none());
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "high");

    // B5. Nested `reasoning: {"effort": "none"}` stays untouched under BOTH CLI `--force-effort`
    //     and header `X-Dyno-Effort-Throttle: force-low` (never re-enables disabled reasoning!).
    let r_nested_cli = client
        .post(format!("http://{addr_forced}/v1/chat/completions"))
        .json(&json!({
            "model": "Inkling-2-Mini",
            "stream": false,
            "reasoning": { "effort": "none" },
            "tools": tools,
            "messages": [{"role": "user", "content": "Inspect app.py"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_nested_cli.headers().get("x-localdyno-effort-throttle").is_none());
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning"]["effort"], "none");

    let r_nested_hdr = client
        .post(format!("http://{addr_default}/v1/chat/completions"))
        .header("x-dyno-effort-throttle", "force-low")
        .json(&json!({
            "model": "Inkling-2-Mini",
            "stream": false,
            "reasoning": { "effort": "none" },
            "tools": tools,
            "messages": [{"role": "user", "content": "Inspect app.py"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_nested_hdr.headers().get("x-localdyno-effort-throttle").is_none());
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning"]["effort"], "none");
}

#[tokio::test]
async fn wave6_block10_t16_escalates_to_high_only_on_post_edit_failed_test() {
    let seen_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let b_clone = seen_bodies.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen = b_clone.clone();
            async move {
                seen.lock().unwrap().push(body);
                Json(json!({
                    "id": "esc_1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "deepseek-flash",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "call_next",
                                "type": "function",
                                "function": { "name": "bash", "arguments": "{\"cmd\":\"pytest\"}" }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": { "prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52 }
                }))
                .into_response()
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
            model: Some("deepseek-flash".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let mut state = ProxyState::new(Arc::new(loaded), Arc::new(upstream), None, ComputeTier::SingleLow);
    state.chain_enabled = true;
    state.force_effort = Some("low".into());
    state.escalate_on_fail = true;
    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, build_router(state)).await;
    });
    let client = reqwest::Client::new();
    let tools = json!([
        { "type": "function", "function": { "name": "read_file", "parameters": { "type": "object", "properties": {} } } },
        { "type": "function", "function": { "name": "edit_file", "parameters": { "type": "object", "properties": {} } } },
        { "type": "function", "function": { "name": "bash", "parameters": { "type": "object", "properties": {} } } }
    ]);

    // (a) Read-only turn stays "low"
    let r_read = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "deepseek-flash",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Fix cfn-lint-4116"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "def check(): raise AssertionError('expected')"}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_read.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("forced=low;was=high")
    );
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "low");

    // (b) Failed test BEFORE any edit (reproduction step!) stays "low"
    let r_repro = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "deepseek-flash",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Fix cfn-lint-4116"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "FAILED tests/test_4116.py\nAssertionError\nExit code: 1"}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_repro.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("forced=low;was=high")
    );
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "low");

    // (c) Failed test AFTER an edit escalates to "high" with exact header!
    let post_edit_fail_msgs = json!([
        {"role": "user", "content": "Fix cfn-lint-4116"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "edited ok"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "FAILED tests/test_4116.py::test_ref\nAssertionError: bad ref\nExit code: 1"}
    ]);
    let r_esc = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "deepseek-flash",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": post_edit_fail_msgs
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_esc.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("escalated=high(reason=failed_test)")
    );
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "high");

    // (d) Passing test AFTER edit drops right back to "low"!
    let r_pass = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "deepseek-flash",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Fix cfn-lint-4116"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "edited ok"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c2", "content": "=== 12 passed, 0 failed in 0.4s ===\nExit code: 0"}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_pass.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("forced=low;was=high")
    );
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "low");

    // (e) `X-Dyno-Effort-Throttle: 0` disables completely, and `force-low-strict` suppresses escalation!
    let r_off = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-effort-throttle", "0")
        .json(&json!({
            "model": "deepseek-flash",
            "stream": false,
            "reasoning_effort": "low",
            "tools": tools,
            "messages": post_edit_fail_msgs
        }))
        .send()
        .await
        .unwrap();
    assert!(r_off.headers().get("x-localdyno-effort-throttle").is_none());
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "low");

    let r_strict = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-effort-throttle", "force-low-strict")
        .json(&json!({
            "model": "deepseek-flash",
            "stream": false,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": post_edit_fail_msgs
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_strict.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("forced=low;was=high")
    );
    assert_eq!(seen_bodies.lock().unwrap().last().unwrap()["reasoning_effort"], "low");

    // (f) v0.6.7 Telemetry: `/dyno/status` exposes `effort_escalations_total` (>= 1) and
    //     `/dyno/events` entries expose `effort_action` (`escalated=high(reason=failed_test)` / `forced=low;was=high`).
    let status: Value = client
        .get(format!("http://{addr}/dyno/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["effort_escalations_total"], 1);
    let events: Value = client
        .get(format!("http://{addr}/dyno/events"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(events["effort_escalations_total"], 1);
    let arr = events["events"].as_array().expect("events array");
    assert!(
        arr.iter()
            .any(|e| e["effort_action"] == "escalated=high(reason=failed_test)"),
        "expected escalated effort_action in /dyno/events: {arr:?}"
    );
    assert!(
        arr.iter()
            .any(|e| e["effort_action"] == "forced=low;was=high"),
        "expected forced effort_action in /dyno/events: {arr:?}"
    );
    assert!(
        arr.iter()
            .any(|e| e["effort_escalated"] == true && e["ts"].as_str().is_some_and(|s| !s.is_empty())),
        "expected effort_escalated=true and RFC3339 ts in /dyno/events: {arr:?}"
    );
}

#[tokio::test]
async fn wave6_v068_events_ring_cap_jsonl_and_upstream_cached_usage_telemetry() {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(_body): Json<Value>| async move {
            let chunk1 = json!({
                "id": "u1", "object": "chat.completion.chunk", "created": 1, "model": "glm-5.3-flash",
                "choices": [{"index": 0, "delta": {"reasoning_content": "checking", "content": "ok"}, "finish_reason": "stop"}]
            });
            let chunk2 = json!({
                "id": "u1", "object": "chat.completion.chunk", "created": 1, "model": "glm-5.3-flash",
                "choices": [],
                "usage": {
                    "prompt_tokens": 10000,
                    "completion_tokens": 250,
                    "total_tokens": 10250,
                    "prompt_tokens_details": { "cached_tokens": 9600 },
                    "completion_tokens_details": { "reasoning_tokens": 180 }
                }
            });
            let s = stream::iter(vec![
                Ok::<Event, Infallible>(Event::default().data(chunk1.to_string())),
                Ok::<Event, Infallible>(Event::default().data(chunk2.to_string())),
                Ok::<Event, Infallible>(Event::default().data("[DONE]")),
            ]);
            Sse::new(s).keep_alive(KeepAlive::default()).into_response()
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
            model: Some("glm-5.3-flash".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let tmp_guard = localdyno::tempdir::TempDirGuard::new("v068_events").unwrap();
    let log_path = tmp_guard.path().join("events.jsonl");
    let mut state = ProxyState::new(Arc::new(loaded), Arc::new(upstream), None, ComputeTier::SingleLow);
    state.chain_enabled = true;
    state.events_cap = 55;
    state.events_log_path = Some(log_path.clone());
    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, build_router(state)).await;
    });
    let client = reqwest::Client::new();

    // 1. Send 55 sequential streaming requests (exceeding the old 50-event cap!) -> zero eviction.
    for i in 0..55 {
        let r = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "glm-5.3-flash",
                "stream": true,
                "messages": [{"role": "user", "content": format!("Turn {i}")}]
            }))
            .send()
            .await
            .unwrap();
        assert!(r.status().is_success());
        let _ = r.text().await.unwrap();
    }

    let events: Value = client
        .get(format!("http://{addr}/dyno/events"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let arr = events["events"].as_array().unwrap();
    assert_eq!(arr.len(), 55, "ring buffer with cap=55 must retain all 55 events");
    let ev = &arr[0];
    assert!(ev["ts"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(ev["tokens"], 10250);
    assert_eq!(ev["upstream_prompt_tokens"], 10000);
    assert_eq!(ev["upstream_cached_tokens"], 9600);
    assert_eq!(ev["upstream_completion_tokens"], 250);
    assert_eq!(ev["upstream_reasoning_tokens"], 180);
    assert_eq!(ev["upstream_cache_hit"], true);
    assert_eq!(ev["effort_escalated"], false);

    // 2. Fire 10 CONCURRENT requests to verify: (a) ring evicts cleanly at cap=55,
    // (b) serialized events.jsonl retains all 65 valid JSONL lines with zero errors!
    let mut futs = Vec::new();
    for i in 55..65 {
        let c = client.clone();
        futs.push(tokio::spawn(async move {
            let r = c
                .post(format!("http://{addr}/v1/chat/completions"))
                .json(&json!({
                    "model": "glm-5.3-flash",
                    "stream": true,
                    "messages": [{"role": "user", "content": format!("Concurrent turn {i}")}]
                }))
                .send()
                .await
                .unwrap();
            assert!(r.status().is_success());
            let _ = r.text().await.unwrap();
        }));
    }
    for f in futs {
        f.await.unwrap();
    }

    let events_after: Value = client
        .get(format!("http://{addr}/dyno/events"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        events_after["events"].as_array().unwrap().len(),
        55,
        "ring buffer must evict oldest entries cleanly at events_cap=55"
    );

    let pipe_info: Value = client
        .get(format!("http://{addr}/dyno/pipeline"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(pipe_info["events_cap"], 55);
    assert_eq!(pipe_info["events_log_errors_total"], 0);

    // Append-only events.jsonl must contain all 65 valid JSONL lines (never truncated by ring cap)!
    let jsonl = std::fs::read_to_string(&log_path).unwrap();
    let lines: Vec<&str> = jsonl.lines().collect();
    assert_eq!(lines.len(), 65);
    for line in &lines {
        let parsed: Value = serde_json::from_str(line).unwrap();
        assert_eq!(parsed["upstream_cached_tokens"], 9600);
        assert_eq!(parsed["upstream_cache_hit"], true);
    }

    // 3. Also verify DAG execution propagates upstream_cached_tokens and upstream_cache_hit!
    let r_dag = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-strategy", "wild-a6-ortho-triad")
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": false,
            "messages": [{"role": "user", "content": "Which option is correct? (A) 1 (B) 2"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_dag.status().is_success());
    let _ = r_dag.text().await.unwrap();
    let events_dag: Value = client
        .get(format!("http://{addr}/dyno/events"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let dag_ev = &events_dag["events"][0];
    assert_eq!(dag_ev["strategy_id"], "wild-a6-ortho-triad");
    assert!(
        dag_ev["upstream_cached_tokens"].as_u64().unwrap_or(0) >= 9600,
        "DAG event must propagate upstream_cached_tokens from node traces: {dag_ev}"
    );
    assert_eq!(dag_ev["upstream_cache_hit"], true);
}

#[tokio::test]
async fn wave6_v069_omp_duplicate_key_repair_shell_effect_and_z22b_retry_cache() {
    use axum::response::sse::{Event, KeepAlive, Sse};
    use axum::response::IntoResponse;
    use futures_util::stream;
    use std::convert::Infallible;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let call_count = Arc::new(AtomicUsize::new(0));
    let seen_efforts: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let c_clone = call_count.clone();
    let eff_clone = seen_efforts.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let c = c_clone.clone();
            let eff = eff_clone.clone();
            async move {
                let n = c.fetch_add(1, Ordering::SeqCst);
                eff.lock().unwrap().push(
                    body.get("reasoning_effort")
                        .and_then(|v| v.as_str())
                        .map(String::from),
                );
                let user_text = body["messages"]
                    .as_array()
                    .and_then(|a| a.last())
                    .and_then(|m| m.get("content"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");

                // Mode routing by prompt tag so one mock serves all 4 scenarios cleanly:
                let (tc_args, cached_tok, r_tok) = if user_text.contains("CASE_T47") {
                    // Exact L7 Turn 47 duplicate top-level "input" JSON keys streamed in 2 fragments!
                    (
                        r#"{"input":"@@:open route.ts\n@@:find\nold_imp\n@@:rep\nnew_imp\n@@:find\nold_type","input":"@@:rep\n/** clean */"}"#,
                        5000u64,
                        80u64,
                    )
                } else if user_text.contains("CASE_T42") {
                    // Negative control L7 Turn 42: two complete @@:open blocks -> must NOT concatenate!
                    (
                        r#"{"input":"@@:open a.ts\n@@:find\nx=1\n@@:rep\nx=2","input":"@@:open a.ts\n@@:find\nx=1\n@@:rep\nx=3"}"#,
                        5000u64,
                        60u64,
                    )
                } else if user_text.contains("CASE_PARSE_RETRY") && n == 3 {
                    // First attempt of CASE_PARSE_RETRY: malformed L6 T56 (@@:before before @@:find)
                    (
                        r#"{"input":"@@:open a.test.tsx\n@@:before\nimport x\n@@:find\nold\n@@:rep\nnew"}"#,
                        4000u64,
                        50u64,
                    )
                } else {
                    // Clean valid OMP edit (used for retry #2 of CASE_PARSE_RETRY and CASE_CD_GREP)
                    (
                        r#"{"input":"@@:open a.test.tsx\n@@:find\nold\n@@:rep\nnew"}"#,
                        4500u64,
                        70u64,
                    )
                };

                // Stream tool call arguments in 2 chunks to exercise SSE delta assembly + Z22b buffering!
                let split = tc_args.len() / 2;
                let (part1, part2) = tc_args.split_at(split);
                let chunk1 = json!({
                    "id": format!("cmpl-v069-{n}"),
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "glm-5.3-flash",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [{
                                "index": 0,
                                "id": format!("call_v069_{n}"),
                                "type": "function",
                                "function": { "name": "edit", "arguments": part1 }
                            }]
                        },
                        "finish_reason": null
                    }]
                });
                let chunk2 = json!({
                    "id": format!("cmpl-v069-{n}"),
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "glm-5.3-flash",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": { "arguments": part2 }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": {
                        "prompt_tokens": 6000,
                        "completion_tokens": 140,
                        "total_tokens": 6140,
                        "prompt_tokens_details": { "cached_tokens": cached_tok },
                        "completion_tokens_details": { "reasoning_tokens": r_tok }
                    }
                });
                let s = stream::iter(vec![
                    Ok::<Event, Infallible>(Event::default().data(chunk1.to_string())),
                    Ok::<Event, Infallible>(Event::default().data(chunk2.to_string())),
                    Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                ]);
                Sse::new(s).keep_alive(KeepAlive::default()).into_response()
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
            model: Some("glm-5.3-flash".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let mut state = ProxyState::new(Arc::new(loaded), Arc::new(upstream), None, ComputeTier::SingleLow);
    state.chain_enabled = true;
    state.force_effort = Some("low".into());
    state.escalate_on_fail = true;
    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, build_router(state)).await;
    });
    let client = reqwest::Client::new();

    let omp_tools = json!([
        {
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Edit files with @@:open path, @@:find, and @@:rep directives.",
                "parameters": {
                    "type": "object",
                    "properties": { "input": { "type": "string" } },
                    "required": ["input"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": { "command": { "type": "string" } },
                    "required": ["command"]
                }
            }
        }
    ]);

    let extract_sse_tool_input = |body: &str| -> String {
        let mut args = String::new();
        for line in body.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if let Some(tcs) = v["choices"][0]["delta"]["tool_calls"].as_array() {
                        for tc in tcs {
                            if let Some(a) = tc["function"]["arguments"].as_str() {
                                args.push_str(a);
                            }
                        }
                    }
                }
            }
        }
        let parsed: Value = serde_json::from_str(&args).expect(&format!("valid JSON args: {args}"));
        parsed["input"].as_str().unwrap().to_string()
    };

    // 1. Call #0: L7 T47 duplicate-key streaming edit MUST be reconstructed losslessly with 0 extra calls!
    let r1 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "tools": omp_tools,
            "messages": [{"role": "user", "content": "CASE_T47"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r1.status().is_success());
    let b1 = r1.text().await.unwrap();
    let input1 = extract_sse_tool_input(&b1);
    assert!(input1.starts_with("@@:open route.ts\n"), "reconstructed input: {input1}");
    assert!(input1.contains("new_imp\n@@:find\nold_type\n@@:rep\n/** clean */"), "reconstructed input: {input1}");
    assert_eq!(call_count.load(Ordering::SeqCst), 1, "T47 repair must require ZERO extra LLM calls");

    // 2. Call #1: L7 T42 negative control (two complete @@:open blocks) MUST NOT be concatenated!
    let r2 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "tools": omp_tools,
            "messages": [{"role": "user", "content": "CASE_T42"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r2.status().is_success());
    let b2 = r2.text().await.unwrap();
    let input2 = extract_sse_tool_input(&b2);
    assert_eq!(input2, "@@:open a.ts\n@@:find\nx=1\n@@:rep\nx=3", "L7 T42 must stay untouched");

    // 3. Call #2: L5 Turn-92 `cd "full-kit" && grep -n "error TS" tsc.log` MUST NOT falsely escalate!
    let r3 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "reasoning_effort": "high",
            "tools": omp_tools,
            "messages": [
                {"role": "user", "content": "Fix TS errors"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "tc_edit_1", "type": "function",
                    "function": {"name": "edit", "arguments": "{\"input\":\"@@:open a.ts\\n@@:find\\nx\\n@@:rep\\ny\"}"}
                }]},
                {"role": "tool", "tool_call_id": "tc_edit_1", "content": "ok"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "tc_grep_92", "type": "function",
                    "function": {"name": "bash", "arguments": "{\"command\":\"cd \\\"full-kit\\\" && grep -n \\\"error TS\\\" /tmp/tsc.log 2>/dev/null | head -20\"}"}
                }]},
                {"role": "tool", "tool_call_id": "tc_grep_92", "content": "src/a.ts(50,1): error TS2304: Cannot find name 'OwnerParcelMatch'."}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert!(r3.status().is_success());
    let et_hdr = r3
        .headers()
        .get("x-localdyno-effort-throttle")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let _ = r3.text().await.unwrap();
    assert!(
        et_hdr.starts_with("forced=low"),
        "cd && grep over saved tsc.log must stay forced=low, got: {et_hdr}"
    );
    assert_eq!(
        seen_efforts.lock().unwrap().last().and_then(|o| o.as_deref()),
        Some("low")
    );

    // 4. Calls #3 & #4: Opt-in X-Dyno-Omp-Edit-Parse: 1 catches L6 T56, retries once, AND merges
    // BOTH attempts' cached_tokens (4000 + 4500 = 8500) and reasoning_tokens (50 + 70 = 120)!
    let r4 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-omp-edit-parse", "1")
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "tools": omp_tools,
            "messages": [{"role": "user", "content": "CASE_PARSE_RETRY"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r4.status().is_success());
    let b4 = r4.text().await.unwrap();
    let input4 = extract_sse_tool_input(&b4);
    assert_eq!(input4, "@@:open a.test.tsx\n@@:find\nold\n@@:rep\nnew");
    assert_eq!(call_count.load(Ordering::SeqCst), 5, "parse error must trigger 1 bounded retry");

    let events: Value = client
        .get(format!("http://{addr}/dyno/events"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let latest = &events["events"][0];
    assert_eq!(
        latest["upstream_cached_tokens"], 8500,
        "Z22b retry must merge cached_tokens from both attempts: {latest}"
    );
    assert_eq!(
        latest["upstream_reasoning_tokens"], 120,
        "Z22b retry must merge reasoning_tokens from both attempts: {latest}"
    );

    // 5. Opt-in X-Dyno-Exact-Read: 1 fires ONLY after >=2 summarized read-only bash outputs and
    // emits x-localdyno-exact-read: injected on non-streaming responses too.
    let tools_with_read = json!([
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": { "type": "object", "properties": { "path": { "type": "string" } } }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": { "type": "object", "properties": { "command": { "type": "string" } } }
            }
        }
    ]);
    let r5 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-exact-read", "1")
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": false,
            "tools": tools_with_read,
            "messages": [
                {"role": "user", "content": "Inspect map chrome"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "tc_cat_1", "type": "function",
                    "function": {"name": "bash", "arguments": "{\"command\":\"cd \\\"full-kit\\\" && cat src/a.tsx\"}"}
                }]},
                {"role": "tool", "tool_call_id": "tc_cat_1", "content": "[250 lines summarized]"},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "tc_cat_2", "type": "function",
                    "function": {"name": "bash", "arguments": "{\"command\":\"cd \\\"full-kit\\\" && cat src/a.tsx\"}"}
                }]},
                {"role": "tool", "tool_call_id": "tc_cat_2", "content": "[250 lines summarized]"}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert!(r5.status().is_success());
    assert_eq!(
        r5.headers()
            .get("x-localdyno-exact-read")
            .and_then(|v| v.to_str().ok()),
        Some("injected")
    );
    let _ = r5.text().await.unwrap();
}

#[tokio::test]
async fn wave6_v0610_z22b_nondestructive_fallback_todo_phase_repair_and_overhead_telemetry() {
    use axum::response::sse::{Event, KeepAlive, Sse};
    use axum::response::IntoResponse;
    use futures_util::stream;
    use std::convert::Infallible;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let call_count = Arc::new(AtomicUsize::new(0));
    let c_clone = call_count.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let c = c_clone.clone();
            async move {
                let n = c.fetch_add(1, Ordering::SeqCst);
                let first_user = body["messages"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(|m| m.get("content"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");

                let (tool_name, args_str) = if first_user.contains("CASE_TODO_PHASE") {
                    // Exact L5-dyno_v069 Turn 4 bug: missing `phase` on list[0] and list[2].
                    (
                        "todo",
                        r#"{"list":[{"items":["Read specs"]},{"phase":"Testing","items":["Run vitest"]},{"items":["Final polish"]}]}"#,
                    )
                } else if first_user.contains("CASE_NONDESTRUCTIVE_FALLBACK") {
                    // Non-destructive `read` missing required `path` even after retry -> MUST pass through!
                    ("read", r#"{"offset":1}"#)
                } else {
                    // Mutating/destructive `bash` missing required `command` -> MUST still fail closed!
                    ("bash", r#"{"timeout":10}"#)
                };

                let chunk = json!({
                    "id": format!("cmpl-v0610-{n}"),
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "glm-5.3-flash",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [{
                                "index": 0,
                                "id": format!("call_v0610_{n}"),
                                "type": "function",
                                "function": { "name": tool_name, "arguments": args_str }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": {
                        "prompt_tokens": 2000,
                        "completion_tokens": 50,
                        "total_tokens": 2050,
                        "prompt_tokens_details": { "cached_tokens": 1800 }
                    }
                });
                let s = stream::iter(vec![
                    Ok::<Event, Infallible>(Event::default().data(chunk.to_string())),
                    Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                ]);
                Sse::new(s).keep_alive(KeepAlive::default()).into_response()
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
            model: Some("glm-5.3-flash".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let mut state = ProxyState::new(Arc::new(loaded), Arc::new(upstream), None, ComputeTier::SingleLow);
    state.chain_enabled = true;
    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, build_router(state)).await;
    });
    let client = reqwest::Client::new();

    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "todo",
                "parameters": {
                    "type": "object",
                    "required": ["list"],
                    "properties": {
                        "list": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["phase", "items"],
                                "properties": {
                                    "phase": { "type": "string" },
                                    "items": { "type": "array", "items": { "type": "string" } }
                                }
                            }
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string" },
                        "offset": { "type": "integer" }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": { "type": "string" },
                        "timeout": { "type": "integer" }
                    }
                }
            }
        }
    ]);

    // 1. OMP `todo` missing `phase` is mechanically auto-repaired with ZERO retries!
    let r1 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "tools": tools,
            "messages": [{"role": "user", "content": "CASE_TODO_PHASE"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r1.status().is_success());
    let b1 = r1.text().await.unwrap();
    let mut todo_args_raw = String::new();
    let mut todo_tc_chunks = 0usize;
    for line in b1.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" { continue; }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if let Some(tcs) = v["choices"][0]["delta"]["tool_calls"].as_array() {
                    todo_tc_chunks += tcs.len();
                    for tc in tcs {
                        if let Some(a) = tc["function"]["arguments"].as_str() {
                            todo_args_raw.push_str(a);
                        }
                    }
                }
            }
        }
    }
    let todo_parsed: Value = serde_json::from_str(&todo_args_raw).expect(&format!("valid repaired todo JSON: {todo_args_raw}"));
    assert_eq!(todo_tc_chunks, 1, "repaired tool call must be emitted once");
    assert_eq!(todo_parsed["list"][0]["phase"], "Implementation");
    assert_eq!(todo_parsed["list"][1]["phase"], "Testing");
    assert_eq!(todo_parsed["list"][2]["phase"], "Testing");
    assert!(b1.contains(r#""finish_reason":"tool_calls""#), "must emit tool_calls: {b1}");
    assert_eq!(call_count.load(Ordering::SeqCst), 1, "todo auto-repair must use 0 retries");

    // 1b. Buffered non-streaming `chain=0` fallback for non-destructive `read` must also work cleanly!
    let r1b = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-chain", "0")
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": false,
            "tools": tools,
            "messages": [{"role": "user", "content": "CASE_NONDESTRUCTIVE_FALLBACK"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r1b.status().is_success());
    assert_eq!(
        r1b.headers()
            .get("x-localdyno-tool-firewall")
            .and_then(|v| v.to_str().ok()),
        Some("passthrough_invalid_nondestructive")
    );
    let b1b: Value = r1b.json().await.unwrap();
    assert_eq!(b1b["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(b1b["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read");

    // 2. Streaming non-destructive `read` still invalid after retry -> passes through with `tool_calls`
    // (NEVER kills `omp -p` with terminal `finish_reason: "stop"`!) + logs z22b_retry_count=1!
    let r2 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "tools": tools,
            "messages": [{"role": "user", "content": "CASE_NONDESTRUCTIVE_FALLBACK"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r2.status().is_success());
    let b2 = r2.text().await.unwrap();
    assert!(
        b2.contains(r#""finish_reason":"tool_calls""#),
        "non-destructive schema fallback must preserve tool_calls (never stop!): {b2}"
    );
    assert!(
        !b2.contains("Z22b Tool Firewall blocked"),
        "must not emit terminal block notice on non-destructive tool: {b2}"
    );
    assert_eq!(call_count.load(Ordering::SeqCst), 5, "1 todo + 2 buffered read + 2 streaming read");

    let events: Value = client
        .get(format!("http://{addr}/dyno/events"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ev2 = &events["events"][0];
    assert_eq!(ev2["z22b_retry_count"], 1, "must record z22b_retry_count=1: {ev2}");
    assert!(ev2["proxy_overhead_ms"].is_u64(), "must record proxy_overhead_ms: {ev2}");
    assert_eq!(
        ev2["pipeline"]["tool_firewall_status"],
        "passthrough_invalid_nondestructive"
    );

    // 3. Security negative control: mutating `bash` missing required `command` STILL fails closed!
    let r3 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "tools": tools,
            "messages": [{"role": "user", "content": "CASE_DESTRUCTIVE_FAIL_CLOSED"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r3.status().is_success());
    let b3 = r3.text().await.unwrap();
    assert!(
        b3.contains("Z22b Tool Firewall blocked"),
        "mutating tool missing required command must still fail closed: {b3}"
    );
    assert!(b3.contains(r#""finish_reason":"stop""#));
}

#[tokio::test]
async fn wave6_v0611_omp_open_prepend_repeated_edit_and_sticky_two_turn_escalation() {
    let seen_efforts: Arc<std::sync::Mutex<Vec<Option<String>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_efforts_srv = seen_efforts.clone();
    let call_count = Arc::new(AtomicUsize::new(0));
    let call_count_srv = call_count.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen_efforts_srv = seen_efforts_srv.clone();
            let call_count_srv = call_count_srv.clone();
            async move {
                let n = call_count_srv.fetch_add(1, Ordering::SeqCst) + 1;
                let effort = body
                    .get("reasoning_effort")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                seen_efforts_srv.lock().unwrap().push(effort);

                let first_user = body["messages"]
                    .as_array()
                    .and_then(|a| a.first())
                    .and_then(|m| m.get("content"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");

                let (tool_name, args_str) = if first_user.contains("CASE_MISSING_OPEN") {
                    (
                        "edit",
                        r#"{"input":"@@:find\nconst x = 1;\n@@:rep\nconst x = 2;"}"#,
                    )
                } else {
                    ("read", r#"{"path":"src/auth.ts"}"#)
                };

                let chunk = json!({
                    "id": format!("cmpl-v0611-{n}"),
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "glm-5.3-flash",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [{
                                "index": 0,
                                "id": format!("call_v0611_{n}"),
                                "type": "function",
                                "function": { "name": tool_name, "arguments": args_str }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": {
                        "prompt_tokens": 2200,
                        "completion_tokens": 40,
                        "total_tokens": 2240,
                        "prompt_tokens_details": { "cached_tokens": 2000 }
                    }
                });
                let s = stream::iter(vec![
                    Ok::<Event, Infallible>(Event::default().data(chunk.to_string())),
                    Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                ]);
                Sse::new(s).keep_alive(KeepAlive::default()).into_response()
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
            model: Some("glm-5.3-flash".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let mut state = ProxyState::new(Arc::new(loaded), Arc::new(upstream), None, ComputeTier::SingleLow);
    state.chain_enabled = true;
    state.force_effort = Some("low".into());
    state.escalate_on_fail = true;
    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, build_router(state)).await;
    });
    let client = reqwest::Client::new();

    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Edit files with @@:open, @@:find, and @@:rep directives.",
                "parameters": {
                    "type": "object",
                    "required": ["input"],
                    "properties": {
                        "input": { "type": "string", "description": "OMP edit payload using @@:open <path>, @@:find, @@:rep" }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": { "command": { "type": "string" } }
                }
            }
        }
    ]);

    let extract_first_tool_args = |sse_body: &str| -> Value {
        let mut raw = String::new();
        for line in sse_body.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    continue;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    if let Some(tcs) = v["choices"][0]["delta"]["tool_calls"].as_array() {
                        for tc in tcs {
                            if let Some(a) = tc["function"]["arguments"].as_str() {
                                raw.push_str(a);
                            }
                        }
                    }
                }
            }
        }
        serde_json::from_str(&raw).expect(&format!("valid JSON tool args: {raw}"))
    };

    // 1. Single-file `read` on Turn N-1 + streaming `edit` missing `@@:open` -> deterministically prepended!
    let r1 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "CASE_MISSING_OPEN fix x"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "r1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/auth.ts"}"#}}
                ]},
                {"role": "tool", "tool_call_id": "r1", "name": "read", "content": "1: const x = 1;"}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert!(r1.status().is_success());
    let b1 = r1.text().await.unwrap();
    let parsed1 = extract_first_tool_args(&b1);
    assert_eq!(
        parsed1["input"].as_str(),
        Some("@@:open src/auth.ts\n@@:find\nconst x = 1;\n@@:rep\nconst x = 2;"),
        "must prepend unambiguous @@:open src/auth.ts"
    );
    let evs1: Value = client
        .get(format!("http://{addr}/dyno/events"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(evs1["events"][0]["dsl_repaired"], true);
    assert_eq!(evs1["events"][0]["z22b_retry_count"], 0);

    // 2. Multi-file `read` on Turn N-1 -> MUST NOT guess a file path!
    let r2 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "CASE_MISSING_OPEN multi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "ra", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/a.ts"}"#}},
                    {"id": "rb", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/b.ts"}"#}}
                ]},
                {"role": "tool", "tool_call_id": "ra", "name": "read", "content": "1: const x = 1;"},
                {"role": "tool", "tool_call_id": "rb", "name": "read", "content": "1: const y = 2;"}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert!(r2.status().is_success());
    let b2 = r2.text().await.unwrap();
    let parsed2 = extract_first_tool_args(&b2);
    assert_eq!(
        parsed2["input"].as_str(),
        Some("@@:find\nconst x = 1;\n@@:rep\nconst x = 2;"),
        "must NOT guess @@:open across multi-file read batch"
    );
    let evs2: Value = client
        .get(format!("http://{addr}/dyno/events"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(evs2["events"][0]["dsl_repaired"], false);

    // 3. Two consecutive `edit` errors -> escalates to `high` with `reason=repeated_edit_failure`!
    let r3 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "CASE_REPEATED_EDIT"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "e1", "type": "function", "function": {"name": "edit", "arguments": r#"{"input":"bad1"}"#}}
                ]},
                {"role": "tool", "tool_call_id": "e1", "name": "edit", "content": "Missing file target: start the payload with @@:open"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "e2", "type": "function", "function": {"name": "edit", "arguments": r#"{"input":"bad2"}"#}}
                ]},
                {"role": "tool", "tool_call_id": "e2", "name": "edit", "content": "src/auth.ts, operation 1: no match found"}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert!(r3.status().is_success());
    assert_eq!(
        r3.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("escalated=high(reason=repeated_edit_failure)")
    );
    let _ = r3.text().await.unwrap();
    let evs3: Value = client
        .get(format!("http://{addr}/dyno/events"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(evs3["events"][0]["effort_escalated"], true);
    assert_eq!(evs3["events"][0]["sticky_escalation_turns"], 0);

    // 4. Bounded 2-turn sticky failed-test escalation:
    //    Turn 1 (after failed vitest) -> high, sticky=1
    //    Turn 2 (after diagnostic read) -> high, sticky=2
    //    Turn 3 (after edit) -> snaps back to low, sticky=0
    //    Early reset (Turn 2 ran passing vitest) -> snaps straight back to low, sticky=0
    let mut sticky_msgs = vec![
        json!({"role": "user", "content": "CASE_STICKY"}),
        json!({"role": "assistant", "content": "", "tool_calls": [
            {"id": "ed0", "type": "function", "function": {"name": "edit", "arguments": r#"{"input":"@@:open src/auth.ts\n@@:find\na\n@@:rep\nb"}"#}}
        ]}),
        json!({"role": "tool", "tool_call_id": "ed0", "name": "edit", "content": "Updated src/auth.ts"}),
        json!({"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"pnpm vitest run"}"#}}
        ]}),
        json!({"role": "tool", "tool_call_id": "t1", "name": "bash", "content": "Tests  1 failed (1)\nFAIL src/auth.test.ts"}),
    ];

    let rs1 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": sticky_msgs
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        rs1.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("escalated=high(reason=failed_test)")
    );
    let _ = rs1.text().await.unwrap();
    let ev_s1: Value = client.get(format!("http://{addr}/dyno/events")).send().await.unwrap().json().await.unwrap();
    assert_eq!(ev_s1["events"][0]["sticky_escalation_turns"], 1);

    // Early reset check: if Turn N+1 ran vitest and PASSED, immediately drop to low!
    let mut early_reset_msgs = sticky_msgs.clone();
    early_reset_msgs.push(json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": "t_pass", "type": "function", "function": {"name": "bash", "arguments": r#"{"command":"pnpm vitest run"}"#}}
    ]}));
    early_reset_msgs.push(json!({"role": "tool", "tool_call_id": "t_pass", "name": "bash", "content": "Tests  5 passed (5)\nExit code: 0"}));
    let rs_pass = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": early_reset_msgs
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        rs_pass.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("forced=low;was=high")
    );
    let _ = rs_pass.text().await.unwrap();
    let ev_sp: Value = client.get(format!("http://{addr}/dyno/events")).send().await.unwrap().json().await.unwrap();
    assert_eq!(ev_sp["events"][0]["sticky_escalation_turns"], 0);

    // Turn N+2 (after diagnostic read) -> stays high with sticky_escalation_turns == 2!
    sticky_msgs.push(json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": "rd1", "type": "function", "function": {"name": "read", "arguments": r#"{"path":"src/auth.ts"}"#}}
    ]}));
    sticky_msgs.push(json!({"role": "tool", "tool_call_id": "rd1", "name": "read", "content": "1: const x = 2;"}));
    let rs2 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": sticky_msgs
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        rs2.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("escalated=high(reason=failed_test_sticky_2)")
    );
    let _ = rs2.text().await.unwrap();
    let ev_s2: Value = client.get(format!("http://{addr}/dyno/events")).send().await.unwrap().json().await.unwrap();
    assert_eq!(ev_s2["events"][0]["sticky_escalation_turns"], 2);

    // Turn N+3 (after applying edit) -> hard cap snaps back to low!
    sticky_msgs.push(json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": "ed2", "type": "function", "function": {"name": "edit", "arguments": r#"{"input":"@@:open src/auth.ts\n@@:find\nb\n@@:rep\nc"}"#}}
    ]}));
    sticky_msgs.push(json!({"role": "tool", "tool_call_id": "ed2", "name": "edit", "content": "Updated src/auth.ts"}));
    let rs3 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glm-5.3-flash",
            "stream": true,
            "reasoning_effort": "high",
            "tools": tools,
            "messages": sticky_msgs
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        rs3.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("forced=low;was=high")
    );
    let _ = rs3.text().await.unwrap();
    let ev_s3: Value = client.get(format!("http://{addr}/dyno/events")).send().await.unwrap().json().await.unwrap();
    assert_eq!(ev_s3["events"][0]["sticky_escalation_turns"], 0);

    // Verify exact upstream reasoning_effort sequence across all 7 calls!
    let efforts = seen_efforts.lock().unwrap().clone();
    assert_eq!(
        efforts,
        vec![
            Some("low".to_string()),  // r1: single-file read -> edit
            Some("low".to_string()),  // r2: multi-file read -> edit
            Some("high".to_string()), // r3: 2 consecutive edit failures -> escalated high!
            Some("high".to_string()), // rs1: failed test turn 1 -> high
            Some("low".to_string()),  // rs_pass: passing test -> immediate early reset to low!
            Some("high".to_string()), // rs2: sticky turn 2 after read -> high
            Some("low".to_string()),  // rs3: turn 3 after edit -> hard cap snaps back to low!
        ]
    );
    assert_eq!(call_count.load(Ordering::SeqCst), 7);
}

#[tokio::test]
async fn wave6_v0612_mistral_clamp_vllm_reasoning_norm_and_muse_t1_t16_t4() {
    let seen_efforts: Arc<std::sync::Mutex<Vec<Option<String>>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_efforts_srv = seen_efforts.clone();
    let seen_t2_reasoning: Arc<std::sync::Mutex<Option<String>>> =
        Arc::new(std::sync::Mutex::new(None));
    let seen_t2_reasoning_srv = seen_t2_reasoning.clone();
    let call_count = Arc::new(AtomicUsize::new(0));
    let call_count_srv = call_count.clone();

    // Mock local vLLM nightly server serving `mistralai/NemoChonk-Nano-95B-A7B-Preview`:
    // 1. Hard-rejects any `reasoning_effort` outside `["low", "high", "max"]` with HTTP 400!
    // 2. Emits thinking strictly in `delta.reasoning` (NO `reasoning_content` key), matching
    //    `vllm --reasoning-parser mistral`!
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let seen_efforts_srv = seen_efforts_srv.clone();
            let seen_t2_reasoning_srv = seen_t2_reasoning_srv.clone();
            let call_count_srv = call_count_srv.clone();
            async move {
                let n = call_count_srv.fetch_add(1, Ordering::SeqCst) + 1;
                let effort = body
                    .get("reasoning_effort")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
                seen_efforts_srv.lock().unwrap().push(effort.clone());

                if let Some(ref eff) = effort {
                    if !matches!(eff.as_str(), "low" | "high" | "max") {
                        return (
                            axum::http::StatusCode::BAD_REQUEST,
                            Json(json!({
                                "error": {
                                    "message": format!("reasoning_effort should be one of ['low', 'high', 'max'], got {eff}.")
                                }
                            })),
                        )
                            .into_response();
                    }
                }

                let msgs = body["messages"].as_array().cloned().unwrap_or_default();
                let first_user = msgs
                    .first()
                    .and_then(|m| m.get("content"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let last_user = msgs
                    .iter()
                    .rev()
                    .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                    .and_then(|m| m.get("content"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");

                // Capture Turn-2 re-injected `reasoning_content` on assistant tool_calls turn!
                if first_user.contains("CASE_VLLM_T1") && msgs.len() >= 3 {
                    let rc = msgs[1]
                        .get("reasoning_content")
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                    *seen_t2_reasoning_srv.lock().unwrap() = rc;
                }

                // Exact rw12 length cutoff at max_tokens=8192 -> rescued on T4 continuation nudge!
                if first_user.contains("CASE_RW12_LENGTH") && !last_user.contains("Emit the required tool call now") {
                    let c1 = json!({
                        "id": format!("cmpl-rw12-{n}"),
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant", "reasoning": "Analyzing shell_effect.py quote parser..." },
                            "finish_reason": null
                        }]
                    });
                    let c2 = json!({
                        "id": format!("cmpl-rw12-{n}"),
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": "length"
                        }],
                        "usage": { "prompt_tokens": 2500, "completion_tokens": 8192, "total_tokens": 10692 }
                    });
                    let s = stream::iter(vec![
                        Ok::<Event, Infallible>(Event::default().data(c1.to_string())),
                        Ok::<Event, Infallible>(Event::default().data(c2.to_string())),
                        Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                    ]);
                    return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                }

                let (tc_id, tc_name, tc_args) = if first_user.contains("CASE_RW12_LENGTH") {
                    ("call_rw12_edit", "edit_file", r#"{"path":"shell_effect.py","content":"fixed"}"#)
                } else {
                    ("call_vllm_read_1", "read_file", r#"{"path":"src/parser.py"}"#)
                };

                let c1 = json!({
                    "id": format!("cmpl-v0612-{n}"),
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "reasoning": "Step 1: inspect parser.py" },
                        "finish_reason": null
                    }]
                });
                let c2 = json!({
                    "id": format!("cmpl-v0612-{n}"),
                    "object": "chat.completion.chunk",
                    "created": 1700000000,
                    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": tc_id,
                                "type": "function",
                                "function": { "name": tc_name, "arguments": tc_args }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }],
                    "usage": { "prompt_tokens": 1000, "completion_tokens": 40, "total_tokens": 1040 }
                });
                let s = stream::iter(vec![
                    Ok::<Event, Infallible>(Event::default().data(c1.to_string())),
                    Ok::<Event, Infallible>(Event::default().data(c2.to_string())),
                    Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                ]);
                Sse::new(s).keep_alive(KeepAlive::default()).into_response()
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
            model: Some("mistralai/NemoChonk-Nano-95B-A7B-Preview".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let mut state = ProxyState::new(Arc::new(loaded), Arc::new(upstream), None, ComputeTier::SingleLow);
    state.chain_enabled = true;
    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, build_router(state)).await;
    });
    let client = reqwest::Client::new();

    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "properties": { "path": { "type": "string" } }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "required": ["path", "content"],
                    "properties": { "path": { "type": "string" }, "content": { "type": "string" } }
                }
            }
        }
    ]);

    // 1. Caller sends `reasoning_effort: "medium"` -> clamped to "high" (NO HTTP 400!), AND
    //    upstream `delta.reasoning` is normalized to downstream `delta.reasoning_content`!
    let r1 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "stream": true,
            "reasoning_effort": "medium",
            "tools": tools,
            "messages": [{"role": "user", "content": "CASE_VLLM_T1 inspect parser"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r1.status().is_success(), "clamped medium->high must succeed without 400");
    assert_eq!(
        r1.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("clamped=high;was=medium")
    );
    let b1 = r1.text().await.unwrap();
    assert!(
        b1.contains(r#""reasoning_content":"Step 1: inspect parser.py""#),
        "upstream delta.reasoning must stream out as delta.reasoning_content: {b1}"
    );

    // 2. Turn 2 omits `reasoning_content` & omits `reasoning_effort`:
    //    - T1 Thinking Cache (AUTO-ON for NemoChonk) restores `reasoning_content` automatically!
    //    - T16 auto-fills omitted effort to `"low"`!
    let r2 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "stream": true,
            "tools": tools,
            "messages": [
                {"role": "user", "content": "CASE_VLLM_T1 inspect parser"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_vllm_read_1", "type": "function", "function": {"name": "read_file", "arguments": r#"{"path":"src/parser.py"}"#}}
                ]},
                {"role": "tool", "tool_call_id": "call_vllm_read_1", "name": "read_file", "content": "def parse(): pass"}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert!(r2.status().is_success());
    assert_eq!(
        r2.headers().get("x-localdyno-thinking-cache").and_then(|v| v.to_str().ok()),
        Some("restored=1")
    );
    assert_eq!(
        r2.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("injected=low")
    );
    let _ = r2.text().await.unwrap();
    assert_eq!(
        seen_t2_reasoning.lock().unwrap().as_deref(),
        Some("Step 1: inspect parser.py"),
        "T1 cache must re-inject cached vLLM delta.reasoning into Turn 2 reasoning_content"
    );

    // 3. `X-Dyno-Bypass: 1` forwards raw `reasoning_effort: "medium"` untouched (hits upstream 400 -> 502).
    let r_bypass = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .header("x-dyno-bypass", "1")
        .json(&json!({
            "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "stream": true,
            "reasoning_effort": "medium",
            "tools": tools,
            "messages": [{"role": "user", "content": "CASE_BYPASS"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bypass.status(), reqwest::StatusCode::BAD_GATEWAY);

    // 4. `rw12` length cutoff at `max_tokens: 8192` with 0 edits -> T4 continuation rescues into `edit_file`!
    let r_rw12 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "stream": true,
            "max_tokens": 8192,
            "reasoning_effort": "xhigh",
            "tools": tools,
            "messages": [{"role": "user", "content": "CASE_RW12_LENGTH fix shell_effect.py"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_rw12.status().is_success());
    assert_eq!(
        r_rw12.headers().get("x-localdyno-effort-throttle").and_then(|v| v.to_str().ok()),
        Some("clamped=max;was=xhigh")
    );
    let b_rw12 = r_rw12.text().await.unwrap();
    assert!(
        b_rw12.contains("call_rw12_edit") && b_rw12.contains(r#""finish_reason":"tool_calls""#),
        "T4 length-cutoff rescue at max_tokens=8192 must emit edit_file tool call: {b_rw12}"
    );
    assert!(
        b_rw12.contains("Analyzing shell_effect.py quote parser...")
            && b_rw12.contains("Step 1: inspect parser.py"),
        "T4 continuation must preserve initial streamed reasoning and append continuation reasoning: {b_rw12}"
    );

    // 4b. Turn 2 after T4 rescue: T1 cache must restore the FULL combined reasoning trace!
    let r_rw12_t2 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "stream": true,
            "tools": tools,
            "messages": [
                {"role": "user", "content": "CASE_VLLM_T1 follow rw12"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_rw12_edit", "type": "function", "function": {"name": "edit_file", "arguments": r#"{"path":"shell_effect.py","content":"fixed"}"#}}
                ]},
                {"role": "tool", "tool_call_id": "call_rw12_edit", "name": "edit_file", "content": "Updated shell_effect.py"}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert!(r_rw12_t2.status().is_success());
    assert_eq!(
        r_rw12_t2.headers().get("x-localdyno-thinking-cache").and_then(|v| v.to_str().ok()),
        Some("restored=1")
    );
    let _ = r_rw12_t2.text().await.unwrap();
    assert_eq!(
        seen_t2_reasoning.lock().unwrap().as_deref(),
        Some("Analyzing shell_effect.py quote parser...\nStep 1: inspect parser.py"),
        "T1 must cache and restore the complete combined reasoning across T4 rescue"
    );

    let efforts = seen_efforts.lock().unwrap().clone();
    assert_eq!(
        efforts,
        vec![
            Some("high".to_string()),   // r1: medium -> clamped high
            Some("low".to_string()),    // r2: omitted -> T16 injected low
            Some("medium".to_string()), // r_bypass: untouched raw medium
            Some("max".to_string()),    // r_rw12 initial: xhigh -> clamped max
            Some("max".to_string()),    // r_rw12 T4 continuation: xhigh -> clamped max
            Some("low".to_string()),    // r_rw12_t2: omitted -> T16 injected low
        ]
    );
}

#[tokio::test]
async fn wave6_v0613_preserves_upstream_sse_and_http_error_type_and_code() {
    let call_count = Arc::new(AtomicUsize::new(0));
    let call_count_srv = call_count.clone();
    let pre_delta_attempts = Arc::new(AtomicUsize::new(0));
    let pre_delta_srv = pre_delta_attempts.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let call_count_srv = call_count_srv.clone();
            let pre_delta_srv = pre_delta_srv.clone();
            async move {
                let n = call_count_srv.fetch_add(1, Ordering::SeqCst) + 1;
                let prompt = body["messages"][0]["content"].as_str().unwrap_or("");

                if prompt.contains("CASE_MID_STREAM_TOOL_ERROR") {
                    // Exact `muse-inference` `ToolOutputError` mid-stream SSE frame AFTER reasoning streamed!
                    let c1 = json!({
                        "id": format!("cmpl-muse-{n}"),
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": "glimmer_1_5",
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant", "reasoning": "Planning todo items..." },
                            "finish_reason": null
                        }]
                    });
                    let err_frame = json!({
                        "error": {
                            "message": "Tool 'todo' arguments violate 'type' at /items/0",
                            "type": "server_error",
                            "code": "invalid_tool_output"
                        }
                    });
                    let s = stream::iter(vec![
                        Ok::<Event, Infallible>(Event::default().data(c1.to_string())),
                        Ok::<Event, Infallible>(Event::default().data(err_frame.to_string())),
                        Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                    ]);
                    return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                }

                if prompt.contains("CASE_PRE_DELTA_RECOVER") {
                    // Attempt 1 fails BEFORE emitting any delta -> LocalDyno retries ONCE cleanly -> Attempt 2 succeeds!
                    let attempt = pre_delta_srv.fetch_add(1, Ordering::SeqCst) + 1;
                    if attempt == 1 {
                        let err_frame = json!({
                            "error": {
                                "message": "Tool 'glob' arguments violate None at /",
                                "type": "server_error",
                                "code": "invalid_tool_output"
                            }
                        });
                        let s = stream::iter(vec![
                            Ok::<Event, Infallible>(Event::default().data(err_frame.to_string())),
                            Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                        ]);
                        return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                    }
                    let ok = json!({
                        "id": format!("cmpl-muse-ok-{n}"),
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": "glimmer_1_5",
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant", "content": "recovered_cleanly" },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105 }
                    });
                    let s = stream::iter(vec![
                        Ok::<Event, Infallible>(Event::default().data(ok.to_string())),
                        Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                    ]);
                    return Sse::new(s).keep_alive(KeepAlive::default()).into_response();
                }

                // Persistent HTTP 502 JSON `ToolOutputError` (tests both streaming pre-delta exhaust & non-streaming JSON).
                (
                    axum::http::StatusCode::BAD_GATEWAY,
                    Json(json!({
                        "error": {
                            "message": "Tool 'todo' arguments violate 'required' at /",
                            "type": "server_error",
                            "code": "invalid_tool_output"
                        }
                    })),
                )
                    .into_response()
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
            model: Some("glimmer_1_5".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let state = ProxyState::new(Arc::new(loaded), Arc::new(upstream), None, ComputeTier::SingleLow);
    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = proxy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(proxy_listener, build_router(state)).await;
    });
    let client = reqwest::Client::new();

    // 1. Mid-stream `muse-inference` ToolOutputError AFTER reasoning delta:
    //    MUST NOT duplicate reasoning via retry, AND MUST preserve `type: "server_error"` + `code: "invalid_tool_output"`!
    let r1 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glimmer_1_5",
            "stream": true,
            "messages": [{"role": "user", "content": "CASE_MID_STREAM_TOOL_ERROR"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r1.status().is_success());
    let b1 = r1.text().await.unwrap();
    assert!(b1.contains("Planning todo items..."));
    let err_line = b1
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .find(|v| v.get("error").is_some())
        .expect(&format!("must emit SSE error frame: {b1}"));
    assert_eq!(err_line["error"]["type"], "server_error");
    assert_eq!(err_line["error"]["code"], "invalid_tool_output");
    assert_eq!(
        err_line["error"]["message"],
        "Tool 'todo' arguments violate 'type' at /items/0"
    );
    assert_eq!(call_count.load(Ordering::SeqCst), 1, "mid-stream error after reasoning must not retry");

    // 2. Pre-delta `invalid_tool_output` (0 deltas sent) transparently retries ONCE and recovers!
    let r2 = client
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&json!({
            "model": "glimmer_1_5",
            "stream": true,
            "messages": [{"role": "user", "content": "CASE_PRE_DELTA_RECOVER"}]
        }))
        .send()
        .await
        .unwrap();
    assert!(r2.status().is_success());
    let b2 = r2.text().await.unwrap();
    assert!(b2.contains("recovered_cleanly"), "pre-delta invalid_tool_output must retry once and recover: {b2}");
    assert_eq!(pre_delta_attempts.load(Ordering::SeqCst), 2);

    // 3. Persistent HTTP 502 `ToolOutputError` preserves `type: "server_error"` & `code: "invalid_tool_output"`
    //    on BOTH streaming and non-streaming responses!
    for stream_flag in [true, false] {
        let r3 = client
            .post(format!("http://{addr}/v1/chat/completions"))
            .json(&json!({
                "model": "glimmer_1_5",
                "stream": stream_flag,
                "messages": [{"role": "user", "content": "CASE_PERSISTENT_502"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r3.status(), reqwest::StatusCode::BAD_GATEWAY);
        let j3: Value = r3.json().await.unwrap();
        assert_eq!(j3["error"]["type"], "server_error", "stream={stream_flag}: {j3}");
        assert_eq!(j3["error"]["code"], "invalid_tool_output", "stream={stream_flag}: {j3}");
        assert_eq!(
            j3["error"]["message"],
            "Tool 'todo' arguments violate 'required' at /",
            "stream={stream_flag}: {j3}"
        );
    }
}
