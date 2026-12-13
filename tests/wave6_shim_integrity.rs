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
