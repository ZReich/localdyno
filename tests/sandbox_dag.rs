use axum::{routing::post, Json, Router};
use localdyno::dag::execute_strategy_dag;
use localdyno::openai::{ChatCompletionRequest, ChatMessage, UpstreamClient, UpstreamEndpoint};
use localdyno::schema::{FrameCatalog, StrategyManifest};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::net::TcpListener;

async fn start_scripted_server(
    handler: impl Fn(Value) -> (u64, String) + Send + Sync + 'static,
) -> (String, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_c = calls.clone();
    let handler = Arc::new(handler);
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let calls = calls_c.clone();
            let handler = handler.clone();
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                let (delay_ms, text) = handler(body);
                if delay_ms > 0 {
                    tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                }
                Json(json!({
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": "scripted-mock",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": text },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": 20,
                        "completion_tokens": 40,
                        "total_tokens": 60
                    }
                }))
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}/v1"), calls)
}

fn test_req(prompt: &str) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: "scripted-mock".into(),
        messages: vec![ChatMessage::text("user", prompt)],
        temperature: Some(0.0),
        top_p: None,
        max_tokens: Some(8192),
        stream: Some(false),
        seed: Some(42),
        reasoning_effort: Some("low".into()),
        tools: None,
        tool_choice: None,
        extra: BTreeMap::new(),
    }
}

#[tokio::test]
async fn sandbox_exec_stdout_verify_grounds_blind_judge() {
    let (url, _) = start_scripted_server(|body| {
        let sys = body["messages"][0]["content"].as_str().unwrap_or("");
        if sys.contains("PYTHON_ORACLE") {
            (
                0,
                "Let's verify in Python:\n```python\nimport math\nprint(math.comb(10, 3) + 84)\n```\n".into(),
            )
        } else if sys.contains("CONCEPTUAL") {
            (0, "My mental guess is \\boxed{199}.".into())
        } else {
            let user = body["messages"][1]["content"].as_str().unwrap_or("");
            // Confirm the blind judge actually received the executed stdout `204`!
            if user.contains("PASSED") && user.contains("204") {
                (0, "Python verification proved \\boxed{204}.".into())
            } else {
                (0, "Missing sandbox output \\boxed{0}.".into())
            }
        }
    })
    .await;

    let manifest: StrategyManifest = serde_yaml::from_str(
        r#"
schema_version: localdyno-strategy-v1
id: test-sandbox-triad
version: 1.0.0
title: Test Triad
plain_summary: p
engineer_summary: e
slot: { layer: proxy_dag, model_class: universal, task_domain: olympiad_math, compute_tier: two_to_three_x }
authors: [{ name: T, github: t }]
dag:
  output: arbiter
  nodes:
    - id: conceptual
      op: chat_call
      system_prompt: "CONCEPTUAL"
      extract: { kind: boxed }
    - id: py_draft
      op: chat_call
      system_prompt: "PYTHON_ORACLE"
      extract: { kind: boxed }
    - id: py_oracle
      op: sandbox_exec
      input: py_draft
      mode: stdout_verify
      timeout_ms: 5000
      extract: { kind: boxed }
    - id: fanout
      op: parallel
      branches: [conceptual, py_oracle]
    - id: arbiter
      op: blind_judge
      when: branches_disagree
      candidates: [conceptual, py_oracle]
      system_prompt: "JUDGE"
      extract: { kind: boxed }
      fallback: py_oracle
"#,
    )
    .unwrap();

    let client = Arc::new(
        UpstreamClient::new(
            UpstreamEndpoint {
                base_url: url,
                model: Some("scripted-mock".into()),
                api_key: None,
                label: None,
            },
            None,
        )
        .unwrap(),
    );
    let res = execute_strategy_dag(&manifest, Arc::new(FrameCatalog::default()), client, &test_req("Compute"))
        .await
        .unwrap();
    assert_eq!(res.extracted_answer.as_deref(), Some("204"));
    assert!(
        res.nodes
            .iter()
            .any(|n| n.node_id == "py_oracle" && n.op == "sandbox_exec" && n.sandbox_passed == Some(true)),
        "expected sandbox_exec trace with sandbox_passed=true: {:?}",
        res.nodes
    );
}

#[tokio::test]
async fn parallel_early_cancel_on_sandbox_pass_ignores_failing_branch_and_aborts_slow_sibling() {
    let (url, _) = start_scripted_server(|body| {
        let sys = body["messages"][0]["content"].as_str().unwrap_or("");
        if sys.contains("FAST_BUGGY") {
            // Finishes immediately, but fails its own assertion -> MUST NOT trigger early_cancel!
            (0, "```python\nassert 1 == 2\n```".into())
        } else if sys.contains("PASSING") {
            // Finishes second and passes sandbox -> triggers early_cancel!
            (30, "```python\ndef solve(x):\n    return x * 2\nassert solve(21) == 42\n```".into())
        } else {
            // Slow sibling -> should be cancelled while in flight
            (2500, "```python\ndef solve(x):\n    return x + x\n```".into())
        }
    })
    .await;

    let manifest: StrategyManifest = serde_yaml::from_str(
        r#"
schema_version: localdyno-strategy-v1
id: test-p1-race
version: 1.0.0
title: Test P1 Race
plain_summary: p
engineer_summary: e
slot: { layer: proxy_dag, model_class: universal, task_domain: hard_coding, compute_tier: two_to_three_x }
authors: [{ name: T, github: t }]
dag:
  output: code_race
  nodes:
    - id: alg_a
      op: chat_call
      system_prompt: "FAST_BUGGY"
      extract: { kind: code_block }
    - id: alg_b
      op: chat_call
      system_prompt: "PASSING"
      extract: { kind: code_block }
    - id: alg_c
      op: chat_call
      system_prompt: "SLOW"
      extract: { kind: code_block }
    - id: verify_a
      op: sandbox_exec
      input: alg_a
      mode: unit_test_gate
      timeout_ms: 5000
      extract: { kind: code_block }
    - id: verify_b
      op: sandbox_exec
      input: alg_b
      mode: unit_test_gate
      timeout_ms: 5000
      extract: { kind: code_block }
    - id: verify_c
      op: sandbox_exec
      input: alg_c
      mode: unit_test_gate
      timeout_ms: 5000
      extract: { kind: code_block }
    - id: code_race
      op: parallel
      branches: [verify_a, verify_b, verify_c]
      early_cancel: { min_agree: 1, on_sandbox_pass: true }
"#,
    )
    .unwrap();

    let client = Arc::new(
        UpstreamClient::new(
            UpstreamEndpoint {
                base_url: url,
                model: Some("scripted-mock".into()),
                api_key: None,
                label: None,
            },
            None,
        )
        .unwrap(),
    );
    let res = execute_strategy_dag(&manifest, Arc::new(FrameCatalog::default()), client, &test_req("Solve"))
        .await
        .unwrap();
    assert!(
        res.content.contains("return x * 2"),
        "passing branch should win over fast buggy branch, got: {}",
        res.content
    );
    assert!(
        res.branches_cancelled >= 1,
        "slow branch should be cancelled early (branches_cancelled={})",
        res.branches_cancelled
    );
    assert!(
        res.wall_ms < 2000,
        "early cancel should finish well before the 2500ms slow branch (wall_ms={})",
        res.wall_ms
    );
}

#[tokio::test]
async fn detox_relay_skips_repair_when_fuzzer_passes_and_repairs_on_counterexample() {
    let (pass_url, pass_calls) = start_scripted_server(|body| {
        let sys = body["messages"][0]["content"].as_str().unwrap_or("");
        if sys.contains("SOLVER") {
            (0, "```python\ndef fast(n): return n * (n + 1) // 2\n```".into())
        } else {
            (0, "```python\nfor n in range(20): assert fast(n) == sum(range(n + 1))\n```".into())
        }
    })
    .await;

    let manifest: StrategyManifest = serde_yaml::from_str(
        r#"
schema_version: localdyno-strategy-v1
id: test-p2-fuzzer
version: 1.0.0
title: Test P2 Fuzzer
plain_summary: p
engineer_summary: e
slot: { layer: proxy_dag, model_class: universal, task_domain: hard_coding, compute_tier: multi_call_heavy }
authors: [{ name: T, github: t }]
dag:
  output: diff_repair
  nodes:
    - id: fast_sol
      op: chat_call
      system_prompt: "SOLVER"
      extract: { kind: code_block }
    - id: fuzzer_script
      op: detox_relay
      input: fast_sol
      system_prompt: "FUZZER"
      extract: { kind: code_block }
    - id: fuzz_exec
      op: sandbox_exec
      input: fast_sol
      test_node: fuzzer_script
      mode: unit_test_gate
      timeout_ms: 5000
      extract: { kind: code_block }
    - id: diff_repair
      op: detox_relay
      input: fuzz_exec
      strip_reasoning: false
      skip_if_input_passed: true
      system_prompt: "REPAIR"
      extract: { kind: code_block }
"#,
    )
    .unwrap();

    // Case 1: Fuzzer passes -> diff_repair is skipped (only 2 LLM calls: SOLVER + FUZZER)
    let client_pass = Arc::new(
        UpstreamClient::new(
            UpstreamEndpoint {
                base_url: pass_url,
                model: Some("scripted-mock".into()),
                api_key: None,
                label: None,
            },
            None,
        )
        .unwrap(),
    );
    let res_pass = execute_strategy_dag(
        &manifest,
        Arc::new(FrameCatalog::default()),
        client_pass,
        &test_req("Sum 0..n"),
    )
    .await
    .unwrap();
    assert_eq!(pass_calls.load(Ordering::SeqCst), 2, "repair call should be skipped on pass");
    assert!(res_pass.content.contains("n * (n + 1) // 2"));

    // Case 2: Fuzzer catches a bug -> diff_repair runs and sees the AssertionError!
    let (fail_url, fail_calls) = start_scripted_server(|body| {
        let sys = body["messages"][0]["content"].as_str().unwrap_or("");
        if sys.contains("SOLVER") {
            (0, "```python\ndef fast(n): return n * n // 2\n```".into())
        } else if sys.contains("FUZZER") {
            (0, "```python\nassert fast(3) == 6, f'counterexample n=3 got {fast(3)}'\n```".into())
        } else {
            let user = body["messages"][1]["content"].as_str().unwrap_or("");
            assert!(user.contains("counterexample n=3"), "repair prompt must contain fuzzer failure: {user}");
            (0, "```python\ndef fast(n): return n * (n + 1) // 2\n```".into())
        }
    })
    .await;
    let client_fail = Arc::new(
        UpstreamClient::new(
            UpstreamEndpoint {
                base_url: fail_url,
                model: Some("scripted-mock".into()),
                api_key: None,
                label: None,
            },
            None,
        )
        .unwrap(),
    );
    let res_fail = execute_strategy_dag(
        &manifest,
        Arc::new(FrameCatalog::default()),
        client_fail,
        &test_req("Sum 0..n"),
    )
    .await
    .unwrap();
    assert_eq!(fail_calls.load(Ordering::SeqCst), 3, "repair call must run when fuzzer finds bug");
    assert!(res_fail.content.contains("n * (n + 1) // 2"));
}

#[tokio::test]
async fn blind_judge_lazy_prefix_gate_skips_python_sandbox_when_en_zh_agree() {
    let (agree_url, agree_calls) = start_scripted_server(|body| {
        let sys = body["messages"][0]["content"].as_str().unwrap_or("");
        if sys.contains("EN") || sys.contains("ZH") {
            (0, "Both agree: \\boxed{42}.".into())
        } else {
            panic!("py_draft or arbiter must NOT be called when EN and ZH agree!");
        }
    })
    .await;

    let manifest: StrategyManifest = serde_yaml::from_str(
        r#"
schema_version: localdyno-strategy-v1
id: test-x2-lazy-gate
version: 1.0.0
title: Test X2 Lazy Gate
plain_summary: p
engineer_summary: e
slot: { layer: proxy_dag, model_class: universal, task_domain: general, compute_tier: two_to_three_x }
authors: [{ name: T, github: t }]
dag:
  output: arbiter
  nodes:
    - id: en_fwd
      op: chat_call
      system_prompt: "EN"
      extract: { kind: boxed }
    - id: zh_olympiad
      op: chat_call
      system_prompt: "ZH"
      extract: { kind: boxed }
    - id: en_zh_gate
      op: parallel
      branches: [en_fwd, zh_olympiad]
      early_cancel: { min_agree: 2 }
    - id: py_draft
      op: chat_call
      system_prompt: "PY"
      extract: { kind: boxed }
    - id: py_oracle
      op: sandbox_exec
      input: py_draft
      mode: stdout_verify
      timeout_ms: 5000
      extract: { kind: boxed }
    - id: arbiter
      op: blind_judge
      when: branches_disagree
      candidates: [en_fwd, zh_olympiad, py_oracle]
      system_prompt: "JUDGE"
      extract: { kind: boxed }
      fallback: en_fwd
"#,
    )
    .unwrap();

    let client = Arc::new(
        UpstreamClient::new(
            UpstreamEndpoint {
                base_url: agree_url,
                model: Some("scripted-mock".into()),
                api_key: None,
                label: None,
            },
            None,
        )
        .unwrap(),
    );
    let res = execute_strategy_dag(&manifest, Arc::new(FrameCatalog::default()), client, &test_req("Easy"))
        .await
        .unwrap();
    assert_eq!(res.extracted_answer.as_deref(), Some("42"));
    assert_eq!(agree_calls.load(Ordering::SeqCst), 2, "only EN + ZH should run on agreement");
}
