//! Wave 5 Integration Tests — Strictly Zero-Gold-Answer Formal Verifiers & Zero-FLOP Polisher
//! (`BLOCK8-N26` HM Unify, `BLOCK8-N38` CFG LL(1), `BLOCK8-N35` Hard SQL Window/CTE Live Guard,
//! `BLOCK8-N58` IPv4 VLSM CIDR, `BLOCK8-N36` SemVer CVE SAT, `BLOCK8-N53` Fencing-CAS/VClock,
//! and Tier-3 Zero-FLOP Polisher -> Selective Witness Escalation).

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

async fn spawn_wave5_proxy(app: Router) -> (std::net::SocketAddr, reqwest::Client) {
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
async fn wave5_live_sql_guard_repairs_last_value_frame_trap_and_formal_endpoint_covers_all_tiers() {
    let sql_calls = Arc::new(AtomicUsize::new(0));
    let sc = sql_calls.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let sc = sc.clone();
            async move {
                let raw = body.to_string();
                let n = sc.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    // Turn 1 emits the classic LAST_VALUE default frame-end bug!
                    return Json(json!({
                        "id": "sql-1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "```sql\nSELECT grp, LAST_VALUE(price) OVER (PARTITION BY grp ORDER BY ts) AS final_price FROM sales;\n```"
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50 }
                    }));
                }
                assert!(
                    raw.contains("UNBOUNDED FOLLOWING"),
                    "repair turn must include exact N35 window-frame witness: {raw}"
                );
                Json(json!({
                    "id": "sql-2",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "DeepSeek-V4.1-Flash",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "```sql\nSELECT grp, LAST_VALUE(price) OVER (PARTITION BY grp ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS final_price FROM sales;\n```"
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75 }
                }))
            }
        }),
    );

    let (addr, http) = spawn_wave5_proxy(app).await;
    let base = format!("http://{addr}");

    // 1. Live SQL proxy guard catches LAST_VALUE bug and auto-repairs in 1 bounded turn!
    let r_sql = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{
                "role": "user",
                "content": "Write a SQL query over `CREATE TABLE sales (grp TEXT, ts INT, price INT);` to compute the final price per group using LAST_VALUE."
            }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        r_sql
            .headers()
            .get("x-localdyno-formal-verify")
            .and_then(|v| v.to_str().ok()),
        Some("sql_repaired")
    );
    let v_sql: Value = r_sql.json().await.unwrap();
    assert!(v_sql["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .contains("UNBOUNDED FOLLOWING"));
    assert_eq!(sql_calls.load(Ordering::SeqCst), 2);

    // 2. `/dyno/verify/formal` endpoint covers Tier 1 (N26, N38), Tier 2 (N58, N36, N53), & Tier 3 Polish!
    let hm: Value = http
        .post(format!("{base}/dyno/verify/formal"))
        .json(&json!({
            "verifier": "hm_unify",
            "payload": {
                "equations": ["List<a> = List<Int>", "a -> b = Int -> String"],
                "substitution": { "a": "Int", "b": "String" }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hm["result"]["passed"], true);

    let ll1: Value = http
        .post(format!("{base}/dyno/verify/formal"))
        .json(&json!({
            "verifier": "cfg_ll1",
            "payload": {
                "original_grammar": "E -> E + id | id",
                "candidate_grammar": "E -> id Ep\nEp -> + id Ep | eps"
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ll1["result"]["passed"], true);

    let vlsm: Value = http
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
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(vlsm["result"]["passed"], true);

    let semver: Value = http
        .post(format!("{base}/dyno/verify/formal"))
        .json(&json!({
            "verifier": "semver_sat",
            "payload": {
                "constraints": { "serde": ["^1.0.100"] },
                "cve_bans": { "serde": [">=1.0.100, <1.0.120"] },
                "lockfile": { "serde": "1.0.115" }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(semver["result"]["passed"], false);
    assert!(semver["result"]["witness"]
        .as_str()
        .unwrap()
        .contains("CVE"));

    let vclock: Value = http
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
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(vclock["result"]["passed"], true);

    let polish: Value = http
        .post(format!("{base}/dyno/verify/formal"))
        .json(&json!({
            "verifier": "constraint_polish",
            "payload": {
                "problem": "graph_coloring",
                "num_vertices": 3,
                "k": 3,
                "edges": [[0, 1], [1, 2], [0, 2]],
                "colors": [0, 0, 2]
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(polish["result"]["status"], "polished_pass");
    assert_eq!(polish["result"]["polish_steps"], 1);
}

#[tokio::test]
async fn wave5_live_sql_guard_rejects_non_sql_sorry_repair_and_preserves_original_sql() {
    let calls = Arc::new(AtomicUsize::new(0));
    let c = calls.clone();

    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(_body): Json<Value>| {
            let c = c.clone();
            async move {
                let n = c.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    Json(json!({
                        "id": "sql-orig",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "```sql\nSELECT grp, LAST_VALUE(price) OVER (PARTITION BY grp ORDER BY ts) FROM sales;\n```"
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35 }
                    }))
                } else {
                    // Adversarial P1-14: repair returns plain non-SQL refusal ("Sorry"), which
                    // returns FormalStatus::NotApplicable — proxy MUST reject it and keep original!
                    Json(json!({
                        "id": "sql-refusal",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "DeepSeek-V4.1-Flash",
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Sorry, I cannot rewrite that right now."
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 30, "completion_tokens": 8, "total_tokens": 38 }
                    }))
                }
            }
        }),
    );

    let (addr, http) = spawn_wave5_proxy(app).await;
    let base = format!("http://{addr}");

    let r = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "DeepSeek-V4.1-Flash",
            "messages": [{
                "role": "user",
                "content": "Write a SQL query over `CREATE TABLE sales (grp TEXT, ts INT, price INT);` to compute the final price per group using LAST_VALUE."
            }],
            "stream": false
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(
        r.headers()
            .get("x-localdyno-formal-verify")
            .and_then(|v| v.to_str().ok()),
        Some("sql_flagged"),
        "non-SQL 'Sorry' repair must NEVER overwrite original SQL or report sql_repaired!"
    );
    let body: Value = r.json().await.unwrap();
    let content = body["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(
        content.contains("LAST_VALUE(price)"),
        "original SQL must be preserved when repair fails strict Pass check: {content}"
    );
}
