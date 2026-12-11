//! N-rig clusters against zero-GPU mock upstreams: the `/dyno/rig` snapshot, the merged
//! `/v1/models` listing, and chat requests routed straight to one named rig.

use localdyno::mock_server::start_mock_openai_server;
use localdyno::openai::{parse_rig_spec, UpstreamClient};
use localdyno::proxy::{build_router, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::schema::ComputeTier;
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

const PRIMARY_MODEL: &str = "GLM-5.3-Flash-Mock";
const SPARK1_MODEL: &str = "Qwen4-35B-A3B-Mock";
const SPARK2_MODEL: &str = "Inkling-2-Mini-Mock";

struct Cluster {
    proxy: SocketAddr,
    /// Mock upstream addresses in rig order: server-1, spark-1, spark-2.
    mocks: Vec<SocketAddr>,
    http: reqwest::Client,
}

/// A local port with nothing listening on it.
async fn dead_url() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);
    format!("http://{addr}/v1")
}

async fn spawn_proxy(upstream: UpstreamClient) -> SocketAddr {
    let (registry, report) = validate_and_load(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
    assert!(report.is_ok(), "{:?}", report.errors);
    let state = ProxyState::new(Arc::new(registry), Arc::new(upstream), None, ComputeTier::TwoToThreeX);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    addr
}

/// server-1 (GLM) + spark-1 (Qwen) + spark-2 (Inkling), plus an optional fourth rig that is offline.
/// Rig models are left unpinned, the way real `--rig LABEL=URL` rigs are.
async fn spawn_cluster(with_offline_rig: bool) -> Cluster {
    let mut mocks = Vec::new();
    for model in [PRIMARY_MODEL, SPARK1_MODEL, SPARK2_MODEL] {
        mocks.push(start_mock_openai_server(model).await.unwrap());
    }
    let rig = |label: &str, addr: SocketAddr| {
        parse_rig_spec(&format!("{label}=http://{addr}/v1"), None, "unused").unwrap()
    };
    let mut extra = vec![rig("spark-2", mocks[2])];
    if with_offline_rig {
        extra.push(parse_rig_spec(&dead_url().await, None, "rig-4").unwrap());
    }
    let upstream =
        UpstreamClient::new_multi(rig("server-1", mocks[0]), Some(rig("spark-1", mocks[1])), extra).unwrap();
    Cluster {
        proxy: spawn_proxy(upstream).await,
        mocks,
        http: reqwest::Client::new(),
    }
}

impl Cluster {
    async fn get(&self, path: &str) -> Value {
        let resp = self.http.get(format!("http://{}{path}", self.proxy)).send().await.unwrap();
        assert!(resp.status().is_success(), "{path} -> {}", resp.status());
        resp.json().await.unwrap()
    }

    async fn model_ids(&self) -> Vec<String> {
        self.get("/v1/models").await["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap().to_string())
            .collect()
    }

    fn chat(&self, model: &str, stream: bool) -> reqwest::RequestBuilder {
        self.http
            .post(format!("http://{}/v1/chat/completions", self.proxy))
            .json(&json!({
                "model": model,
                "stream": stream,
                "messages": [{ "role": "user", "content": "Say hello." }]
            }))
    }

    /// Chat streams each mock rig has served so far, in rig order.
    async fn served(&self) -> Vec<u64> {
        let mut counts = Vec::new();
        for mock in &self.mocks {
            let stats: Value = self
                .http
                .get(format!("http://{mock}/mock/stats"))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            counts.push(stats["completed_streams"].as_u64().unwrap());
        }
        counts
    }
}

#[tokio::test]
async fn rig_snapshot_reports_every_rig_and_keeps_the_dual_rig_fields() {
    let cluster = spawn_cluster(true).await;
    let snap = cluster.get("/dyno/rig").await;

    assert_eq!(snap["total_rig_count"], 4);
    assert_eq!(snap["connected_rig_count"], 3);
    assert_eq!(snap["multi_rig_active"], true);
    assert_eq!(snap["dual_rig_active"], true);
    assert_eq!(snap["effective_model_class"], "dual_rig_heterogeneous");
    assert_eq!(snap["connected_families"], json!(["glm", "inkling", "qwen"]));

    let rigs = snap["rigs"].as_array().unwrap();
    let column = |key: &str| rigs.iter().map(|r| r[key].clone()).collect::<Vec<_>>();
    assert_eq!(column("role"), [json!("primary"), json!("secondary"), json!("rig-3"), json!("rig-4")]);
    assert_eq!(column("label"), [json!("server-1"), json!("spark-1"), json!("spark-2"), json!("rig-4")]);
    assert_eq!(column("connected"), [json!(true), json!(true), json!(true), json!(false)]);
    assert_eq!(
        column("active_model"),
        [json!(PRIMARY_MODEL), json!(SPARK1_MODEL), json!(SPARK2_MODEL), Value::Null]
    );
    assert_eq!(column("model_family"), [json!("glm"), json!("qwen"), json!("inkling"), Value::Null]);
    assert!(rigs[3]["error"].is_string());

    // The pre-existing two-rig fields are the same objects as rigs[0] / rigs[1].
    assert_eq!(snap["primary"], rigs[0]);
    assert_eq!(snap["secondary"], rigs[1]);
    assert_eq!(snap["pairings"].as_array().unwrap().len(), 6);
}

#[tokio::test]
async fn single_rig_snapshot_is_not_multi_rig() {
    let mock = start_mock_openai_server(PRIMARY_MODEL).await.unwrap();
    let upstream =
        UpstreamClient::new(parse_rig_spec(&format!("http://{mock}/v1"), None, "primary").unwrap(), None).unwrap();
    let proxy = spawn_proxy(upstream).await;
    let snap: Value = reqwest::get(format!("http://{proxy}/dyno/rig")).await.unwrap().json().await.unwrap();

    assert_eq!(snap["total_rig_count"], 1);
    assert_eq!(snap["connected_rig_count"], 1);
    assert_eq!(snap["multi_rig_active"], false);
    assert_eq!(snap["dual_rig_active"], false);
    assert_eq!(snap["secondary"], Value::Null);
    assert_eq!(snap["rigs"].as_array().unwrap().len(), 1);
    assert_eq!(snap["rigs"][0], snap["primary"]);
}

#[tokio::test]
async fn models_listing_merges_all_rigs_and_survives_an_offline_one() {
    let cluster = spawn_cluster(true).await;
    let ids = cluster.model_ids().await;

    assert_eq!(&ids[..3], [PRIMARY_MODEL, SPARK1_MODEL, SPARK2_MODEL]);
    for model in [PRIMARY_MODEL, SPARK1_MODEL, SPARK2_MODEL] {
        assert_eq!(ids.iter().filter(|id| id.as_str() == model).count(), 1, "{model} listed once");
    }
    // Strategy aliases still hang off the primary rig's model.
    assert!(ids[3..].iter().all(|id| id.starts_with(&format!("{PRIMARY_MODEL}@"))));
    assert!(ids.len() > 3);
}

#[tokio::test]
async fn rigs_serving_the_same_model_are_listed_once() {
    let mock = start_mock_openai_server(PRIMARY_MODEL).await.unwrap();
    let rig = |label: &str| parse_rig_spec(&format!("{label}=http://{mock}/v1"), None, "unused").unwrap();
    let upstream = UpstreamClient::new_multi(rig("a"), Some(rig("b")), vec![rig("c")]).unwrap();
    let proxy = spawn_proxy(upstream).await;
    let listing: Value = reqwest::get(format!("http://{proxy}/v1/models")).await.unwrap().json().await.unwrap();
    let plain: Vec<&str> = listing["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["id"].as_str())
        .filter(|id| !id.contains('@'))
        .collect();
    assert_eq!(plain, [PRIMARY_MODEL]);
}

#[tokio::test]
async fn a_model_only_one_rig_serves_is_routed_to_that_rig() {
    let cluster = spawn_cluster(false).await;

    // Before any probe the proxy has no model → rig index: everything goes to the primary, as before.
    let resp = cluster.chat(SPARK2_MODEL, false).send().await.unwrap();
    assert!(resp.status().is_success());
    assert_eq!(cluster.served().await, [1, 0, 0]);

    cluster.model_ids().await;

    let resp = cluster.chat(SPARK2_MODEL, false).send().await.unwrap();
    assert!(resp.status().is_success());
    assert_eq!(resp.headers()["x-dyno-rig"], "rig-3");
    assert_eq!(resp.headers()["x-dyno-strategy"], "passthrough");
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["model"], SPARK2_MODEL);
    assert_eq!(cluster.served().await, [1, 0, 1]);

    let resp = cluster.chat(SPARK1_MODEL, false).send().await.unwrap();
    assert_eq!(resp.headers()["x-dyno-rig"], "secondary");
    assert_eq!(cluster.served().await, [1, 1, 1]);

    // The primary's own model keeps its normal routing and never carries the rig header.
    let resp = cluster.chat(PRIMARY_MODEL, false).send().await.unwrap();
    assert!(resp.status().is_success());
    assert!(resp.headers().get("x-dyno-rig").is_none());
    assert_eq!(cluster.served().await[1..], [1, 1]);
}

#[tokio::test]
async fn the_rig_probe_also_teaches_the_proxy_which_rig_serves_a_model() {
    let cluster = spawn_cluster(false).await;
    cluster.get("/dyno/rig").await;
    let resp = cluster.chat(SPARK2_MODEL, false).send().await.unwrap();
    assert_eq!(resp.headers()["x-dyno-rig"], "rig-3");
    assert_eq!(cluster.served().await, [0, 0, 1]);
}

#[tokio::test]
async fn rig_header_targets_a_rig_by_label_role_or_number() {
    let cluster = spawn_cluster(false).await;
    for (target, expect_role, expect_served) in [
        ("spark-2", "rig-3", [0, 0, 1]),
        ("SPARK-1", "secondary", [0, 1, 1]),
        ("rig-3", "rig-3", [0, 1, 2]),
        ("primary", "primary", [1, 1, 2]),
    ] {
        let resp = cluster.chat("any-model", false).header("x-dyno-rig", target).send().await.unwrap();
        assert!(resp.status().is_success(), "{target}");
        assert_eq!(resp.headers()["x-dyno-rig"], expect_role, "{target}");
        assert_eq!(cluster.served().await, expect_served, "{target}");
    }
}

#[tokio::test]
async fn rig_header_streams_from_the_targeted_rig() {
    let cluster = spawn_cluster(false).await;
    let resp = cluster.chat("any-model", true).header("x-dyno-rig", "spark-2").send().await.unwrap();
    assert!(resp.status().is_success());
    assert_eq!(resp.headers()["x-dyno-stream"], "live");
    let body = resp.text().await.unwrap();
    assert!(body.contains("[DONE]"), "{body}");
    assert_eq!(cluster.served().await, [0, 0, 1]);
}

#[tokio::test]
async fn bad_rig_targets_are_rejected_before_any_upstream_call() {
    let cluster = spawn_cluster(false).await;

    let resp = cluster.chat("any-model", false).header("x-dyno-rig", "spark-9").send().await.unwrap();
    assert_eq!(resp.status(), 400);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "invalid_rig_target");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("spark-9") && message.contains("server-1, spark-1, spark-2"), "{message}");

    let resp = cluster
        .chat("any-model", false)
        .header("x-dyno-rig", "spark-2")
        .header("x-dyno-strategy", "wild-k1-mistake-playbook-kill")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    assert_eq!(cluster.served().await, [0, 0, 0]);
}

#[tokio::test]
async fn an_explicit_strategy_still_runs_on_the_primary_for_a_rig_only_model() {
    let cluster = spawn_cluster(false).await;
    cluster.model_ids().await;
    let resp = cluster
        .chat(&format!("{SPARK2_MODEL}@wild-k1-mistake-playbook-kill"), false)
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success());
    assert_eq!(resp.headers()["x-dyno-strategy"], "wild-k1-mistake-playbook-kill");
    assert!(resp.headers().get("x-dyno-rig").is_none());
    let served = cluster.served().await;
    assert!(served[0] >= 1 && served[2] == 0, "{served:?}");
}
