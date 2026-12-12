//! Smart-proxy hardening: the optional admin token, opt-in CORS, the sync source guard, and the
//! single-crunch admission lock.

use axum::http::HeaderValue;
use localdyno::openai::{parse_rig_spec, UpstreamClient};
use localdyno::proxy::{build_router, is_loopback_bind, parse_admin_token, parse_cors_origin, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::schema::ComputeTier;
use serde_json::json;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;

fn state() -> ProxyState {
    let (registry, report) = validate_and_load(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
    assert!(report.is_ok(), "{:?}", report.errors);
    // Nothing listens on port 9; none of these tests reach an upstream.
    let upstream = UpstreamClient::new(parse_rig_spec("http://127.0.0.1:9/v1", None, "primary").unwrap(), None).unwrap();
    ProxyState::new(Arc::new(registry), Arc::new(upstream), None, ComputeTier::TwoToThreeX)
}

async fn serve(state: ProxyState) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr: SocketAddr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn admin_routes_require_the_token_only_when_one_is_set() {
    let http = reqwest::Client::new();
    let open = serve(state()).await;
    assert_eq!(http.get(format!("{open}/dyno/events")).send().await.unwrap().status(), 200);

    let mut locked = state();
    locked.admin_token = Some("s3cret".into());
    let base = serve(locked).await;
    let events = || http.get(format!("{base}/dyno/events"));
    assert_eq!(events().send().await.unwrap().status(), 401);
    assert_eq!(events().bearer_auth("wrong").send().await.unwrap().status(), 401);
    assert_eq!(events().bearer_auth("s3cret").send().await.unwrap().status(), 200);
    assert_eq!(events().header("X-Dyno-Admin-Token", "s3cret").send().await.unwrap().status(), 200);
    for (path, body) in [
        ("/dyno/crunch", json!({})),
        ("/dyno/sync", json!({})),
        ("/dyno/override", json!({"domain": "science_mcq"})),
        ("/dyno/test", json!({})),
    ] {
        let resp = http.post(format!("{base}{path}")).json(&body).send().await.unwrap();
        assert_eq!(resp.status(), 401, "{path} must be admin-gated");
    }
    // Public read-only routes stay open.
    assert_eq!(http.get(format!("{base}/health")).send().await.unwrap().status(), 200);
    assert_eq!(http.get(format!("{base}/dyno/slots")).send().await.unwrap().status(), 200);
}

#[tokio::test]
async fn cors_is_off_unless_one_origin_is_allowed() {
    let http = reqwest::Client::new();
    let origin = "http://localhost:5173";
    let base = serve(state()).await;
    let resp = http.get(format!("{base}/health")).header("Origin", origin).send().await.unwrap();
    assert!(resp.headers().get("access-control-allow-origin").is_none());

    let mut st = state();
    st.cors_origin = Some(HeaderValue::from_static("http://localhost:5173"));
    let base = serve(st).await;
    let resp = http.get(format!("{base}/health")).header("Origin", origin).send().await.unwrap();
    assert_eq!(resp.headers().get("access-control-allow-origin").unwrap(), origin);
}

#[tokio::test]
async fn sync_refuses_hub_urls_other_than_the_configured_one() {
    let http = reqwest::Client::new();
    let mut st = state();
    st.hub_url = Some("https://hub.example/localdyno".into());
    let base = serve(st).await;
    let resp = http
        .post(format!("{base}/dyno/sync"))
        .json(&json!({ "hub_url": "http://attacker.invalid" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 403);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["hot_reloaded"], false);
}

#[tokio::test]
async fn a_second_crunch_is_refused_while_one_runs() {
    let st = state();
    let lock = st.crunch_lock.clone();
    let base = serve(st).await;
    let _running = lock.lock().await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/dyno/crunch"))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 409);
}

#[test]
fn loopback_binds_are_recognised() {
    for bind in ["127.0.0.1:8080", "[::1]:8080", "localhost:8080"] {
        assert!(is_loopback_bind(bind), "{bind}");
    }
    for bind in ["0.0.0.0:8080", "192.0.2.7:8080", "[::]:8080"] {
        assert!(!is_loopback_bind(bind), "{bind}");
    }
}

#[test]
fn blank_admin_tokens_are_rejected_not_silently_dropped() {
    assert_eq!(parse_admin_token(None).unwrap(), None);
    assert_eq!(parse_admin_token(Some("s3cret".into())).unwrap().as_deref(), Some("s3cret"));
    for blank in ["", "   ", "\t"] {
        assert!(parse_admin_token(Some(blank.into())).is_err(), "{blank:?}");
    }
}

#[test]
fn cors_origin_must_be_one_http_origin() {
    for ok in ["http://localhost:5173", "https://example.com", "http://127.0.0.1:8080"] {
        assert!(parse_cors_origin(ok).is_ok(), "{ok}");
    }
    for bad in ["*", " * ", "example.com", "ftp://example.com", "null", "http://", "https://a.com/path", "javascript:alert(1)"] {
        assert!(parse_cors_origin(bad).is_err(), "{bad}");
    }
}

#[tokio::test]
async fn lifetime_token_odometer_tracks_requests_and_persists_across_restarts() {
    let tmp = std::env::temp_dir().join(format!(
        "localdyno_odometer_integ_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mock_addr = localdyno::mock_server::start_mock_openai_server("Odometer-Mock-35B")
        .await
        .unwrap();
    let (registry, report) = validate_and_load(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
    assert!(report.is_ok(), "{:?}", report.errors);
    let upstream = UpstreamClient::new(
        parse_rig_spec(&format!("server-1=http://{mock_addr}/v1"), None, "primary").unwrap(),
        None,
    )
    .unwrap();
    let mut st = ProxyState::new(
        Arc::new(registry),
        Arc::new(upstream),
        None,
        ComputeTier::TwoToThreeX,
    );
    st.odometer = Arc::new(localdyno::odometer::TokenOdometer::load_for_state_dir(Some(
        &tmp,
    )));
    let base = serve(st).await;
    let http = reqwest::Client::new();

    // Send a passthrough request through the proxy
    let resp = http
        .post(format!("{base}/v1/chat/completions"))
        .header("x-dyno-bypass", "1")
        .json(&json!({
            "model": "Odometer-Mock-35B",
            "messages": [{"role": "user", "content": "Say hello."}],
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // Verify GET /dyno/odometer and GET /dyno/rig report the recorded tokens
    let odo: serde_json::Value = http
        .get(format!("{base}/dyno/odometer"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(odo["requests"], 1);
    assert!(odo["total_tokens"].as_u64().unwrap() > 0);
    assert!(odo["by_rig"]["server-1"]["requests"] == 1);
    assert!(odo["by_strategy"]["passthrough"]["requests"] == 1);

    let rig: serde_json::Value = http
        .get(format!("{base}/dyno/rig"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rig["odometer"]["requests"], 1);
    assert_eq!(rig["odometer"]["total_tokens"], odo["total_tokens"]);

    // Simulate restart: reload odometer from the same state_dir
    let reloaded = localdyno::odometer::TokenOdometer::load_for_state_dir(Some(&tmp)).snapshot();
    assert_eq!(reloaded.requests, 1);
    assert_eq!(reloaded.total_tokens, odo["total_tokens"].as_u64().unwrap());
    let _ = std::fs::remove_dir_all(&tmp);
}
