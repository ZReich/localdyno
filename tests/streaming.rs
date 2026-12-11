//! End-to-end streaming behaviour of the smart proxy against the zero-GPU mock upstream:
//! incremental delivery, tool-call survival, buffering of judged strategies, upstream errors,
//! and cancellation when the downstream client disconnects.

use futures_util::StreamExt;
use localdyno::mock_server::{
    start_mock_openai_server, DELAY_CHUNK_GAP, DELAY_CHUNK_MARKER, HANG_CHUNK_MARKER,
    TOOL_CALL_MARKER,
};
use localdyno::openai::{UpstreamClient, UpstreamEndpoint};
use localdyno::proxy::{build_router, ProxyState};
use localdyno::registry::validate_and_load;
use localdyno::schema::ComputeTier;
use localdyno::sse::{probe_sse_timing, tool_calls_from_sse};
use serde_json::{json, Value};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

const SINGLE_CALL_STRATEGY: &str = "wild-k1-mistake-playbook-kill";
const JUDGED_STRATEGY: &str = "wild-a6-ortho-triad";
const TOOL_STRATEGY: &str = "wild-g1-same-ctx-check";

async fn serve(app: axum::Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    addr
}

/// Starts a proxy in front of `upstream_url`; returns the proxy address.
async fn spawn_proxy(upstream_url: String) -> SocketAddr {
    let (registry, report) = validate_and_load(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
    assert!(report.is_ok(), "{:?}", report.errors);
    let upstream = UpstreamClient::new(
        UpstreamEndpoint {
            base_url: upstream_url,
            model: Some("Mock-Local-35B".into()),
            api_key: None,
            label: None,
        },
        None,
    )
    .unwrap();
    let state = ProxyState::new(
        Arc::new(registry),
        Arc::new(upstream),
        None,
        ComputeTier::TwoToThreeX,
    );
    serve(build_router(state)).await
}

/// Mock upstream + proxy. Returns `(proxy, mock)` addresses.
async fn spawn_stack() -> (SocketAddr, SocketAddr) {
    let mock = start_mock_openai_server("Mock-Local-35B").await.unwrap();
    (spawn_proxy(format!("http://{mock}/v1")).await, mock)
}

fn chat(
    http: &reqwest::Client,
    proxy: SocketAddr,
    route: (&str, &str),
    prompt: String,
    stream: bool,
) -> reqwest::RequestBuilder {
    http.post(format!("http://{proxy}/v1/chat/completions"))
        .header(route.0, route.1)
        .json(&json!({
            "model": "Mock-Local-35B",
            "stream": stream,
            "messages": [{ "role": "user", "content": prompt }]
        }))
}

fn stream_mode(resp: &reqwest::Response) -> String {
    resp.headers()
        .get("x-dyno-stream")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string()
}

#[tokio::test]
async fn first_chunk_reaches_client_before_second_is_sent() {
    let (proxy, _) = spawn_stack().await;
    let http = reqwest::Client::new();
    for route in [("x-dyno-bypass", "1"), ("x-dyno-strategy", SINGLE_CALL_STRATEGY)] {
        let started = Instant::now();
        let resp = chat(&http, proxy, route, format!("{DELAY_CHUNK_MARKER} go"), true)
            .send()
            .await
            .unwrap();
        assert_eq!(stream_mode(&resp), "live", "{route:?}");
        let timing = probe_sse_timing(resp, started, "FIRST_CHUNK", "SECOND_CHUNK")
            .await
            .unwrap();
        assert!(
            timing.first_marker < Duration::from_millis(180),
            "{route:?}: first chunk took {:?}",
            timing.first_marker
        );
        assert!(
            timing.total >= Duration::from_millis(240),
            "{route:?}: stream finished in {:?}, before the upstream's {DELAY_CHUNK_GAP:?} gap",
            timing.total
        );
        // The closing chunk carries usage because live streams cannot put totals in headers.
        assert!(timing.body.contains("\"completion_tokens\":8"), "{}", timing.body);
        assert!(timing.body.contains("\"finish_reason\":\"stop\""));
    }
}

#[tokio::test]
async fn tool_calls_survive_live_buffered_and_json_responses() {
    let (proxy, _) = spawn_stack().await;
    let http = reqwest::Client::new();
    let prompt = || format!("{TOOL_CALL_MARKER} what is the weather");
    let assert_call = |call: &Value, ctx: &str| {
        assert_eq!(call["id"], "call_mock_1", "{ctx}");
        assert_eq!(call["function"]["name"], "get_weather", "{ctx}");
        assert_eq!(call["function"]["arguments"], "{\"city\":\"Austin\"}", "{ctx}");
    };

    for (route, mode) in [
        (("x-dyno-bypass", "1"), "live"),
        (("x-dyno-strategy", SINGLE_CALL_STRATEGY), "live"),
        (("x-dyno-strategy", TOOL_STRATEGY), "buffered"),
    ] {
        let resp = chat(&http, proxy, route, prompt(), true).send().await.unwrap();
        assert_eq!(stream_mode(&resp), mode, "{route:?}");
        let body = resp.text().await.unwrap();
        let calls = tool_calls_from_sse(&body);
        assert_eq!(calls.len(), 1, "{route:?}: {body}");
        assert_call(&calls[0], &body);
        assert!(body.contains("\"finish_reason\":\"tool_calls\""), "{body}");
    }

    // Non-streaming clients get the fragments merged into one complete call.
    let json_body: Value = chat(&http, proxy, ("x-dyno-bypass", "1"), prompt(), false)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let calls = json_body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("tool_calls array");
    assert_eq!(calls.len(), 1);
    assert_call(&calls[0], &json_body.to_string());
}

#[tokio::test]
async fn judged_strategies_stay_buffered_until_a_winner_exists() {
    let (proxy, _) = spawn_stack().await;
    let http = reqwest::Client::new();
    let prompt = "Which activity of DNA polymerase corrects mismatched bases? A) 5'->3' B) 3'->5' exonuclease C) helicase D) ligase";
    let resp = chat(&http, proxy, ("x-dyno-strategy", JUDGED_STRATEGY), prompt.into(), true)
        .send()
        .await
        .unwrap();
    assert_eq!(stream_mode(&resp), "buffered");
    assert!(resp.headers().contains_key("x-dyno-tokens"));
    let body = resp.text().await.unwrap();
    assert!(body.contains("ANSWER: B") && body.contains("[DONE]"), "{body}");
}

#[tokio::test]
async fn client_disconnect_cancels_the_upstream_request() {
    let (proxy, mock) = spawn_stack().await;
    let http = reqwest::Client::new();
    let aborted = || async {
        let stats: Value = reqwest::get(format!("http://{mock}/mock/stats"))
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        stats["aborted_streams"].as_u64().unwrap()
    };

    for route in [("x-dyno-bypass", "1"), ("x-dyno-strategy", SINGLE_CALL_STRATEGY)] {
        let before = aborted().await;
        let resp = chat(&http, proxy, route, format!("{HANG_CHUNK_MARKER} go"), true)
            .send()
            .await
            .unwrap();
        let mut chunks = resp.bytes_stream();
        let mut seen = String::new();
        while !seen.contains("FIRST_CHUNK") {
            let chunk = chunks.next().await.expect("stream open").unwrap();
            seen.push_str(&String::from_utf8_lossy(&chunk));
        }
        // Walk away mid-stream: the upstream is parked for 30 s before its next chunk.
        drop(chunks);

        let deadline = Instant::now() + Duration::from_secs(5);
        while aborted().await == before {
            assert!(
                Instant::now() < deadline,
                "{route:?}: upstream stream was never cancelled after the client disconnected"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }
}

#[tokio::test]
async fn upstream_failure_before_first_byte_is_a_502_not_an_empty_stream() {
    let failing = serve(axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(|| async { (axum::http::StatusCode::INTERNAL_SERVER_ERROR, "boom") }),
    ))
    .await;
    let proxy = spawn_proxy(format!("http://{failing}/v1")).await;
    let http = reqwest::Client::new();
    for route in [("x-dyno-bypass", "1"), ("x-dyno-strategy", SINGLE_CALL_STRATEGY)] {
        let resp = chat(&http, proxy, route, "hello".into(), true).send().await.unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::BAD_GATEWAY, "{route:?}");
        let body: Value = resp.json().await.unwrap();
        assert!(body["error"]["message"].as_str().unwrap().contains("500"), "{body}");
    }
}

#[tokio::test]
async fn dyno_card_endpoint_serves_svg() {
    let (proxy, _) = spawn_stack().await;
    for path in ["wild-a6-ortho-triad", "wild-a6-ortho-triad.svg"] {
        let resp = reqwest::get(format!("http://{proxy}/dyno/card/{path}")).await.unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let content_type = resp.headers()["content-type"].to_str().unwrap().to_string();
        assert!(content_type.starts_with("image/svg+xml"), "{content_type}");
        let svg = resp.text().await.unwrap();
        assert!(svg.starts_with("<svg") && svg.contains("WILD-A6") && svg.contains("+6.1"));
    }
    let missing = reqwest::get(format!("http://{proxy}/dyno/card/no-such-strategy")).await.unwrap();
    assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);
}
