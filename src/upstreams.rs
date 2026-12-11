//! Turns `--upstream` / `--secondary` / `--rig` arguments (CLI and MCP) into one `UpstreamClient`,
//! spinning up a built-in mock SSE server for every rig whose URL is `mock`.

use crate::mock_server::start_mock_openai_server;
use crate::openai::{parse_rig_spec, UpstreamClient, UpstreamEndpoint};
use anyhow::Result;

/// Raw rig arguments exactly as the user gave them.
#[derive(Debug, Clone, Default)]
pub struct RigArgs {
    /// Primary rig: `URL`, `LABEL=URL`, or `mock`.
    pub upstream: String,
    pub model: Option<String>,
    pub secondary: Option<String>,
    pub secondary_model: Option<String>,
    /// Additional rigs, each `URL`, `LABEL=URL`, or `LABEL=mock`.
    pub rigs: Vec<String>,
    /// Bearer key for the primary rig.
    pub api_key: Option<String>,
    /// Also send `api_key` to the secondary and extra rigs. Off by default: separately
    /// administered rigs never receive the primary's credentials unless the operator opts in.
    pub share_api_key: bool,
}

/// Distinct model name for the mock server standing in for rig number `rig_number` (1-based).
fn default_mock_model(rig_number: usize) -> String {
    match rig_number {
        1 => "Inkling-2-Small-594B-Mock".into(),
        2 => "Qwen4-35B-A3B-Mock".into(),
        3 => "Inkling-2-Mini-Mock".into(),
        4 => "GLM-5.3-Flash-Mock".into(),
        n => format!("Mock-Rig-{n}-35B"),
    }
}

fn is_mock(ep: &UpstreamEndpoint) -> bool {
    ep.base_url.eq_ignore_ascii_case("mock")
}

async fn start_if_mock(mut ep: UpstreamEndpoint, rig_number: usize) -> Result<UpstreamEndpoint> {
    if is_mock(&ep) {
        let name = ep.model.take().unwrap_or_else(|| default_mock_model(rig_number));
        let addr = start_mock_openai_server(&name).await?;
        ep.base_url = format!("http://{addr}/v1");
        ep.model = Some(name);
    }
    Ok(ep)
}

/// Resolves every rig into a ready `UpstreamClient`.
///
/// Rig 1 is `--upstream`. Rig 2 (`secondary`, the slot dual-rig strategies use) is `--secondary`,
/// else the first `--rig`, else a mock when the primary is `mock`. Every remaining `--rig` becomes
/// rig 3, 4, ... in `extra_rigs`.
pub async fn build_upstream_endpoints(args: RigArgs) -> Result<UpstreamClient> {
    let mut primary = parse_rig_spec(&args.upstream, args.api_key.clone(), "primary")?;
    let rig_key = args.api_key.clone().filter(|_| args.share_api_key);
    primary.model = args.model;
    let primary_is_mock = is_mock(&primary);

    let mut rig_specs = args.rigs.into_iter();
    let secondary_spec = match args.secondary {
        Some(url) => Some((url, "secondary")),
        None => match rig_specs.next() {
            Some(spec) => Some((spec, "rig-2")),
            None if primary_is_mock => Some(("mock".to_string(), "secondary")),
            None => None,
        },
    };

    let primary = start_if_mock(primary, 1).await?;
    let secondary = match secondary_spec {
        Some((spec, fallback_label)) => {
            let mut ep = parse_rig_spec(&spec, rig_key.clone(), fallback_label)?;
            ep.model = args.secondary_model;
            Some(start_if_mock(ep, 2).await?)
        }
        None => None,
    };
    let mut extra_rigs = Vec::new();
    for (i, spec) in rig_specs.enumerate() {
        let rig_number = i + 3;
        let ep = parse_rig_spec(&spec, rig_key.clone(), &format!("rig-{rig_number}"))?;
        extra_rigs.push(start_if_mock(ep, rig_number).await?);
    }
    UpstreamClient::new_multi(primary, secondary, extra_rigs)
}

/// One-line roster of every attached rig, e.g. `server-1=http://127.0.0.1:8890/v1 · spark-1=...`.
pub fn rig_roster(client: &UpstreamClient) -> String {
    client
        .all_endpoints()
        .into_iter()
        .map(|(role, ep)| format!("{}={}", ep.label.as_deref().unwrap_or(&role), ep.base_url))
        .collect::<Vec<_>>()
        .join(" · ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(upstream: &str, rigs: &[&str]) -> RigArgs {
        RigArgs {
            upstream: upstream.into(),
            rigs: rigs.iter().map(|r| r.to_string()).collect(),
            ..RigArgs::default()
        }
    }

    #[tokio::test]
    async fn single_real_upstream_stays_single_rig() {
        let client = build_upstream_endpoints(args("http://127.0.0.1:8890/v1", &[])).await.unwrap();
        assert!(client.secondary.is_none() && client.extra_rigs.is_empty());
        assert_eq!(client.primary.label.as_deref(), Some("primary"));
        assert!(client.primary.model.is_none());
    }

    #[tokio::test]
    async fn bare_mock_keeps_its_automatic_mock_secondary() {
        let client = build_upstream_endpoints(args("mock", &[])).await.unwrap();
        assert_eq!(client.primary.model.as_deref(), Some("Inkling-2-Small-594B-Mock"));
        let secondary = client.secondary.as_ref().unwrap();
        assert_eq!(secondary.model.as_deref(), Some("Qwen4-35B-A3B-Mock"));
        assert!(secondary.base_url.starts_with("http://127.0.0.1:"));
        assert!(client.extra_rigs.is_empty());
    }

    #[tokio::test]
    async fn first_rig_fills_the_secondary_slot() {
        let client = build_upstream_endpoints(args(
            "server-1=http://127.0.0.1:8890/v1",
            &["spark-1=http://127.0.0.1:8895/v1", "http://127.0.0.1:8896/v1"],
        ))
        .await
        .unwrap();
        assert_eq!(client.primary.label.as_deref(), Some("server-1"));
        assert_eq!(client.primary.base_url, "http://127.0.0.1:8890/v1");
        assert_eq!(client.secondary.as_ref().unwrap().label.as_deref(), Some("spark-1"));
        assert_eq!(client.extra_rigs.len(), 1);
        assert_eq!(client.extra_rigs[0].label.as_deref(), Some("rig-3"));
        assert_eq!(
            rig_roster(&client),
            "server-1=http://127.0.0.1:8890/v1 · spark-1=http://127.0.0.1:8895/v1 · rig-3=http://127.0.0.1:8896/v1"
        );
    }

    #[tokio::test]
    async fn explicit_secondary_pushes_every_rig_to_extras() {
        let client = build_upstream_endpoints(RigArgs {
            secondary: Some("http://127.0.0.1:8895/v1".into()),
            secondary_model: Some("Qwen4-35B-A3B".into()),
            api_key: Some("k".into()),
            share_api_key: true,
            ..args("http://127.0.0.1:8890/v1", &["http://127.0.0.1:8896/v1", "gpu-4=http://127.0.0.1:8897/v1"])
        })
        .await
        .unwrap();
        let secondary = client.secondary.as_ref().unwrap();
        assert_eq!(secondary.label.as_deref(), Some("secondary"));
        assert_eq!(secondary.model.as_deref(), Some("Qwen4-35B-A3B"));
        let labels: Vec<_> = client.extra_rigs.iter().map(|e| e.label.clone().unwrap()).collect();
        assert_eq!(labels, ["rig-3", "gpu-4"]);
        assert!(client.all_endpoints().iter().all(|(_, ep)| ep.api_key.as_deref() == Some("k")));
    }

    #[tokio::test]
    async fn api_key_stays_on_the_primary_unless_shared() {
        let client = build_upstream_endpoints(RigArgs {
            secondary: Some("http://127.0.0.1:8895/v1".into()),
            api_key: Some("k".into()),
            ..args("http://127.0.0.1:8890/v1", &["http://127.0.0.1:8896/v1"])
        })
        .await
        .unwrap();
        assert_eq!(client.primary.api_key.as_deref(), Some("k"));
        assert!(client.secondary.as_ref().unwrap().api_key.is_none());
        assert!(client.extra_rigs.iter().all(|ep| ep.api_key.is_none()));
    }

    #[tokio::test]
    async fn three_mock_rigs_get_distinct_models() {
        let client = build_upstream_endpoints(args("mock", &["spark-1=mock", "spark-2=mock"]))
            .await
            .unwrap();
        let models: Vec<_> = client
            .all_endpoints()
            .into_iter()
            .map(|(_, ep)| ep.model.clone().unwrap())
            .collect();
        assert_eq!(models, ["Inkling-2-Small-594B-Mock", "Qwen4-35B-A3B-Mock", "Inkling-2-Mini-Mock"]);
        assert_eq!(client.extra_rigs[0].label.as_deref(), Some("spark-2"));
        let urls: std::collections::BTreeSet<_> =
            client.all_endpoints().into_iter().map(|(_, ep)| ep.base_url.clone()).collect();
        assert_eq!(urls.len(), 3, "every mock rig gets its own server");
    }

    #[tokio::test]
    async fn malformed_rig_spec_is_rejected() {
        let err = build_upstream_endpoints(args("http://127.0.0.1:8890/v1", &["spark-2="]))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("empty URL"), "{err}");
    }
}
