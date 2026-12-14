//! Turns `--upstream` / `--secondary` / `--rig` arguments (CLI and MCP) into one `UpstreamClient`,
//! spinning up a built-in mock SSE server for every rig whose URL is `mock`.

use crate::mock_server::start_mock_openai_server;
use crate::openai::{parse_rig_spec, UpstreamClient, UpstreamEndpoint};
use anyhow::{anyhow, Result};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Raw rig arguments exactly as the user gave them.
#[derive(Clone, Default)]
pub struct RigArgs {
    /// Primary rig: `URL`, `LABEL=URL`, or `mock`.
    pub upstream: String,
    pub model: Option<String>,
    pub secondary: Option<String>,
    pub secondary_model: Option<String>,
    /// Additional rigs, each `URL`, `LABEL=URL`, or `LABEL=mock`.
    pub rigs: Vec<String>,
    /// Optional per-rig Bearer API keys (`LABEL=KEY`, e.g. `zai=sk-...`).
    pub rig_keys: Vec<String>,
    /// Allow `LOCALDYNO_RIG_KEY_<LABEL>` env resolution for explicitly user-labeled rigs.
    /// MUST stay `false` for untrusted callers (MCP / dynamic probes) so caller-supplied URLs
    /// can never exfiltrate operator environment secrets!
    pub allow_env_rig_keys: bool,
    /// Bearer key for the primary rig.
    pub api_key: Option<String>,
    /// Also send `api_key` to the secondary and extra rigs. Off by default: separately
    /// administered rigs never receive the primary's credentials unless the operator opts in.
    pub share_api_key: bool,
}

impl fmt::Debug for RigArgs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RigArgs")
            .field("upstream", &self.upstream)
            .field("model", &self.model)
            .field("secondary", &self.secondary)
            .field("secondary_model", &self.secondary_model)
            .field("rigs", &self.rigs)
            .field("rig_keys_count", &self.rig_keys.len())
            .field("allow_env_rig_keys", &self.allow_env_rig_keys)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("share_api_key", &self.share_api_key)
            .finish()
    }
}

fn parse_rig_keys(specs: &[String]) -> Result<HashMap<String, String>> {
    let mut map = HashMap::new();
    for raw in specs {
        let Some((label, key)) = raw.split_once('=') else {
            return Err(anyhow!(
                "invalid --rig-key format (expected LABEL=KEY, no empty label or key)"
            ));
        };
        let label = label.trim().to_ascii_lowercase();
        let key = key.trim();
        if label.is_empty() || key.is_empty() {
            return Err(anyhow!(
                "invalid --rig-key entry: both LABEL and KEY must be non-empty"
            ));
        }
        if map.insert(label.clone(), key.to_string()).is_some() {
            return Err(anyhow!("duplicate --rig-key for label '{label}'"));
        }
    }
    Ok(map)
}

fn normalized_env_suffix(label: &str) -> String {
    label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

fn env_key_for_label(label: &str) -> Option<String> {
    let norm = normalized_env_suffix(label);
    if norm.is_empty() {
        return None;
    }
    std::env::var(format!("LOCALDYNO_RIG_KEY_{norm}"))
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn has_explicit_label(raw_spec: &str) -> bool {
    raw_spec
        .trim()
        .split_once('=')
        .is_some_and(|(label, _)| !label.contains("://") && !label.trim().is_empty())
}

fn resolve_key_for_ep(
    ep: &mut UpstreamEndpoint,
    explicit_label: bool,
    allow_env: bool,
    explicit_keys: &HashMap<String, String>,
    primary_key: Option<&String>,
    shared_fallback: Option<&String>,
    used_key_labels: &mut HashSet<String>,
) {
    let label_lo = ep
        .label
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    // Strict precedence: explicit `--rig-key` > primary `--api-key` > env (explicit user label only) > shared fallback
    if let Some(k) = explicit_keys.get(&label_lo) {
        used_key_labels.insert(label_lo);
        ep.api_key = Some(k.clone());
    } else if let Some(pk) = primary_key {
        ep.api_key = Some(pk.clone());
    } else if allow_env && explicit_label {
        if let Some(k) = env_key_for_label(&label_lo) {
            ep.api_key = Some(k);
        } else {
            ep.api_key = shared_fallback.cloned();
        }
    } else {
        ep.api_key = shared_fallback.cloned();
    }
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
    let explicit_keys = parse_rig_keys(&args.rig_keys)?;
    let mut seen_labels: HashSet<String> = HashSet::new();
    let mut seen_env_suffixes: HashMap<String, String> = HashMap::new();
    let mut used_key_labels: HashSet<String> = HashSet::new();

    let register_label = |label: &str,
                          is_explicit: bool,
                          seen: &mut HashSet<String>,
                          seen_env: &mut HashMap<String, String>|
     -> Result<()> {
        let lo = label.trim().to_ascii_lowercase();
        if !seen.insert(lo.clone()) {
            return Err(anyhow!("duplicate rig label '{lo}'"));
        }
        if args.allow_env_rig_keys && is_explicit {
            let env_s = normalized_env_suffix(&lo);
            if let Some(prev) = seen_env.insert(env_s.clone(), lo.clone()) {
                return Err(anyhow!(
                    "rig labels '{prev}' and '{lo}' collide on env var LOCALDYNO_RIG_KEY_{env_s}"
                ));
            }
        }
        Ok(())
    };

    let primary_explicit = has_explicit_label(&args.upstream);
    let mut primary = parse_rig_spec(&args.upstream, None, "primary")?;
    register_label(
        primary.label.as_deref().unwrap_or("primary"),
        primary_explicit,
        &mut seen_labels,
        &mut seen_env_suffixes,
    )?;
    resolve_key_for_ep(
        &mut primary,
        primary_explicit,
        args.allow_env_rig_keys,
        &explicit_keys,
        args.api_key.as_ref(),
        None,
        &mut used_key_labels,
    );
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
            let exp = has_explicit_label(&spec);
            let mut ep = parse_rig_spec(&spec, None, fallback_label)?;
            register_label(
                ep.label.as_deref().unwrap_or(fallback_label),
                exp,
                &mut seen_labels,
                &mut seen_env_suffixes,
            )?;
            resolve_key_for_ep(
                &mut ep,
                exp,
                args.allow_env_rig_keys,
                &explicit_keys,
                None,
                rig_key.as_ref(),
                &mut used_key_labels,
            );
            ep.model = args.secondary_model;
            Some(start_if_mock(ep, 2).await?)
        }
        None => None,
    };
    let mut extra_rigs = Vec::new();
    for (i, spec) in rig_specs.enumerate() {
        let rig_number = i + 3;
        let fallback_label = format!("rig-{rig_number}");
        let exp = has_explicit_label(&spec);
        let mut ep = parse_rig_spec(&spec, None, &fallback_label)?;
        register_label(
            ep.label.as_deref().unwrap_or(&fallback_label),
            exp,
            &mut seen_labels,
            &mut seen_env_suffixes,
        )?;
        resolve_key_for_ep(
            &mut ep,
            exp,
            args.allow_env_rig_keys,
            &explicit_keys,
            None,
            rig_key.as_ref(),
            &mut used_key_labels,
        );
        extra_rigs.push(start_if_mock(ep, rig_number).await?);
    }
    for k_label in explicit_keys.keys() {
        if !used_key_labels.contains(k_label) {
            return Err(anyhow!(
                "--rig-key label '{k_label}' does not match any configured rig"
            ));
        }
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

    #[tokio::test]
    async fn per_rig_api_keys_stay_isolated_by_label() {
        let client = build_upstream_endpoints(RigArgs {
            upstream: "server-1=http://127.0.0.1:8890/v1".into(),
            rigs: vec![
                "zai=https://api.z.ai/api/paas/v4".into(),
                "spark-1=http://127.0.0.1:8895/v1".into(),
            ],
            rig_keys: vec!["zai=zai-secret-123".into()],
            api_key: Some("primary-secret-999".into()),
            share_api_key: false,
            ..RigArgs::default()
        })
        .await
        .unwrap();
        assert_eq!(client.primary.api_key.as_deref(), Some("primary-secret-999"));
        assert_eq!(
            client.secondary.as_ref().unwrap().api_key.as_deref(),
            Some("zai-secret-123")
        );
        assert!(
            client.extra_rigs[0].api_key.is_none(),
            "unlisted local rig must never receive primary or zai API keys"
        );
        // Debug formatting must never leak raw API keys
        let dbg = format!("{:?}", client.secondary.as_ref().unwrap());
        assert!(!dbg.contains("zai-secret-123"), "Debug leaked secret: {dbg}");

        // Duplicate rig labels and unmatched --rig-key labels must fail loudly
        let dup_err = build_upstream_endpoints(RigArgs {
            upstream: "zai=http://127.0.0.1:8890/v1".into(),
            rigs: vec!["ZAI=http://127.0.0.1:8895/v1".into()],
            ..RigArgs::default()
        })
        .await
        .unwrap_err();
        assert!(dup_err.to_string().contains("duplicate rig label"), "{dup_err}");

        let orphan_err = build_upstream_endpoints(RigArgs {
            upstream: "local=http://127.0.0.1:8890/v1".into(),
            rig_keys: vec!["typo=sk-123".into()],
            ..RigArgs::default()
        })
        .await
        .unwrap_err();
        assert!(orphan_err.to_string().contains("does not match any configured rig"), "{orphan_err}");
    }
}
