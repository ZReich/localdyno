//! Turns `--upstream` / `--secondary` / `--rig` arguments (CLI and MCP) into one `UpstreamClient`,
//! spinning up a built-in mock SSE server for every rig whose URL is `mock`.

use crate::mock_server::start_mock_openai_server;
use crate::openai::{parse_rig_spec, UpstreamClient, UpstreamEndpoint};
use anyhow::{anyhow, Result};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::fmt;
use reqwest::Url;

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

    let mut explicit_labels = vec![primary_explicit];
    let primary = start_if_mock(primary, 1).await?;
    let secondary = match secondary_spec {
        Some((spec, fallback_label)) => {
            let exp = has_explicit_label(&spec);
            explicit_labels.push(exp);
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
        explicit_labels.push(exp);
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
    let mut client = UpstreamClient::new_multi(primary, secondary, extra_rigs)?;
    client.set_explicit_labels(explicit_labels);
    Ok(client)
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

/// Canonical lowercase HTTP(S) hostname with any trailing DNS root dot stripped.
/// Returns `None` for non-HTTP(S) schemes or malformed URLs.
fn canonical_http_host(base_url: &str) -> Option<String> {
    let parsed = Url::parse(base_url.trim()).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let host = parsed
        .host_str()?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() {
        None
    } else {
        Some(host)
    }
}

/// Known cloud API hosts that strictly require a Bearer API key (returning HTTP 401 without one).
/// Matches strictly on canonical HTTP(S) host (exact host or subdomain) so localhost URLs never false-match.
pub fn auth_required_cloud_host(base_url: &str) -> Option<&'static str> {
    let host = canonical_http_host(base_url)?;
    const AUTH_HOSTS: &[&str] = &[
        "api.z.ai",
        "openrouter.ai",
        "api.deepseek.com",
        "api.openai.com",
        "api.anthropic.com",
        "api.together.xyz",
        "api.fireworks.ai",
        "api.groq.com",
        "generativelanguage.googleapis.com",
        "open.bigmodel.cn",
    ];
    AUTH_HOSTS
        .iter()
        .copied()
        .find(|&h| host == h || host.ends_with(&format!(".{h}")))
}

/// Returns `true` when the canonical HTTP(S) URL host is `openrouter.ai` (or a subdomain of it).
pub fn is_openrouter_host(base_url: &str) -> bool {
    let Some(lower) = canonical_http_host(base_url) else {
        return false;
    };
    lower == "openrouter.ai" || lower.ends_with(".openrouter.ai")
}

/// Describes one attached cloud endpoint that requires authentication yet has no API key configured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingCloudKey {
    pub role: String,
    pub label: String,
    pub explicit_label: bool,
    pub base_url: String,
    pub host: &'static str,
}

impl MissingCloudKey {
    /// Actionable CLI/env remediation tailored to this rig's role and explicit-label status.
    pub fn remediation_hint(&self) -> String {
        let env_var = format!(
            "LOCALDYNO_RIG_KEY_{}",
            normalized_env_suffix(&self.label)
        );
        if self.role == "primary" {
            if self.explicit_label {
                format!(
                    "Pass --api-key <KEY> (or LOCALDYNO_API_KEY), --rig-key {}=<KEY>, or set {env_var}.",
                    self.label
                )
            } else {
                "Pass --api-key <KEY> (or set LOCALDYNO_API_KEY).".to_string()
            }
        } else if self.explicit_label {
            format!(
                "Pass --rig-key {}=<KEY>, set {env_var}, or pass --api-key <KEY> --share-api-key.",
                self.label
            )
        } else {
            format!(
                "Give this rig an explicit label (e.g. --rig myrig={} --rig-key myrig=<KEY>), or pass --api-key <KEY> --share-api-key.",
                self.base_url
            )
        }
    }
}

/// Lists every attached cloud endpoint that requires authentication yet has no API key configured.
pub fn find_unauthenticated_cloud_endpoints(client: &UpstreamClient) -> Vec<MissingCloudKey> {
    let mut missing = Vec::new();
    for (idx, (role, ep)) in client.all_endpoints().into_iter().enumerate() {
        let has_key = ep
            .api_key
            .as_deref()
            .map(str::trim)
            .is_some_and(|k| !k.is_empty());
        if has_key {
            continue;
        }
        if let Some(host) = auth_required_cloud_host(&ep.base_url) {
            let label = ep.label.clone().unwrap_or_else(|| role.clone());
            let explicit_label = client.is_explicit_label(idx).unwrap_or_else(|| {
                ep.label
                    .as_deref()
                    .is_some_and(|l| l != role && !matches!(l, "primary" | "secondary") && !l.starts_with("rig-"))
            });
            missing.push(MissingCloudKey {
                role,
                label,
                explicit_label,
                base_url: ep.base_url.clone(),
                host,
            });
        }
    }
    missing
}

/// Builds a validated OpenRouter `provider` routing object from CLI flags / env vars:
/// `--provider-order DeepSeek,DeepInfra,Fireworks`, `--provider-quantizations fp8,bf16`,
/// and/or `--openrouter-provider-json '{"allow_fallbacks":true}'`.
pub fn build_openrouter_provider_pref(
    provider_order: Option<&str>,
    provider_quantizations: Option<&str>,
    provider_json: Option<&str>,
) -> Result<Option<Map<String, Value>>> {
    let mut map: Map<String, Value> = match provider_json {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(anyhow!(
                    "--openrouter-provider-json must be a non-empty JSON object"
                ));
            }
            let parsed: Value = serde_json::from_str(trimmed)
                .map_err(|e| anyhow!("invalid --openrouter-provider-json: {e}"))?;
            parsed
                .as_object()
                .cloned()
                .ok_or_else(|| anyhow!("--openrouter-provider-json must be a JSON object"))?
        }
        None => Map::new(),
    };

    if let Some(raw_order) = provider_order {
        let items: Vec<Value> = raw_order
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| Value::String(s.to_string()))
            .collect();
        if items.is_empty() {
            return Err(anyhow!(
                "--provider-order must contain at least one non-empty provider name"
            ));
        }
        map.insert("order".into(), Value::Array(items));
    }

    if let Some(raw_quants) = provider_quantizations {
        let items: Vec<Value> = raw_quants
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| Value::String(s.to_string()))
            .collect();
        if items.is_empty() {
            return Err(anyhow!(
                "--provider-quantizations must contain at least one non-empty quantization"
            ));
        }
        map.insert("quantizations".into(), Value::Array(items));
    }

    if map.is_empty() {
        Ok(None)
    } else {
        Ok(Some(map))
    }
}

/// Injects an operator-configured OpenRouter `provider` routing preference into an outbound
/// JSON payload object ONLY when forwarding to `openrouter.ai` and the caller did not already
/// supply `"provider"` (preserving even an explicit `"provider": null`).
pub fn maybe_apply_openrouter_provider(
    payload_obj: &mut Map<String, Value>,
    upstream_url: &str,
    configured: Option<&Map<String, Value>>,
) -> bool {
    let Some(pref) = configured else {
        return false;
    };
    if !is_openrouter_host(upstream_url) {
        return false;
    }
    if payload_obj.contains_key("provider") {
        return false;
    }
    payload_obj.insert("provider".into(), Value::Object(pref.clone()));
    true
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

    #[tokio::test]
    async fn detects_unauthenticated_cloud_endpoints_without_false_positives_on_localhost() {
        assert_eq!(
            auth_required_cloud_host("https://api.z.ai/api/coding/paas/v4"),
            Some("api.z.ai")
        );
        assert_eq!(
            auth_required_cloud_host("https://API.Z.AI./api/coding/paas/v4"),
            Some("api.z.ai")
        );
        assert_eq!(
            auth_required_cloud_host("https://openrouter.ai./api/v1"),
            Some("openrouter.ai")
        );
        assert_eq!(
            auth_required_cloud_host("https://api.deepseek.com:443/v1"),
            Some("api.deepseek.com")
        );
        assert_eq!(
            auth_required_cloud_host("ftp://openrouter.ai/api/v1"),
            None,
            "non-HTTP(S) schemes must not match"
        );
        assert_eq!(
            auth_required_cloud_host("http://127.0.0.1:8890/api.z.ai/v1"),
            None
        );
        assert_eq!(auth_required_cloud_host("http://server1:8892/v1"), None);

        let client = build_upstream_endpoints(RigArgs {
            upstream: "https://api.z.ai/api/coding/paas/v4".into(),
            rigs: vec![
                "or=https://openrouter.ai/api/v1".into(),
                "https://api.deepseek.com/v1".into(),
                "local=http://127.0.0.1:8892/v1".into(),
            ],
            rig_keys: vec!["or=sk-or-test".into()],
            ..RigArgs::default()
        })
        .await
        .unwrap();
        let missing = find_unauthenticated_cloud_endpoints(&client);
        assert_eq!(missing.len(), 2);
        assert_eq!(missing[0].role, "primary");
        assert!(!missing[0].explicit_label);
        assert_eq!(missing[0].host, "api.z.ai");
        assert!(missing[0].remediation_hint().contains("--api-key"));
        assert!(!missing[0].remediation_hint().contains("LOCALDYNO_RIG_KEY_PRIMARY"));
        assert_eq!(missing[1].host, "api.deepseek.com");
        assert!(!missing[1].explicit_label);
        assert!(missing[1].remediation_hint().contains("explicit label"));
        assert!(!missing[1].remediation_hint().contains("LOCALDYNO_RIG_KEY_RIG_3"));
    }

    #[test]
    fn builds_and_applies_openrouter_provider_routing_only_for_openrouter() {
        let pref = build_openrouter_provider_pref(
            Some("DeepSeek, DeepInfra, Fireworks"),
            Some("fp8, bf16"),
            Some(r#"{"allow_fallbacks":false}"#),
        )
        .unwrap()
        .unwrap();
        assert_eq!(pref["allow_fallbacks"], serde_json::json!(false));
        assert_eq!(
            pref["order"],
            serde_json::json!(["DeepSeek", "DeepInfra", "Fireworks"])
        );
        assert_eq!(pref["quantizations"], serde_json::json!(["fp8", "bf16"]));

        // Non-object and blank JSON/CSV fail fast.
        assert!(build_openrouter_provider_pref(None, None, Some("[1,2,3]")).is_err());
        assert!(build_openrouter_provider_pref(None, None, Some("   ")).is_err());
        assert!(build_openrouter_provider_pref(Some(" , "), None, None).is_err());
        assert!(build_openrouter_provider_pref(None, Some("   "), None).is_err());

        // Injects on openrouter.ai (including trailing DNS dot) when caller omitted `provider`.
        let mut payload = Map::new();
        assert!(maybe_apply_openrouter_provider(
            &mut payload,
            "https://openrouter.ai./api/v1",
            Some(&pref)
        ));
        assert_eq!(
            payload["provider"]["order"],
            serde_json::json!(["DeepSeek", "DeepInfra", "Fireworks"])
        );

        // Respects explicit caller `provider`, including explicit `provider: null`.
        let mut caller_obj = Map::new();
        caller_obj.insert(
            "provider".into(),
            serde_json::json!({"order": ["Parasail"]}),
        );
        assert!(!maybe_apply_openrouter_provider(
            &mut caller_obj,
            "https://openrouter.ai/api/v1",
            Some(&pref)
        ));
        assert_eq!(
            caller_obj["provider"]["order"],
            serde_json::json!(["Parasail"])
        );

        let mut caller_null = Map::new();
        caller_null.insert("provider".into(), Value::Null);
        assert!(!maybe_apply_openrouter_provider(
            &mut caller_null,
            "https://openrouter.ai/api/v1",
            Some(&pref)
        ));
        assert!(caller_null["provider"].is_null());

        // NEVER injects on Z.AI, DeepSeek direct, non-HTTP schemes, or local rigs.
        for non_or in [
            "https://api.z.ai/api/coding/paas/v4",
            "https://api.deepseek.com/v1",
            "http://127.0.0.1:8891/openrouter.ai/v1",
            "ftp://openrouter.ai/api/v1",
        ] {
            let mut e = Map::new();
            assert!(!maybe_apply_openrouter_provider(&mut e, non_or, Some(&pref)));
            assert!(!e.contains_key("provider"));
        }
    }
}
