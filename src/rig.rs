use crate::frontier::known_model_family;
use crate::odometer::OdometerSummary;
use crate::openai::{UpstreamClient, UpstreamEndpoint};
use crate::registry::LoadedRegistry;
use crate::schema::{ComputeTier, GoalProfile, ModelClass, TaskDomain};
use futures_util::future::join_all;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedGpu {
    pub index: usize,
    pub name: String,
    pub vram_gb: f64,
    pub compute_cap: String,
    pub driver_version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub gpu_count: usize,
    pub total_vram_gb: f64,
    pub gpus: Vec<DetectedGpu>,
    pub detection_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpstreamProbeInfo {
    pub role: String,
    pub base_url: String,
    pub connected: bool,
    pub engine_guess: String,
    pub active_model: Option<String>,
    pub available_models: Vec<String>,
    pub inferred_model_class: ModelClass,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_family: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainPairingRow {
    pub domain: TaskDomain,
    pub domain_label: String,
    pub active_strategy_id: Option<String>,
    pub active_strategy_title: Option<String>,
    pub match_reason: String,
    pub slot_id: Option<String>,
    pub expected_acc: Option<f64>,
    pub expected_delta_pp: Option<f64>,
    pub expected_tok_ratio: Option<f64>,
    pub verified_on_active_model: bool,
    pub pinned_override: Option<String>,
    pub available_strategies: Vec<StrategyOption>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyOption {
    pub id: String,
    pub title: String,
    pub is_champion: bool,
    pub verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigSnapshot {
    pub live_proxy: bool,
    #[serde(default)]
    pub active_profile: GoalProfile,
    pub default_tier: ComputeTier,
    pub hardware: HardwareProfile,
    pub primary: UpstreamProbeInfo,
    pub secondary: Option<UpstreamProbeInfo>,
    pub effective_model_class: ModelClass,
    pub dual_rig_active: bool,
    pub pairings: Vec<DomainPairingRow>,
    /// Every configured rig in order: `[primary, secondary?, ...extra rigs]`.
    #[serde(default)]
    pub rigs: Vec<UpstreamProbeInfo>,
    #[serde(default)]
    pub total_rig_count: usize,
    #[serde(default)]
    pub connected_rig_count: usize,
    #[serde(default)]
    pub multi_rig_active: bool,
    /// Sorted, deduplicated model families across the connected rigs.
    #[serde(default)]
    pub connected_families: Vec<String>,
    /// Persistent lifetime token odometer summary (populated by live `localdyno serve`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub odometer: Option<OdometerSummary>,
}

/// Checks via lightweight read-only `nvidia-smi` whether local GPU compute utilization is idle enough
/// for `--auto-crunch` (prevents background crunching from colliding with games or parallel lab sweeps).
/// Fails CLOSED if NVIDIA GPUs were detected and telemetry fails or returns `N/A`; preserves CPU/mock rigs.
pub fn is_gpu_idle_for_crunch(max_util_pct: u32, has_nvidia_gpu: bool) -> (bool, String) {
    if !has_nvidia_gpu {
        return (true, "cpu-or-mock-rig".into());
    }
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return (false, "nvidia-smi-exec-failed-on-nvidia-rig".into());
    };
    if !out.status.success() {
        return (false, "nvidia-smi-non-zero-exit-on-nvidia-rig".into());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut peak_util = 0u32;
    let mut parsed_rows = 0usize;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(|s| s.trim()).collect();
        if parts.len() < 2 {
            return (false, "nvidia-smi-malformed-row".into());
        }
        let Ok(util) = parts[1].parse::<u32>() else {
            return (
                false,
                format!("gpu-{} unreadable utilization '{}'", parts[0], parts[1]),
            );
        };
        parsed_rows += 1;
        if util > peak_util {
            peak_util = util;
        }
        if util >= max_util_pct {
            return (
                false,
                format!(
                    "gpu-{} busy at {}% compute utilization (threshold {}%)",
                    parts[0], util, max_util_pct
                ),
            );
        }
    }
    if parsed_rows == 0 {
        return (false, "nvidia-smi-empty-output-on-nvidia-rig".into());
    }
    (true, format!("idle (peak gpu util {}%)", peak_util))
}

/// Auto-detects local GPU / silicon hardware without interfering with running GPU workloads.
pub fn detect_local_hardware() -> HardwareProfile {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    // Try lightweight read-only `nvidia-smi` query
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let mut gpus = Vec::new();
            for (idx, line) in stdout.lines().enumerate() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 2 {
                    let vram_mb: f64 = parts[1].parse().unwrap_or(0.0);
                    gpus.push(DetectedGpu {
                        index: idx,
                        name: parts[0].to_string(),
                        vram_gb: (vram_mb / 1024.0 * 10.0).round() / 10.0,
                        compute_cap: parts.get(2).copied().unwrap_or("unknown").to_string(),
                        driver_version: parts.get(3).copied().unwrap_or("").to_string(),
                    });
                }
            }
            if !gpus.is_empty() {
                let total_vram_gb = (gpus.iter().map(|g| g.vram_gb).sum::<f64>() * 10.0).round() / 10.0;
                return HardwareProfile {
                    os,
                    arch,
                    cpu_cores,
                    gpu_count: gpus.len(),
                    total_vram_gb,
                    gpus,
                    detection_source: "nvidia-smi".into(),
                };
            }
        }
    }

    HardwareProfile {
        os,
        arch,
        cpu_cores,
        gpu_count: 0,
        total_vram_gb: 0.0,
        gpus: Vec::new(),
        detection_source: "host-cpu-fallback".into(),
    }
}

/// Infers LocalDyno 4-axis ModelClass from a live model ID string.
pub fn infer_model_class(model_id: &str, dual_rig: bool) -> ModelClass {
    if dual_rig {
        return ModelClass::DualRigHeterogeneous;
    }
    let m = model_id.to_lowercase();
    if m.contains("594b")
        || m.contains("671b")
        || m.contains("405b")
        || m.contains("inkling-2-small")
        || m.contains("deepseek-r1")
        || m.contains("deepseek-v3")
        || m.contains("deepseek-v4")
    {
        ModelClass::Moe500bPlus
    } else if m.contains("a3b")
        || m.contains("35b")
        || m.contains("30b")
        || m.contains("qwen4-35b")
        || m.contains("inkling-2-mini")
        || m.contains("mixtral")
        || m.contains("moe")
    {
        ModelClass::Moe30bA3b
    } else if m.contains("7b")
        || m.contains("8b")
        || m.contains("9b")
        || m.contains("14b")
        || m.contains("27b")
        || m.contains("32b")
    {
        ModelClass::Dense7b32b
    } else {
        ModelClass::Universal
    }
}

/// Canonical lowercase model family (`glm`, `qwen`, `inkling`, ...) for a live model ID, or `None` if unrecognized.
/// Shares the Cross-LLM family table in `frontier`, plus families that only show up on live rigs.
pub fn infer_model_family(model_id: &str) -> Option<String> {
    if let Some(fam) = known_model_family(model_id) {
        return Some(fam.to_string());
    }
    let lower = model_id.to_ascii_lowercase();
    // `yi` is too short for a substring match; require it as a whole name token.
    if lower.split(|c: char| !c.is_ascii_alphanumeric()).any(|tok| tok == "yi") {
        return Some("yi".into());
    }
    [
        "claude", "codestral", "command", "granite", "internlm", "olmo", "starcoder", "gpt",
    ]
    .into_iter()
    .find(|fam| lower.contains(fam))
    .map(String::from)
}

pub fn guess_engine_from_url_and_models(url: &str, models: &[String]) -> String {
    let u = url.to_lowercase();
    if models.iter().any(|m| m.to_lowercase().contains("mock")) {
        return "LocalDyno Built-In Mock SSE".into();
    }
    if [":8888", ":8890", ":8895", ":8896", ":8897", ":8898", ":8899"]
        .iter()
        .any(|port| u.contains(port))
    {
        "TensorFold".into()
    } else if u.contains(":11434") {
        "Ollama".into()
    } else if u.contains(":1234") {
        "LM Studio".into()
    } else if u.contains(":30000") {
        "SGLang".into()
    } else if u.contains(":8000") {
        "vLLM / OpenAI-Compatible".into()
    } else if u.contains(":8080") || u.contains(":8081") {
        "llama.cpp / OpenAI-Compatible".into()
    } else {
        "OpenAI-Compatible Local Server".into()
    }
}

/// Probes every configured upstream rig and computes the exact
/// live 4-axis pairing matrix for every task domain under the default Balanced profile.
pub async fn build_rig_snapshot(
    registry: &LoadedRegistry,
    upstream: &UpstreamClient,
    hardware: &HardwareProfile,
    default_tier: &ComputeTier,
    overrides: &HashMap<TaskDomain, String>,
) -> RigSnapshot {
    build_rig_snapshot_with_profile(
        registry,
        upstream,
        hardware,
        &GoalProfile::Balanced,
        default_tier,
        overrides,
    )
    .await
}

/// Profile-aware live rig probe & pairing matrix computation.
pub async fn build_rig_snapshot_with_profile(
    registry: &LoadedRegistry,
    upstream: &UpstreamClient,
    hardware: &HardwareProfile,
    profile: &GoalProfile,
    default_tier: &ComputeTier,
    overrides: &HashMap<TaskDomain, String>,
) -> RigSnapshot {
    let rigs: Vec<UpstreamProbeInfo> = join_all(
        upstream
            .all_endpoints()
            .into_iter()
            .map(|(role, ep)| probe_one(upstream, role, ep)),
    )
    .await;
    let primary = rigs[0].clone();
    let secondary = upstream.secondary.as_ref().and(rigs.get(1).cloned());

    let total_rig_count = rigs.len();
    let connected_rig_count = rigs.iter().filter(|r| r.connected).count();
    let multi_rig_active = connected_rig_count >= 2;
    let dual_rig_active = multi_rig_active;
    let connected_families: Vec<String> = rigs
        .iter()
        .filter(|r| r.connected)
        .filter_map(|r| r.model_family.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let effective_model_class = if multi_rig_active {
        ModelClass::DualRigHeterogeneous
    } else {
        primary.inferred_model_class.clone()
    };

    let active_model_str = primary
        .active_model
        .clone()
        .unwrap_or_default()
        .to_lowercase();

    let domains = [
        (TaskDomain::ScienceMcq, "Science & MCQ (GPQA)"),
        (TaskDomain::OlympiadMath, "Olympiad Math (AIME)"),
        (TaskDomain::HardCoding, "Hard Coding (LCB)"),
        (TaskDomain::ToolCalling, "Tool Calling (BFCL)"),
        (TaskDomain::AntiSycophancy, "Anti-Sycophancy Audit"),
        (TaskDomain::PremiseSafety, "Premise / Trap Safety"),
    ];

    let mut pairings = Vec::new();
    for (dom, label) in domains {
        let pinned = overrides.get(&dom).cloned();
        let eff_tier = if dual_rig_active && dom == TaskDomain::OlympiadMath {
            ComputeTier::DualRig
        } else {
            default_tier.clone()
        };

        let (resolved_owned, match_reason) = if let Some(ref pid) = pinned {
            if pid == "passthrough" {
                (None, "pinned_passthrough".to_string())
            } else {
                (
                    registry.manifests.get(pid).cloned(),
                    "pinned_override".to_string(),
                )
            }
        } else if let Some(m) = registry.resolve_strategy_for_profile(
            profile,
            None,
            Some(&dom),
            Some(&eff_tier),
            Some(&effective_model_class),
        ) {
            let reason = if dual_rig_active && dom == TaskDomain::OlympiadMath {
                "dual_rig_champion".to_string()
            } else {
                format!("profile_{}_champion", profile.slug().replace('-', "_"))
            };
            (Some(m), reason)
        } else {
            let reason = if matches!(profile, GoalProfile::FastAgent | GoalProfile::LowVram) {
                format!("passthrough_{}_guardrail", profile.slug().replace('-', "_"))
            } else {
                "passthrough_no_champion".to_string()
            };
            (None, reason)
        };
        let resolved = resolved_owned.as_ref();

        let summary = resolved.and_then(|m| registry.hub.strategies.iter().find(|s| s.id == m.id));
        let verified_on_active_model = summary
            .map(|s| {
                !active_model_str.is_empty()
                    && s.models_tested.iter().any(|mt| {
                        let ml = mt.to_lowercase();
                        ml.contains(&active_model_str) || active_model_str.contains(&ml)
                    })
            })
            .unwrap_or(false);

        let available_strategies: Vec<StrategyOption> = registry
            .hub
            .strategies
            .iter()
            .filter(|s| s.executable_in_proxy && s.slot.task_domain == dom)
            .map(|s| StrategyOption {
                id: s.id.clone(),
                title: s.title.clone(),
                is_champion: s.is_champion,
                verdict: s.verdict.to_string(),
            })
            .collect();

        pairings.push(DomainPairingRow {
            domain: dom,
            domain_label: label.to_string(),
            active_strategy_id: resolved.map(|m| m.id.clone()),
            active_strategy_title: resolved.map(|m| m.title.clone()),
            match_reason,
            slot_id: resolved.map(|m| m.slot.canonical_id()),
            expected_acc: summary.and_then(|s| s.best_acc),
            expected_delta_pp: summary.and_then(|s| s.best_delta_pp),
            expected_tok_ratio: summary.and_then(|s| s.best_tok_ratio),
            verified_on_active_model,
            pinned_override: pinned,
            available_strategies,
        });
    }

    RigSnapshot {
        live_proxy: true,
        active_profile: profile.clone(),
        default_tier: default_tier.clone(),
        hardware: hardware.clone(),
        primary,
        secondary,
        effective_model_class,
        dual_rig_active,
        pairings,
        rigs,
        total_rig_count,
        connected_rig_count,
        multi_rig_active,
        connected_families,
        odometer: None,
    }
}

async fn probe_one(upstream: &UpstreamClient, role: String, ep: &UpstreamEndpoint) -> UpstreamProbeInfo {
    let (models, error) = match upstream.probe_models_for_endpoint(ep).await {
        Ok(models) => (Some(models), None),
        Err(err) => (None, Some(err.to_string())),
    };
    let connected = models.is_some();
    let available_models = models.unwrap_or_default();
    let active_model = ep.model.clone().or_else(|| available_models.first().cloned());
    UpstreamProbeInfo {
        role,
        base_url: ep.base_url.clone(),
        connected,
        engine_guess: guess_engine_from_url_and_models(&ep.base_url, &available_models),
        inferred_model_class: active_model
            .as_deref()
            .map(|m| infer_model_class(m, false))
            .unwrap_or(ModelClass::Universal),
        model_family: active_model.as_deref().and_then(infer_model_family),
        active_model,
        available_models,
        error,
        label: ep.label.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_canonical_model_families() {
        for (model, family) in [
            ("GLM-5.3-Flash", Some("glm")),
            ("Qwen4-35B-A3B-Mock", Some("qwen")),
            ("Inkling-2-Mini", Some("inkling")),
            ("deepseek-ai/DeepSeek-V4", Some("deepseek")),
            ("gpt-oss-120b", Some("gpt-oss")),
            ("gpt-4o", Some("gpt")),
            ("claude-fable-5", Some("claude")),
            ("command-r-plus", Some("command")),
            ("01-ai/Yi-34B", Some("yi")),
            ("ibm/granite-3-8b", Some("granite")),
            ("codestral-22b", Some("codestral")),
            ("Mock-Local-35B", None),
            ("playing-around-7b", None),
        ] {
            assert_eq!(infer_model_family(model).as_deref(), family, "{model}");
        }
    }

    #[test]
    fn live_families_match_the_frontier_table() {
        for model in ["GLM-5.3-Flash", "Qwen4-35B-A3B", "Inkling-2-Mini", "kimi-k3", "Llama-4-70B"] {
            assert_eq!(
                infer_model_family(model),
                Some(crate::frontier::infer_model_family(model)),
                "{model}"
            );
        }
    }

    #[test]
    fn recognizes_tensorfold_cluster_ports() {
        for port in [8890, 8895, 8896, 8897, 8898, 8899] {
            let url = format!("http://127.0.0.1:{port}/v1");
            assert_eq!(guess_engine_from_url_and_models(&url, &[]), "TensorFold", "{url}");
        }
        assert_eq!(
            guess_engine_from_url_and_models("http://127.0.0.1:11434/v1", &[]),
            "Ollama"
        );
    }

    #[test]
    fn old_snapshot_json_without_rig_fields_still_deserializes() {
        let probe = serde_json::json!({
            "role": "primary", "base_url": "http://127.0.0.1:8890/v1", "connected": true,
            "engine_guess": "TensorFold", "active_model": "Qwen4-35B-A3B",
            "available_models": ["Qwen4-35B-A3B"], "inferred_model_class": "moe_30b_a3b", "error": null
        });
        let snap: RigSnapshot = serde_json::from_value(serde_json::json!({
            "live_proxy": true, "default_tier": "two_to_three_x",
            "hardware": { "os": "linux", "arch": "x86_64", "cpu_cores": 8, "gpu_count": 0,
                          "total_vram_gb": 0.0, "gpus": [], "detection_source": "host-cpu-fallback" },
            "primary": probe, "secondary": null, "effective_model_class": "moe_30b_a3b",
            "dual_rig_active": false, "pairings": []
        }))
        .unwrap();
        assert!(snap.rigs.is_empty());
        assert_eq!(snap.total_rig_count, 0);
        assert!(!snap.multi_rig_active);
        assert!(snap.primary.label.is_none() && snap.primary.model_family.is_none());
    }
}
