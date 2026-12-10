use crate::openai::UpstreamClient;
use crate::registry::LoadedRegistry;
use crate::schema::{ComputeTier, GoalProfile, ModelClass, TaskDomain};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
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

pub fn guess_engine_from_url_and_models(url: &str, models: &[String]) -> String {
    let u = url.to_lowercase();
    if models.iter().any(|m| m.to_lowercase().contains("mock")) {
        return "LocalDyno Built-In Mock SSE".into();
    }
    if u.contains(":8890") || u.contains(":8895") || u.contains(":8888") {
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

/// Probes primary (and optional secondary) upstream endpoints and computes the exact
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
    let primary = probe_one(upstream, false).await;
    let secondary = if upstream.secondary.is_some() {
        Some(probe_one(upstream, true).await)
    } else {
        None
    };

    let dual_rig_active = secondary.as_ref().map(|s| s.connected).unwrap_or(false);
    let effective_model_class = if dual_rig_active {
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
    }
}

async fn probe_one(upstream: &UpstreamClient, is_secondary: bool) -> UpstreamProbeInfo {
    let ep = upstream.endpoint_for(is_secondary);
    let role = if is_secondary { "secondary" } else { "primary" }.to_string();
    match upstream.probe_models(is_secondary).await {
        Ok(models) => {
            let active = ep.model.clone().or_else(|| models.first().cloned());
            let inferred = active
                .as_deref()
                .map(|m| infer_model_class(m, false))
                .unwrap_or(ModelClass::Universal);
            let engine_guess = guess_engine_from_url_and_models(&ep.base_url, &models);
            UpstreamProbeInfo {
                role,
                base_url: ep.base_url.clone(),
                connected: true,
                engine_guess,
                active_model: active,
                available_models: models,
                inferred_model_class: inferred,
                error: None,
            }
        }
        Err(err) => {
            let active = ep.model.clone();
            let inferred = active
                .as_deref()
                .map(|m| infer_model_class(m, false))
                .unwrap_or(ModelClass::Universal);
            UpstreamProbeInfo {
                role,
                base_url: ep.base_url.clone(),
                connected: false,
                engine_guess: guess_engine_from_url_and_models(&ep.base_url, &[]),
                active_model: active,
                available_models: Vec::new(),
                inferred_model_class: inferred,
                error: Some(err.to_string()),
            }
        }
    }
}
