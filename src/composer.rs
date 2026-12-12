use crate::frontier::check_profile_eligibility;
use crate::registry::{LoadedRegistry, StrategySummary};
use crate::rig::RigSnapshot;
use crate::schema::{ComputeTier, Layer, ModelClass, TaskDomain, Verdict};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionSurface {
    /// Executed directly inside the Rust `localdyno serve` HTTP/SSE proxy on every request.
    LiveInProxy,
    /// Applied when launching the inference engine (TensorFold/vLLM/SGLang/llama.cpp flags/patches)
    /// or preparing weights offline; LocalDyno prescribes, audits compatibility, and exports launch config.
    EngineOrWeights,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossCheckStatus {
    /// Paired receipts verified clean with no conflicts against active stack Champions.
    VerifiedSafe,
    /// Valid solo receipt, but modifies token distribution or overlaps a sibling layer —
    /// needs `localdyno lab cross-check` joint run before auto-stacking.
    NeedsJointCrossCheck,
    /// Explicitly blocked by `conflicts_with` or overlapping tensor/op target collision.
    BlockedCollision,
    /// Honest cross-domain split: wins on target domain, regresses on a guard domain.
    DomainTradeoff,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackLayerRecommendation {
    pub layer: Layer,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subsystem: Option<String>,
    pub surface: ExecutionSurface,
    pub strategy_id: String,
    pub title: String,
    pub slot_id: String,
    pub verdict: Verdict,
    pub is_champion: bool,
    pub cross_check: CrossCheckStatus,
    pub cross_check_reason: String,
    pub quality_guard_ok: bool,
    pub speed_delta_pct: Option<f64>,
    pub acc_delta_pp: Option<f64>,
    pub tok_ratio: Option<f64>,
    pub conflicts: Vec<String>,
    pub layer_params: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackCollisionFinding {
    pub severity: String, // "blocker" | "warning"
    pub strategy_a: String,
    pub strategy_b: String,
    pub kind: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainedStageSlot {
    pub stage_number: u8,
    pub stage_name: String,
    pub strategy_ids: Vec<String>,
    pub cross_check: CrossCheckStatus,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainedPipelinePlan {
    pub enabled: bool,
    pub auto_composed_safe: bool,
    pub stages: Vec<ChainedStageSlot>,
    pub launch_flag: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComposedModelStack {
    pub model_id: String,
    pub engine: String,
    pub effective_model_class: ModelClass,
    pub dual_rig_active: bool,
    pub live_proxy_layers: Vec<StackLayerRecommendation>,
    pub engine_weight_layers: Vec<StackLayerRecommendation>,
    pub collisions: Vec<StackCollisionFinding>,
    pub cross_check_summary: String,
    pub recommended_cli_launch: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chained_pipeline: Option<ChainedPipelinePlan>,
}

/// Composes the deterministic 4-stage orthogonal pipeline plan (`Stage 1 -> Stage 2 -> Stage 3 -> Stage 4`)
/// using ONLY exact, verified `Verdict::VerifiedWin` registry strategies (never prefix-matching
/// Honest Kills like `wild-z79-checkmate-hamming-early-stop-kill`!).
pub fn build_chained_pipeline_plan(
    registry: &LoadedRegistry,
    rig: &RigSnapshot,
    chain_enabled: bool,
) -> ChainedPipelinePlan {
    let verified_exact = |exact_ids: &[&str]| -> Vec<String> {
        let mut out = Vec::new();
        for &id in exact_ids {
            if let Some(s) = registry
                .hub
                .strategies
                .iter()
                .find(|s| s.id == id && s.verdict == Verdict::VerifiedWin)
            {
                if !out.contains(&s.id) {
                    out.push(s.id.clone());
                }
            }
        }
        out
    };

    let stage1_ids = verified_exact(&["wild-z93-prefix-thermodynamics"]);
    let stage2_ids = verified_exact(&[
        "wild-z65-intent-git-versioned-state",
        "wild-z72-double-exposure-bitemporal",
        "wild-z92-phantom-dependency-ledger",
        "wild-z92-phantom-dependency",
    ]);
    let stage3_ids = verified_exact(&[
        "wild-z57b-carbon-paper-ast-spans",
        "wild-z74b-rosetta-stencil-positional",
    ]);
    let stage4_ids = verified_exact(&[
        "wild-z89-asymptote-exchange",
        "wild-z71-grain-laser-sql-multiplicity",
    ]);

    let stage_status = |ids: &[String]| {
        if ids.is_empty() {
            CrossCheckStatus::NeedsJointCrossCheck
        } else {
            CrossCheckStatus::VerifiedSafe
        }
    };

    let spec_note = if rig.primary.engine_guess.to_ascii_lowercase().contains("tensorfold") {
        "DSpark/TensorFold spec-decode dialect steering + Carbon Paper spans + Rosetta positional addressing"
    } else {
        "Drafter dialect steering (when SPEC_K>=5) + Carbon Paper spans + Rosetta positional addressing"
    };

    let all_backed = !stage1_ids.is_empty()
        && !stage2_ids.is_empty()
        && !stage3_ids.is_empty()
        && !stage4_ids.is_empty();

    ChainedPipelinePlan {
        enabled: chain_enabled,
        auto_composed_safe: all_backed,
        launch_flag: "--chain".into(),
        stages: vec![
            ChainedStageSlot {
                stage_number: 1,
                stage_name: "Pre-Prompt KV Layout".into(),
                cross_check: stage_status(&stage1_ids),
                strategy_ids: stage1_ids,
                description: "Smith's Rule L*(1-p)/p block ordering with static prefix pinning (<0.2ms CPU, lossless KV reuse)".into(),
            },
            ChainedStageSlot {
                stage_number: 2,
                stage_name: "Memory, Bitemporal & Phantom-Read Ledger".into(),
                cross_check: stage_status(&stage2_ids),
                strategy_ids: stage2_ids,
                description: "Deterministic RAM Intent Git + 2-axis bitemporal grid + predicate-indexed phantom cache & surgical replay".into(),
            },
            ChainedStageSlot {
                stage_number: 3,
                stage_name: "Decode Dialect & Compact Addressing".into(),
                cross_check: stage_status(&stage3_ids),
                strategy_ids: stage3_ids,
                description: spec_note.into(),
            },
            ChainedStageSlot {
                stage_number: 4,
                stage_name: "Deterministic Post-GPU Compilers & Guards".into(),
                cross_check: stage_status(&stage4_ids),
                strategy_ids: stage4_ids,
                description: "Opt-in Recurrence-IR -> verified O(N log N)/O(N) kernel compiler (25-case gate) + 1ms PK/FK SQL fanout guard".into(),
            },
        ],
    }
}

/// Cross-checks ALL strategies across all 5 layers for a given rig/model and composes:
/// 1) What runs LIVE inside the Rust proxy (`proxy_dag` + `sampling`), and
/// 2) What belongs to engine/weight launch time (`engine_kernel`, `quant_recipe`, `whitebox_hooks`),
/// with automatic collision detection and bidirectional Speed-vs-Quality gate auditing.
pub fn compose_model_stack(registry: &LoadedRegistry, rig: &RigSnapshot) -> ComposedModelStack {
    compose_model_stack_with_chain(registry, rig, false)
}

pub fn compose_model_stack_with_chain(
    registry: &LoadedRegistry,
    rig: &RigSnapshot,
    chain_enabled: bool,
) -> ComposedModelStack {
    let model_id = rig
        .primary
        .active_model
        .clone()
        .unwrap_or_else(|| "universal-local-model".to_string());
    let engine = rig.primary.engine_guess.clone();
    let eff_class = rig.effective_model_class.clone();

    let mut live_proxy_layers = Vec::new();
    let mut engine_weight_layers = Vec::new();
    let mut active_ids: Vec<String> = Vec::new();
    let mut selected_summaries: Vec<&StrategySummary> = Vec::new();

    // 1. Live proxy strategies directly paired in `rig.pairings`
    let mut seen_live = HashSet::new();
    for p in &rig.pairings {
        let Some(sid) = p.active_strategy_id.as_ref() else {
            continue;
        };
        if !seen_live.insert(sid.clone()) {
            continue;
        }
        if let Some(s) = registry.hub.strategies.iter().find(|x| &x.id == sid) {
            selected_summaries.push(s);
            active_ids.push(s.id.clone());
            let (status, reason) = audit_single_strategy(s, &[]);
            live_proxy_layers.push(to_recommendation(
                s,
                ExecutionSurface::LiveInProxy,
                status,
                reason,
            ));
        }
    }

    // 2. Matching Engine / Quant / White-Box layer strategies compatible with this ModelClass
    let matching_classes = compatible_model_classes(&eff_class, &model_id);
    for s in &registry.hub.strategies {
        if s.slot.layer == Layer::ProxyDag {
            continue;
        }
        if !matching_classes.contains(&s.slot.model_class) {
            continue;
        }
        // Only surface Winners and honest Domain Splits compatible with the active GoalProfile
        if !matches!(s.verdict, Verdict::VerifiedWin | Verdict::DomainSplit) {
            continue;
        }
        if s.verdict == Verdict::VerifiedWin
            && check_profile_eligibility(&rig.active_profile, s).is_err()
        {
            continue;
        }
        selected_summaries.push(s);
    }

    // 3. Detect ALL pairwise collisions (explicit `conflicts_with` + overlapping tensor targets + lossy-under-proxy risk)
    let collisions = audit_pairwise_interactions(&selected_summaries);

    for s in &selected_summaries {
        if s.slot.layer == Layer::ProxyDag {
            continue;
        }
        let related: Vec<&StackCollisionFinding> = collisions
            .iter()
            .filter(|c| c.strategy_a == s.id || c.strategy_b == s.id)
            .collect();
        let (status, reason) = audit_single_strategy(s, &related);
        engine_weight_layers.push(to_recommendation(
            s,
            ExecutionSurface::EngineOrWeights,
            status,
            reason,
        ));
    }

    // Update live proxy layer cross-check statuses if any collision touched them
    for rec in &mut live_proxy_layers {
        let blockers: Vec<_> = collisions
            .iter()
            .filter(|c| {
                c.severity == "blocker"
                    && (c.strategy_a == rec.strategy_id || c.strategy_b == rec.strategy_id)
            })
            .collect();
        if !blockers.is_empty() {
            rec.cross_check = CrossCheckStatus::BlockedCollision;
            rec.cross_check_reason = blockers[0].detail.clone();
        }
    }

    let blocker_cnt = collisions.iter().filter(|c| c.severity == "blocker").count();
    let warn_cnt = collisions.iter().filter(|c| c.severity == "warning").count();
    let cross_check_summary = format!(
        "{} live proxy DAGs active + {} engine/weight recipes matched · {} blocked collisions · {} joint cross-check advisories",
        live_proxy_layers.len(),
        engine_weight_layers.len(),
        blocker_cnt,
        warn_cnt
    );

    let sec_flag = rig
        .secondary
        .as_ref()
        .map(|s| format!(" --secondary {}", s.base_url))
        .unwrap_or_default();
    let chain_flag = if chain_enabled { " --chain" } else { "" };
    let recommended_cli_launch = format!(
        "localdyno serve --upstream {}{} --profile {} --default-tier {}{} --bind 127.0.0.1:8080",
        rig.primary.base_url,
        sec_flag,
        rig.active_profile.slug(),
        tier_str(&rig.default_tier),
        chain_flag
    );

    let chained_pipeline = Some(build_chained_pipeline_plan(registry, rig, chain_enabled));

    ComposedModelStack {
        model_id,
        engine,
        effective_model_class: eff_class,
        dual_rig_active: rig.dual_rig_active,
        live_proxy_layers,
        engine_weight_layers,
        collisions,
        cross_check_summary,
        recommended_cli_launch,
        chained_pipeline,
    }
}

/// Cross-checks a brand-new candidate StrategyManifest against ALL incumbent Champions in the registry
/// before acceptance (used by `localdyno validate`, `localdyno submit`, and UI upload studio).
pub fn cross_check_candidate_against_registry(
    registry: &LoadedRegistry,
    candidate_id: &str,
    candidate_layer: &Layer,
    candidate_conflicts: &[String],
    candidate_layer_params: &BTreeMap<String, serde_json::Value>,
    candidate_speed_only: bool,
    has_quality_guard: bool,
) -> Vec<StackCollisionFinding> {
    let mut findings = Vec::new();

    // Gate 1: Speed climbs MUST attach a paired quality guard (speed never promotes silent regression!)
    if candidate_speed_only && !has_quality_guard {
        findings.push(StackCollisionFinding {
            severity: "blocker".into(),
            strategy_a: candidate_id.into(),
            strategy_b: "quality_guard_policy".into(),
            kind: "missing_quality_guard".into(),
            detail: "Speed climb claims require a paired correctness guard (bit-exactness, KLD_net <= 0.05, or paired accuracy receipt). Speed never promotes a quality regression.".into(),
        });
    }

    let cand_target = candidate_layer_params
        .get("target_module")
        .or_else(|| candidate_layer_params.get("target_param"))
        .and_then(|v| v.as_str());

    for inc in registry.hub.strategies.iter().filter(|s| s.is_champion) {
        if inc.id == candidate_id {
            continue;
        }
        // Explicit declared conflict
        if candidate_conflicts.iter().any(|c| c == &inc.id)
            || inc.conflicts_with.iter().any(|c| c == candidate_id)
        {
            findings.push(StackCollisionFinding {
                severity: "blocker".into(),
                strategy_a: candidate_id.into(),
                strategy_b: inc.id.clone(),
                kind: "declared_conflict".into(),
                detail: format!(
                    "Explicit negative collision declared between '{}' and active Champion '{}'. Do not auto-stack.",
                    candidate_id, inc.id
                ),
            });
        }
        // Mechanical tensor/parameter target overlap
        let inc_target = inc
            .manifest
            .layer_params
            .get("target_module")
            .or_else(|| inc.manifest.layer_params.get("target_param"))
            .and_then(|v| v.as_str());
        if let (Some(ct), Some(it)) = (cand_target, inc_target) {
            if ct == it {
                findings.push(StackCollisionFinding {
                    severity: "blocker".into(),
                    strategy_a: candidate_id.into(),
                    strategy_b: inc.id.clone(),
                    kind: "overlapping_tensor_target".into(),
                    detail: format!(
                        "Both '{}' and Champion '{}' mutate the exact same tensor target '{}'. Requires ablation before stacking.",
                        candidate_id, inc.id, ct
                    ),
                });
            }
        }
        // Cross-layer interaction advisory: lossy quant/whitebox change stacked under a live proxy Champion
        if matches!(candidate_layer, Layer::WhiteboxHooks | Layer::QuantRecipe)
            && inc.slot.layer == Layer::ProxyDag
        {
            findings.push(StackCollisionFinding {
                severity: "warning".into(),
                strategy_a: candidate_id.into(),
                strategy_b: inc.id.clone(),
                kind: "cross_layer_interaction".into(),
                detail: format!(
                    "Weight/quant modification '{}' can shift logit/thinking distributions under proxy Champion '{}'. Run `localdyno lab cross-check` to verify joint gain.",
                    candidate_id, inc.id
                ),
            });
            break; // one representative cross-layer advisory per candidate
        }
    }

    findings
}

fn audit_pairwise_interactions(items: &[&StrategySummary]) -> Vec<StackCollisionFinding> {
    let mut findings = Vec::new();
    let mut seen = HashSet::new();

    for i in 0..items.len() {
        for j in (i + 1)..items.len() {
            let a = items[i];
            let b = items[j];
            let pair_key = if a.id < b.id {
                (a.id.clone(), b.id.clone())
            } else {
                (b.id.clone(), a.id.clone())
            };
            if !seen.insert(pair_key) {
                continue;
            }

            // Explicit negative interaction (e.g., WILD-D1 + WILD-B7, EXP-163 SURE + w^1.3)
            if a.conflicts_with.contains(&b.id) || b.conflicts_with.contains(&a.id) {
                findings.push(StackCollisionFinding {
                    severity: "blocker".into(),
                    strategy_a: a.id.clone(),
                    strategy_b: b.id.clone(),
                    kind: "declared_collision".into(),
                    detail: format!(
                        "Known anti-synergy: '{}' conflicts_with '{}'. Run one or the other, never stack both.",
                        a.id, b.id
                    ),
                });
                continue;
            }

            // Overlapping whitebox/weight target module
            let ta = a
                .manifest
                .layer_params
                .get("target_module")
                .or_else(|| a.manifest.layer_params.get("target_param"))
                .and_then(|v| v.as_str());
            let tb = b
                .manifest
                .layer_params
                .get("target_module")
                .or_else(|| b.manifest.layer_params.get("target_param"))
                .and_then(|v| v.as_str());
            if let (Some(ta), Some(tb)) = (ta, tb) {
                if ta == tb {
                    findings.push(StackCollisionFinding {
                        severity: "blocker".into(),
                        strategy_a: a.id.clone(),
                        strategy_b: b.id.clone(),
                        kind: "overlapping_tensor_target".into(),
                        detail: format!(
                            "Both '{}' and '{}' modify '{}'; cannot safely combine without joint ablation.",
                            a.id, b.id, ta
                        ),
                    });
                }
            }

            // Cross-layer warning when a DomainSplit whitebox tweak sits underneath a math proxy Champion
            if a.verdict == Verdict::DomainSplit && b.slot.task_domain == TaskDomain::OlympiadMath
                || b.verdict == Verdict::DomainSplit
                    && a.slot.task_domain == TaskDomain::OlympiadMath
            {
                findings.push(StackCollisionFinding {
                    severity: "warning".into(),
                    strategy_a: a.id.clone(),
                    strategy_b: b.id.clone(),
                    kind: "domain_split_advisory".into(),
                    detail: format!(
                        "'{}' has a verified cross-domain split (gains Science/Speed, dips RL Math). Keep disabled on pure Olympiad Math runs or verify jointly with `localdyno lab cross-check`.",
                        if a.verdict == Verdict::DomainSplit { &a.id } else { &b.id }
                    ),
                });
            }
        }
    }

    findings
}

fn audit_single_strategy(
    s: &StrategySummary,
    related_collisions: &[&StackCollisionFinding],
) -> (CrossCheckStatus, String) {
    if let Some(blocker) = related_collisions.iter().find(|c| c.severity == "blocker") {
        return (CrossCheckStatus::BlockedCollision, blocker.detail.clone());
    }
    if s.verdict == Verdict::DomainSplit {
        return (
            CrossCheckStatus::DomainTradeoff,
            "Verified win on primary domain + speedup, with honest regression on guard domain; opt-in per workload.".into(),
        );
    }
    if let Some(warn) = related_collisions.iter().find(|c| c.severity == "warning") {
        return (CrossCheckStatus::NeedsJointCrossCheck, warn.detail.clone());
    }
    if s.slot.layer == Layer::ProxyDag {
        (
            CrossCheckStatus::VerifiedSafe,
            "Active inside Rust O(1) proxy with paired McNemar & cap-rate verification.".into(),
        )
    } else {
        (
            CrossCheckStatus::VerifiedSafe,
            "Verified compatible for this model class; apply at engine/weight launch time.".into(),
        )
    }
}

fn to_recommendation(
    s: &StrategySummary,
    surface: ExecutionSurface,
    cross_check: CrossCheckStatus,
    cross_check_reason: String,
) -> StackLayerRecommendation {
    let quality_guard_ok = s
        .receipts
        .first()
        .map(|r| !r.computed.cap_guard_failed && r.computed.negative_controls_ok)
        .unwrap_or(false);
    let speed_delta_pct = s
        .receipts
        .first()
        .and_then(|r| r.computed.tok_s_delta_pct);
    StackLayerRecommendation {
        layer: s.slot.layer.clone(),
        subsystem: s.subsystem.clone(),
        surface,
        strategy_id: s.id.clone(),
        title: s.title.clone(),
        slot_id: s.slot_id.clone(),
        verdict: s.verdict.clone(),
        is_champion: s.is_champion,
        cross_check,
        cross_check_reason,
        quality_guard_ok,
        speed_delta_pct,
        acc_delta_pp: s.best_delta_pp,
        tok_ratio: s.best_tok_ratio,
        conflicts: s.conflicts_with.clone(),
        layer_params: s.manifest.layer_params.clone(),
    }
}

fn compatible_model_classes(eff: &ModelClass, model_id: &str) -> Vec<ModelClass> {
    let mut out = vec![ModelClass::Universal, eff.clone()];
    let m = model_id.to_lowercase();
    if *eff == ModelClass::DualRigHeterogeneous {
        out.push(ModelClass::Moe500bPlus);
        out.push(ModelClass::Moe30bA3b);
    } else if m.contains("35b") || m.contains("qwen4") {
        out.push(ModelClass::Moe30bA3b);
    } else if m.contains("594b") || m.contains("inkling-2-small") {
        out.push(ModelClass::Moe500bPlus);
    }
    out
}

fn tier_str(t: &ComputeTier) -> &'static str {
    match t {
        ComputeTier::ZeroExtraFlops => "zero_extra_flops",
        ComputeTier::SingleLow => "single_low",
        ComputeTier::TwoToThreeX => "two_to_three_x",
        ComputeTier::MultiCallHeavy => "multi_call_heavy",
        ComputeTier::DualRig => "dual_rig",
    }
}
