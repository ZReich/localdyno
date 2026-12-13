use crate::dag::synthesize_adhoc_stack_manifest;
use crate::frontier::{
    build_agent_missions, build_model_dyno_sheets, build_profile_boards, build_research_frontier,
    check_profile_eligibility, dag_topology_hash, profile_score, AgentMission, ModelDynoSheet,
    ProfileBoard, ResearchFrontier,
};
use crate::privacy;
use crate::schema::{
    manifest_is_faithfully_executable, BountyItem, BountyKind, ComputedReceiptStats, ComputeTier,
    ContributorRef, DagOp, FrameCatalog, GoalProfile, Layer, LegacyCatalogEntry, ModelClass,
    Receipt, SlotKey, StackMode, StrategyManifest, TaskDomain, TypedMeasurement, Verdict,
    VerificationLevel, MEASUREMENT_KINDS, RECEIPT_SCHEMA_VERSION, STRATEGY_SCHEMA_VERSION,
};
use crate::stats::{compute_receipt_stats, pareto_dominates};
use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::sync::Arc;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedReceiptRecord {
    pub file: String,
    pub receipt: Receipt,
    pub computed: ComputedReceiptStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategySummary {
    pub id: String,
    pub version: String,
    pub sha256: String,
    pub file: String,
    pub title: String,
    pub plain_summary: String,
    pub engineer_summary: String,
    pub slot: SlotKey,
    pub slot_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subsystem: Option<String>,
    pub authors: Vec<ContributorRef>,
    pub tags: Vec<String>,
    pub conflicts_with: Vec<String>,
    pub is_zombie_synergy: bool,
    pub derived_from: Vec<String>,
    pub combinator: Option<String>,
    pub executable_in_proxy: bool,
    pub dag_node_count: usize,
    pub verdict: Verdict,
    pub badges: Vec<String>,
    pub is_champion: bool,
    pub on_pareto_frontier: bool,
    pub reproduction_count: usize,
    pub receipt_count: usize,
    #[serde(default)]
    pub primary_n_items: usize,
    pub total_items_tested: usize,
    pub best_acc: Option<f64>,
    pub best_baseline_acc: Option<f64>,
    pub best_delta_pp: Option<f64>,
    pub best_mcnemar_p: Option<f64>,
    pub best_n01: usize,
    pub best_n10: usize,
    pub avg_candidate_tok: Option<f64>,
    pub best_tok_ratio: Option<f64>,
    /// Unit of `best_tok_ratio`: `tok` (completion tokens) or `bpw` (bit-width ratio).
    #[serde(default = "default_cost_unit")]
    pub cost_unit: String,
    /// Typed physical measurements from the primary receipt (bit-widths, KL divergence, throughput).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measurements: Vec<TypedMeasurement>,
    /// True when every receipt reuses its sweep-selection items: such a strategy cannot dethrone a confirmed Champion.
    #[serde(default)]
    pub provisional: bool,
    /// Exact named comparator of the primary receipt (`"Stock"`, `"WILD-P1"`, etc.).
    #[serde(default = "default_baseline_label_summary")]
    pub best_baseline_label: String,
    /// Wall-clock latency ratio (`candidate_ms / baseline_ms`) ONLY when actually measured (`None` = untimed, renders `—`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_wall_ratio: Option<f64>,
    #[serde(default)]
    pub has_token_telemetry: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_ci90_low: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_ci90_high: Option<f64>,
    #[serde(default)]
    pub underpowered: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dag_topology_hash: Option<String>,
    pub models_tested: Vec<String>,
    pub receipts: Vec<VerifiedReceiptRecord>,
    pub manifest: StrategyManifest,
}

fn default_cost_unit() -> String {
    "tok".to_string()
}

fn default_baseline_label_summary() -> String {
    "Stock".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotChampionEntry {
    pub slot_id: String,
    pub slot: SlotKey,
    pub champion_id: Option<String>,
    pub champion_title: Option<String>,
    pub champion_acc: Option<f64>,
    pub champion_delta_pp: Option<f64>,
    pub champion_tok_ratio: Option<f64>,
    pub pareto_frontier_ids: Vec<String>,
    pub total_strategies: usize,
    pub verified_wins: usize,
    pub honest_kills: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContributorLeaderboardRow {
    pub github: String,
    pub name: String,
    pub x_handle: Option<String>,
    pub champions_held: usize,
    pub verified_wins: usize,
    pub honest_kills: usize,
    pub zombie_synergies: usize,
    pub reproductions: usize,
    pub strategies_authored: usize,
    pub total_paired_items: usize,
    pub credit_score: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubMeta {
    pub generated_at: String,
    pub schema_version: String,
    pub total_strategies: usize,
    pub proxy_executable_strategies: usize,
    pub total_receipts: usize,
    pub total_paired_items: usize,
    pub active_champions: usize,
    pub verified_wins: usize,
    pub domain_splits: usize,
    pub honest_kills: usize,
    pub zombie_synergies: usize,
    pub total_slots: usize,
    #[serde(default)]
    pub untested_bounties: usize,
    #[serde(default)]
    pub scouted_leads: usize,
    pub legacy_catalog_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvaluatedOrgCredit {
    pub org_slug: String,
    pub org_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_url: Option<String>,
    pub models: Vec<String>,
    pub receipts: usize,
    pub total_paired_items: usize,
    pub engines: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubIndex {
    pub meta: HubMeta,
    pub slots: Vec<SlotChampionEntry>,
    pub strategies: Vec<StrategySummary>,
    pub contributors: Vec<ContributorLeaderboardRow>,
    #[serde(default)]
    pub evaluated_orgs: Vec<EvaluatedOrgCredit>,
    #[serde(default)]
    pub bounties: Vec<BountyItem>,
    #[serde(default)]
    pub scout_intake: Vec<crate::scout::ScoutLead>,
    #[serde(default)]
    pub profile_boards: Vec<ProfileBoard>,
    #[serde(default)]
    pub model_dyno_sheets: Vec<ModelDynoSheet>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub research_frontier: Option<ResearchFrontier>,
    #[serde(default)]
    pub agent_missions: Vec<AgentMission>,
    #[serde(default)]
    pub missions_by_profile: BTreeMap<String, Vec<AgentMission>>,
    pub legacy_catalog: Vec<LegacyCatalogEntry>,
}

#[derive(Debug, Clone)]
pub struct LoadedRegistry {
    pub root: PathBuf,
    /// Shared so every proxied request hands the DAG executor a pointer, not a deep copy.
    pub frames: Arc<FrameCatalog>,
    pub manifests: Arc<BTreeMap<String, StrategyManifest>>,
    pub hub: HubIndex,
    /// O(1) exact slot dispatch table -> active Champion strategy manifest
    pub slot_champions: HashMap<String, StrategyManifest>,
    /// O(1) fallback dispatch by `(task_domain, compute_tier)` -> best proxy_dag Champion
    pub domain_tier_champions: HashMap<(TaskDomain, ComputeTier), StrategyManifest>,
    /// O(1) fallback dispatch by `task_domain` -> highest-accuracy proxy_dag Champion
    pub domain_default_champions: HashMap<TaskDomain, StrategyManifest>,
    /// O(1) verified sampling Champion presets layered underneath proxy DAGs
    pub sampling_champions: HashMap<TaskDomain, StrategyManifest>,
    pub default_sampling_champion: Option<StrategyManifest>,
}

#[derive(Debug, Clone, Default)]
pub struct ValidationReport {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub strategies_checked: usize,
    pub receipts_checked: usize,
    pub legacy_entries_checked: usize,
}

impl ValidationReport {
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }
}

pub fn load_frames(root: &Path) -> Result<FrameCatalog> {
    let fp = root.join("prompts").join("frames.yaml");
    if !fp.exists() {
        return Ok(FrameCatalog::default());
    }
    let raw = fs::read_to_string(&fp)
        .with_context(|| format!("failed reading frame catalog {}", fp.display()))?;
    let catalog: FrameCatalog =
        serde_yaml::from_str(&raw).with_context(|| format!("invalid YAML in {}", fp.display()))?;
    Ok(catalog)
}

pub fn validate_and_load(root: &Path) -> Result<(LoadedRegistry, ValidationReport)> {
    let mut report = ValidationReport::default();
    let frames = load_frames(root)?;

    let strat_dir = root.join("registry").join("strategies");
    let rec_dir = root.join("registry").join("receipts");

    let mut manifests: BTreeMap<String, StrategyManifest> = BTreeMap::new();
    let mut manifest_files: BTreeMap<String, String> = BTreeMap::new();

    if strat_dir.exists() {
        let mut files: Vec<PathBuf> = fs::read_dir(&strat_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                matches!(
                    p.extension().and_then(|s| s.to_str()),
                    Some("yaml") | Some("yml") | Some("json")
                )
            })
            .collect();
        files.sort();

        for fp in files {
            report.strategies_checked += 1;
            let rel = fp
                .strip_prefix(root)
                .unwrap_or(&fp)
                .to_string_lossy()
                .replace('\\', "/");
            let raw = fs::read_to_string(&fp)?;
            for pf in privacy::scan_text(&raw) {
                report.errors.push(format!(
                    "{rel}: privacy violation [{}] -> {}",
                    pf.rule, pf.snippet
                ));
            }
            let manifest: StrategyManifest = match serde_yaml::from_str(&raw) {
                Ok(m) => m,
                Err(err) => {
                    report.errors.push(format!("{rel}: parse error -> {err}"));
                    continue;
                }
            };
            validate_strategy(&rel, &manifest, &frames, &mut report);
            if manifests.contains_key(&manifest.id) {
                report
                    .errors
                    .push(format!("{rel}: duplicate strategy id '{}'", manifest.id));
            } else {
                manifest_files.insert(manifest.id.clone(), rel);
                manifests.insert(manifest.id.clone(), manifest);
            }
        }
    }

    // Cross-strategy reference & cycle check for `call_strategy` / `stack` DAG ops
    validate_cross_strategy_stacks(&manifests, &manifest_files, &mut report);

    let mut receipts_by_strategy: BTreeMap<String, Vec<VerifiedReceiptRecord>> = BTreeMap::new();

    if rec_dir.exists() {
        let mut files: Vec<PathBuf> = fs::read_dir(&rec_dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        files.sort();

        let mut seen_receipt_ids = HashSet::new();
        for fp in files {
            report.receipts_checked += 1;
            let rel = fp
                .strip_prefix(root)
                .unwrap_or(&fp)
                .to_string_lossy()
                .replace('\\', "/");
            let raw = fs::read_to_string(&fp)?;
            for pf in privacy::scan_text(&raw) {
                report.errors.push(format!(
                    "{rel}: privacy violation [{}] -> {}",
                    pf.rule, pf.snippet
                ));
            }
            let receipt: Receipt = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(err) => {
                    report.errors.push(format!("{rel}: JSON error -> {err}"));
                    continue;
                }
            };
            if receipt.schema_version != RECEIPT_SCHEMA_VERSION {
                report.errors.push(format!(
                    "{rel}: unexpected schema_version '{}' (expected '{}')",
                    privacy::redact_if_private(&receipt.schema_version),
                    RECEIPT_SCHEMA_VERSION
                ));
            }
            if !seen_receipt_ids.insert(receipt.receipt_id.clone()) {
                report.errors.push(format!(
                    "{rel}: duplicate receipt_id '{}'",
                    privacy::redact_if_private(&receipt.receipt_id)
                ));
            }
            // New submissions are rejected for this in `audit_submission`; checked-in history only warns.
            let dupes = redacted_ids(&duplicate_item_ids(&receipt));
            if !dupes.is_empty() {
                report.warnings.push(format!(
                    "{rel}: duplicate paired item ids {dupes:?} (each item must be counted once)"
                ));
            }
            if let Some(xh) = receipt.submitter.x_handle.as_deref() {
                if !is_valid_x_handle(xh) {
                    report.errors.push(format!(
                        "{rel}: invalid submitter x_handle '{xh}' (expected optional '@' + 1..15 [A-Za-z0-9_])"
                    ));
                }
            }
            let strategy = manifests.get(&receipt.strategy_id);
            if strategy.is_none() {
                report.errors.push(format!(
                    "{rel}: references unknown strategy_id '{}'",
                    privacy::redact_if_private(&receipt.strategy_id)
                ));
            }
            if receipt.verification_level == VerificationLevel::ItemVerified
                && receipt.items.is_empty()
            {
                report.errors.push(format!(
                    "{rel}: item_verified receipt has 0 paired items"
                ));
            }
            if receipt.verification_level == VerificationLevel::LegacySummary
                && receipt.items.is_empty()
                && receipt.summary_override.is_none()
            {
                report.errors.push(format!(
                    "{rel}: legacy_summary receipt missing summary_override"
                ));
            }
            validate_measurements(&rel, &receipt.measurements, &mut report);

            let computed = compute_receipt_stats(&receipt, strategy);
            if computed.infra_error_count > 0 {
                report.warnings.push(format!(
                    "{rel}: {} of {} items hit a grader infrastructure error; verdict forced to inconclusive. Fix the sandbox (`python` on PATH, scripts/code_sandbox_eval.py) and re-run.",
                    computed.infra_error_count, computed.n_items
                ));
            }
            receipts_by_strategy
                .entry(receipt.strategy_id.clone())
                .or_default()
                .push(VerifiedReceiptRecord {
                    file: rel,
                    receipt,
                    computed,
                });
        }
    }

    // Load optional imported local-ai-lab legacy catalog
    let legacy_path = root.join("registry").join("seed_catalog_local_ai_lab.json");
    let legacy_catalog: Vec<LegacyCatalogEntry> = if legacy_path.exists() {
        let raw = fs::read_to_string(&legacy_path)?;
        for pf in privacy::scan_text(&raw) {
            report.errors.push(format!(
                "registry/seed_catalog_local_ai_lab.json: privacy violation [{}] -> {}",
                pf.rule, pf.snippet
            ));
        }
        let entries: Vec<LegacyCatalogEntry> = serde_json::from_str(&raw)
            .context("invalid registry/seed_catalog_local_ai_lab.json")?;
        report.legacy_entries_checked = entries.len();
        entries
    } else {
        Vec::new()
    };

    // Build initial strategy summaries
    let mut summaries: Vec<StrategySummary> = Vec::new();
    for (id, manifest) in &manifests {
        let recs = receipts_by_strategy.remove(id).unwrap_or_default();
        let file = manifest_files.get(id).cloned().unwrap_or_default();
        let summary = build_strategy_summary(manifest, &file, recs, &manifests);
        summaries.push(summary);
    }

    // King-of-the-Hill Pareto Promotion per 4-axis slot
    let mut by_slot: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, s) in summaries.iter().enumerate() {
        by_slot.entry(s.slot_id.clone()).or_default().push(idx);
    }

    let mut slots: Vec<SlotChampionEntry> = Vec::new();
    let mut slot_champions: HashMap<String, StrategyManifest> = HashMap::new();
    let mut domain_tier_champions: HashMap<(TaskDomain, ComputeTier), (f64, StrategyManifest)> =
        HashMap::new();
    let mut domain_default_champions: HashMap<TaskDomain, (f64, StrategyManifest)> = HashMap::new();
    let mut sampling_champions: HashMap<TaskDomain, (f64, StrategyManifest)> = HashMap::new();
    let mut default_sampling_champion: Option<(f64, StrategyManifest)> = None;

    for (slot_id, idxs) in by_slot {
        let slot_key = summaries[idxs[0]].slot.clone();
        // Eligible winners inside this slot
        let winners: Vec<usize> = idxs
            .iter()
            .copied()
            .filter(|&i| {
                let s = &summaries[i];
                s.verdict == Verdict::VerifiedWin && s.best_acc.is_some()
            })
            .collect();
        // A provisional win (evidence = its own sweep-selection items) may hold an otherwise empty
        // throne, but it never competes against a confirmed winner for the same crown.
        let same_crown = |a: usize, b: usize| {
            slot_key.layer == Layer::ProxyDag || summaries[a].subsystem == summaries[b].subsystem
        };
        let eligible: Vec<usize> = winners
            .iter()
            .copied()
            .filter(|&i| {
                !summaries[i].provisional
                    || !winners
                        .iter()
                        .any(|&j| !summaries[j].provisional && same_crown(i, j))
            })
            .collect();

        // Compute Pareto frontier among eligible winners
        let mut pareto_idxs = Vec::new();
        for &i in &eligible {
            let a_acc = summaries[i].best_acc.unwrap_or(0.0);
            let a_tok = summaries[i].best_tok_ratio.unwrap_or(1.0);
            let dominated = eligible.iter().any(|&j| {
                i != j
                    && summaries[i].subsystem == summaries[j].subsystem
                    && pareto_dominates(
                        summaries[j].best_acc.unwrap_or(0.0),
                        summaries[j].best_tok_ratio.unwrap_or(1.0),
                        a_acc,
                        a_tok,
                    )
            });
            if !dominated {
                pareto_idxs.push(i);
                summaries[i].on_pareto_frontier = true;
                summaries[i].badges.push("pareto_frontier".to_string());
            }
        }

        // For non-proxy layers (engine_kernel, quant_recipe, whitebox_hooks, sampling), allow orthogonal
        // disjoint `subsystem` keys (e.g., `prefill_attn`, `moe_gemm`, `kv_cache`) to EACH hold Champion status
        // simultaneously so 3-4 orthogonal speed/quant recipes stack cleanly without knocking each other out!
        let mut crowned_idxs: Vec<usize> = Vec::new();
        if slot_key.layer != Layer::ProxyDag {
            let mut by_sub: BTreeMap<Option<String>, Vec<usize>> = BTreeMap::new();
            for &pi in &pareto_idxs {
                by_sub
                    .entry(summaries[pi].subsystem.clone())
                    .or_default()
                    .push(pi);
            }
            for (_sub, sub_idxs) in by_sub {
                if let Some(best_ci) = sub_idxs.iter().copied().max_by(|&a, &b| {
                    champion_utility(&summaries[a])
                        .partial_cmp(&champion_utility(&summaries[b]))
                        .unwrap_or(std::cmp::Ordering::Equal)
                }) {
                    crowned_idxs.push(best_ci);
                }
            }
        } else if let Some(ci) = pareto_idxs.iter().copied().max_by(|&a, &b| {
            champion_utility(&summaries[a])
                .partial_cmp(&champion_utility(&summaries[b]))
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            crowned_idxs.push(ci);
        }

        // Primary representative Champion for slot table display
        let champion_idx = crowned_idxs.iter().copied().max_by(|&a, &b| {
            champion_utility(&summaries[a])
                .partial_cmp(&champion_utility(&summaries[b]))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut champ_id = None;
        let mut champ_title = None;
        let mut champ_acc = None;
        let mut champ_delta = None;
        let mut champ_tok = None;

        for &ci in &crowned_idxs {
            summaries[ci].is_champion = true;
            summaries[ci].badges.push("champion".to_string());
            let cs = &summaries[ci];
            if cs.slot.layer == Layer::Sampling {
                let sc = champion_utility(cs);
                let upd = sampling_champions
                    .get(&slot_key.task_domain)
                    .map(|(old, _)| sc > *old)
                    .unwrap_or(true);
                if upd {
                    sampling_champions.insert(slot_key.task_domain.clone(), (sc, cs.manifest.clone()));
                }
                if default_sampling_champion.as_ref().map(|(old, _)| sc > *old).unwrap_or(true) {
                    default_sampling_champion = Some((sc, cs.manifest.clone()));
                }
            }
        }

        if let Some(ci) = champion_idx {
            let cs = &summaries[ci];
            champ_id = Some(cs.id.clone());
            champ_title = Some(cs.title.clone());
            champ_acc = cs.best_acc;
            champ_delta = cs.best_delta_pp;
            champ_tok = cs.best_tok_ratio;

            if slot_key.layer != Layer::ProxyDag {
                slot_champions.insert(slot_id.clone(), cs.manifest.clone());
            }
        }

        // For live proxy dispatch (`Layer::ProxyDag`), populate the dispatch tables strictly from
        // faithfully executable DAGs so placeholder research manifests neither execute nor shadow
        // real executable winners in the same slot.
        if slot_key.layer == Layer::ProxyDag {
            let exec_champ_idx = pareto_idxs
                .iter()
                .copied()
                .filter(|&i| summaries[i].executable_in_proxy)
                .max_by(|&a, &b| {
                    champion_utility(&summaries[a])
                        .partial_cmp(&champion_utility(&summaries[b]))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .or_else(|| {
                    eligible
                        .iter()
                        .copied()
                        .filter(|&i| summaries[i].executable_in_proxy)
                        .max_by(|&a, &b| {
                            champion_utility(&summaries[a])
                                .partial_cmp(&champion_utility(&summaries[b]))
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                });
            if let Some(eci) = exec_champ_idx {
                let cs = &summaries[eci];
                slot_champions.insert(slot_id.clone(), cs.manifest.clone());
                let score = champion_utility(cs);
                let dt_key = (slot_key.task_domain.clone(), slot_key.compute_tier.clone());
                let update_dt = domain_tier_champions
                    .get(&dt_key)
                    .map(|(old, _)| score > *old)
                    .unwrap_or(true);
                if update_dt {
                    domain_tier_champions.insert(dt_key, (score, cs.manifest.clone()));
                }
                let update_dom = domain_default_champions
                    .get(&slot_key.task_domain)
                    .map(|(old, _)| score > *old)
                    .unwrap_or(true);
                if update_dom {
                    domain_default_champions
                        .insert(slot_key.task_domain.clone(), (score, cs.manifest.clone()));
                }
            }
        }

        let verified_wins = idxs
            .iter()
            .filter(|&&i| summaries[i].verdict == Verdict::VerifiedWin)
            .count();
        let honest_kills = idxs
            .iter()
            .filter(|&&i| {
                matches!(
                    summaries[i].verdict,
                    Verdict::HonestKill | Verdict::ControlRejected
                )
            })
            .count();

        slots.push(SlotChampionEntry {
            slot_id,
            slot: slot_key,
            champion_id: champ_id,
            champion_title: champ_title,
            champion_acc: champ_acc,
            champion_delta_pp: champ_delta,
            champion_tok_ratio: champ_tok,
            pareto_frontier_ids: pareto_idxs
                .iter()
                .map(|&i| summaries[i].id.clone())
                .collect(),
            total_strategies: idxs.len(),
            verified_wins,
            honest_kills,
        });
    }

    // Sort strategies: Champions first, then Verified Wins, Domain Splits, Kills
    summaries.sort_by(|a, b| {
        b.is_champion
            .cmp(&a.is_champion)
            .then_with(|| verdict_rank(&a.verdict).cmp(&verdict_rank(&b.verdict)))
            .then_with(|| {
                b.best_delta_pp
                    .unwrap_or(-999.0)
                    .partial_cmp(&a.best_delta_pp.unwrap_or(-999.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.id.cmp(&b.id))
    });

    // Aggregate Contributor Hall of Fame (including automatic lineage co-credit for composite stacks!)
    let contributors = build_contributor_leaderboard(&summaries, &manifests);

    // Automatically aggregate all evaluated open-weight labs & models directly from receipts
    let evaluated_orgs = build_evaluated_orgs(&summaries);

    // Deterministically compute the Untested Bounties Queue so ZERO research ever gets lost!
    let bounties = build_bounty_queue(&summaries);

    // Load quarantined community scout leads (`registry/scout_intake.json`) if present
    let scout_intake = crate::scout::load_scout_intake(root);

    // Pure-Rust Goal Profile Boards, Model Dyno Sheets, Research Frontier, and Safe Agent Missions
    let profile_boards = build_profile_boards(&summaries);
    let model_dyno_sheets = build_model_dyno_sheets(&summaries, &profile_boards);
    let research_frontier = build_research_frontier(&summaries, &manifests, &profile_boards);
    let agent_missions = build_agent_missions(
        &summaries,
        &profile_boards,
        &research_frontier,
        &scout_intake,
        &GoalProfile::Balanced,
        None,
        None,
        24,
    );
    let mut missions_by_profile: BTreeMap<String, Vec<AgentMission>> = BTreeMap::new();
    for prof in GoalProfile::all() {
        missions_by_profile.insert(
            prof.slug().to_string(),
            build_agent_missions(
                &summaries,
                &profile_boards,
                &research_frontier,
                &scout_intake,
                &prof,
                None,
                None,
                14,
            ),
        );
    }

    let total_receipts: usize = summaries.iter().map(|s| s.receipt_count).sum();
    let total_paired_items: usize = summaries.iter().map(|s| s.total_items_tested).sum();
    let active_champions = summaries.iter().filter(|s| s.is_champion).count();
    let verified_wins = summaries
        .iter()
        .filter(|s| s.verdict == Verdict::VerifiedWin)
        .count();
    let domain_splits = summaries
        .iter()
        .filter(|s| s.verdict == Verdict::DomainSplit)
        .count();
    let honest_kills = summaries
        .iter()
        .filter(|s| {
            matches!(
                s.verdict,
                Verdict::HonestKill | Verdict::ControlRejected | Verdict::Saturated
            )
        })
        .count();
    let zombie_synergies = summaries.iter().filter(|s| s.is_zombie_synergy).count();
    let proxy_executable_strategies = summaries.iter().filter(|s| s.executable_in_proxy).count();

    let hub = HubIndex {
        meta: HubMeta {
            generated_at: Utc::now().to_rfc3339(),
            schema_version: "localdyno-hub-v1".to_string(),
            total_strategies: summaries.len(),
            proxy_executable_strategies,
            total_receipts,
            total_paired_items,
            active_champions,
            verified_wins,
            domain_splits,
            honest_kills,
            zombie_synergies,
            total_slots: slots.len(),
            untested_bounties: bounties.len(),
            scouted_leads: scout_intake.len(),
            legacy_catalog_count: legacy_catalog.len(),
        },
        slots,
        strategies: summaries,
        contributors,
        evaluated_orgs,
        bounties,
        scout_intake,
        profile_boards,
        model_dyno_sheets,
        research_frontier: Some(research_frontier),
        agent_missions,
        missions_by_profile,
        legacy_catalog,
    };

    let loaded = LoadedRegistry {
        root: root.to_path_buf(),
        frames: Arc::new(frames),
        manifests: Arc::new(manifests),
        hub,
        slot_champions,
        domain_tier_champions: domain_tier_champions
            .into_iter()
            .map(|(k, (_, m))| (k, m))
            .collect(),
        domain_default_champions: domain_default_champions
            .into_iter()
            .map(|(k, (_, m))| (k, m))
            .collect(),
        sampling_champions: sampling_champions
            .into_iter()
            .map(|(k, (_, m))| (k, m))
            .collect(),
        default_sampling_champion: default_sampling_champion.map(|(_, m)| m),
    };

    Ok((loaded, report))
}

impl LoadedRegistry {
    /// O(1) runtime strategy resolution for the smart proxy:
    /// 1. Explicit strategy ID (`X-Dyno-Strategy` or `model` suffix `@strategy_id`)
    /// 2. Exact 4-axis slot Champion lookup
    /// 3. `(task_domain, compute_tier)` Champion lookup
    /// 4. `task_domain` default Champion lookup
    pub fn resolve_strategy(
        &self,
        explicit_id: Option<&str>,
        domain: Option<&TaskDomain>,
        tier: Option<&ComputeTier>,
        model_class: Option<&ModelClass>,
    ) -> Option<&StrategyManifest> {
        if let Some(id) = explicit_id {
            if let Some(m) = self.manifests.get(id) {
                if m.dag.is_some() {
                    return Some(m);
                }
            }
        }
        if let (Some(dom), Some(tr)) = (domain, tier) {
            if let Some(mc) = model_class {
                let exact = SlotKey {
                    layer: Layer::ProxyDag,
                    model_class: mc.clone(),
                    task_domain: dom.clone(),
                    compute_tier: tr.clone(),
                }
                .canonical_id();
                if let Some(m) = self.slot_champions.get(&exact) {
                    return Some(m);
                }
            }
            let univ = SlotKey {
                layer: Layer::ProxyDag,
                model_class: ModelClass::Universal,
                task_domain: dom.clone(),
                compute_tier: tr.clone(),
            }
            .canonical_id();
            if let Some(m) = self.slot_champions.get(&univ) {
                return Some(m);
            }
            if let Some(m) = self.domain_tier_champions.get(&(dom.clone(), tr.clone())) {
                return Some(m);
            }
        }
        if let Some(dom) = domain {
            if let Some(m) = self.domain_default_champions.get(dom) {
                return Some(m);
            }
        }
        None
    }

    /// Resolves either an O(1) registered strategy OR an ad-hoc live multi-strategy stack
    /// (`stratA+stratB[+stratC]` via `X-Dyno-Strategy` or `model@stratA+stratB`).
    pub fn resolve_strategy_owned(
        &self,
        explicit_id: Option<&str>,
        domain: Option<&TaskDomain>,
        tier: Option<&ComputeTier>,
        model_class: Option<&ModelClass>,
    ) -> Option<StrategyManifest> {
        if let Some(id) = explicit_id {
            if id.contains('+') {
                let parts: Vec<String> = id
                    .split('+')
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect();
                if let Ok(synth) =
                    synthesize_adhoc_stack_manifest(&parts, &self.manifests, StackMode::SequentialRefine)
                {
                    return Some(synth);
                }
            }
        }
        self.resolve_strategy(explicit_id, domain, tier, model_class)
            .cloned()
    }

    /// Profile-aware O(1) runtime strategy resolution honoring explicit tier/model_class AND hard
    /// latency/token guardrails on EVERY automatic return path. Returns `None` (clean passthrough)
    /// whenever no profile-eligible strategy exists.
    pub fn resolve_strategy_for_profile(
        &self,
        profile: &GoalProfile,
        explicit_id: Option<&str>,
        domain: Option<&TaskDomain>,
        tier: Option<&ComputeTier>,
        model_class: Option<&ModelClass>,
    ) -> Option<StrategyManifest> {
        if explicit_id.is_some() {
            return self
                .resolve_strategy_owned(explicit_id, domain, tier, model_class)
                .filter(|m| {
                    m.dag
                        .as_ref()
                        .map(crate::schema::dag_is_faithfully_executable)
                        .unwrap_or(false)
                });
        }
        let is_eligible = |m: &StrategyManifest| -> bool {
            self.hub
                .strategies
                .iter()
                .find(|s| s.id == m.id)
                .map(|s| s.executable_in_proxy && check_profile_eligibility(profile, s).is_ok())
                .unwrap_or(false)
        };
        // 1. Honor explicit tier + compatible model class FIRST among profile-eligible slot Champions
        if let (Some(dom), Some(tr)) = (domain, tier) {
            if let Some(mc) = model_class {
                let exact = SlotKey {
                    layer: Layer::ProxyDag,
                    model_class: mc.clone(),
                    task_domain: dom.clone(),
                    compute_tier: tr.clone(),
                }
                .canonical_id();
                if let Some(m) = self.slot_champions.get(&exact).filter(|m| is_eligible(m)) {
                    return Some(m.clone());
                }
            }
            let univ = SlotKey {
                layer: Layer::ProxyDag,
                model_class: ModelClass::Universal,
                task_domain: dom.clone(),
                compute_tier: tr.clone(),
            }
            .canonical_id();
            if let Some(m) = self.slot_champions.get(&univ).filter(|m| is_eligible(m)) {
                return Some(m.clone());
            }
            if let Some(m) = self
                .domain_tier_champions
                .get(&(dom.clone(), tr.clone()))
                .filter(|m| is_eligible(m))
            {
                return Some(m.clone());
            }
        }
        // 2. Domain Champion under this GoalProfile's precomputed Pareto board
        if let Some(dom) = domain {
            let dom_str = dom.to_string();
            if let Some(board) = self.hub.profile_boards.iter().find(|b| &b.profile == profile) {
                if let Some(pick) = board.domain_champions.get(&dom_str) {
                    if let Some(m) = self.manifests.get(&pick.strategy_id) {
                        if m.dag.is_some() && is_eligible(m) {
                            return Some(m.clone());
                        }
                    }
                }
            }
        }
        // 3. No profile-eligible candidate -> clean passthrough (never violate profile caps!)
        None
    }

    /// O(1) lookup for an active `sampling` Champion preset eligible under the selected GoalProfile.
    pub fn resolve_sampling_champion_for_profile(
        &self,
        profile: &GoalProfile,
        domain: Option<&TaskDomain>,
    ) -> Option<&StrategyManifest> {
        let cand = self.resolve_sampling_champion(domain)?;
        let ok = self
            .hub
            .strategies
            .iter()
            .find(|s| s.id == cand.id)
            .map(|s| check_profile_eligibility(profile, s).is_ok())
            .unwrap_or(false);
        if ok {
            Some(cand)
        } else {
            None
        }
    }

    /// O(1) lookup for an active `sampling` Champion preset to layer underneath a live `proxy_dag`.
    pub fn resolve_sampling_champion(&self, domain: Option<&TaskDomain>) -> Option<&StrategyManifest> {
        if let Some(dom) = domain {
            if let Some(m) = self.sampling_champions.get(dom) {
                return Some(m);
            }
        }
        self.default_sampling_champion.as_ref()
    }
}

/// Honest lower-bound Champion utility (replaces raw `acc*100` where +1 item at n=12 dominated large-N wins).
fn champion_utility(s: &StrategySummary) -> f64 {
    profile_score(&GoalProfile::Balanced, s)
}

fn verdict_rank(v: &Verdict) -> u8 {
    match v {
        Verdict::VerifiedWin => 0,
        Verdict::DomainSplit => 1,
        Verdict::Inconclusive => 2,
        Verdict::Saturated => 3,
        Verdict::HonestKill => 4,
        Verdict::ControlRejected => 5,
    }
}

fn build_strategy_summary(
    manifest: &StrategyManifest,
    file: &str,
    mut receipts: Vec<VerifiedReceiptRecord>,
    manifests: &BTreeMap<String, StrategyManifest>,
) -> StrategySummary {
    // Prefer confirmed (non-provisional), then item-verified, then larger N receipts first
    receipts.sort_by(|a, b| {
        let la = matches!(a.receipt.verification_level, VerificationLevel::ItemVerified);
        let lb = matches!(b.receipt.verification_level, VerificationLevel::ItemVerified);
        a.computed
            .provisional
            .cmp(&b.computed.provisional)
            .then_with(|| lb.cmp(&la))
            .then_with(|| b.computed.n_items.cmp(&a.computed.n_items))
            .then_with(|| a.receipt.receipt_id.cmp(&b.receipt.receipt_id))
    });

    let total_items_tested: usize = receipts.iter().map(|r| r.computed.n_items).sum();
    let models_tested: Vec<String> = receipts
        .iter()
        .map(|r| r.receipt.fingerprint.model_id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    // Count independent reproductions: receipts marked `is_reproduction` OR distinct models beyond first
    let mut repro_keys: BTreeSet<String> = BTreeSet::new();
    for (idx, r) in receipts.iter().enumerate() {
        if r.receipt.is_reproduction || idx > 0 {
            repro_keys.insert(format!(
                "{}::{}::{}",
                r.receipt.submitter.github.to_lowercase(),
                r.receipt.fingerprint.model_id,
                r.receipt.fingerprint.hardware_chip
            ));
        }
    }
    let reproduction_count = repro_keys.len();

    let primary = receipts.first();
    let verdict = if let Some(p) = primary {
        // If any receipt fails negative controls, propagate ControlRejected
        if receipts
            .iter()
            .any(|r| r.computed.verdict == Verdict::ControlRejected)
        {
            Verdict::ControlRejected
        } else {
            p.computed.verdict.clone()
        }
    } else if manifest
        .declared_status
        .as_deref()
        .map(|s| s.eq_ignore_ascii_case("kill") || s.eq_ignore_ascii_case("honest_kill"))
        .unwrap_or(false)
    {
        Verdict::HonestKill
    } else {
        Verdict::Inconclusive
    };

    let mut badges = vec!["submitted".to_string()];
    match verdict {
        Verdict::VerifiedWin => badges.push("verified_win".to_string()),
        Verdict::DomainSplit => badges.push("domain_split".to_string()),
        Verdict::HonestKill => badges.push("honest_kill".to_string()),
        Verdict::ControlRejected => badges.push("control_rejected".to_string()),
        Verdict::Saturated => badges.push("saturated".to_string()),
        Verdict::Inconclusive => {}
    }
    if reproduction_count > 0 {
        badges.push(format!("reproduced_{}x", reproduction_count));
    }
    if manifest.lineage.is_zombie_synergy {
        badges.push("zombie_synergy".to_string());
    }
    let provisional = primary.map(|p| p.computed.provisional).unwrap_or(false);
    if provisional {
        badges.push("provisional".to_string());
    }

    let dag_node_count = manifest.dag.as_ref().map(|d| d.nodes.len()).unwrap_or(0);

    StrategySummary {
        id: manifest.id.clone(),
        version: manifest.version.clone(),
        sha256: manifest.canonical_sha256(),
        file: file.to_string(),
        title: manifest.title.clone(),
        plain_summary: manifest.plain_summary.clone(),
        engineer_summary: manifest.engineer_summary.clone(),
        slot_id: manifest.slot.canonical_id(),
        subsystem: manifest.subsystem.clone(),
        slot: manifest.slot.clone(),
        authors: manifest.authors.clone(),
        tags: manifest.tags.clone(),
        conflicts_with: manifest.conflicts_with.clone(),
        is_zombie_synergy: manifest.lineage.is_zombie_synergy,
        derived_from: manifest.lineage.derived_from.clone(),
        combinator: manifest.lineage.combinator.clone(),
        executable_in_proxy: manifest_is_faithfully_executable(manifest, manifests),
        dag_node_count,
        verdict,
        badges,
        is_champion: false,
        on_pareto_frontier: false,
        reproduction_count,
        receipt_count: receipts.len(),
        primary_n_items: primary.map(|r| r.computed.n_items).unwrap_or(0),
        total_items_tested,
        best_acc: primary.map(|r| r.computed.candidate_acc),
        best_baseline_acc: primary.map(|r| r.computed.baseline_acc),
        best_delta_pp: primary.map(|r| r.computed.delta_pp),
        best_mcnemar_p: primary.map(|r| r.computed.mcnemar_p),
        best_n01: primary.map(|r| r.computed.n01_improved).unwrap_or(0),
        best_n10: primary.map(|r| r.computed.n10_regressed).unwrap_or(0),
        avg_candidate_tok: primary.map(|r| r.computed.avg_candidate_tok),
        best_tok_ratio: primary.map(|r| r.computed.tok_ratio),
        cost_unit: primary
            .map(|r| r.computed.cost_unit.clone())
            .unwrap_or_else(default_cost_unit),
        measurements: primary
            .map(|r| r.computed.measurements.clone())
            .unwrap_or_default(),
        provisional,
        best_baseline_label: primary
            .map(|r| r.computed.baseline_label.clone())
            .unwrap_or_else(default_baseline_label_summary),
        best_wall_ratio: primary.and_then(|r| r.computed.wall_ratio),
        has_token_telemetry: primary
            .map(|r| r.computed.has_token_telemetry)
            .unwrap_or(false),
        best_ci90_low: primary.map(|r| r.computed.paired_delta_ci90_low),
        best_ci90_high: primary.map(|r| r.computed.paired_delta_ci90_high),
        underpowered: primary.map(|r| r.computed.is_underpowered).unwrap_or(false),
        dag_topology_hash: dag_topology_hash(manifest),
        models_tested,
        receipts,
        manifest: manifest.clone(),
    }
}

fn build_contributor_leaderboard(
    strategies: &[StrategySummary],
    manifests: &BTreeMap<String, StrategyManifest>,
) -> Vec<ContributorLeaderboardRow> {
    let mut map: BTreeMap<String, ContributorLeaderboardRow> = BTreeMap::new();

    for s in strategies {
        // Deduplicate per strategy so co-authors inherited from `derived_from` get clean credit without double-counting
        let mut credited_for_strategy: HashSet<String> = HashSet::new();
        let mut all_authors: Vec<ContributorRef> = s.authors.clone();
        if s.verdict == Verdict::VerifiedWin {
            for parent_id in &s.derived_from {
                if let Some(pm) = manifests.get(parent_id) {
                    for pa in &pm.authors {
                        all_authors.push(pa.clone());
                    }
                }
            }
        }
        for a in &all_authors {
            let key = a.github.to_lowercase();
            if !credited_for_strategy.insert(key.clone()) {
                continue;
            }
            let row = map
                .entry(key)
                .or_insert_with(|| ContributorLeaderboardRow {
                    github: a.github.clone(),
                    name: a.name.clone(),
                    x_handle: a.x_handle.clone(),
                    champions_held: 0,
                    verified_wins: 0,
                    honest_kills: 0,
                    zombie_synergies: 0,
                    reproductions: 0,
                    strategies_authored: 0,
                    total_paired_items: 0,
                    credit_score: 0,
                });
            if row.x_handle.is_none() && a.x_handle.is_some() {
                row.x_handle = a.x_handle.clone();
            }
            row.strategies_authored += 1;
            if s.is_champion {
                row.champions_held += 1;
            }
            if s.verdict == Verdict::VerifiedWin {
                row.verified_wins += 1;
            }
            if matches!(
                s.verdict,
                Verdict::HonestKill | Verdict::ControlRejected | Verdict::Saturated
            ) {
                row.honest_kills += 1;
            }
            if s.is_zombie_synergy && s.verdict == Verdict::VerifiedWin {
                row.zombie_synergies += 1;
            }
        }

        for r in &s.receipts {
            let sub = &r.receipt.submitter;
            let key = sub.github.to_lowercase();
            let row = map
                .entry(key)
                .or_insert_with(|| ContributorLeaderboardRow {
                    github: sub.github.clone(),
                    name: sub.name.clone(),
                    x_handle: sub.x_handle.clone(),
                    champions_held: 0,
                    verified_wins: 0,
                    honest_kills: 0,
                    zombie_synergies: 0,
                    reproductions: 0,
                    strategies_authored: 0,
                    total_paired_items: 0,
                    credit_score: 0,
                });
            row.total_paired_items += r.computed.n_items;
            if r.receipt.is_reproduction {
                row.reproductions += 1;
            }
        }
    }

    let mut rows: Vec<ContributorLeaderboardRow> = map
        .into_values()
        .map(|mut r| {
            // Transparent community credit formula: Champions, Verified Wins, Zombie Synergies,
            // Independent Reproductions, AND Honest Kills all earn visible credit!
            r.credit_score = r.champions_held * 100
                + r.verified_wins * 40
                + r.zombie_synergies * 60
                + r.reproductions * 35
                + r.honest_kills * 25;
            r
        })
        .collect();

    rows.sort_by(|a, b| {
        b.credit_score
            .cmp(&a.credit_score)
            .then_with(|| b.total_paired_items.cmp(&a.total_paired_items))
            .then_with(|| a.github.cmp(&b.github))
    });
    rows
}

fn validate_strategy(
    rel: &str,
    m: &StrategyManifest,
    frames: &FrameCatalog,
    report: &mut ValidationReport,
) {
    if m.schema_version != STRATEGY_SCHEMA_VERSION {
        report.errors.push(format!(
            "{rel}: unexpected schema_version '{}' (expected '{}')",
            m.schema_version, STRATEGY_SCHEMA_VERSION
        ));
    }
    if m.id.trim().is_empty()
        || !m
            .id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        report.errors.push(format!(
            "{rel}: id '{}' must be lowercase kebab-case [a-z0-9-]",
            m.id
        ));
    }
    if m.authors.is_empty() {
        report
            .errors
            .push(format!("{rel}: must include at least one author for attribution"));
    }
    for a in &m.authors {
        if let Some(xh) = a.x_handle.as_deref() {
            if !is_valid_x_handle(xh) {
                report.errors.push(format!(
                    "{rel}: invalid author x_handle '{xh}' (expected optional '@' + 1..15 [A-Za-z0-9_])"
                ));
            }
        }
    }
    if m.slot.layer == Layer::ProxyDag && m.dag.is_none() {
        report
            .errors
            .push(format!("{rel}: proxy_dag strategy must define a `dag` section"));
    }
    if let Some(dag) = &m.dag {
        let mut node_ids: HashSet<&str> = HashSet::new();
        for n in &dag.nodes {
            if !node_ids.insert(n.id.as_str()) {
                report
                    .errors
                    .push(format!("{rel}: duplicate DAG node id '{}'", n.id));
            }
        }
        if !node_ids.contains(dag.output.as_str()) {
            report.errors.push(format!(
                "{rel}: dag.output '{}' does not match any node id",
                dag.output
            ));
        }

        // Validate references & prompt frame IDs + cycle-free check via DFS
        let mut deps: HashMap<&str, Vec<&str>> = HashMap::new();
        for n in &dag.nodes {
            let mut n_deps = Vec::new();
            match &n.op {
                DagOp::ChatCall {
                    system_prompt_id, ..
                } => {
                    check_frame(rel, system_prompt_id.as_deref(), frames, report);
                }
                DagOp::Parallel {
                    branches,
                    early_cancel,
                } => {
                    if branches.is_empty() {
                        report
                            .errors
                            .push(format!("{rel}: parallel node '{}' has 0 branches", n.id));
                    }
                    if let Some(ec) = early_cancel {
                        if ec.min_agree == 0 && !ec.on_sandbox_pass {
                            report.errors.push(format!(
                                "{rel}: parallel node '{}' early_cancel must set min_agree >= 1 or on_sandbox_pass: true",
                                n.id
                            ));
                        }
                    }
                    for b in branches {
                        check_node_ref(rel, &n.id, b, &node_ids, report);
                        n_deps.push(b.as_str());
                    }
                }
                DagOp::StreamWatch {
                    source, on_exceed, ..
                } => {
                    check_node_ref(rel, &n.id, source, &node_ids, report);
                    check_node_ref(rel, &n.id, on_exceed, &node_ids, report);
                    n_deps.push(source.as_str());
                    n_deps.push(on_exceed.as_str());
                }
                DagOp::DetoxRelay {
                    input,
                    system_prompt_id,
                    ..
                } => {
                    check_node_ref(rel, &n.id, input, &node_ids, report);
                    check_frame(rel, system_prompt_id.as_deref(), frames, report);
                    n_deps.push(input.as_str());
                }
                DagOp::BlindJudge {
                    candidates,
                    fallback,
                    system_prompt_id,
                    ..
                } => {
                    if candidates.is_empty() {
                        report
                            .errors
                            .push(format!("{rel}: blind_judge '{}' has 0 candidates", n.id));
                    }
                    for c in candidates {
                        check_node_ref(rel, &n.id, c, &node_ids, report);
                        n_deps.push(c.as_str());
                    }
                    check_node_ref(rel, &n.id, fallback, &node_ids, report);
                    n_deps.push(fallback.as_str());
                    check_frame(rel, system_prompt_id.as_deref(), frames, report);
                }
                DagOp::SameCtxVerify {
                    input,
                    verify_prompt_id,
                    ..
                } => {
                    check_node_ref(rel, &n.id, input, &node_ids, report);
                    check_frame(rel, verify_prompt_id.as_deref(), frames, report);
                    n_deps.push(input.as_str());
                }
                DagOp::Vote {
                    candidates,
                    fallback,
                } => {
                    for c in candidates {
                        check_node_ref(rel, &n.id, c, &node_ids, report);
                        n_deps.push(c.as_str());
                    }
                    check_node_ref(rel, &n.id, fallback, &node_ids, report);
                    n_deps.push(fallback.as_str());
                }
                DagOp::Select { source } => {
                    check_node_ref(rel, &n.id, source, &node_ids, report);
                    n_deps.push(source.as_str());
                }
                DagOp::CallStrategy {
                    strategy_id,
                    input_node,
                    ..
                } => {
                    if strategy_id.trim().is_empty() {
                        report
                            .errors
                            .push(format!("{rel}: call_strategy '{}' has empty strategy_id", n.id));
                    }
                    if let Some(in_ref) = input_node {
                        check_node_ref(rel, &n.id, in_ref, &node_ids, report);
                        n_deps.push(in_ref.as_str());
                    }
                }
                DagOp::Stack { strategies, .. } => {
                    if strategies.len() < 2 || strategies.len() > crate::dag::MAX_STACK_STRATEGIES {
                        report.errors.push(format!(
                            "{rel}: stack node '{}' must list 2..{} strategy IDs (got {})",
                            n.id,
                            crate::dag::MAX_STACK_STRATEGIES,
                            strategies.len()
                        ));
                    }
                }
                DagOp::SandboxExec {
                    input,
                    test_node,
                    timeout_ms,
                    ..
                } => {
                    check_node_ref(rel, &n.id, input, &node_ids, report);
                    n_deps.push(input.as_str());
                    if let Some(tn) = test_node {
                        check_node_ref(rel, &n.id, tn, &node_ids, report);
                        n_deps.push(tn.as_str());
                    }
                    if *timeout_ms < crate::sandbox::MIN_TIMEOUT_MS
                        || *timeout_ms > crate::sandbox::MAX_TIMEOUT_MS
                    {
                        report.errors.push(format!(
                            "{rel}: sandbox_exec node '{}' timeout_ms must be {}..={} (got {})",
                            n.id,
                            crate::sandbox::MIN_TIMEOUT_MS,
                            crate::sandbox::MAX_TIMEOUT_MS,
                            timeout_ms
                        ));
                    }
                }
            }
            deps.insert(n.id.as_str(), n_deps);
        }

        // Cycle detection (3-color DFS)
        let mut color: HashMap<&str, u8> = HashMap::new();
        for &nid in &node_ids {
            if has_cycle(nid, &deps, &mut color) {
                report
                    .errors
                    .push(format!("{rel}: DAG contains a cycle involving '{nid}'"));
                break;
            }
        }
    }
}

/// Typed measurements must use a known `(kind, unit)` pair and finite values, so a chart can
/// never be handed a bit-width labelled as tokens or a KL value with no unit.
fn validate_measurements(rel: &str, measurements: &[TypedMeasurement], report: &mut ValidationReport) {
    for m in measurements {
        match MEASUREMENT_KINDS.iter().find(|(kind, _)| *kind == m.kind) {
            None => report.errors.push(format!(
                "{rel}: measurement kind '{}' is not one of {:?}",
                m.kind,
                MEASUREMENT_KINDS.map(|(kind, _)| kind)
            )),
            Some((_, unit)) if *unit != m.unit => report.errors.push(format!(
                "{rel}: measurement '{}' must use unit '{unit}' (got '{}')",
                m.kind, m.unit
            )),
            Some(_) => {}
        }
        if !m.baseline.is_finite() || !m.candidate.is_finite() {
            report.errors.push(format!(
                "{rel}: measurement '{}' has a non-finite baseline or candidate",
                m.kind
            ));
        }
        if m.label.trim().is_empty() {
            report
                .errors
                .push(format!("{rel}: measurement '{}' needs a label", m.kind));
        }
    }
}

fn is_valid_x_handle(handle: &str) -> bool {
    let raw = handle.strip_prefix('@').unwrap_or(handle);
    !raw.is_empty()
        && raw.len() <= 15
        && raw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn check_node_ref(
    rel: &str,
    from: &str,
    target: &str,
    node_ids: &HashSet<&str>,
    report: &mut ValidationReport,
) {
    if !node_ids.contains(target) {
        report.errors.push(format!(
            "{rel}: node '{from}' references unknown node '{target}'"
        ));
    }
}

fn check_frame(
    rel: &str,
    frame_id: Option<&str>,
    frames: &FrameCatalog,
    report: &mut ValidationReport,
) {
    if let Some(fid) = frame_id {
        if !frames.frames.contains_key(fid) {
            report.errors.push(format!(
                "{rel}: unknown system_prompt_id '{fid}' (not found in prompts/frames.yaml)"
            ));
        }
    }
}

fn has_cycle<'a>(
    node: &'a str,
    deps: &HashMap<&'a str, Vec<&'a str>>,
    color: &mut HashMap<&'a str, u8>,
) -> bool {
    match color.get(node).copied().unwrap_or(0) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    color.insert(node, 1);
    if let Some(children) = deps.get(node) {
        for &c in children {
            if has_cycle(c, deps, color) {
                return true;
            }
        }
    }
    color.insert(node, 2);
    false
}

/// Validates cross-strategy references (`call_strategy` / `stack`) and ensures no strategy-level cycles.
fn validate_cross_strategy_stacks(
    manifests: &BTreeMap<String, StrategyManifest>,
    manifest_files: &BTreeMap<String, String>,
    report: &mut ValidationReport,
) {
    let mut deps: HashMap<&str, Vec<&str>> = HashMap::new();
    for (id, m) in manifests {
        let rel = manifest_files.get(id).map(|s| s.as_str()).unwrap_or(id.as_str());
        let mut s_deps = Vec::new();
        if let Some(dag) = &m.dag {
            for n in &dag.nodes {
                match &n.op {
                    DagOp::CallStrategy { strategy_id, .. } => {
                        match manifests.get(strategy_id) {
                            None => report.errors.push(format!(
                                "{rel}: call_strategy '{}' references unknown strategy '{strategy_id}'",
                                n.id
                            )),
                            Some(t) if t.dag.is_none() => report.errors.push(format!(
                                "{rel}: call_strategy '{}' targets non-proxy strategy '{strategy_id}'",
                                n.id
                            )),
                            Some(_) => s_deps.push(strategy_id.as_str()),
                        }
                    }
                    DagOp::Stack { strategies, .. } => {
                        for sid in strategies {
                            match manifests.get(sid) {
                                None => report.errors.push(format!(
                                    "{rel}: stack '{}' references unknown strategy '{sid}'",
                                    n.id
                                )),
                                Some(t) if t.dag.is_none() => report.errors.push(format!(
                                    "{rel}: stack '{}' targets non-proxy strategy '{sid}'",
                                    n.id
                                )),
                                Some(_) => s_deps.push(sid.as_str()),
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        deps.insert(id.as_str(), s_deps);
    }

    let mut color: HashMap<&str, u8> = HashMap::new();
    for id in manifests.keys() {
        if has_cycle(id.as_str(), &deps, &mut color) {
            report.errors.push(format!(
                "strategy '{id}' participates in a cyclic stack/call_strategy dependency"
            ));
            break;
        }
    }
}

/// Deterministically generates the prioritized Untested Bounties Queue from the current registry
/// so newly contributed strategies, untested Champion+Sibling stacks, un-reproduced wins, and
/// untested Kill+Kill zombie pairs NEVER get buried or lost.
fn build_bounty_queue(strategies: &[StrategySummary]) -> Vec<BountyItem> {
    let mut bounties: Vec<BountyItem> = Vec::new();
    let mut covered_pairs: HashSet<(String, String)> = HashSet::new();

    for s in strategies {
        if s.derived_from.len() >= 2 {
            for i in 0..s.derived_from.len() {
                for j in (i + 1)..s.derived_from.len() {
                    let a = &s.derived_from[i];
                    let b = &s.derived_from[j];
                    let key = if a < b { (a.clone(), b.clone()) } else { (b.clone(), a.clone()) };
                    covered_pairs.insert(key);
                }
            }
        }
    }

    let conflicts = |a: &StrategySummary, b: &StrategySummary| -> bool {
        a.conflicts_with.contains(&b.id) || b.conflicts_with.contains(&a.id)
    };

    let proxy_wins: Vec<&StrategySummary> = strategies
        .iter()
        .filter(|s| s.executable_in_proxy && s.verdict == Verdict::VerifiedWin)
        .collect();
    let proxy_kills: Vec<&StrategySummary> = strategies
        .iter()
        .filter(|s| {
            s.executable_in_proxy
                && matches!(s.verdict, Verdict::HonestKill | Verdict::ControlRejected)
        })
        .collect();

    // 1) Priority 1: Untested Multi-Strategy Stacks (`Champion + Sibling Win` or `Champion + Orthogonal Wrapper`)
    let mut stack_seen: HashSet<(String, String)> = HashSet::new();
    let universal_wrappers: Vec<&StrategySummary> = proxy_wins
        .iter()
        .copied()
        .filter(|s| {
            s.id.contains("detox") || s.id.contains("blind-audit") || s.id.contains("same-ctx")
        })
        .collect();

    for champ in proxy_wins.iter().copied().filter(|s| s.is_champion) {
        let mut partners: Vec<&StrategySummary> = proxy_wins
            .iter()
            .copied()
            .filter(|s| s.id != champ.id && s.slot.task_domain == champ.slot.task_domain)
            .collect();
        for w in &universal_wrappers {
            if w.id != champ.id && !partners.iter().any(|p| p.id == w.id) {
                partners.push(w);
            }
        }
        // Prioritize newly graduated Zombie Synergy wins first so Kill+Kill wins are automatically
        // cross-checked against live Champions for potential stacking gains!
        partners.sort_by(|a, b| {
            b.is_zombie_synergy
                .cmp(&a.is_zombie_synergy)
                .then_with(|| b.best_delta_pp.unwrap_or(0.0).partial_cmp(&a.best_delta_pp.unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal))
        });
        for partner in partners.into_iter().take(3) {
            if conflicts(champ, partner) {
                continue;
            }
            let pk = if champ.id < partner.id {
                (champ.id.clone(), partner.id.clone())
            } else {
                (partner.id.clone(), champ.id.clone())
            };
            if covered_pairs.contains(&pk) || !stack_seen.insert(pk) {
                continue;
            }
            let dom = champ.slot.task_domain.clone();
            bounties.push(BountyItem {
                id: format!("bounty-stack-{}-{}", champ.id, partner.id),
                kind: BountyKind::UntestedStack,
                priority: 1,
                domain: dom.clone(),
                title: format!("Stack Test: {} + {}", champ.id, partner.id),
                rationale: format!(
                    "Both '{}' and '{}' are verified wins with zero declared conflicts, but have never been tested stacked head-to-head against '{}' on {}.",
                    champ.id, partner.id, champ.id, dom
                ),
                strategies: vec![champ.id.clone(), partner.id.clone()],
                baseline_strategy: Some(champ.id.clone()),
                recommended_command: format!(
                    "localdyno lab stack-sweep --endpoint http://127.0.0.1:8890/v1 --domain {dom} --max-depth 3"
                ),
                mcp_tool: "localdyno_stack_sweep".into(),
            });
        }
    }

    // 2) Priority 2: Verified Champions & Wins with 0 independent reproductions (`Submitted` -> `Reproduced`)
    for s in proxy_wins.iter().copied() {
        if s.reproduction_count == 0 {
            let dom = s.slot.task_domain.clone();
            bounties.push(BountyItem {
                id: format!("bounty-repro-{}", s.id),
                kind: BountyKind::NeedsReproduction,
                priority: if s.is_champion { 2 } else { 3 },
                domain: dom.clone(),
                title: format!("Reproduce {}: needs 2nd independent rig", s.id),
                rationale: format!(
                    "Currently verified on {} model(s) with 0 independent reproductions. Running paired A/B on your silicon earns a `Reproduced` badge and populates your model's matrix.",
                    s.models_tested.len()
                ),
                strategies: vec![s.id.clone()],
                baseline_strategy: None,
                recommended_command: format!(
                    "localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --strategy {} --domain {dom}",
                    s.id
                ),
                mcp_tool: "localdyno_reproduce_champion".into(),
            });
        }
    }

    // 3) Priority 3: Untested Kill + Kill Zombie Synergy pairs (top 6 non-conflicting pairs)
    let mut zombie_added = 0usize;
    for i in 0..proxy_kills.len() {
        for j in (i + 1)..proxy_kills.len() {
            if zombie_added >= 6 {
                break;
            }
            let a = proxy_kills[i];
            let b = proxy_kills[j];
            if conflicts(a, b) {
                continue;
            }
            let pk = if a.id < b.id {
                (a.id.clone(), b.id.clone())
            } else {
                (b.id.clone(), a.id.clone())
            };
            if covered_pairs.contains(&pk) {
                continue;
            }
            let dom = a.slot.task_domain.clone();
            bounties.push(BountyItem {
                id: format!("bounty-zombie-{}-{}", a.id, b.id),
                kind: BountyKind::UntestedZombie,
                priority: 4,
                domain: dom.clone(),
                title: format!("Zombie Hunt: {} + {}", a.id, b.id),
                rationale: format!(
                    "Both '{}' and '{}' were clean Honest Kills solo with no declared conflict — untested as a Kill+Kill orthogonal pair on {}.",
                    a.id, b.id, dom
                ),
                strategies: vec![a.id.clone(), b.id.clone()],
                baseline_strategy: None,
                recommended_command: format!(
                    "localdyno lab zombie-sweep --endpoint http://127.0.0.1:8890/v1 --domain {dom} --max-combos 6"
                ),
                mcp_tool: "localdyno_zombie_sweep".into(),
            });
            zombie_added += 1;
        }
    }

    bounties.sort_by(|a, b| a.priority.cmp(&b.priority).then_with(|| a.id.cmp(&b.id)));
    bounties
}

/// Privacy-safe copies of `ids` for diagnostics: any id carrying private data is redacted.
pub fn redacted_ids(ids: &[String]) -> Vec<String> {
    ids.iter().map(|id| privacy::redact_if_private(id)).collect()
}

/// Item ids that appear more than once in a receipt (each listed once, in first-repeat order).
pub fn duplicate_item_ids(receipt: &Receipt) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut dupes = Vec::new();
    for item in &receipt.items {
        if !seen.insert(item.id.as_str()) && !dupes.contains(&item.id) {
            dupes.push(item.id.clone());
        }
    }
    dupes
}

const AUTO_MODELS_START: &str = "<!-- AUTO-MODELS-START -->";
const AUTO_MODELS_END: &str = "<!-- AUTO-MODELS-END -->";
const MAX_CREDITS_MODELS_PER_ORG: usize = 6;

fn known_org_display_name(org_slug: &str) -> Option<&'static str> {
    match org_slug.to_ascii_lowercase().as_str() {
        "zai-org" | "thudm" => Some("Z.AI"),
        "thinkingmachines" => Some("Thinking Machines Lab"),
        "qwen" => Some("Qwen"),
        "deepseek-ai" => Some("DeepSeek"),
        "meta-llama" => Some("Meta Llama"),
        "google" => Some("Google"),
        "mistralai" => Some("Mistral AI"),
        "nvidia" => Some("NVIDIA"),
        "moonshotai" => Some("Moonshot AI"),
        "minimaxai" => Some("MiniMax"),
        "nousresearch" => Some("Nous Research"),
        "allenai" => Some("AllenAI"),
        "microsoft" => Some("Microsoft"),
        "openai" => Some("OpenAI"),
        "stepfun-ai" => Some("StepFun"),
        "xiaomimimo" => Some("Xiaomi MiMo"),
        "01-ai" => Some("01.AI"),
        "baai" => Some("BAAI"),
        "internlm" => Some("InternLM"),
        _ => None,
    }
}

fn is_valid_hf_org_slug(slug: &str) -> bool {
    !slug.is_empty()
        && slug.len() <= 64
        && slug
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

fn build_evaluated_orgs(summaries: &[StrategySummary]) -> Vec<EvaluatedOrgCredit> {
    // Pass 1: discover canonical `<org>/<repo>` names so bare `<repo>` receipts (e.g. `GLM-5.3-Flash`)
    // merge cleanly with their scoped counterpart (`zai-org/GLM-5.3-Flash`) without manual hardcoding.
    let mut repo_to_scoped: HashMap<String, (String, String)> = HashMap::new();
    for s in summaries {
        for r in &s.receipts {
            let raw = r.receipt.fingerprint.model_id.trim();
            if let Some((org, repo)) = raw.split_once('/') {
                let org_t = org.trim();
                let repo_t = repo.trim();
                if is_valid_hf_org_slug(org_t) && !repo_t.is_empty() {
                    let key = repo_t.to_ascii_lowercase();
                    repo_to_scoped
                        .entry(key)
                        .or_insert_with(|| (org_t.to_string(), format!("{org_t}/{repo_t}")));
                }
            }
        }
    }

    #[derive(Default)]
    struct OrgAcc {
        org_slug: String,
        models: BTreeSet<String>,
        receipts: usize,
        total_paired_items: usize,
        engines: BTreeSet<String>,
    }

    let mut by_org: HashMap<String, OrgAcc> = HashMap::new();
    for s in summaries {
        for r in &s.receipts {
            let raw = r.receipt.fingerprint.model_id.trim();
            if raw.is_empty() {
                continue;
            }
            let (org_slug, canonical_model) = if let Some((org, repo)) = raw.split_once('/') {
                let org_t = org.trim();
                let repo_t = repo.trim();
                if is_valid_hf_org_slug(org_t) && !repo_t.is_empty() {
                    (org_t.to_string(), format!("{org_t}/{repo_t}"))
                } else {
                    ("other".to_string(), raw.to_string())
                }
            } else if let Some((org, scoped)) = repo_to_scoped.get(&raw.to_ascii_lowercase()) {
                (org.clone(), scoped.clone())
            } else {
                ("other".to_string(), raw.to_string())
            };

            let key = org_slug.to_ascii_lowercase();
            let acc = by_org.entry(key).or_insert_with(|| OrgAcc {
                org_slug: org_slug.clone(),
                ..OrgAcc::default()
            });
            acc.models.insert(canonical_model);
            acc.receipts += 1;
            acc.total_paired_items += r.computed.n_items;
            let eng = r.receipt.fingerprint.engine.trim();
            if !eng.is_empty() {
                acc.engines.insert(eng.to_string());
            }
        }
    }

    let mut rows: Vec<EvaluatedOrgCredit> = by_org
        .into_values()
        .map(|acc| {
            let is_other = acc.org_slug == "other";
            let org_name = if is_other {
                "Other / Unscoped Local Models".to_string()
            } else {
                known_org_display_name(&acc.org_slug)
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| acc.org_slug.clone())
            };
            let org_url = if is_other {
                None
            } else {
                Some(format!("https://huggingface.co/{}", acc.org_slug))
            };
            EvaluatedOrgCredit {
                org_slug: acc.org_slug,
                org_name,
                org_url,
                models: acc.models.into_iter().collect(),
                receipts: acc.receipts,
                total_paired_items: acc.total_paired_items,
                engines: acc.engines.into_iter().collect(),
            }
        })
        .collect();

    rows.sort_by(|a, b| {
        b.receipts
            .cmp(&a.receipts)
            .then_with(|| b.total_paired_items.cmp(&a.total_paired_items))
            .then_with(|| a.org_slug.to_ascii_lowercase().cmp(&b.org_slug.to_ascii_lowercase()))
    });
    rows
}

fn format_thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

pub fn render_evaluated_orgs_markdown(orgs: &[EvaluatedOrgCredit]) -> String {
    if orgs.is_empty() {
        return "_No evaluated models recorded in `registry/receipts/` yet._".to_string();
    }
    let mut out = String::new();
    out.push_str("| Open-Weight Lab / Org | Models Evaluated | Receipts | Paired Items | Engines |\n");
    out.push_str("| :--- | :--- | :---: | :---: | :--- |\n");

    let mut total_models = 0usize;
    let mut total_receipts = 0usize;
    let mut total_items = 0usize;

    for o in orgs {
        total_models += o.models.len();
        total_receipts += o.receipts;
        total_items += o.total_paired_items;

        let org_cell = match &o.org_url {
            Some(url) if o.org_name.eq_ignore_ascii_case(&o.org_slug) => {
                format!("[**{}**]({})", o.org_name, url)
            }
            Some(url) => format!("**{}** ([`{}`]({}))", o.org_name, o.org_slug, url),
            None => format!("**{}**", o.org_name),
        };

        let shown: Vec<String> = o
            .models
            .iter()
            .take(MAX_CREDITS_MODELS_PER_ORG)
            .map(|m| format!("`{m}`"))
            .collect();
        let mut models_cell = shown.join(", ");
        if o.models.len() > MAX_CREDITS_MODELS_PER_ORG {
            let extra = o.models.len() - MAX_CREDITS_MODELS_PER_ORG;
            models_cell.push_str(&format!(", *+{extra} more in `docs/data/hub.json`*"));
        }

        let engines_cell = if o.engines.is_empty() {
            "—".to_string()
        } else {
            o.engines.join(", ")
        };

        out.push_str(&format!(
            "| {org_cell} | {models_cell} | {} | {} | {engines_cell} |\n",
            o.receipts,
            format_thousands(o.total_paired_items)
        ));
    }

    out.push_str(&format!(
        "\n<sub>Auto-generated from `registry/receipts/*.json` by `localdyno build-index` ({} orgs · {} models · {} receipts · {} paired items). Full machine-readable catalog: [`docs/data/hub.json`](docs/data/hub.json).</sub>",
        orgs.len(),
        total_models,
        total_receipts,
        format_thousands(total_items)
    ));
    out
}

fn replace_auto_models_block(existing: &str, hub: &HubIndex) -> Option<String> {
    let start_idx = existing.find(AUTO_MODELS_START)?;
    let end_idx = existing.find(AUTO_MODELS_END)?;
    if end_idx < start_idx {
        return None;
    }
    let after_start = start_idx + AUTO_MODELS_START.len();
    let eol = if existing.contains("\r\n") { "\r\n" } else { "\n" };
    let rendered = render_evaluated_orgs_markdown(&hub.evaluated_orgs);
    let rendered_eol = if eol == "\r\n" {
        rendered.replace('\n', "\r\n")
    } else {
        rendered
    };
    let mut updated = String::with_capacity(existing.len() + rendered_eol.len() + 32);
    updated.push_str(&existing[..after_start]);
    updated.push_str(eol);
    updated.push_str(&rendered_eol);
    updated.push_str(eol);
    updated.push_str(&existing[end_idx..]);
    Some(updated)
}

pub fn check_credits_models_sync(root: &Path, hub: &HubIndex) -> Result<bool> {
    let credits_path = root.join("CREDITS.md");
    if !credits_path.exists() {
        return Ok(true);
    }
    let existing = fs::read_to_string(&credits_path)?;
    let Some(expected) = replace_auto_models_block(&existing, hub) else {
        return Ok(true);
    };
    Ok(existing.replace("\r\n", "\n") == expected.replace("\r\n", "\n"))
}

pub fn sync_credits_models_section(root: &Path, hub: &HubIndex) -> Result<bool> {
    let credits_path = root.join("CREDITS.md");
    if !credits_path.exists() {
        return Ok(false);
    }
    let existing = fs::read_to_string(&credits_path)?;
    let Some(updated) = replace_auto_models_block(&existing, hub) else {
        return Ok(false);
    };
    if existing.replace("\r\n", "\n") != updated.replace("\r\n", "\n") {
        fs::write(&credits_path, updated)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

pub fn write_hub_index(root: &Path, hub: &HubIndex) -> Result<PathBuf> {
    let out = root.join("docs").join("data").join("hub.json");
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(hub)?;
    fs::write(&out, format!("{json}\n"))?;
    let _ = sync_credits_models_section(root, hub)?;
    let _ = crate::publication::sync_publication_artifacts(root, hub)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a throwaway registry with two quant recipes competing for one slot.
    fn two_strategy_registry(tag: &str, challenger_provisional: bool, measurement_unit: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("localdyno_registry_test_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("registry/strategies")).unwrap();
        fs::create_dir_all(root.join("registry/receipts")).unwrap();

        for id in ["confirmed-recipe", "pilot-only-recipe"] {
            fs::write(
                root.join(format!("registry/strategies/{id}.yaml")),
                format!(
                    "schema_version: localdyno-strategy-v1\nid: {id}\nversion: 1.0.0\ntitle: {id}\nplain_summary: p\nengineer_summary: e\nslot: {{layer: quant_recipe, model_class: universal, task_domain: general, compute_tier: zero_extra_flops}}\nauthors: [{{name: T, github: t}}]\n"
                ),
            )
            .unwrap();
        }

        let receipt = |strategy: &str, candidate_ok: usize, provisional: bool| {
            let items: Vec<_> = (0..10)
                .map(|i| serde_json::json!({ "id": format!("i{i}"), "baseline_ok": i < 5, "candidate_ok": i < candidate_ok }))
                .collect();
            serde_json::json!({
                "schema_version": RECEIPT_SCHEMA_VERSION,
                "receipt_id": format!("r-{strategy}"), "strategy_id": strategy,
                "created_at": "2026-01-01T00:00:00Z",
                "submitter": { "name": "T", "github": "t" },
                "fingerprint": { "engine": "e", "model_id": "m", "hardware_chip": "h" },
                "benchmark": { "dataset_id": "d", "baseline_arm": "a", "candidate_arm": "b" },
                "provisional": provisional,
                "measurements": [{
                    "kind": "weight_bitwidth_bpw", "unit": measurement_unit, "label": "Weight bit-width",
                    "baseline": 4.0, "candidate": 3.0, "lower_is_better": true
                }],
                "items": items
            })
            .to_string()
        };
        fs::write(root.join("registry/receipts/confirmed.json"), receipt("confirmed-recipe", 8, false)).unwrap();
        fs::write(
            root.join("registry/receipts/pilot.json"),
            receipt("pilot-only-recipe", 10, challenger_provisional),
        )
        .unwrap();
        root
    }

    fn champion_of(root: &Path) -> (Option<String>, LoadedRegistry) {
        let (loaded, report) = validate_and_load(root).unwrap();
        assert!(report.is_ok(), "{:?}", report.errors);
        (loaded.hub.slots[0].champion_id.clone(), loaded)
    }

    #[test]
    fn provisional_receipt_alone_cannot_dethrone_a_confirmed_champion() {
        let root = two_strategy_registry("provisional", true, "bpw");
        let (champion, loaded) = champion_of(&root);
        assert_eq!(champion.as_deref(), Some("confirmed-recipe"));
        let pilot = loaded.hub.strategies.iter().find(|s| s.id == "pilot-only-recipe").unwrap();
        assert!(pilot.provisional && !pilot.is_champion && !pilot.on_pareto_frontier);
        assert!(pilot.badges.contains(&"provisional".to_string()));
        assert_eq!(pilot.verdict, Verdict::VerifiedWin, "still a recorded win, just not crowned");
        let _ = fs::remove_dir_all(&root);

        // Control: the same higher-accuracy evidence, once confirmed on held-out items, does take the crown.
        let root = two_strategy_registry("confirmed", false, "bpw");
        assert_eq!(champion_of(&root).0.as_deref(), Some("pilot-only-recipe"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn typed_measurements_surface_in_summaries_and_reject_unit_mixing() {
        let root = two_strategy_registry("measure_ok", false, "bpw");
        let (_, loaded) = champion_of(&root);
        let s = &loaded.hub.strategies[0];
        assert_eq!(s.measurements[0].kind, "weight_bitwidth_bpw");
        assert_eq!(s.receipts[0].computed.measurements, s.measurements);
        // No token counts in these receipts, so cost is the bit-width ratio.
        assert_eq!(s.cost_unit, "bpw");
        assert_eq!(s.best_tok_ratio, Some(0.75));
        let _ = fs::remove_dir_all(&root);

        let root = two_strategy_registry("measure_bad", false, "tok");
        let (_, report) = validate_and_load(&root).unwrap();
        assert!(
            report.errors.iter().any(|e| e.contains("must use unit 'bpw'")),
            "{:?}",
            report.errors
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn evaluated_orgs_auto_group_merge_bare_ids_and_sync_credits_md() {
        let root = std::env::temp_dir().join(format!("localdyno_credits_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("registry/strategies")).unwrap();
        fs::create_dir_all(root.join("registry/receipts")).unwrap();
        fs::write(
            root.join("registry/strategies/s1.yaml"),
            "schema_version: localdyno-strategy-v1\nid: s1\nversion: 1.0.0\ntitle: S1\nplain_summary: p\nengineer_summary: e\nslot: {layer: quant_recipe, model_class: universal, task_domain: general, compute_tier: zero_extra_flops}\nauthors: [{name: T, github: t}]\n",
        )
        .unwrap();

        let mk_receipt = |id: &str, model: &str, engine: &str| {
            serde_json::json!({
                "schema_version": RECEIPT_SCHEMA_VERSION,
                "receipt_id": id,
                "strategy_id": "s1",
                "created_at": "2026-01-01T00:00:00Z",
                "submitter": { "name": "T", "github": "t" },
                "fingerprint": { "engine": engine, "model_id": model, "hardware_chip": "h" },
                "benchmark": { "dataset_id": "d", "baseline_arm": "a", "candidate_arm": "b" },
                "items": [{ "id": "i1", "baseline_ok": true, "candidate_ok": true }]
            })
            .to_string()
        };
        // Both scoped and bare GLM-5.3-Flash should merge cleanly into Z.AI; unknown org auto-credits too.
        fs::write(root.join("registry/receipts/r1.json"), mk_receipt("r1", "zai-org/GLM-5.3-Flash", "TensorFold")).unwrap();
        fs::write(root.join("registry/receipts/r2.json"), mk_receipt("r2", "GLM-5.3-Flash", "TensorFold")).unwrap();
        fs::write(root.join("registry/receipts/r3.json"), mk_receipt("r3", "acme-lab/Acme-70B", "vLLM")).unwrap();
        fs::write(
            root.join("CREDITS.md"),
            "# Credits\n\n<!-- AUTO-MODELS-START -->\nstale\n<!-- AUTO-MODELS-END -->\n",
        )
        .unwrap();

        let (loaded, report) = validate_and_load(&root).unwrap();
        assert!(report.is_ok(), "{:?}", report.errors);
        assert_eq!(loaded.hub.evaluated_orgs.len(), 2);
        let zai = &loaded.hub.evaluated_orgs[0];
        assert_eq!(zai.org_slug, "zai-org");
        assert_eq!(zai.org_name, "Z.AI");
        assert_eq!(zai.receipts, 2);
        assert_eq!(zai.models, vec!["zai-org/GLM-5.3-Flash".to_string()]);
        let acme = &loaded.hub.evaluated_orgs[1];
        assert_eq!(acme.org_slug, "acme-lab");
        assert_eq!(acme.org_name, "acme-lab");
        assert_eq!(acme.org_url.as_deref(), Some("https://huggingface.co/acme-lab"));

        assert!(!check_credits_models_sync(&root, &loaded.hub).unwrap());
        write_hub_index(&root, &loaded.hub).unwrap();
        assert!(check_credits_models_sync(&root, &loaded.hub).unwrap());
        let rendered = fs::read_to_string(root.join("CREDITS.md")).unwrap();
        assert!(rendered.contains("**Z.AI** ([`zai-org`](https://huggingface.co/zai-org))"));
        assert!(rendered.contains("`zai-org/GLM-5.3-Flash`"));
        assert!(rendered.contains("`acme-lab/Acme-70B`"));

        // >6 models under one org stays compact with "+ N more in docs/data/hub.json"
        let many = EvaluatedOrgCredit {
            org_slug: "mega-org".into(),
            org_name: "Mega Org".into(),
            org_url: Some("https://huggingface.co/mega-org".into()),
            models: (1..=9).map(|i| format!("mega-org/M-{i}")).collect(),
            receipts: 9,
            total_paired_items: 90,
            engines: vec!["vLLM".into()],
        };
        let md = render_evaluated_orgs_markdown(&[many]);
        assert!(md.contains("+3 more in `docs/data/hub.json`"));

        let _ = fs::remove_dir_all(&root);
    }
}
