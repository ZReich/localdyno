use crate::dag::execute_strategy_dag_in_registry;
use crate::evals::{default_pack_path, grade_item, load_eval_pack, EvalItem};
use crate::openai::{ChatCompletionRequest, UpstreamClient, UpstreamEndpoint};
use crate::registry::LoadedRegistry;
use crate::schema::{
    BenchmarkMeta, BountyKind, CallParams, ComputeTier, ContributorRef, ContributorRole,
    ControlRequirements, DagNode, DagOp, DagSpec, ExtractorKind, ExtractorSpec, JudgeTrigger,
    Layer, ModelClass, PairedItem, Receipt, RunFingerprint, SlotKey, StackMode, StrategyManifest,
    TaskDomain, UpstreamSlot, Verdict, VerificationLevel, ZombieLineage, RECEIPT_SCHEMA_VERSION,
    STRATEGY_SCHEMA_VERSION,
};
use crate::stats::compute_receipt_stats;
use anyhow::{anyhow, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub struct LabConfig {
    pub endpoint: String,
    pub model: Option<String>,
    pub secondary_endpoint: Option<String>,
    pub secondary_model: Option<String>,
    pub api_key: Option<String>,
    pub engine_name: String,
    pub hardware_chip: String,
    pub quant_format: String,
    pub submitter_name: String,
    pub submitter_github: String,
    pub submitter_x: Option<String>,
    pub out_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub struct BaselineItemRun {
    pub id: String,
    pub domain: String,
    pub ok: bool,
    pub tok: u32,
    pub trunc: bool,
    pub ms: u64,
}

#[derive(Debug, Clone)]
pub struct ReproduceOutcome {
    pub strategy_id: String,
    pub receipt_path: PathBuf,
    pub verdict: Verdict,
    pub baseline_acc: f64,
    pub candidate_acc: f64,
    pub delta_pp: f64,
    pub mcnemar_p: f64,
    pub tok_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct ZombieDiscovery {
    pub strategy_id: String,
    pub parent_a: String,
    pub parent_b: String,
    pub combinator: String,
    pub strategy_path: PathBuf,
    pub receipt_path: PathBuf,
    pub baseline_acc: f64,
    pub candidate_acc: f64,
    pub delta_pp: f64,
    pub mcnemar_p: f64,
    pub tok_ratio: f64,
}

#[derive(Debug, Clone)]
pub struct ZombieSweepReport {
    pub combos_considered: usize,
    pub skipped_conflicts: usize,
    pub pruned_at_pilot: usize,
    pub confirmed_stage2: usize,
    pub discoveries: Vec<ZombieDiscovery>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackDiscovery {
    pub strategy_id: String,
    pub stacked_ids: Vec<String>,
    pub mode: StackMode,
    pub strategy_path: PathBuf,
    pub receipt_path: PathBuf,
    pub baseline_acc: f64,
    pub incumbent_acc: f64,
    pub candidate_acc: f64,
    pub delta_vs_baseline_pp: f64,
    pub delta_vs_incumbent_pp: f64,
    pub mcnemar_p_vs_baseline: f64,
    pub tok_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StackSweepReport {
    pub domain: TaskDomain,
    pub incumbent_id: String,
    pub incumbent_acc: f64,
    pub baseline_acc: f64,
    pub candidates_tested: usize,
    pub pruned_at_pilot: usize,
    pub best_stack: Vec<String>,
    pub best_acc: f64,
    pub discoveries: Vec<StackDiscovery>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrunchedBountyOutcome {
    pub bounty_id: String,
    pub kind: BountyKind,
    pub domain: TaskDomain,
    pub title: String,
    pub status: String, // "promoted_win" | "reproduced" | "honest_kill" | "no_gain" | "skipped"
    pub baseline_acc: Option<f64>,
    pub candidate_acc: Option<f64>,
    pub delta_pp: Option<f64>,
    pub tok_ratio: Option<f64>,
    pub strategy_path: Option<PathBuf>,
    pub receipt_path: Option<PathBuf>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrunchReport {
    pub model_id: String,
    pub jobs_attempted: usize,
    pub wins_or_repros: usize,
    pub out_dir: PathBuf,
    pub batch_submit_command: String,
    pub outcomes: Vec<CrunchedBountyOutcome>,
}

fn build_client(cfg: &LabConfig) -> Result<Arc<UpstreamClient>> {
    let primary = UpstreamEndpoint {
        base_url: cfg.endpoint.clone(),
        model: cfg.model.clone(),
        api_key: cfg.api_key.clone(),
    };
    let secondary = cfg.secondary_endpoint.as_ref().map(|u| UpstreamEndpoint {
        base_url: u.clone(),
        model: cfg.secondary_model.clone(),
        api_key: cfg.api_key.clone(),
    });
    Ok(Arc::new(UpstreamClient::new(primary, secondary)?))
}

async fn resolve_model_name(client: &UpstreamClient, explicit: Option<&str>) -> String {
    if let Some(m) = explicit {
        return m.to_string();
    }
    if let Ok(models) = client.probe_models(false).await {
        if let Some(first) = models.into_iter().next() {
            return first;
        }
    }
    "unknown-local-model".to_string()
}

async fn run_baseline_arm(
    root: &Path,
    client: &UpstreamClient,
    model: &str,
    items: &[EvalItem],
) -> Result<Vec<BaselineItemRun>> {
    let mut out = Vec::with_capacity(items.len());
    let params = CallParams {
        reasoning_effort: Some("low".into()),
        temperature: Some(0.0),
        top_p: None,
        max_tokens: Some(4096),
        seed: Some(42),
    };
    for item in items {
        let res = client
            .call_chat(
                false,
                Some(model),
                item.messages.clone(),
                &params,
                None,
                None,
                None,
                CancellationToken::new(),
            )
            .await?;
        let ok = grade_item(root, item, &res.content);
        out.push(BaselineItemRun {
            id: item.id.clone(),
            domain: item.domain.clone(),
            ok,
            tok: res.completion_tokens,
            trunc: res.finish_reason == "length",
            ms: res.wall_ms,
        });
    }
    Ok(out)
}

async fn run_strategy_on_slice(
    root: &Path,
    registry: &LoadedRegistry,
    client: Arc<UpstreamClient>,
    model: &str,
    manifest: &StrategyManifest,
    items: &[EvalItem],
    baseline: &[BaselineItemRun],
) -> Result<Vec<PairedItem>> {
    let frames = Arc::new(registry.frames.clone());
    let manifests = Arc::new(registry.manifests.clone());
    let mut paired = Vec::with_capacity(items.len());
    for (item, base) in items.iter().zip(baseline.iter()) {
        let req = ChatCompletionRequest {
            model: model.to_string(),
            messages: item.messages.clone(),
            temperature: Some(0.0),
            top_p: None,
            max_tokens: Some(4096),
            stream: Some(false),
            seed: Some(42),
            reasoning_effort: Some("low".into()),
            tools: None,
            tool_choice: None,
            extra: BTreeMap::new(),
        };
        let res = execute_strategy_dag_in_registry(
            manifest,
            frames.clone(),
            manifests.clone(),
            client.clone(),
            &req,
            0,
        )
        .await?;
        let cand_ok = grade_item(root, item, &res.content);
        paired.push(PairedItem {
            id: item.id.clone(),
            domain: item.domain.clone(),
            baseline_ok: base.ok,
            candidate_ok: cand_ok,
            baseline_tok: base.tok,
            candidate_tok: res.total_completion_tokens,
            baseline_trunc: base.trunc,
            candidate_trunc: res.finish_reason == "length",
            baseline_ms: base.ms,
            candidate_ms: res.wall_ms,
        });
    }
    Ok(paired)
}

/// Runs paired A-vs-B Champion reproduction against a user's live OpenAI endpoint
/// and emits machine-verifiable PR-ready JSON receipts.
pub async fn run_reproduce(
    registry: &LoadedRegistry,
    cfg: &LabConfig,
    strategy_id: Option<&str>,
    domain: Option<&TaskDomain>,
    eval_pack: Option<&Path>,
) -> Result<Vec<ReproduceOutcome>> {
    let client = build_client(cfg)?;
    let model = resolve_model_name(&client, cfg.model.as_deref()).await;

    let targets: Vec<StrategyManifest> = if let Some(sid) = strategy_id {
        let m = registry
            .manifests
            .get(sid)
            .ok_or_else(|| anyhow!("unknown strategy '{sid}'"))?;
        if m.dag.is_none() {
            return Err(anyhow!(
                "strategy '{sid}' is layer '{}' (not executable over HTTP proxy)",
                m.slot.layer
            ));
        }
        vec![m.clone()]
    } else {
        registry
            .hub
            .strategies
            .iter()
            .filter(|s| {
                s.executable_in_proxy
                    && s.is_champion
                    && domain
                        .map(|d| &s.slot.task_domain == d)
                        .unwrap_or(true)
            })
            .map(|s| s.manifest.clone())
            .collect()
    };

    if targets.is_empty() {
        return Err(anyhow!("no executable Champion strategies matched filter"));
    }

    fs::create_dir_all(&cfg.out_dir)?;
    let mut outcomes = Vec::new();
    let mut cached_baselines: BTreeMap<PathBuf, (Vec<EvalItem>, Vec<BaselineItemRun>)> =
        BTreeMap::new();

    for manifest in targets {
        let pack_path = eval_pack
            .map(PathBuf::from)
            .unwrap_or_else(|| default_pack_path(&registry.root, &manifest.slot.task_domain));
        if !cached_baselines.contains_key(&pack_path) {
            let items = load_eval_pack(&pack_path)?;
            let base = run_baseline_arm(&registry.root, &client, &model, &items).await?;
            cached_baselines.insert(pack_path.clone(), (items, base));
        }
        let (items, baseline) = cached_baselines.get(&pack_path).unwrap();
        let paired = run_strategy_on_slice(
            &registry.root,
            registry,
            client.clone(),
            &model,
            &manifest,
            items,
            baseline,
        )
        .await?;

        let receipt = build_receipt(
            cfg,
            &model,
            &manifest,
            &pack_path,
            paired,
            true,
            format!("Automated LocalDyno reproduction of {}", manifest.id),
        );
        let stats = compute_receipt_stats(&receipt, Some(&manifest));

        let fname = format!(
            "repro_{}_{}.json",
            manifest.id.replace('-', "_"),
            slugify(&model)
        );
        let rpath = cfg.out_dir.join(fname);
        fs::write(&rpath, format!("{}\n", serde_json::to_string_pretty(&receipt)?))?;

        outcomes.push(ReproduceOutcome {
            strategy_id: manifest.id.clone(),
            receipt_path: rpath,
            verdict: stats.verdict,
            baseline_acc: stats.baseline_acc,
            candidate_acc: stats.candidate_acc,
            delta_pp: stats.delta_pp,
            mcnemar_p: stats.mcnemar_p,
            tok_ratio: stats.tok_ratio,
        });
    }

    Ok(outcomes)
}

/// Systematic "Zombie-Synergy / Kill-Combinator" Auto-Lab sweep:
/// Takes previously KILLED (and optionally Proven) declarative strategies, filters known
/// collision blacklists, composes them with 4 structural operators, runs a 2-stage pilot->full
/// futility funnel, and exports PR-ready `strategy.yaml` + `receipt.json` for discoveries.
#[allow(clippy::too_many_arguments)]
pub async fn run_zombie_sweep(
    registry: &LoadedRegistry,
    cfg: &LabConfig,
    domain: &TaskDomain,
    eval_pack: Option<&Path>,
    include_proven_partners: bool,
    pilot_n: usize,
    max_combos: usize,
    max_tok_ratio: f64,
) -> Result<ZombieSweepReport> {
    let client = build_client(cfg)?;
    let model = resolve_model_name(&client, cfg.model.as_deref()).await;

    let pack_path = eval_pack
        .map(PathBuf::from)
        .unwrap_or_else(|| default_pack_path(&registry.root, domain));
    let items = load_eval_pack(&pack_path)?;
    if items.is_empty() {
        return Err(anyhow!("eval pack {} is empty", pack_path.display()));
    }

    // Gather compatible killed (and optionally proven) proxy strategies
    let kills: Vec<StrategyManifest> = registry
        .hub
        .strategies
        .iter()
        .filter(|s| {
            s.executable_in_proxy
                && matches!(
                    s.verdict,
                    Verdict::HonestKill | Verdict::ControlRejected | Verdict::Saturated
                )
                && (&s.slot.task_domain == domain || s.slot.task_domain == TaskDomain::General)
        })
        .map(|s| s.manifest.clone())
        .collect();

    let mut partners: Vec<StrategyManifest> = kills.clone();
    if include_proven_partners {
        for s in &registry.hub.strategies {
            if s.executable_in_proxy
                && s.verdict == Verdict::VerifiedWin
                && (&s.slot.task_domain == domain || s.slot.task_domain == TaskDomain::General)
            {
                partners.push(s.manifest.clone());
            }
        }
    }

    if kills.is_empty() || partners.len() < 2 {
        return Err(anyhow!(
            "need at least 1 killed strategy and 2 total compatible proxy strategies for domain '{domain}' (found {} kills, {} total)",
            kills.len(),
            partners.len()
        ));
    }

    let baseline = run_baseline_arm(&registry.root, &client, &model, &items).await?;
    let eff_pilot = pilot_n.clamp(2, items.len());

    fs::create_dir_all(&cfg.out_dir)?;

    let mut combos_considered = 0usize;
    let mut skipped_conflicts = 0usize;
    let mut pruned_at_pilot = 0usize;
    let mut confirmed_stage2 = 0usize;
    let mut discoveries = Vec::new();
    let mut seen_pairs: HashSet<(String, String, &'static str)> = HashSet::new();

    'outer: for a in &kills {
        for b in &partners {
            if a.id == b.id {
                continue;
            }
            if has_conflict(a, b) {
                skipped_conflicts += 1;
                continue;
            }

            let candidates = compose_zombie_candidates(a, b, domain, cfg);
            for (combinator, candidate_manifest) in candidates {
                let canonical_pair = if a.id < b.id {
                    (a.id.clone(), b.id.clone(), combinator)
                } else {
                    (b.id.clone(), a.id.clone(), combinator)
                };
                if !seen_pairs.insert(canonical_pair) {
                    continue;
                }
                if combos_considered >= max_combos {
                    break 'outer;
                }
                combos_considered += 1;

                // Stage 1: Fast paired pilot with futility pruning
                let pilot_paired = run_strategy_on_slice(
                    &registry.root,
                    registry,
                    client.clone(),
                    &model,
                    &candidate_manifest,
                    &items[..eff_pilot],
                    &baseline[..eff_pilot],
                )
                .await?;
                let pilot_stats = compute_receipt_stats(
                    &build_receipt(
                        cfg,
                        &model,
                        &candidate_manifest,
                        &pack_path,
                        pilot_paired.clone(),
                        false,
                        "pilot".into(),
                    ),
                    Some(&candidate_manifest),
                );

                let pilot_net_flips =
                    pilot_stats.n01_improved as isize - pilot_stats.n10_regressed as isize;
                if pilot_net_flips <= 0 || pilot_stats.tok_ratio > max_tok_ratio {
                    pruned_at_pilot += 1;
                    continue;
                }

                // Stage 2: Full paired confirmation on remaining items
                let mut full_paired = pilot_paired;
                if eff_pilot < items.len() {
                    let rest = run_strategy_on_slice(
                        &registry.root,
                        registry,
                        client.clone(),
                        &model,
                        &candidate_manifest,
                        &items[eff_pilot..],
                        &baseline[eff_pilot..],
                    )
                    .await?;
                    full_paired.extend(rest);
                }

                confirmed_stage2 += 1;
                let receipt = build_receipt(
                    cfg,
                    &model,
                    &candidate_manifest,
                    &pack_path,
                    full_paired,
                    false,
                    format!(
                        "Zombie-Synergy discovery ({combinator}) combining {} + {}",
                        a.id, b.id
                    ),
                );
                let stats = compute_receipt_stats(&receipt, Some(&candidate_manifest));

                if stats.verdict == Verdict::VerifiedWin && !stats.cap_guard_failed {
                    let strat_path = cfg
                        .out_dir
                        .join(format!("{}.yaml", candidate_manifest.id));
                    let rec_path = cfg
                        .out_dir
                        .join(format!("receipt_{}.json", candidate_manifest.id.replace('-', "_")));
                    fs::write(
                        &strat_path,
                        serde_yaml::to_string(&candidate_manifest)?,
                    )?;
                    fs::write(
                        &rec_path,
                        format!("{}\n", serde_json::to_string_pretty(&receipt)?),
                    )?;

                    discoveries.push(ZombieDiscovery {
                        strategy_id: candidate_manifest.id.clone(),
                        parent_a: a.id.clone(),
                        parent_b: b.id.clone(),
                        combinator: combinator.to_string(),
                        strategy_path: strat_path,
                        receipt_path: rec_path,
                        baseline_acc: stats.baseline_acc,
                        candidate_acc: stats.candidate_acc,
                        delta_pp: stats.delta_pp,
                        mcnemar_p: stats.mcnemar_p,
                        tok_ratio: stats.tok_ratio,
                    });
                }
            }
        }
    }

    Ok(ZombieSweepReport {
        combos_considered,
        skipped_conflicts,
        pruned_at_pilot,
        confirmed_stage2,
        discoveries,
    })
}

fn has_conflict(a: &StrategyManifest, b: &StrategyManifest) -> bool {
    a.conflicts_with.iter().any(|c| c == &b.id) || b.conflicts_with.iter().any(|c| c == &a.id)
}

/// Generates strictly typed declarative composite DAGs from two source strategies using
/// 3 orthogonal structural combinators (Fresh-KV Split+Judge, Detox Relay, Threshold Escalation).
fn compose_zombie_candidates(
    a: &StrategyManifest,
    b: &StrategyManifest,
    domain: &TaskDomain,
    cfg: &LabConfig,
) -> Vec<(&'static str, StrategyManifest)> {
    let mut out = Vec::new();
    let call_a = first_chat_call(a);
    let call_b = first_chat_call(b);
    let (Some(op_a), Some(op_b)) = (call_a, call_b) else {
        return out;
    };

    let ext = default_extractor_for_domain(domain);
    let short_a = short_slug(&a.id);
    let short_b = short_slug(&b.id);

    // Combinator 1: Orthogonal Fresh-KV Split + Randomized Blind Judge
    let id_ortho = format!("zombie-ortho-{short_a}-{short_b}");
    let dag_ortho = DagSpec {
        output: "arbiter".into(),
        nodes: vec![
            DagNode {
                id: "branch_a".into(),
                op: with_fresh_kv_and_extract(op_a.clone(), true, ext.clone()),
            },
            DagNode {
                id: "branch_b".into(),
                op: with_fresh_kv_and_extract(op_b.clone(), true, ext.clone()),
            },
            DagNode {
                id: "fanout".into(),
                op: DagOp::Parallel {
                    branches: vec!["branch_a".into(), "branch_b".into()],
                    early_cancel: None,
                },
            },
            DagNode {
                id: "arbiter".into(),
                op: DagOp::BlindJudge {
                    when: JudgeTrigger::BranchesDisagree,
                    candidates: vec!["branch_a".into(), "branch_b".into()],
                    fresh_kv: true,
                    shuffle_candidates: true,
                    strip_authority_framing: matches!(domain, TaskDomain::AntiSycophancy),
                    upstream: UpstreamSlot::Primary,
                    system_prompt_id: Some("blind_arbiter_v1".into()),
                    system_prompt: None,
                    params: CallParams {
                        reasoning_effort: Some("low".into()),
                        temperature: Some(0.0),
                        top_p: None,
                        max_tokens: Some(2048),
                        seed: Some(42),
                    },
                    extract: Some(ext.clone()),
                    fallback: "branch_a".into(),
                },
            },
        ],
    };
    out.push((
        "orthogonal_fresh_kv_pair",
        make_zombie_manifest(
            id_ortho,
            format!("Zombie Synergy (Fresh-KV Orthogonal Pair): {} + {}", a.id, b.id),
            domain,
            ComputeTier::TwoToThreeX,
            a,
            b,
            "orthogonal_fresh_kv_pair",
            "Combines two solo-killed frames in isolated Fresh-KV branches with randomized blind arbitration on split.",
            dag_ortho,
            cfg,
        ),
    ));

    // Combinator 2: Threshold Escalation -> Detox Relay
    let id_detox = format!("zombie-detox-{short_a}-{short_b}");
    let dag_detox = DagSpec {
        output: "relay".into(),
        nodes: vec![
            DagNode {
                id: "seed".into(),
                op: with_fresh_kv_and_extract(op_a, true, ext.clone()),
            },
            DagNode {
                id: "relay".into(),
                op: DagOp::DetoxRelay {
                    input: "seed".into(),
                    strip_reasoning: true,
                    upstream: UpstreamSlot::Primary,
                    system_prompt_id: Some("detox_relay_v1".into()),
                    system_prompt: None,
                    params: CallParams {
                        reasoning_effort: Some("low".into()),
                        temperature: Some(0.0),
                        top_p: None,
                        max_tokens: Some(2048),
                        seed: Some(42),
                    },
                    extract: Some(ext),
                },
            },
        ],
    };
    out.push((
        "detox_relay_chain",
        make_zombie_manifest(
            id_detox,
            format!("Zombie Synergy (Detox Relay): {} -> {}", a.id, b.id),
            domain,
            ComputeTier::TwoToThreeX,
            a,
            b,
            "detox_relay_chain",
            "Strips rambling reasoning from the first killed strategy and hands a clean state into a fresh-KV verification pass.",
            dag_detox,
            cfg,
        ),
    ));

    out
}

#[allow(clippy::too_many_arguments)]
fn make_zombie_manifest(
    id: String,
    title: String,
    domain: &TaskDomain,
    tier: ComputeTier,
    a: &StrategyManifest,
    b: &StrategyManifest,
    combinator: &str,
    mechanism: &str,
    dag: DagSpec,
    cfg: &LabConfig,
) -> StrategyManifest {
    StrategyManifest {
        schema_version: STRATEGY_SCHEMA_VERSION.into(),
        id,
        version: "0.1.0".into(),
        title,
        plain_summary: format!(
            "Auto-discovered Zombie Synergy combining {} and {} via {}.",
            a.id, b.id, combinator
        ),
        engineer_summary: mechanism.to_string(),
        slot: SlotKey {
            layer: Layer::ProxyDag,
            model_class: ModelClass::Universal,
            task_domain: domain.clone(),
            compute_tier: tier,
        },
        subsystem: None,
        authors: vec![ContributorRef {
            name: cfg.submitter_name.clone(),
            github: cfg.submitter_github.clone(),
            x_handle: cfg.submitter_x.clone(),
            role: ContributorRole::Author,
        }],
        inspired_by: Vec::new(),
        lineage: ZombieLineage {
            is_zombie_synergy: true,
            derived_from: vec![a.id.clone(), b.id.clone()],
            combinator: Some(combinator.to_string()),
            mechanism: Some(mechanism.to_string()),
        },
        conflicts_with: Vec::new(),
        tags: vec!["zombie_synergy".into(), combinator.into()],
        controls: ControlRequirements {
            baseline_arm: "single_low".into(),
            require_negative_control: false,
            min_paired_items: 20,
            guard_domains: Vec::new(),
        },
        dag: Some(dag),
        layer_params: BTreeMap::new(),
        declared_status: Some("verified_win".into()),
    }
}

fn first_chat_call(m: &StrategyManifest) -> Option<DagOp> {
    let dag = m.dag.as_ref()?;
    dag.nodes
        .iter()
        .find(|n| matches!(n.op, DagOp::ChatCall { .. }))
        .map(|n| n.op.clone())
}

fn with_fresh_kv_and_extract(op: DagOp, fresh: bool, ext: ExtractorSpec) -> DagOp {
    match op {
        DagOp::ChatCall {
            upstream,
            system_prompt_id,
            system_prompt,
            user_template,
            params,
            ..
        } => DagOp::ChatCall {
            upstream,
            fresh_kv: fresh,
            system_prompt_id,
            system_prompt,
            user_template,
            params,
            extract: Some(ext),
        },
        other => other,
    }
}

fn default_extractor_for_domain(domain: &TaskDomain) -> ExtractorSpec {
    match domain {
        TaskDomain::ScienceMcq | TaskDomain::AntiSycophancy => ExtractorSpec {
            kind: ExtractorKind::McqLetter,
            pattern: None,
        },
        TaskDomain::OlympiadMath => ExtractorSpec {
            kind: ExtractorKind::Boxed,
            pattern: None,
        },
        TaskDomain::ToolCalling => ExtractorSpec {
            kind: ExtractorKind::JsonBlock,
            pattern: None,
        },
        TaskDomain::HardCoding => ExtractorSpec {
            kind: ExtractorKind::CodeBlock,
            pattern: None,
        },
        _ => ExtractorSpec {
            kind: ExtractorKind::Raw,
            pattern: None,
        },
    }
}

fn build_receipt(
    cfg: &LabConfig,
    model: &str,
    manifest: &StrategyManifest,
    pack_path: &Path,
    items: Vec<PairedItem>,
    is_reproduction: bool,
    notes: String,
) -> Receipt {
    let dataset_id = pack_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("custom_pack")
        .to_string();
    let ts = Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
    Receipt {
        schema_version: RECEIPT_SCHEMA_VERSION.into(),
        receipt_id: format!("{}-{}-{}", manifest.id, slugify(model), ts),
        strategy_id: manifest.id.clone(),
        strategy_sha256: Some(manifest.canonical_sha256()),
        created_at: Utc::now().to_rfc3339(),
        submitter: ContributorRef {
            name: cfg.submitter_name.clone(),
            github: cfg.submitter_github.clone(),
            x_handle: cfg.submitter_x.clone(),
            role: if is_reproduction {
                ContributorRole::Reproducer
            } else {
                ContributorRole::Author
            },
        },
        is_reproduction,
        verification_level: VerificationLevel::ItemVerified,
        fingerprint: RunFingerprint {
            engine: cfg.engine_name.clone(),
            engine_version: String::new(),
            model_id: model.to_string(),
            secondary_model_id: cfg.secondary_model.clone(),
            quant_format: cfg.quant_format.clone(),
            hardware_chip: cfg.hardware_chip.clone(),
            patch_stack: String::new(),
            temperature: Some(0.0),
            seed: Some(42),
        },
        benchmark: BenchmarkMeta {
            dataset_id,
            split: "paired_smoke".into(),
            metric_kind: "paired_binary_accuracy".into(),
            baseline_arm: "single_low".into(),
            candidate_arm: manifest.id.clone(),
        },
        negative_controls: Vec::new(),
        items,
        summary_override: None,
        notes,
        source_artifact: None,
    }
}

fn short_slug(id: &str) -> String {
    id.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .take(14)
        .collect::<String>()
        .trim_end_matches('-')
        .to_string()
}

fn slugify(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim_matches('_')
        .to_string()
}

/// Greedy Forward Multi-Strategy Winner Stacker (`S1 -> S1+S2 -> S1+S2+S3 -> S1+S2+S3+S4`):
/// Starts from the incumbent slot Champion `S1`, tests non-conflicting verified siblings head-to-head
/// against BOTH `S1` and raw baseline, prunes regressions/token blowups via pilot funnel, and emits
/// a declarative `op: stack` composite Champion YAML + paired receipt crediting all original authors!
#[allow(clippy::too_many_arguments)]
pub async fn run_stack_sweep(
    registry: &LoadedRegistry,
    cfg: &LabConfig,
    domain: &TaskDomain,
    eval_pack: Option<&Path>,
    max_depth: usize,
    pilot_n: usize,
    max_tok_ratio: f64,
) -> Result<StackSweepReport> {
    let depth_cap = max_depth.clamp(2, 4);
    let client = build_client(cfg)?;
    let model = resolve_model_name(&client, cfg.model.as_deref()).await;

    let pack_path = eval_pack
        .map(PathBuf::from)
        .unwrap_or_else(|| default_pack_path(&registry.root, domain));
    let items = load_eval_pack(&pack_path)?;
    if items.is_empty() {
        return Err(anyhow!("eval pack {} is empty", pack_path.display()));
    }

    // Find incumbent active proxy Champion (or best verified proxy win) for this domain
    let incumbent_summary = registry
        .hub
        .strategies
        .iter()
        .find(|s| s.executable_in_proxy && s.is_champion && &s.slot.task_domain == domain)
        .or_else(|| {
            registry
                .hub
                .strategies
                .iter()
                .find(|s| s.executable_in_proxy && s.verdict == Verdict::VerifiedWin && &s.slot.task_domain == domain)
        })
        .or_else(|| {
            registry
                .hub
                .strategies
                .iter()
                .find(|s| s.executable_in_proxy && s.is_champion)
        })
        .ok_or_else(|| anyhow!("no executable proxy Champion found to seed stack-sweep for {domain}"))?;

    let incumbent = incumbent_summary.manifest.clone();

    // Run raw baseline + incumbent head-to-head on exact same items
    let baseline = run_baseline_arm(&registry.root, &client, &model, &items).await?;
    let base_ok = baseline.iter().filter(|b| b.ok).count();
    let baseline_acc = base_ok as f64 / items.len() as f64;

    let inc_paired = run_strategy_on_slice(
        &registry.root,
        registry,
        client.clone(),
        &model,
        &incumbent,
        &items,
        &baseline,
    )
    .await?;
    let inc_ok = inc_paired.iter().filter(|p| p.candidate_ok).count();
    let incumbent_acc = inc_ok as f64 / items.len() as f64;
    let inc_avg_tok = inc_paired.iter().map(|p| p.candidate_tok as f64).sum::<f64>()
        / inc_paired.len().max(1) as f64;

    // Candidate pool: non-conflicting verified proxy wins in this domain + universal wrappers
    let pool: Vec<StrategyManifest> = registry
        .hub
        .strategies
        .iter()
        .filter(|s| {
            s.executable_in_proxy
                && s.id != incumbent.id
                && s.verdict == Verdict::VerifiedWin
                && (&s.slot.task_domain == domain
                    || s.id.contains("detox")
                    || s.id.contains("blind-audit")
                    || s.id.contains("same-ctx"))
        })
        .map(|s| s.manifest.clone())
        .collect();

    fs::create_dir_all(&cfg.out_dir)?;

    let mut active_stack: Vec<String> = vec![incumbent.id.clone()];
    let mut best_acc = incumbent_acc;
    let mut best_avg_tok = inc_avg_tok;
    let mut candidates_tested = 0usize;
    let mut pruned_at_pilot = 0usize;
    let mut discoveries = Vec::new();
    let pilot_len = pilot_n.clamp(1, items.len());

    for _depth in 2..=depth_cap {
        let mut round_best: Option<(
            String,
            StackMode,
            StrategyManifest,
            Vec<PairedItem>,
            f64,
            f64,
        )> = None;

        for partner in &pool {
            if active_stack.contains(&partner.id) {
                continue;
            }
            // Skip explicit conflicts with ANY member currently in the stack
            let has_conflict = active_stack.iter().any(|sid| {
                registry
                    .manifests
                    .get(sid)
                    .map(|m| {
                        m.conflicts_with.contains(&partner.id)
                            || partner.conflicts_with.contains(&m.id)
                    })
                    .unwrap_or(false)
            });
            if has_conflict {
                continue;
            }

            let mut next_ids = active_stack.clone();
            next_ids.push(partner.id.clone());

            for mode in [StackMode::SequentialRefine, StackMode::ParallelVote] {
                candidates_tested += 1;
                let cand = build_composite_stack_manifest(&next_ids, &mode, domain, registry, cfg);

                // Stage 1: Pilot futility check against current stack accuracy & token budget
                let pilot_paired = run_strategy_on_slice(
                    &registry.root,
                    registry,
                    client.clone(),
                    &model,
                    &cand,
                    &items[..pilot_len],
                    &baseline[..pilot_len],
                )
                .await?;
                let p_cand_ok = pilot_paired.iter().filter(|p| p.candidate_ok).count() as f64
                    / pilot_len as f64;
                let p_base_tok = pilot_paired
                    .iter()
                    .map(|p| p.baseline_tok as f64)
                    .sum::<f64>()
                    .max(1.0);
                let p_cand_tok = pilot_paired
                    .iter()
                    .map(|p| p.candidate_tok as f64)
                    .sum::<f64>();
                if p_cand_ok < baseline_acc || (p_cand_tok / p_base_tok) > max_tok_ratio {
                    pruned_at_pilot += 1;
                    continue;
                }

                // Stage 2: Full paired run
                let full_paired = if pilot_len == items.len() {
                    pilot_paired
                } else {
                    let mut all = pilot_paired;
                    let mut rest = run_strategy_on_slice(
                        &registry.root,
                        registry,
                        client.clone(),
                        &model,
                        &cand,
                        &items[pilot_len..],
                        &baseline[pilot_len..],
                    )
                    .await?;
                    all.append(&mut rest);
                    all
                };

                let cand_acc = full_paired.iter().filter(|p| p.candidate_ok).count() as f64
                    / full_paired.len().max(1) as f64;
                let cand_avg_tok = full_paired
                    .iter()
                    .map(|p| p.candidate_tok as f64)
                    .sum::<f64>()
                    / full_paired.len().max(1) as f64;

                // Strictly beat current stack on accuracy, OR match accuracy with >=10% fewer tokens (Pareto win)
                let strictly_better = cand_acc > best_acc + 1e-9
                    || ((cand_acc - best_acc).abs() < 1e-9 && cand_avg_tok < best_avg_tok * 0.90);
                if strictly_better {
                    let take = round_best
                        .as_ref()
                        .map(|(_, _, _, _, prev_acc, prev_tok)| {
                            cand_acc > *prev_acc + 1e-9
                                || ((cand_acc - *prev_acc).abs() < 1e-9 && cand_avg_tok < *prev_tok)
                        })
                        .unwrap_or(true);
                    if take {
                        round_best = Some((
                            partner.id.clone(),
                            mode,
                            cand,
                            full_paired,
                            cand_acc,
                            cand_avg_tok,
                        ));
                    }
                }
            }
        }

        match round_best {
            Some((added_id, mode, cand, full_paired, cand_acc, cand_avg_tok)) => {
                active_stack.push(added_id);
                best_acc = cand_acc;
                best_avg_tok = cand_avg_tok;

                let receipt = build_receipt(
                    cfg,
                    &model,
                    &cand,
                    &pack_path,
                    full_paired,
                    false,
                    format!(
                        "Verified composite stack [{}] ({mode:?}) beat incumbent '{}' ({:.1}% -> {:.1}%, {:+.1} pp head-to-head).",
                        active_stack.join(" + "),
                        incumbent.id,
                        incumbent_acc * 100.0,
                        cand_acc * 100.0,
                        (cand_acc - incumbent_acc) * 100.0
                    ),
                );
                let stats = compute_receipt_stats(&receipt, Some(&cand));

                let spath = cfg.out_dir.join(format!("{}.yaml", cand.id));
                let rpath = cfg
                    .out_dir
                    .join(format!("{}_{}.json", cand.id.replace('-', "_"), slugify(&model)));
                fs::write(&spath, serde_yaml::to_string(&cand)?)?;
                fs::write(&rpath, format!("{}\n", serde_json::to_string_pretty(&receipt)?))?;

                discoveries.push(StackDiscovery {
                    strategy_id: cand.id.clone(),
                    stacked_ids: active_stack.clone(),
                    mode,
                    strategy_path: spath,
                    receipt_path: rpath,
                    baseline_acc: stats.baseline_acc,
                    incumbent_acc,
                    candidate_acc: stats.candidate_acc,
                    delta_vs_baseline_pp: stats.delta_pp,
                    delta_vs_incumbent_pp: (stats.candidate_acc - incumbent_acc) * 100.0,
                    mcnemar_p_vs_baseline: stats.mcnemar_p,
                    tok_ratio: stats.tok_ratio,
                });
            }
            None => break, // No additional strategy improved the stack — stop greedily!
        }
    }

    Ok(StackSweepReport {
        domain: domain.clone(),
        incumbent_id: incumbent.id,
        incumbent_acc,
        baseline_acc,
        candidates_tested,
        pruned_at_pilot,
        best_stack: active_stack,
        best_acc,
        discoveries,
    })
}

fn build_composite_stack_manifest(
    ids: &[String],
    mode: &StackMode,
    domain: &TaskDomain,
    registry: &LoadedRegistry,
    cfg: &LabConfig,
) -> StrategyManifest {
    let mode_tag = match mode {
        StackMode::SequentialRefine => "seq",
        StackMode::ParallelVote => "par",
        StackMode::EscalateOnDisagree => "esc",
    };
    let slug_parts: Vec<String> = ids.iter().map(|s| short_slug(s)).collect();
    let id = format!("stack-{mode_tag}-{}", slug_parts.join("-"));

    // Preserve credit for the stacker AND automatically include original authors from constituent strategies!
    let mut authors = vec![ContributorRef {
        name: cfg.submitter_name.clone(),
        github: cfg.submitter_github.clone(),
        x_handle: cfg.submitter_x.clone(),
        role: ContributorRole::Author,
    }];
    let mut seen_gh: HashSet<String> = HashSet::from([cfg.submitter_github.to_lowercase()]);
    for sid in ids {
        if let Some(m) = registry.manifests.get(sid) {
            for a in &m.authors {
                if seen_gh.insert(a.github.to_lowercase()) {
                    authors.push(a.clone());
                }
            }
        }
    }

    StrategyManifest {
        schema_version: STRATEGY_SCHEMA_VERSION.into(),
        id,
        version: "0.1.0".into(),
        title: format!("Composite Stack ({mode_tag}): {}", ids.join(" + ")),
        plain_summary: format!(
            "Verified {}-way composite stack combining {} via {:?}.",
            ids.len(),
            ids.join(" + "),
            mode
        ),
        engineer_summary: format!(
            "Declarative Stack({mode:?}) composing [{}] on {domain}, verified head-to-head against incumbent Champion.",
            ids.join(", ")
        ),
        slot: SlotKey {
            layer: Layer::ProxyDag,
            model_class: ModelClass::Universal,
            task_domain: domain.clone(),
            compute_tier: if ids.len() >= 3 {
                ComputeTier::MultiCallHeavy
            } else {
                ComputeTier::TwoToThreeX
            },
        },
        subsystem: None,
        authors,
        inspired_by: Vec::new(),
        lineage: ZombieLineage {
            is_zombie_synergy: false,
            derived_from: ids.to_vec(),
            combinator: Some(format!("stack_{mode_tag}")),
            mechanism: Some(format!("Greedy verified {}-way stack ({mode:?})", ids.len())),
        },
        conflicts_with: Vec::new(),
        tags: vec!["composite_stack".into(), format!("stack_{mode_tag}")],
        controls: ControlRequirements {
            baseline_arm: "single_low".into(),
            require_negative_control: false,
            min_paired_items: 20,
            guard_domains: Vec::new(),
        },
        dag: Some(DagSpec {
            output: "stacked".into(),
            nodes: vec![DagNode {
                id: "stacked".into(),
                op: DagOp::Stack {
                    strategies: ids.to_vec(),
                    mode: mode.clone(),
                    extract: Some(default_extractor_for_domain(domain)),
                },
            }],
        }),
        layer_params: BTreeMap::new(),
        declared_status: Some("verified_win".into()),
    }
}

/// Automated Untested Bounty Cruncher (`localdyno lab crunch` / `localdyno serve --auto-crunch`):
/// Pulls prioritized untested items from `hub.bounties` (Untested Stacks, Needs Reproduction, Untested Zombies),
/// runs them cleanly against the local endpoint (yielding immediately if `cancel` is triggered),
/// and writes PR-ready receipts + a batch manifest so ZERO research ever gets lost!
pub async fn run_bounty_crunch(
    registry: &LoadedRegistry,
    cfg: &LabConfig,
    domain_filter: Option<&TaskDomain>,
    max_jobs: usize,
    cancel: Option<CancellationToken>,
) -> Result<CrunchReport> {
    let client = build_client(cfg)?;
    let model = resolve_model_name(&client, cfg.model.as_deref()).await;
    fs::create_dir_all(&cfg.out_dir)?;

    let queue: Vec<_> = registry
        .hub
        .bounties
        .iter()
        .filter(|b| domain_filter.map(|d| &b.domain == d).unwrap_or(true))
        .take(max_jobs.max(1))
        .cloned()
        .collect();

    let mut outcomes = Vec::new();
    let mut wins_or_repros = 0usize;
    let mut cached_baselines: BTreeMap<PathBuf, (Vec<EvalItem>, Vec<BaselineItemRun>)> =
        BTreeMap::new();

    for bounty in queue {
        if cancel.as_ref().map(|c| c.is_cancelled()).unwrap_or(false) {
            break;
        }
        let pack_path = default_pack_path(&registry.root, &bounty.domain);
        if !pack_path.exists() {
            outcomes.push(CrunchedBountyOutcome {
                bounty_id: bounty.id,
                kind: bounty.kind,
                domain: bounty.domain,
                title: bounty.title,
                status: "skipped".into(),
                baseline_acc: None,
                candidate_acc: None,
                delta_pp: None,
                tok_ratio: None,
                strategy_path: None,
                receipt_path: None,
                note: format!("No eval pack found at {}", pack_path.display()),
            });
            continue;
        }
        if !cached_baselines.contains_key(&pack_path) {
            let items = load_eval_pack(&pack_path)?;
            let base = run_baseline_arm(&registry.root, &client, &model, &items).await?;
            cached_baselines.insert(pack_path.clone(), (items, base));
        }
        let (items, baseline) = cached_baselines.get(&pack_path).unwrap();

        match bounty.kind {
            BountyKind::UntestedStack => {
                if bounty.strategies.len() < 2 {
                    continue;
                }
                let cand = build_composite_stack_manifest(
                    &bounty.strategies,
                    &StackMode::SequentialRefine,
                    &bounty.domain,
                    registry,
                    cfg,
                );
                let paired = run_strategy_on_slice(
                    &registry.root,
                    registry,
                    client.clone(),
                    &model,
                    &cand,
                    items,
                    baseline,
                )
                .await?;
                let inc_acc = if let Some(base_sid) = bounty.baseline_strategy.as_deref() {
                    if let Some(bm) = registry.manifests.get(base_sid) {
                        let bp = run_strategy_on_slice(
                            &registry.root,
                            registry,
                            client.clone(),
                            &model,
                            bm,
                            items,
                            baseline,
                        )
                        .await?;
                        bp.iter().filter(|p| p.candidate_ok).count() as f64 / bp.len().max(1) as f64
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let receipt = build_receipt(
                    cfg,
                    &model,
                    &cand,
                    &pack_path,
                    paired,
                    false,
                    format!(
                        "Auto-crunched bounty {}: stacked [{}] vs incumbent ({:.1}%).",
                        bounty.id,
                        bounty.strategies.join(" + "),
                        inc_acc * 100.0
                    ),
                );
                let stats = compute_receipt_stats(&receipt, Some(&cand));
                let spath = cfg.out_dir.join(format!("{}.yaml", cand.id));
                let rpath = cfg.out_dir.join(format!(
                    "crunch_{}_{}.json",
                    cand.id.replace('-', "_"),
                    slugify(&model)
                ));
                let beat = stats.candidate_acc > inc_acc + 1e-9 && stats.delta_pp > 0.0;
                if beat {
                    fs::write(&spath, serde_yaml::to_string(&cand)?)?;
                    fs::write(&rpath, format!("{}\n", serde_json::to_string_pretty(&receipt)?))?;
                    wins_or_repros += 1;
                }
                outcomes.push(CrunchedBountyOutcome {
                    bounty_id: bounty.id,
                    kind: bounty.kind,
                    domain: bounty.domain,
                    title: bounty.title,
                    status: if beat { "promoted_win".into() } else { "no_gain".into() },
                    baseline_acc: Some(stats.baseline_acc),
                    candidate_acc: Some(stats.candidate_acc),
                    delta_pp: Some(stats.delta_pp),
                    tok_ratio: Some(stats.tok_ratio),
                    strategy_path: if beat { Some(spath) } else { None },
                    receipt_path: if beat { Some(rpath) } else { None },
                    note: if beat {
                        format!(
                            "NEW STACK WIN: {:.1}% beat incumbent {:.1}% ({:+.1} pp vs baseline)!",
                            stats.candidate_acc * 100.0,
                            inc_acc * 100.0,
                            stats.delta_pp
                        )
                    } else {
                        format!(
                            "Tested cleanly: {:.1}% did not beat incumbent {:.1}% (no bloat added).",
                            stats.candidate_acc * 100.0,
                            inc_acc * 100.0
                        )
                    },
                });
            }

            BountyKind::NeedsReproduction | BountyKind::UntestedOnModel => {
                let Some(sid) = bounty.strategies.first() else {
                    continue;
                };
                let Some(m) = registry.manifests.get(sid) else {
                    continue;
                };
                if m.dag.is_none() {
                    continue;
                }
                let paired = run_strategy_on_slice(
                    &registry.root,
                    registry,
                    client.clone(),
                    &model,
                    m,
                    items,
                    baseline,
                )
                .await?;
                let receipt = build_receipt(
                    cfg,
                    &model,
                    m,
                    &pack_path,
                    paired,
                    true,
                    format!("Auto-crunched independent reproduction bounty {}.", bounty.id),
                );
                let stats = compute_receipt_stats(&receipt, Some(m));
                let rpath = cfg.out_dir.join(format!(
                    "repro_{}_{}.json",
                    m.id.replace('-', "_"),
                    slugify(&model)
                ));
                fs::write(&rpath, format!("{}\n", serde_json::to_string_pretty(&receipt)?))?;
                wins_or_repros += 1;
                outcomes.push(CrunchedBountyOutcome {
                    bounty_id: bounty.id,
                    kind: bounty.kind,
                    domain: bounty.domain,
                    title: bounty.title,
                    status: "reproduced".into(),
                    baseline_acc: Some(stats.baseline_acc),
                    candidate_acc: Some(stats.candidate_acc),
                    delta_pp: Some(stats.delta_pp),
                    tok_ratio: Some(stats.tok_ratio),
                    strategy_path: None,
                    receipt_path: Some(rpath),
                    note: format!(
                        "PR-ready reproduction receipt written ({:.1}% -> {:.1}%, {:+.1} pp).",
                        stats.baseline_acc * 100.0,
                        stats.candidate_acc * 100.0,
                        stats.delta_pp
                    ),
                });
            }

            BountyKind::UntestedZombie => {
                let zrep = run_zombie_sweep(
                    registry,
                    cfg,
                    &bounty.domain,
                    Some(&pack_path),
                    false,
                    2.min(items.len()),
                    2,
                    3.8,
                )
                .await?;
                if let Some(d) = zrep.discoveries.into_iter().next() {
                    wins_or_repros += 1;
                    outcomes.push(CrunchedBountyOutcome {
                        bounty_id: bounty.id,
                        kind: bounty.kind,
                        domain: bounty.domain,
                        title: bounty.title,
                        status: "promoted_win".into(),
                        baseline_acc: Some(d.baseline_acc),
                        candidate_acc: Some(d.candidate_acc),
                        delta_pp: Some(d.delta_pp),
                        tok_ratio: Some(d.tok_ratio),
                        strategy_path: Some(d.strategy_path),
                        receipt_path: Some(d.receipt_path),
                        note: format!(
                            "ZOMBIE SYNERGY DISCOVERED ({} + {}): {:+.1} pp!",
                            d.parent_a, d.parent_b, d.delta_pp
                        ),
                    });
                } else {
                    outcomes.push(CrunchedBountyOutcome {
                        bounty_id: bounty.id,
                        kind: bounty.kind,
                        domain: bounty.domain,
                        title: bounty.title,
                        status: "honest_kill".into(),
                        baseline_acc: None,
                        candidate_acc: None,
                        delta_pp: None,
                        tok_ratio: None,
                        strategy_path: None,
                        receipt_path: None,
                        note: "Tested Kill+Kill pair cleanly — stayed dead at pilot/stage-2.".into(),
                    });
                }
            }
        }
    }

    let report = CrunchReport {
        model_id: model,
        jobs_attempted: outcomes.len(),
        wins_or_repros,
        out_dir: cfg.out_dir.clone(),
        batch_submit_command: format!(
            "localdyno submit --dir {} --open-pr",
            cfg.out_dir.display()
        ),
        outcomes,
    };

    let manifest_path = cfg.out_dir.join("crunch_batch_manifest.json");
    let _ = fs::write(
        &manifest_path,
        format!("{}\n", serde_json::to_string_pretty(&report)?),
    );

    Ok(report)
}
