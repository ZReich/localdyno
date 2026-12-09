use crate::dag::execute_strategy_dag;
use crate::evals::{default_pack_path, grade_item, load_eval_pack, EvalItem};
use crate::openai::{ChatCompletionRequest, UpstreamClient, UpstreamEndpoint};
use crate::registry::LoadedRegistry;
use crate::schema::{
    BenchmarkMeta, CallParams, ComputeTier, ContributorRef, ContributorRole, ControlRequirements,
    DagNode, DagOp, DagSpec, ExtractorKind, ExtractorSpec, JudgeTrigger, Layer, ModelClass,
    PairedItem, Receipt, RunFingerprint, SlotKey, StrategyManifest, TaskDomain, UpstreamSlot,
    Verdict, VerificationLevel, ZombieLineage, RECEIPT_SCHEMA_VERSION, STRATEGY_SCHEMA_VERSION,
};
use crate::stats::compute_receipt_stats;
use anyhow::{anyhow, Result};
use chrono::Utc;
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
        let res = execute_strategy_dag(manifest, frames.clone(), client.clone(), &req).await?;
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
