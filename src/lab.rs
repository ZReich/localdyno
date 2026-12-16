use crate::dag::{
    execute_strategy_dag_in_registry_with_policy, uses_python_sandbox, uses_secondary_rig,
};
use crate::evals::{
    grade_item_outcome, load_eval_pack, preflight_eval_pack, resolve_eval_pack, EvalItem,
    GraderKind,
};
use crate::openai::{ChatCompletionRequest, UpstreamClient, UpstreamEndpoint};
use crate::registry::LoadedRegistry;
use crate::schema::{
    BenchmarkMeta, BountyItem, BountyKind, CallParams, ComputeTier, ContributorRef, ContributorRole,
    ControlRequirements, DagNode, DagOp, DagSpec, ExtractorKind, ExtractorSpec, JudgeTrigger,
    Layer, ModelClass, PairedItem, Receipt, RunFingerprint, SlotKey, StackMode, StrategyManifest,
    TaskDomain, UpstreamSlot, Verdict, VerificationLevel, ZombieLineage, RECEIPT_SCHEMA_VERSION,
    STRATEGY_SCHEMA_VERSION,
};
use crate::stats::{compute_receipt_stats, multiplicity_adjusted_p};
use anyhow::{anyhow, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

pub const DEFAULT_LAB_MAX_TOKENS: u32 = 8192;

#[derive(Debug, Clone)]
pub struct LabConfig {
    pub endpoint: String,
    pub model: Option<String>,
    pub secondary_endpoint: Option<String>,
    pub secondary_model: Option<String>,
    pub api_key: Option<String>,
    /// Bearer key for the secondary rig only; the primary `api_key` is never sent there implicitly.
    pub secondary_api_key: Option<String>,
    pub engine_name: String,
    pub hardware_chip: String,
    pub quant_format: String,
    pub submitter_name: String,
    pub submitter_github: String,
    pub submitter_x: Option<String>,
    pub max_tokens: u32,
    pub out_dir: PathBuf,
}

impl LabConfig {
    pub fn effective_max_tokens(&self) -> u32 {
        if self.max_tokens == 0 {
            DEFAULT_LAB_MAX_TOKENS
        } else {
            self.max_tokens
        }
    }
}

#[derive(Debug, Clone)]
pub struct BaselineItemRun {
    pub id: String,
    pub domain: String,
    pub ok: bool,
    pub tok: u32,
    pub trunc: bool,
    pub ms: u64,
    /// Set when the grader could not run for this item (setup error, not a model failure).
    pub infra_error: Option<String>,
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
    /// True when no held-out items existed, so the receipt reuses the pilot items.
    pub provisional: bool,
    pub sweep_trials_count: usize,
    pub multiplicity_adjusted_p: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ZombieSweepReport {
    /// True when cancellation stopped the sweep early: its "no discoveries" proves nothing.
    pub cancelled: bool,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_ratio: Option<f64>,
    /// Immediate parent stack this candidate was confirmed against on the same items.
    pub parent_id: String,
    pub parent_acc: f64,
    pub delta_vs_parent_pp: f64,
    pub provisional: bool,
    pub sweep_trials_count: usize,
    pub multiplicity_adjusted_p: Option<f64>,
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
    /// Items used only to select candidates.
    pub pilot_n: usize,
    /// Disjoint held-out items every accuracy in this report is measured on (equals `pilot_n` when provisional).
    pub confirmation_n: usize,
    /// True when the pack had no held-out items beyond the pilot.
    pub provisional: bool,
    /// Pilot-selected stacks that failed to beat their parent on the held-out slice.
    pub rejected_at_confirmation: usize,
    pub discoveries: Vec<StackDiscovery>,
    /// True when the sweep stopped before finishing. Stack sweeps take no cancellation token
    /// today, so this stays false; it mirrors `ZombieSweepReport::cancelled` for callers.
    #[serde(default)]
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrunchedBountyOutcome {
    pub bounty_id: String,
    pub kind: BountyKind,
    pub domain: TaskDomain,
    pub title: String,
    /// "promoted_win" | "provisional_win" | "quick_screen_pass" | "reproduced" | "honest_kill" |
    /// "no_gain" | "skipped". A quick screen writes no receipt, so it never reports "promoted_win".
    pub status: String,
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
    /// Wall-clock seconds this crunch run took.
    #[serde(default)]
    pub elapsed_secs: u64,
    /// Bounties skipped because the resume ledger already records them for this model.
    #[serde(default)]
    pub skipped_completed: usize,
    /// "completed_limit" | "time_budget_reached" | "queue_empty" | "cancelled_for_live_traffic"
    #[serde(default)]
    pub stopped_reason: String,
}

pub const CRUNCH_LEDGER_SCHEMA_VERSION: &str = "localdyno-crunch-ledger-v1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrunchLedgerEntry {
    pub bounty_id: String,
    pub model_id: String,
    pub status: String,
    pub completed_at: String,
}

/// Resume ledger for `lab crunch` / `serve --auto-crunch`: which bounties already finished on
/// which model, so an interrupted or repeated run never re-tests the same pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrunchLedger {
    pub schema_version: String,
    #[serde(default)]
    pub entries: Vec<CrunchLedgerEntry>,
}

impl Default for CrunchLedger {
    fn default() -> Self {
        Self {
            schema_version: CRUNCH_LEDGER_SCHEMA_VERSION.into(),
            entries: Vec::new(),
        }
    }
}

impl CrunchLedger {
    pub fn is_completed(&self, bounty_id: &str, model_id: &str) -> bool {
        self.entries
            .iter()
            .any(|e| e.bounty_id == bounty_id && e.model_id == model_id)
    }

    /// Upserts the `(bounty_id, model_id)` entry with the latest status and timestamp.
    pub fn record(&mut self, bounty_id: &str, model_id: &str, status: &str) {
        let completed_at = Utc::now().to_rfc3339();
        match self
            .entries
            .iter_mut()
            .find(|e| e.bounty_id == bounty_id && e.model_id == model_id)
        {
            Some(entry) => {
                entry.status = status.into();
                entry.completed_at = completed_at;
            }
            None => self.entries.push(CrunchLedgerEntry {
                bounty_id: bounty_id.into(),
                model_id: model_id.into(),
                status: status.into(),
                completed_at,
            }),
        }
    }
}

/// The ledger lives one level below `out_dir` because `localdyno submit --dir <out_dir>` audits
/// every top-level `*.json` there as a receipt.
pub fn crunch_ledger_path(out_dir: &Path) -> PathBuf {
    out_dir.join(".crunch_state").join("crunch_ledger.json")
}

/// A missing, unreadable, or foreign-schema ledger loads as empty (the bounties simply re-run).
pub fn load_crunch_ledger(out_dir: &Path) -> CrunchLedger {
    fs::read_to_string(crunch_ledger_path(out_dir))
        .ok()
        .and_then(|raw| serde_json::from_str::<CrunchLedger>(&raw).ok())
        .filter(|l| l.schema_version == CRUNCH_LEDGER_SCHEMA_VERSION)
        .unwrap_or_default()
}

/// Writes an exclusively created sibling temp file, then atomically renames it over the ledger.
/// A refused rename (e.g. a transient Windows lock) is retried briefly; if it still fails the temp
/// file is removed and an error is returned, leaving the existing ledger untouched. The ledger is
/// never rewritten in place, so a crash can't leave it half-written.
pub fn save_crunch_ledger(out_dir: &Path, ledger: &CrunchLedger) -> Result<()> {
    let path = crunch_ledger_path(out_dir);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let body = format!("{}\n", serde_json::to_string_pretty(ledger)?);
    let (tmp, mut file) = create_exclusive_sibling(&path)?;
    let written = file.write_all(body.as_bytes()).and_then(|()| file.sync_all());
    drop(file);
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return Err(anyhow!("failed to write crunch ledger temp file: {e}"));
    }
    let mut last_err = None;
    for attempt in 0..LEDGER_RENAME_ATTEMPTS {
        match fs::rename(&tmp, &path) {
            Ok(()) => return Ok(()),
            Err(e) => last_err = Some(e),
        }
        if attempt + 1 < LEDGER_RENAME_ATTEMPTS {
            std::thread::sleep(Duration::from_millis(25 << attempt));
        }
    }
    let _ = fs::remove_file(&tmp);
    Err(anyhow!(
        "could not replace crunch ledger {} (existing ledger kept): {}",
        path.display(),
        last_err.map(|e| e.to_string()).unwrap_or_default()
    ))
}

const LEDGER_RENAME_ATTEMPTS: u32 = 5;

/// Creates a new sibling of `path` with `create_new`, so it never clobbers or shares a file with
/// another writer. Retries with a fresh name on `AlreadyExists`.
fn create_exclusive_sibling(path: &Path) -> Result<(PathBuf, fs::File)> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    for _ in 0..64 {
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = Utc::now().timestamp_nanos_opt().unwrap_or_default();
        let tmp = path.with_extension(format!("json.tmp.{}.{nanos}.{seq}", std::process::id()));
        match fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(anyhow!("failed to create {}: {e}", tmp.display())),
        }
    }
    Err(anyhow!("could not create a unique temp file next to {}", path.display()))
}

#[derive(Debug, Clone)]
pub struct CrunchOptions {
    /// Job cap for this run. `0` together with a time budget means "no cap".
    pub max_jobs: usize,
    /// Wall-clock budget; the run stops starting new bounties and cancels the in-flight one at this limit.
    pub max_duration_secs: Option<u64>,
    /// Ignore `max_jobs` and run through every remaining bounty.
    pub until_empty: bool,
    /// Skip bounties the ledger already records for this model.
    pub resume: bool,
    /// Fast n<=12 screen: writes no receipts and never touches the ledger.
    pub quick: bool,
}

impl Default for CrunchOptions {
    fn default() -> Self {
        Self {
            max_jobs: 3,
            max_duration_secs: None,
            until_empty: false,
            resume: true,
            quick: false,
        }
    }
}

/// Aborts the time-budget timer task as soon as the crunch run returns, on every exit path.
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// A bounty passed over without running (no pack, grader preflight failure, missing rig).
fn skipped_outcome(bounty: BountyItem, note: String) -> CrunchedBountyOutcome {
    CrunchedBountyOutcome {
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
        note,
    }
}

/// Bounties the cruncher cannot execute are passed over before any baseline tokens are spent.
fn bounty_is_runnable(bounty: &BountyItem, registry: &LoadedRegistry) -> bool {
    match bounty.kind {
        BountyKind::UntestedStack => bounty.strategies.len() >= 2,
        BountyKind::NeedsReproduction | BountyKind::UntestedOnModel => bounty
            .strategies
            .first()
            .and_then(|sid| registry.manifests.get(sid))
            .map(|m| m.dag.is_some())
            .unwrap_or(false),
        BountyKind::UntestedZombie => true,
    }
}

fn build_client(cfg: &LabConfig) -> Result<Arc<UpstreamClient>> {
    let primary = UpstreamEndpoint {
        base_url: cfg.endpoint.clone(),
        model: cfg.model.clone(),
        api_key: cfg.api_key.clone(),
        label: None,
    };
    let secondary = cfg.secondary_endpoint.as_ref().map(|u| UpstreamEndpoint {
        base_url: u.clone(),
        model: cfg.secondary_model.clone(),
        api_key: cfg.secondary_api_key.clone(),
        label: None,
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

/// Standardized smoke-screen item cap for `--quick` runs across reproduce, stack-sweep, and crunch.
pub const QUICK_SCREEN_ITEMS: usize = 12;

async fn run_baseline_arm(
    root: &Path,
    client: &UpstreamClient,
    model: &str,
    items: &[EvalItem],
    max_tokens: u32,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<BaselineItemRun>> {
    let mut out = Vec::with_capacity(items.len());
    let params = CallParams {
        reasoning_effort: Some("low".into()),
        temperature: Some(0.0),
        top_p: None,
        max_tokens: Some(max_tokens),
        seed: Some(42),
        extra: BTreeMap::new(),
        bypass_provider_routing: false,
    };
    for item in items {
        if cancel.map(|c| c.is_cancelled()).unwrap_or(false) {
            return Err(anyhow!("cancelled_by_foreground_traffic"));
        }
        let call_tok = cancel.cloned().unwrap_or_default();
        let call_fut = client.call_chat(
            false,
            Some(model),
            item.messages.clone(),
            &params,
            None,
            None,
            None,
            call_tok,
        );
        let res = if let Some(tok) = cancel {
            tokio::select! {
                _ = tok.cancelled() => return Err(anyhow!("cancelled_by_foreground_traffic")),
                r = call_fut => r?,
            }
        } else {
            call_fut.await?
        };
        if cancel.map(|c| c.is_cancelled()).unwrap_or(false) {
            return Err(anyhow!("cancelled_by_foreground_traffic"));
        }
        let grade = grade_item_outcome(root, item, &res.content);
        out.push(BaselineItemRun {
            id: item.id.clone(),
            domain: item.domain.clone(),
            ok: grade.is_pass(),
            tok: res.completion_tokens,
            trunc: res.finish_reason == "length",
            ms: res.wall_ms,
            infra_error: grade.infra_detail().map(String::from),
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
async fn run_strategy_on_slice(
    root: &Path,
    registry: &LoadedRegistry,
    client: Arc<UpstreamClient>,
    model: &str,
    manifest: &StrategyManifest,
    items: &[EvalItem],
    baseline: &[BaselineItemRun],
    max_tokens: u32,
    cancel: Option<&CancellationToken>,
) -> Result<Vec<PairedItem>> {
    require_secondary_rig(registry, manifest, &client)?;
    let frames = registry.frames.clone();
    let manifests = registry.manifests.clone();
    let mut paired = Vec::with_capacity(items.len());
    for (item, base) in items.iter().zip(baseline.iter()) {
        if cancel.map(|c| c.is_cancelled()).unwrap_or(false) {
            return Err(anyhow!("cancelled_by_foreground_traffic"));
        }
        let req = ChatCompletionRequest {
            model: model.to_string(),
            messages: item.messages.clone(),
            temperature: Some(0.0),
            top_p: None,
            max_tokens: Some(max_tokens),
            stream: Some(false),
            seed: Some(42),
            reasoning_effort: Some("low".into()),
            tools: None,
            tool_choice: None,
            extra: BTreeMap::new(),
        };
        let dag_fut = execute_strategy_dag_in_registry_with_policy(
            manifest,
            frames.clone(),
            manifests.clone(),
            client.clone(),
            &req,
            0,
            !crate::sandbox::is_python_sandbox_disabled(),
        );
        let res = if let Some(tok) = cancel {
            tokio::select! {
                _ = tok.cancelled() => return Err(anyhow!("cancelled_by_foreground_traffic")),
                r = dag_fut => r?,
            }
        } else {
            dag_fut.await?
        };
        let grade = grade_item_outcome(root, item, &res.content);
        let infra_error_detail = base
            .infra_error
            .clone()
            .or_else(|| grade.infra_detail().map(String::from));
        let is_tool_case = matches!(item.grader, GraderKind::JsonSchemaFields)
            || item.domain == "tool_calling";
        let tool_ready_ms = if is_tool_case && grade.is_pass() && res.wall_ms > 0 {
            Some(res.wall_ms)
        } else {
            None
        };
        paired.push(PairedItem {
            id: item.id.clone(),
            domain: item.domain.clone(),
            baseline_ok: base.ok,
            candidate_ok: grade.is_pass(),
            baseline_tok: base.tok,
            candidate_tok: res.total_completion_tokens,
            baseline_trunc: base.trunc,
            candidate_trunc: res.finish_reason == "length",
            baseline_ms: base.ms,
            candidate_ms: res.wall_ms,
            tool_ready_ms,
            ttft_ms: None,
            infra_error: infra_error_detail.is_some(),
            infra_error_detail,
            candidate_cache_hit: false,
        });
    }
    Ok(paired)
}

/// Loads an eval pack and proves its grader works before a single model call is spent on it.
fn load_checked_pack(root: &Path, pack_path: &Path) -> Result<Vec<EvalItem>> {
    let items = load_eval_pack(pack_path)?;
    if items.is_empty() {
        return Err(anyhow!("eval pack {} is empty", pack_path.display()));
    }
    preflight_eval_pack(root, &items)?;
    Ok(items)
}

/// `benchmark.split` for a sweep receipt confirmed on items the selection stage never saw.
const SPLIT_HELDOUT: &str = "heldout_confirmation";
/// `benchmark.split` for a sweep receipt that had to reuse its pilot items (always `provisional`).
const SPLIT_PILOT_PROVISIONAL: &str = "pilot_provisional";

fn candidate_acc(paired: &[PairedItem]) -> f64 {
    paired.iter().filter(|p| p.candidate_ok).count() as f64 / paired.len().max(1) as f64
}

fn avg_candidate_tok(paired: &[PairedItem]) -> f64 {
    paired.iter().map(|p| p.candidate_tok as f64).sum::<f64>() / paired.len().max(1) as f64
}

/// Stack acceptance rule: strictly higher accuracy, or equal accuracy at >= 10% fewer tokens.
fn beats(acc: f64, avg_tok: f64, ref_acc: f64, ref_avg_tok: f64) -> bool {
    acc > ref_acc + 1e-9 || ((acc - ref_acc).abs() < 1e-9 && avg_tok < ref_avg_tok * 0.90)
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
    run_reproduce_opts(registry, cfg, strategy_id, domain, eval_pack, false).await
}

/// Runs paired A-vs-B Champion reproduction (or a fast `n<=4` viability screen when `quick_screen` is true).
/// When `quick_screen` is true, NO receipt is written to disk so smoke screens can never pollute the registry.
pub async fn run_reproduce_opts(
    registry: &LoadedRegistry,
    cfg: &LabConfig,
    strategy_id: Option<&str>,
    domain: Option<&TaskDomain>,
    eval_pack: Option<&Path>,
    quick_screen: bool,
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

    if !quick_screen {
        fs::create_dir_all(&cfg.out_dir)?;
    }
    let mut outcomes = Vec::new();
    let mut cached_baselines: BTreeMap<PathBuf, (Vec<EvalItem>, Vec<BaselineItemRun>)> =
        BTreeMap::new();

    for manifest in targets {
        let pack_path = resolve_eval_pack(&registry.root, &manifest.slot.task_domain, eval_pack)?;
        if !cached_baselines.contains_key(&pack_path) {
            let mut items = load_checked_pack(&registry.root, &pack_path)?;
            if quick_screen && items.len() > QUICK_SCREEN_ITEMS {
                items.truncate(QUICK_SCREEN_ITEMS);
            }
            let base = run_baseline_arm(
                &registry.root,
                &client,
                &model,
                &items,
                cfg.effective_max_tokens(),
                None,
            )
            .await?;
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
            cfg.effective_max_tokens(),
            None,
        )
        .await?;

        let receipt = build_receipt(
            cfg,
            &model,
            &manifest,
            &pack_path,
            paired,
            true,
            if quick_screen {
                format!("SCREEN ONLY — NOT A RECEIPT (quick n={} viability check of {})", items.len(), manifest.id)
            } else {
                format!("Automated LocalDyno reproduction of {}", manifest.id)
            },
        );
        let stats = compute_receipt_stats(&receipt, Some(&manifest));

        let rpath = if quick_screen {
            PathBuf::from("SCREEN-ONLY-NOT-A-RECEIPT")
        } else {
            let fname = format!(
                "repro_{}_{}.json",
                manifest.id.replace('-', "_"),
                slugify(&model)
            );
            let p = cfg.out_dir.join(fname);
            fs::write(&p, format!("{}\n", serde_json::to_string_pretty(&receipt)?))?;
            p
        };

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
/// collision blacklists, composes them with 4 structural operators, and runs a 2-stage funnel:
/// pilot items select candidates, then a disjoint held-out slice confirms them. Receipts carry only
/// the held-out items plus `sweep_trials_count`, so a win is never certified by the data that picked it.
/// A pack with no items beyond the pilot yields `provisional` receipts.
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
    run_zombie_sweep_opts(
        registry,
        cfg,
        domain,
        eval_pack,
        include_proven_partners,
        None,
        pilot_n,
        max_combos,
        max_tok_ratio,
        false,
        None,
    )
    .await
}

/// Cancellable & quick-screen-aware variant of `run_zombie_sweep` (used by `--auto-crunch` & `crunch --quick`).
/// `pair` restricts the sweep to exactly those two parents (a zombie bounty's named pair).
#[allow(clippy::too_many_arguments)]
pub async fn run_zombie_sweep_opts(
    registry: &LoadedRegistry,
    cfg: &LabConfig,
    domain: &TaskDomain,
    eval_pack: Option<&Path>,
    include_proven_partners: bool,
    pair: Option<(&str, &str)>,
    pilot_n: usize,
    max_combos: usize,
    max_tok_ratio: f64,
    quick_screen: bool,
    cancel: Option<&CancellationToken>,
) -> Result<ZombieSweepReport> {
    let client = build_client(cfg)?;
    let model = resolve_model_name(&client, cfg.model.as_deref()).await;

    let pack_path = resolve_eval_pack(&registry.root, domain, eval_pack)?;
    let mut items = load_checked_pack(&registry.root, &pack_path)?;
    if quick_screen && items.len() > QUICK_SCREEN_ITEMS {
        items.truncate(QUICK_SCREEN_ITEMS);
    }

    let (kills, partners) = match pair {
        Some((a, b)) => {
            let (a, b) = (zombie_parent(registry, a, &client)?, zombie_parent(registry, b, &client)?);
            (vec![a], vec![b])
        }
        None => zombie_pool(registry, domain, include_proven_partners, &client)?,
    };

    let baseline = run_baseline_arm(
        &registry.root,
        &client,
        &model,
        &items,
        cfg.effective_max_tokens(),
        cancel,
    )
    .await?;
    let eff_pilot = pilot_n.max(2).min(items.len());
    let has_heldout = eff_pilot < items.len();

    if !quick_screen {
        fs::create_dir_all(&cfg.out_dir)?;
    }

    let mut cancelled = false;
    let mut combos_considered = 0usize;
    let mut skipped_conflicts = 0usize;
    let mut pruned_at_pilot = 0usize;
    let mut confirmed_stage2 = 0usize;
    // Wins wait here until the sweep ends: the multiplicity family is every candidate it tried.
    let mut confirmed_wins: Vec<(String, String, &'static str, StrategyManifest, Receipt)> =
        Vec::new();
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
                // A named pair is only tested by combinators that actually run both parents;
                // a single-parent chain would credit B in lineage without exercising it.
                if pair.is_some() && !combines_both_parents(combinator) {
                    continue;
                }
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

                if cancel.map(|c| c.is_cancelled()).unwrap_or(false) {
                    cancelled = true;
                    break 'outer;
                }
                // Stage 1: Fast paired pilot with futility pruning
                let pilot_paired = match run_strategy_on_slice(
                    &registry.root,
                    registry,
                    client.clone(),
                    &model,
                    &candidate_manifest,
                    &items[..eff_pilot],
                    &baseline[..eff_pilot],
                    cfg.effective_max_tokens(),
                    cancel,
                )
                .await
                {
                    Ok(p) => p,
                    Err(_) if cancel.map(|c| c.is_cancelled()).unwrap_or(false) => {
                        cancelled = true;
                        break 'outer;
                    }
                    Err(e) => return Err(e),
                };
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

                // Stage 2: confirm strictly on the disjoint held-out slice, so the pilot that
                // selected this candidate never also certifies it.
                let (confirm_paired, split) = if has_heldout {
                    let heldout = match run_strategy_on_slice(
                        &registry.root,
                        registry,
                        client.clone(),
                        &model,
                        &candidate_manifest,
                        &items[eff_pilot..],
                        &baseline[eff_pilot..],
                        cfg.effective_max_tokens(),
                        cancel,
                    )
                    .await
                    {
                        Ok(p) => p,
                        Err(_) if cancel.map(|c| c.is_cancelled()).unwrap_or(false) => {
                            cancelled = true;
                            break 'outer;
                        }
                        Err(e) => return Err(e),
                    };
                    (heldout, SPLIT_HELDOUT)
                } else {
                    (pilot_paired, SPLIT_PILOT_PROVISIONAL)
                };

                confirmed_stage2 += 1;
                let mut receipt = build_receipt(
                    cfg,
                    &model,
                    &candidate_manifest,
                    &pack_path,
                    confirm_paired,
                    false,
                    format!(
                        "Zombie-Synergy discovery ({combinator}) combining {} + {}",
                        a.id, b.id
                    ),
                );
                receipt.benchmark.split = split.into();
                receipt.provisional = !has_heldout;
                let stats = compute_receipt_stats(&receipt, Some(&candidate_manifest));

                if stats.verdict == Verdict::VerifiedWin && !stats.cap_guard_failed {
                    confirmed_wins.push((
                        a.id.clone(),
                        b.id.clone(),
                        combinator,
                        candidate_manifest,
                        receipt,
                    ));
                }
            }
        }
    }

    let mut discoveries = Vec::new();
    for (parent_a, parent_b, combinator, manifest, mut receipt) in confirmed_wins {
        receipt.sweep_trials_count = Some(combos_considered);
        let stats = compute_receipt_stats(&receipt, Some(&manifest));
        let strat_path = cfg.out_dir.join(format!("{}.yaml", manifest.id));
        let rec_path = cfg
            .out_dir
            .join(format!("receipt_{}.json", manifest.id.replace('-', "_")));
        if !quick_screen {
            fs::write(&strat_path, serde_yaml::to_string(&manifest)?)?;
            fs::write(
                &rec_path,
                format!("{}\n", serde_json::to_string_pretty(&receipt)?),
            )?;
        }
        discoveries.push(ZombieDiscovery {
            strategy_id: manifest.id.clone(),
            parent_a,
            parent_b,
            combinator: combinator.to_string(),
            strategy_path: strat_path,
            receipt_path: rec_path,
            baseline_acc: stats.baseline_acc,
            candidate_acc: stats.candidate_acc,
            delta_pp: stats.delta_pp,
            mcnemar_p: stats.mcnemar_p,
            tok_ratio: stats.tok_ratio,
            provisional: stats.provisional,
            sweep_trials_count: combos_considered,
            multiplicity_adjusted_p: stats.multiplicity_adjusted_p,
        });
    }

    Ok(ZombieSweepReport {
        cancelled,
        combos_considered,
        skipped_conflicts,
        pruned_at_pilot,
        confirmed_stage2,
        discoveries,
    })
}

/// A strategy with any node on the secondary rig needs one attached: running those nodes on the
/// primary instead would test a different strategy than the one the receipt names.
fn require_secondary_rig(
    registry: &LoadedRegistry,
    manifest: &StrategyManifest,
    client: &UpstreamClient,
) -> Result<()> {
    if !client.has_non_primary_rig() && uses_secondary_rig(manifest, &registry.manifests) {
        return Err(anyhow!(
            "strategy '{}' runs nodes on the secondary rig, but none is attached; pass --secondary <URL>",
            manifest.id
        ));
    }
    Ok(())
}

/// A named zombie-bounty parent: it must exist, be executable over the proxy, and have its rigs.
fn zombie_parent(registry: &LoadedRegistry, id: &str, client: &UpstreamClient) -> Result<StrategyManifest> {
    let m = registry
        .manifests
        .get(id)
        .filter(|m| m.dag.is_some())
        .cloned()
        .ok_or_else(|| anyhow!("zombie parent '{id}' is not an executable proxy strategy"))?;
    require_secondary_rig(registry, &m, client)?;
    Ok(m)
}

/// Killed strategies (and optionally proven partners) compatible with `domain`, exact-domain first.
fn zombie_pool(
    registry: &LoadedRegistry,
    domain: &TaskDomain,
    include_proven_partners: bool,
    client: &UpstreamClient,
) -> Result<(Vec<StrategyManifest>, Vec<StrategyManifest>)> {
    // Dual-rig strategies are left out when no secondary rig is attached.
    let runnable = |m: &StrategyManifest| require_secondary_rig(registry, m, client).is_ok();
    // Gather compatible killed (and optionally proven) proxy strategies,
    // prioritizing exact-domain strategies ahead of `general` fallbacks.
    let mut kills: Vec<StrategyManifest> = registry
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
        .filter(|m| runnable(m))
        .collect();
    kills.sort_by_key(|m| (&m.slot.task_domain != domain) as u8);

    let mut partners: Vec<StrategyManifest> = kills.clone();
    if include_proven_partners {
        let mut proven: Vec<StrategyManifest> = registry
            .hub
            .strategies
            .iter()
            .filter(|s| {
                s.executable_in_proxy
                    && s.verdict == Verdict::VerifiedWin
                    && (&s.slot.task_domain == domain || s.slot.task_domain == TaskDomain::General)
            })
            .map(|s| s.manifest.clone())
            .filter(|m| runnable(m))
            .collect();
        proven.sort_by_key(|m| (&m.slot.task_domain != domain) as u8);
        partners.extend(proven);
    }

    if kills.is_empty() || partners.len() < 2 {
        return Err(anyhow!(
            "need at least 1 killed strategy and 2 total compatible proxy strategies for domain '{domain}' (found {} kills, {} total)",
            kills.len(),
            partners.len()
        ));
    }
    Ok((kills, partners))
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
                depends_on: Vec::new(),
                op: with_fresh_kv_and_extract(op_a.clone(), true, ext.clone()),
            },
            DagNode {
                id: "branch_b".into(),
                depends_on: Vec::new(),
                op: with_fresh_kv_and_extract(op_b.clone(), true, ext.clone()),
            },
            DagNode {
                id: "fanout".into(),
                depends_on: Vec::new(),
                op: DagOp::Parallel {
                    branches: vec!["branch_a".into(), "branch_b".into()],
                    early_cancel: None,
                },
            },
            DagNode {
                id: "arbiter".into(),
                depends_on: Vec::new(),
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
                        max_tokens: Some(cfg.effective_max_tokens()),
                        seed: Some(42),
                        extra: BTreeMap::new(),
                        bypass_provider_routing: false,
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
                depends_on: Vec::new(),
                op: with_fresh_kv_and_extract(op_a, true, ext.clone()),
            },
            DagNode {
                id: "relay".into(),
                depends_on: Vec::new(),
                op: DagOp::DetoxRelay {
                    input: "seed".into(),
                    strip_reasoning: true,
                    skip_if_input_passed: false,
                    upstream: UpstreamSlot::Primary,
                    system_prompt_id: Some("detox_relay_v1".into()),
                    system_prompt: None,
                    params: CallParams {
                        reasoning_effort: Some("low".into()),
                        temperature: Some(0.0),
                        top_p: None,
                        max_tokens: Some(cfg.effective_max_tokens()),
                        seed: Some(42),
                        extra: BTreeMap::new(),
                        bypass_provider_routing: false,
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

/// True for combinators whose DAG executes both parents (the detox chain only runs parent A).
fn combines_both_parents(combinator: &str) -> bool {
    matches!(combinator, "orthogonal_fresh_kv_pair")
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
        measurements: Vec::new(),
        provisional: false,
        sweep_trials_count: None,
        parent_comparator: None,
        parent_acc: None,
        parent_delta_pp: None,
        parent_tok_ratio: None,
        notes,
        source_artifact: None,
    }
}

/// Records the head-to-head against the immediate parent strategy (run on the exact same items).
fn set_parent_comparator(receipt: &mut Receipt, parent_id: &str, parent: &[PairedItem]) {
    let cand_acc = candidate_acc(&receipt.items);
    let parent_acc = candidate_acc(parent);
    let parent_tok = avg_candidate_tok(parent);
    receipt.parent_comparator = Some(parent_id.to_string());
    receipt.parent_acc = Some(parent_acc);
    receipt.parent_delta_pp = Some((cand_acc - parent_acc) * 100.0);
    receipt.parent_tok_ratio =
        (parent_tok > 0.0).then(|| avg_candidate_tok(&receipt.items) / parent_tok);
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

/// Greedy Forward Multi-Strategy Winner Stacker (`S1 -> S1+S2 -> ... -> up to 8 strategies`):
/// Starts from the incumbent slot Champion `S1` and, each round, uses ONLY the pilot items to pick the
/// best non-conflicting partner within token (`max_tok_ratio`) and wall-clock (`max_wall_ratio`) budgets.
/// The pick is then confirmed once on the disjoint held-out slice against its immediate parent stack
/// (enforcing both accuracy/efficiency dominance and cost/latency budgets); greedy stops automatically
/// the moment no additional partner improves the stack!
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
    run_stack_sweep_opts(
        registry,
        cfg,
        domain,
        eval_pack,
        max_depth,
        pilot_n,
        max_tok_ratio,
        4.5,
        false,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn run_stack_sweep_opts(
    registry: &LoadedRegistry,
    cfg: &LabConfig,
    domain: &TaskDomain,
    eval_pack: Option<&Path>,
    max_depth: usize,
    pilot_n: usize,
    max_tok_ratio: f64,
    max_wall_ratio: f64,
    quick_screen: bool,
) -> Result<StackSweepReport> {
    let depth_cap = max_depth.clamp(2, crate::dag::MAX_STACK_STRATEGIES);
    let client = build_client(cfg)?;
    let model = resolve_model_name(&client, cfg.model.as_deref()).await;

    let pack_path = resolve_eval_pack(&registry.root, domain, eval_pack)?;
    let mut items = load_checked_pack(&registry.root, &pack_path)?;
    if quick_screen && items.len() > QUICK_SCREEN_ITEMS {
        items.truncate(QUICK_SCREEN_ITEMS);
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

    // Pilot items select; the disjoint remainder confirms. Without a remainder the pilot does both (provisional).
    let pilot_len = pilot_n.clamp(1, items.len());
    let has_heldout = pilot_len < items.len();
    let confirm_range = if has_heldout {
        pilot_len..items.len()
    } else {
        0..pilot_len
    };
    let split = if has_heldout {
        SPLIT_HELDOUT
    } else {
        SPLIT_PILOT_PROVISIONAL
    };

    // Run raw baseline + incumbent head-to-head on exact same items
    let max_tok = cfg.effective_max_tokens();
    let baseline = run_baseline_arm(&registry.root, &client, &model, &items, max_tok, None).await?;
    let inc_paired = run_strategy_on_slice(
        &registry.root,
        registry,
        client.clone(),
        &model,
        &incumbent,
        &items,
        &baseline,
        max_tok,
        None,
    )
    .await?;

    let ok_rate = |runs: &[BaselineItemRun]| {
        runs.iter().filter(|b| b.ok).count() as f64 / runs.len().max(1) as f64
    };
    let pilot_baseline_acc = ok_rate(&baseline[..pilot_len]);
    let baseline_acc = ok_rate(&baseline[confirm_range.clone()]);
    let incumbent_acc = candidate_acc(&inc_paired[confirm_range.clone()]);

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
        // Dual-rig partners are left out when no secondary rig is attached.
        .filter(|m| require_secondary_rig(registry, m, &client).is_ok())
        .collect();

    fs::create_dir_all(&cfg.out_dir)?;

    // The parent is the stack accepted so far (the incumbent `S1` at depth 2).
    let mut active_stack: Vec<String> = vec![incumbent.id.clone()];
    let mut parent_id = incumbent.id.clone();
    let mut parent_pilot: Vec<PairedItem> = inc_paired[..pilot_len].to_vec();
    let mut parent_confirm: Vec<PairedItem> = inc_paired[confirm_range.clone()].to_vec();
    let mut best_acc = incumbent_acc;
    let mut candidates_tested = 0usize;
    let mut pruned_at_pilot = 0usize;
    let mut rejected_at_confirmation = 0usize;
    let mut discoveries = Vec::new();

    for _depth in 2..=depth_cap {
        let parent_pilot_acc = candidate_acc(&parent_pilot);
        let parent_pilot_tok = avg_candidate_tok(&parent_pilot);
        // (partner id, mode, manifest, pilot runs, pilot acc, pilot avg tok)
        let mut round_best: Option<(String, StackMode, StrategyManifest, Vec<PairedItem>, f64, f64)> =
            None;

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

            let mut modes = vec![StackMode::SequentialRefine, StackMode::ParallelVote];
            // Once stacking 3+ pieces, also test lightweight disagreement-gated escalation
            // so extra branches are skipped on easy prompts whenever the first two agree!
            if next_ids.len() >= 3 {
                modes.push(StackMode::EscalateOnDisagree);
            }

            for mode in modes {
                candidates_tested += 1;
                let cand = build_composite_stack_manifest(&next_ids, &mode, domain, registry, cfg);

                // Selection stage: pilot items only.
                let pilot_paired = run_strategy_on_slice(
                    &registry.root,
                    registry,
                    client.clone(),
                    &model,
                    &cand,
                    &items[..pilot_len],
                    &baseline[..pilot_len],
                    max_tok,
                    None,
                )
                .await?;
                let p_acc = candidate_acc(&pilot_paired);
                let p_tok = avg_candidate_tok(&pilot_paired);
                let p_tok_ratio = slice_tok_ratio(&pilot_paired);
                let p_wall_ratio = slice_wall_ratio(&pilot_paired);
                let wall_over = max_wall_ratio > 0.0
                    && p_wall_ratio.map(|w| w > max_wall_ratio).unwrap_or(false);
                if p_acc < pilot_baseline_acc || p_tok_ratio > max_tok_ratio || wall_over {
                    pruned_at_pilot += 1;
                    continue;
                }

                let beats_round_best = round_best
                    .as_ref()
                    .map(|(_, _, _, _, prev_acc, prev_tok)| {
                        p_acc > *prev_acc + 1e-9
                            || ((p_acc - *prev_acc).abs() < 1e-9 && p_tok < *prev_tok)
                    })
                    .unwrap_or(true);
                if beats(p_acc, p_tok, parent_pilot_acc, parent_pilot_tok) && beats_round_best {
                    round_best = Some((partner.id.clone(), mode, cand, pilot_paired, p_acc, p_tok));
                }
            }
        }

        // No partner improved the stack on the pilot: stop greedily.
        let Some((added_id, mode, cand, pilot_paired, _, _)) = round_best else {
            break;
        };

        // Confirmation stage: one look at the held-out slice, head-to-head against the parent stack.
        let confirm_paired = if has_heldout {
            run_strategy_on_slice(
                &registry.root,
                registry,
                client.clone(),
                &model,
                &cand,
                &items[pilot_len..],
                &baseline[pilot_len..],
                max_tok,
                None,
            )
            .await?
        } else {
            pilot_paired.clone()
        };
        let cand_acc = candidate_acc(&confirm_paired);
        let parent_acc = candidate_acc(&parent_confirm);
        let confirm_tok_ratio = slice_tok_ratio(&confirm_paired);
        let confirm_wall_ratio = slice_wall_ratio(&confirm_paired);
        let confirm_wall_over = max_wall_ratio > 0.0
            && confirm_wall_ratio.map(|w| w > max_wall_ratio).unwrap_or(false);
        if confirm_tok_ratio > max_tok_ratio
            || confirm_wall_over
            || !beats(
                cand_acc,
                avg_candidate_tok(&confirm_paired),
                parent_acc,
                avg_candidate_tok(&parent_confirm),
            )
        {
            rejected_at_confirmation += 1;
            break;
        }

        active_stack.push(added_id);
        best_acc = cand_acc;

        let mut receipt = build_receipt(
            cfg,
            &model,
            &cand,
            &pack_path,
            confirm_paired.clone(),
            false,
            format!(
                "Composite stack [{}] ({mode:?}) beat its parent '{parent_id}' on {} {split} items ({:.1}% -> {:.1}%, {:+.1} pp head-to-head) after {candidates_tested} pilot-screened candidates.",
                active_stack.join(" + "),
                confirm_paired.len(),
                parent_acc * 100.0,
                cand_acc * 100.0,
                (cand_acc - parent_acc) * 100.0
            ),
        );
        receipt.benchmark.split = split.into();
        receipt.provisional = !has_heldout;
        receipt.sweep_trials_count = Some(candidates_tested);
        set_parent_comparator(&mut receipt, &parent_id, &parent_confirm);
        let stats = compute_receipt_stats(&receipt, Some(&cand));

        let spath = if quick_screen {
            PathBuf::from("(screen-only — not written)")
        } else {
            let p = cfg.out_dir.join(format!("{}.yaml", cand.id));
            fs::write(&p, serde_yaml::to_string(&cand)?)?;
            p
        };
        let rpath = if quick_screen {
            PathBuf::from("(screen-only — not written)")
        } else {
            let p = cfg
                .out_dir
                .join(format!("{}_{}.json", cand.id.replace('-', "_"), slugify(&model)));
            fs::write(&p, format!("{}\n", serde_json::to_string_pretty(&receipt)?))?;
            p
        };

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
            wall_ratio: confirm_wall_ratio,
            parent_id: parent_id.clone(),
            parent_acc,
            delta_vs_parent_pp: (cand_acc - parent_acc) * 100.0,
            provisional: stats.provisional,
            sweep_trials_count: candidates_tested,
            multiplicity_adjusted_p: multiplicity_adjusted_p(
                stats.mcnemar_p,
                Some(candidates_tested),
            ),
        });

        parent_id = cand.id;
        parent_pilot = pilot_paired;
        parent_confirm = confirm_paired;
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
        pilot_n: pilot_len,
        confirmation_n: confirm_range.len(),
        provisional: !has_heldout,
        rejected_at_confirmation,
        discoveries,
        cancelled: false,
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
    let raw_id = format!("stack-{mode_tag}-{}", slug_parts.join("-"));
    let id = if raw_id.len() <= 63 {
        raw_id
    } else {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(raw_id.as_bytes());
        let suffix = hex::encode(&h.finalize()[..3]);
        let prefix = raw_id[..55].trim_end_matches(['-', '_']);
        format!("{prefix}-{suffix}")
    };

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
                depends_on: Vec::new(),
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

fn slice_tok_ratio(items: &[PairedItem]) -> f64 {
    let base: f64 = items.iter().map(|p| p.baseline_tok as f64).sum::<f64>().max(1.0);
    let cand: f64 = items.iter().map(|p| p.candidate_tok as f64).sum::<f64>();
    cand / base
}

/// Returns candidate-vs-baseline wall-clock ratio when baseline latency is meaningful (>= 50ms avg),
/// avoiding false rejections from sub-millisecond jitter on synthetic CPU mock tests.
fn slice_wall_ratio(items: &[PairedItem]) -> Option<f64> {
    if items.is_empty() {
        return None;
    }
    let mut base_sum = 0u64;
    let mut cand_sum = 0u64;
    let mut count = 0usize;
    for p in items {
        if p.baseline_ms > 0 {
            base_sum += p.baseline_ms;
            cand_sum += p.candidate_ms;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let avg_base = base_sum as f64 / count as f64;
    if avg_base < 50.0 {
        return None;
    }
    Some(cand_sum as f64 / base_sum as f64)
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
    run_bounty_crunch_targeted(registry, cfg, domain_filter, None, max_jobs, cancel).await
}

pub async fn run_bounty_crunch_targeted(
    registry: &LoadedRegistry,
    cfg: &LabConfig,
    domain_filter: Option<&TaskDomain>,
    bounty_id: Option<&str>,
    max_jobs: usize,
    cancel: Option<CancellationToken>,
) -> Result<CrunchReport> {
    // Callers of the legacy entry points asked for these jobs explicitly: they always run
    // (no ledger skip), but still record completions so idle auto-crunch never repeats them.
    let opts = CrunchOptions {
        max_jobs,
        resume: false,
        ..CrunchOptions::default()
    };
    run_bounty_crunch_opts(registry, cfg, domain_filter, bounty_id, None, &opts, cancel).await
}

/// Resumable, time-budgeted cruncher behind `lab crunch --hours/--until-empty` and
/// `serve --auto-crunch`. Progress is persisted to the crunch ledger after every finished bounty.
pub async fn run_bounty_crunch_opts(
    registry: &LoadedRegistry,
    cfg: &LabConfig,
    domain_filter: Option<&TaskDomain>,
    bounty_id: Option<&str>,
    eval_pack: Option<&Path>,
    opts: &CrunchOptions,
    cancel: Option<CancellationToken>,
) -> Result<CrunchReport> {
    let started = Instant::now();
    let quick_screen = opts.quick;
    let client = build_client(cfg)?;
    let model = resolve_model_name(&client, cfg.model.as_deref()).await;
    let max_tok = cfg.effective_max_tokens();
    if !quick_screen {
        fs::create_dir_all(&cfg.out_dir)?;
    }

    let targeted = bounty_id.filter(|s| !s.trim().is_empty());
    let queue: Vec<BountyItem> = registry
        .hub
        .bounties
        .iter()
        .filter(|b| match targeted {
            Some(bid) => b.id == bid,
            None => domain_filter.map(|d| &b.domain == d).unwrap_or(true),
        })
        .cloned()
        .collect();

    let budget = opts.max_duration_secs.map(Duration::from_secs);
    let unlimited = opts.until_empty || (budget.is_some() && opts.max_jobs == 0);
    let job_cap = if unlimited { usize::MAX } else { opts.max_jobs.max(1) };

    // A quick screen is not a receipt, so it neither reads nor writes the ledger. An explicitly
    // targeted bounty always runs.
    let use_ledger = !quick_screen;
    let skip_completed = use_ledger && opts.resume && targeted.is_none();
    let mut ledger = if use_ledger {
        load_crunch_ledger(&cfg.out_dir)
    } else {
        CrunchLedger::default()
    };

    // One token for the whole run: cancelled by the caller (live traffic) or by the time budget,
    // so an in-flight bounty cannot run far past `--hours`.
    let caller_cancel = cancel;
    let cancel: Option<CancellationToken> = match (&caller_cancel, budget) {
        (None, None) => None,
        (Some(parent), _) => Some(parent.child_token()),
        (None, Some(_)) => Some(CancellationToken::new()),
    };
    let _budget_timer = match (budget, cancel.clone()) {
        (Some(limit), Some(tok)) => Some(AbortOnDrop(tokio::spawn(async move {
            tokio::time::sleep(limit).await;
            tok.cancel();
        }))),
        _ => None,
    };
    let caller_cancelled = || caller_cancel.as_ref().map(|c| c.is_cancelled()).unwrap_or(false);

    let mut outcomes = Vec::new();
    let mut wins_or_repros = 0usize;
    let mut cached_baselines: BTreeMap<PathBuf, (Vec<EvalItem>, Vec<BaselineItemRun>)> =
        BTreeMap::new();

    let mut jobs_run = 0usize;
    let mut skipped_completed = 0usize;
    // Set at each deliberate stop; an interrupted bounty leaves it empty and is resolved below.
    let mut stopped_reason: Option<&str> = None;

    for bounty in queue {
        if caller_cancelled() {
            stopped_reason = Some("cancelled_for_live_traffic");
            break;
        }
        if budget.map(|limit| started.elapsed() >= limit).unwrap_or(false) {
            stopped_reason = Some("time_budget_reached");
            break;
        }
        if jobs_run >= job_cap {
            stopped_reason = Some("completed_limit");
            break;
        }
        if skip_completed && ledger.is_completed(&bounty.id, &model) {
            skipped_completed += 1;
            continue;
        }
        if !bounty_is_runnable(&bounty, registry) {
            continue;
        }
        if crate::sandbox::is_python_sandbox_disabled() {
            let needs_sandbox = bounty.strategies.iter().any(|sid| {
                registry
                    .manifests
                    .get(sid)
                    .is_some_and(|m| uses_python_sandbox(m, &registry.manifests))
            });
            if needs_sandbox {
                outcomes.push(skipped_outcome(
                    bounty,
                    "Skipped: strategy requires host Python sandbox (--no-python-sandbox active)"
                        .into(),
                ));
                continue;
            }
        }
        let outcomes_before = outcomes.len();
        // A domain with no pack, a missing pack, or a grader that fails preflight skips the
        // bounty; it must never be scored as a model failure or on an unrelated pack.
        let pack_path = match resolve_eval_pack(&registry.root, &bounty.domain, eval_pack) {
            Ok(p) => p,
            Err(err) => {
                outcomes.push(skipped_outcome(bounty, format!("Eval pack unavailable: {err}")));
                continue;
            }
        };
        if !cached_baselines.contains_key(&pack_path) {
            let mut items = match load_checked_pack(&registry.root, &pack_path) {
                Ok(items) => items,
                Err(err) => {
                    outcomes.push(skipped_outcome(bounty, format!("Eval pack unavailable: {err}")));
                    continue;
                }
            };
            if quick_screen && items.len() > QUICK_SCREEN_ITEMS {
                items.truncate(QUICK_SCREEN_ITEMS);
            }
            let base = match run_baseline_arm(
                &registry.root,
                &client,
                &model,
                &items,
                max_tok,
                cancel.as_ref(),
            )
            .await
            {
                Ok(b) => b,
                Err(_) if cancel.as_ref().map(|c| c.is_cancelled()).unwrap_or(false) => break,
                Err(err) => return Err(err),
            };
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
                if let Err(err) = require_secondary_rig(registry, &cand, &client) {
                    outcomes.push(skipped_outcome(bounty, err.to_string()));
                    continue;
                }
                let paired = match run_strategy_on_slice(
                    &registry.root,
                    registry,
                    client.clone(),
                    &model,
                    &cand,
                    items,
                    baseline,
                    max_tok,
                    cancel.as_ref(),
                )
                .await
                {
                    Ok(p) => p,
                    Err(_) if cancel.as_ref().map(|c| c.is_cancelled()).unwrap_or(false) => break,
                    Err(err) => return Err(err),
                };
                // Head-to-head parent: the incumbent Champion the bounty names, on the same items.
                let parent_run = match bounty
                    .baseline_strategy
                    .as_deref()
                    .and_then(|sid| registry.manifests.get(sid))
                {
                    Some(bm) => {
                        let bp = match run_strategy_on_slice(
                            &registry.root,
                            registry,
                            client.clone(),
                            &model,
                            bm,
                            items,
                            baseline,
                            max_tok,
                            cancel.as_ref(),
                        )
                        .await
                        {
                            Ok(p) => p,
                            Err(_) if cancel.as_ref().map(|c| c.is_cancelled()).unwrap_or(false) => {
                                break
                            }
                            Err(err) => return Err(err),
                        };
                        Some((bm.id.clone(), bp))
                    }
                    None => None,
                };
                let inc_acc = parent_run
                    .as_ref()
                    .map(|(_, bp)| candidate_acc(bp))
                    .unwrap_or(0.0);
                let mut receipt = build_receipt(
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
                if let Some((parent_id, bp)) = &parent_run {
                    set_parent_comparator(&mut receipt, parent_id, bp);
                }
                let stats = compute_receipt_stats(&receipt, Some(&cand));
                let spath = cfg.out_dir.join(format!("{}.yaml", cand.id));
                let rpath = cfg.out_dir.join(format!(
                    "crunch_{}_{}.json",
                    cand.id.replace('-', "_"),
                    slugify(&model)
                ));
                // Promotion follows the computed verdict, never raw accuracy alone: a verified win
                // with no grader infra errors (on either candidate OR incumbent), confirmed (not
                // provisional), and ahead of the incumbent.
                let inc_infra_errors = parent_run
                    .as_ref()
                    .map(|(_, bp)| bp.iter().filter(|p| p.infra_error).count())
                    .unwrap_or(0);
                let beats_incumbent = parent_run.is_none() || stats.candidate_acc > inc_acc + 1e-9;
                let beat = stats.verdict == Verdict::VerifiedWin
                    && stats.infra_error_count == 0
                    && inc_infra_errors == 0
                    && !stats.provisional
                    && stats.delta_pp > 0.0
                    && beats_incumbent;
                if beat && !quick_screen {
                    fs::write(&spath, serde_yaml::to_string(&cand)?)?;
                    fs::write(&rpath, format!("{}\n", serde_json::to_string_pretty(&receipt)?))?;
                    wins_or_repros += 1;
                } else if beat {
                    wins_or_repros += 1;
                }
                outcomes.push(CrunchedBountyOutcome {
                    bounty_id: bounty.id,
                    kind: bounty.kind,
                    domain: bounty.domain,
                    title: bounty.title,
                    status: match (beat, quick_screen) {
                        (true, false) => "promoted_win".into(),
                        (true, true) => "quick_screen_pass".into(),
                        (false, _) => "no_gain".into(),
                    },
                    baseline_acc: Some(stats.baseline_acc),
                    candidate_acc: Some(stats.candidate_acc),
                    delta_pp: Some(stats.delta_pp),
                    tok_ratio: Some(stats.tok_ratio),
                    strategy_path: if beat && !quick_screen { Some(spath) } else { None },
                    receipt_path: if beat && !quick_screen { Some(rpath) } else { None },
                    note: if quick_screen {
                        format!(
                            "SCREEN ONLY — NOT A RECEIPT (n={}): {:.1}% vs incumbent {:.1}% ({:+.1} pp vs baseline).",
                            items.len(),
                            stats.candidate_acc * 100.0,
                            inc_acc * 100.0,
                            stats.delta_pp
                        )
                    } else if beat {
                        format!(
                            "NEW STACK WIN ({}): {:.1}% beat incumbent {:.1}% ({:+.1} pp vs baseline)!",
                            stats.verdict,
                            stats.candidate_acc * 100.0,
                            inc_acc * 100.0,
                            stats.delta_pp
                        )
                    } else {
                        format!(
                            "Tested cleanly: {:.1}% vs incumbent {:.1}%, verdict {} (not promoted, no bloat added).",
                            stats.candidate_acc * 100.0,
                            inc_acc * 100.0,
                            stats.verdict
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
                if let Err(err) = require_secondary_rig(registry, m, &client) {
                    outcomes.push(skipped_outcome(bounty, err.to_string()));
                    continue;
                }
                let paired = match run_strategy_on_slice(
                    &registry.root,
                    registry,
                    client.clone(),
                    &model,
                    m,
                    items,
                    baseline,
                    max_tok,
                    cancel.as_ref(),
                )
                .await
                {
                    Ok(p) => p,
                    Err(_) if cancel.as_ref().map(|c| c.is_cancelled()).unwrap_or(false) => break,
                    Err(err) => return Err(err),
                };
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
                if !quick_screen {
                    fs::write(&rpath, format!("{}\n", serde_json::to_string_pretty(&receipt)?))?;
                }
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
                    receipt_path: if quick_screen { None } else { Some(rpath) },
                    note: if quick_screen {
                        format!(
                            "SCREEN ONLY — NOT A RECEIPT (n={}): {:.1}% -> {:.1}% ({:+.1} pp).",
                            items.len(),
                            stats.baseline_acc * 100.0,
                            stats.candidate_acc * 100.0,
                            stats.delta_pp
                        )
                    } else {
                        format!(
                            "PR-ready reproduction receipt written ({:.1}% -> {:.1}%, {:+.1} pp).",
                            stats.baseline_acc * 100.0,
                            stats.candidate_acc * 100.0,
                            stats.delta_pp
                        )
                    },
                });
            }

            BountyKind::UntestedZombie => {
                // Test exactly the pair the bounty names, never an unrelated sweep hit.
                let pair = match bounty.strategies.as_slice() {
                    [a, b] => Some((a.as_str(), b.as_str())),
                    _ => None,
                };
                if let Some(Err(err)) = pair.map(|(a, b)| {
                    zombie_parent(registry, a, &client).and(zombie_parent(registry, b, &client))
                }) {
                    outcomes.push(skipped_outcome(bounty, format!("Zombie pair not runnable: {err}")));
                    continue;
                }
                let zrep = match run_zombie_sweep_opts(
                    registry,
                    cfg,
                    &bounty.domain,
                    Some(&pack_path),
                    false,
                    pair,
                    2.min(items.len()),
                    2,
                    3.8,
                    quick_screen,
                    cancel.as_ref(),
                )
                .await
                {
                    Ok(z) => z,
                    Err(_) if cancel.as_ref().map(|c| c.is_cancelled()).unwrap_or(false) => break,
                    Err(e) => return Err(e),
                };
                // A cancelled sweep's "no discoveries" proves nothing: never log it as a kill.
                if zrep.cancelled {
                    break;
                }
                if let Some(d) = zrep.discoveries.into_iter().next() {
                    // Discoveries are already verified wins (no infra errors); a pilot-only one
                    // still needs a held-out confirmation before it counts as promoted.
                    let promoted = !d.provisional && d.delta_pp > 0.0;
                    if promoted {
                        wins_or_repros += 1;
                    }
                    outcomes.push(CrunchedBountyOutcome {
                        bounty_id: bounty.id,
                        kind: bounty.kind,
                        domain: bounty.domain,
                        title: bounty.title,
                        status: if quick_screen {
                            "quick_screen_pass".into()
                        } else if promoted {
                            "promoted_win".into()
                        } else {
                            "provisional_win".into()
                        },
                        baseline_acc: Some(d.baseline_acc),
                        candidate_acc: Some(d.candidate_acc),
                        delta_pp: Some(d.delta_pp),
                        tok_ratio: Some(d.tok_ratio),
                        strategy_path: if quick_screen { None } else { Some(d.strategy_path) },
                        receipt_path: if quick_screen { None } else { Some(d.receipt_path) },
                        note: if quick_screen {
                            format!(
                                "SCREEN ONLY — NOT A RECEIPT: Zombie candidate ({} + {}) {:+.1} pp!",
                                d.parent_a, d.parent_b, d.delta_pp
                            )
                        } else {
                            format!(
                                "ZOMBIE SYNERGY DISCOVERED ({} + {}): {:+.1} pp!",
                                d.parent_a, d.parent_b, d.delta_pp
                            )
                        },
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

        // The bounty ran to completion: persist it now so Ctrl-C, a reboot, or live-traffic
        // cancellation never loses it and the next run moves on down the queue.
        jobs_run += 1;
        if use_ledger && outcomes.len() > outcomes_before {
            if let Some(done) = outcomes.last() {
                ledger.record(&done.bounty_id, &model, &done.status);
                if let Err(err) = save_crunch_ledger(&cfg.out_dir, &ledger) {
                    tracing::warn!("could not persist crunch ledger: {err}");
                }
            }
        }
    }

    // No deliberate stop recorded: either a bounty was interrupted mid-run or the queue ran dry.
    let stopped_reason = stopped_reason.unwrap_or_else(|| {
        if caller_cancelled() {
            "cancelled_for_live_traffic"
        } else if cancel.as_ref().map(|c| c.is_cancelled()).unwrap_or(false) {
            "time_budget_reached"
        } else {
            "queue_empty"
        }
    });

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
        elapsed_secs: started.elapsed().as_secs(),
        skipped_completed,
        stopped_reason: stopped_reason.into(),
    };

    // A `--quick` screen writes nothing: it must not replace the manifest of a real crunch run.
    if !quick_screen {
        let manifest_path = cfg.out_dir.join("crunch_batch_manifest.json");
        let _ = fs::write(
            &manifest_path,
            format!("{}\n", serde_json::to_string_pretty(&report)?),
        );
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock_server::start_mock_openai_server;
    use crate::registry::validate_and_load;

    const MOCK_MODEL: &str = "Mock-Local-35B";

    fn registry() -> LoadedRegistry {
        let (loaded, report) = validate_and_load(Path::new(env!("CARGO_MANIFEST_DIR"))).unwrap();
        assert!(report.is_ok(), "{:?}", report.errors);
        loaded
    }

    fn crunch_cfg(tag: &str, endpoint: &str, model: &str) -> LabConfig {
        let out_dir =
            std::env::temp_dir().join(format!("localdyno_crunch_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&out_dir);
        LabConfig {
            endpoint: endpoint.into(),
            model: Some(model.into()),
            secondary_endpoint: None,
            secondary_model: None,
            api_key: None,
            secondary_api_key: None,
            engine_name: "MockSSE".into(),
            hardware_chip: "CPU-Test".into(),
            quant_format: "FP16-Mock".into(),
            submitter_name: "Test Bot".into(),
            submitter_github: "localdyno-bot".into(),
            submitter_x: None,
            max_tokens: DEFAULT_LAB_MAX_TOKENS,
            out_dir,
        }
    }

    #[tokio::test]
    async fn crunch_ledger_skips_completed_per_model() {
        let reg = registry();
        let science = TaskDomain::ScienceMcq;
        let science_ids: Vec<String> = reg
            .hub
            .bounties
            .iter()
            .filter(|b| b.domain == science)
            .map(|b| b.id.clone())
            .collect();
        assert!(science_ids.len() >= 2, "need at least two science bounties");
        let bounty_1 = science_ids[0].clone();

        let mock = start_mock_openai_server(MOCK_MODEL).await.unwrap();
        let mut cfg = crunch_cfg("ledger", &format!("http://{mock}/v1"), "model-a");

        // model-a already finished every science bounty; the ledger must round-trip through disk.
        let mut ledger = CrunchLedger::default();
        for id in &science_ids {
            ledger.record(id, "model-a", "reproduced");
        }
        save_crunch_ledger(&cfg.out_dir, &ledger).unwrap();
        assert_eq!(load_crunch_ledger(&cfg.out_dir), ledger);
        assert!(crunch_ledger_path(&cfg.out_dir).is_file());

        let one_job = CrunchOptions {
            max_jobs: 1,
            ..CrunchOptions::default()
        };
        let until_empty = CrunchOptions {
            until_empty: true,
            ..CrunchOptions::default()
        };

        let rep_a = run_bounty_crunch_opts(&reg, &cfg, Some(&science), None, None, &until_empty, None)
            .await
            .unwrap();
        assert_eq!(rep_a.jobs_attempted, 0);
        assert_eq!(rep_a.skipped_completed, science_ids.len());
        assert_eq!(rep_a.stopped_reason, "queue_empty");

        // The same bounty is still open for a different model.
        cfg.model = Some(MOCK_MODEL.into());
        let rep_b = run_bounty_crunch_opts(&reg, &cfg, Some(&science), None, None, &one_job, None)
            .await
            .unwrap();
        assert_eq!(rep_b.skipped_completed, 0);
        assert_eq!(rep_b.jobs_attempted, 1);
        assert_eq!(rep_b.outcomes[0].bounty_id, bounty_1);
        assert_eq!(rep_b.stopped_reason, "completed_limit");

        let on_disk = load_crunch_ledger(&cfg.out_dir);
        assert!(on_disk.is_completed(&bounty_1, MOCK_MODEL));
        assert!(on_disk.is_completed(&bounty_1, "model-a"));

        // A second pass on that model moves down the queue instead of repeating bounty_1.
        let rep_b2 = run_bounty_crunch_opts(&reg, &cfg, Some(&science), None, None, &one_job, None)
            .await
            .unwrap();
        assert_eq!(rep_b2.skipped_completed, 1);
        assert_eq!(rep_b2.jobs_attempted, 1);
        assert_ne!(rep_b2.outcomes[0].bounty_id, bounty_1);

        // `resume: false` ignores the ledger and re-runs from the top.
        let no_resume = CrunchOptions {
            max_jobs: 1,
            resume: false,
            ..CrunchOptions::default()
        };
        let rep_b3 = run_bounty_crunch_opts(&reg, &cfg, Some(&science), None, None, &no_resume, None)
            .await
            .unwrap();
        assert_eq!(rep_b3.skipped_completed, 0);
        assert_eq!(rep_b3.outcomes[0].bounty_id, bounty_1);

        let _ = fs::remove_dir_all(&cfg.out_dir);
    }

    #[test]
    fn secondary_rig_requirement_follows_the_dag() {
        let reg = registry();
        let dual = reg.manifests.get("WILD-I1").or_else(|| {
            reg.manifests.values().find(|m| {
                serde_yaml::to_string(m).map(|y| y.contains("upstream: secondary")).unwrap_or(false)
            })
        });
        let dual = dual.expect("registry has a dual-rig strategy");
        assert!(uses_secondary_rig(dual, &reg.manifests));
        let single = UpstreamClient::new(
            UpstreamEndpoint { base_url: "http://127.0.0.1:9/v1".into(), model: None, api_key: None, label: None },
            None,
        )
        .unwrap();
        let err = require_secondary_rig(&reg, dual, &single).unwrap_err().to_string();
        assert!(err.contains("secondary rig"), "{err}");
        let solo = reg
            .manifests
            .values()
            .find(|m| m.dag.is_some() && !uses_secondary_rig(m, &reg.manifests))
            .unwrap();
        assert!(require_secondary_rig(&reg, solo, &single).is_ok());
    }

    #[tokio::test]
    async fn zombie_bounty_tests_exactly_its_named_pair() {
        let reg = registry();
        let bounty = reg
            .hub
            .bounties
            .iter()
            .find(|b| b.kind == BountyKind::UntestedZombie && b.strategies.len() == 2)
            .expect("registry has a zombie bounty")
            .clone();
        let (a, b) = (&bounty.strategies[0], &bounty.strategies[1]);
        let mock = start_mock_openai_server(MOCK_MODEL).await.unwrap();
        let cfg = crunch_cfg("zombie_pair", &format!("http://{mock}/v1"), MOCK_MODEL);
        let expected = compose_zombie_candidates(&reg.manifests[a], &reg.manifests[b], &bounty.domain, &cfg)
            .into_iter()
            .map(|(combinator, _)| combinator)
            .filter(|c| combines_both_parents(c))
            .collect::<HashSet<_>>()
            .len();
        assert!(expected > 0, "a named pair always has at least one two-parent combinator");
        // Zombie bounties may sit in domains with no built-in pack, so name one explicitly.
        let pack = reg.root.join("eval_packs").join("science_mcq_smoke.jsonl");
        let rep = run_zombie_sweep_opts(
            &reg,
            &cfg,
            &bounty.domain,
            Some(&pack),
            false,
            Some((a.as_str(), b.as_str())),
            2,
            usize::MAX,
            3.8,
            true,
            None,
        )
        .await
        .unwrap();
        assert!(!rep.cancelled);
        assert_eq!(rep.combos_considered, expected, "only {a} + {b} combinations are tried");
        for d in &rep.discoveries {
            assert_eq!((d.parent_a.as_str(), d.parent_b.as_str()), (a.as_str(), b.as_str()));
        }

        let missing = run_zombie_sweep_opts(
            &reg, &cfg, &bounty.domain, Some(&pack), false, Some((a.as_str(), "NO-SUCH-STRATEGY")), 2, 4, 3.8, true, None,
        )
        .await
        .unwrap_err();
        assert!(missing.to_string().contains("NO-SUCH-STRATEGY"), "{missing}");
        let _ = fs::remove_dir_all(&cfg.out_dir);
    }

    #[test]
    fn ledger_writes_leave_no_temp_files_behind() {
        let cfg = crunch_cfg("ledger_tmp", "http://127.0.0.1:9/v1", "model-a");
        let mut ledger = CrunchLedger::default();
        ledger.record("b1", "model-a", "no_gain");
        save_crunch_ledger(&cfg.out_dir, &ledger).unwrap();
        save_crunch_ledger(&cfg.out_dir, &ledger).unwrap();
        let state_dir = crunch_ledger_path(&cfg.out_dir).parent().unwrap().to_path_buf();
        let names: Vec<_> = fs::read_dir(&state_dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names, ["crunch_ledger.json"]);
        let _ = fs::remove_dir_all(&cfg.out_dir);
    }

    #[tokio::test]
    async fn crunch_stops_cleanly_on_zero_time_budget() {
        let reg = registry();
        assert!(!reg.hub.bounties.is_empty());
        // Nothing listens here: a zero budget must return before any upstream call.
        let cfg = crunch_cfg("zero_budget", "http://127.0.0.1:9/v1", "model-a");
        let opts = CrunchOptions {
            max_jobs: 0,
            max_duration_secs: Some(0),
            ..CrunchOptions::default()
        };
        let rep = run_bounty_crunch_opts(&reg, &cfg, None, None, None, &opts, None)
            .await
            .unwrap();
        assert_eq!(rep.stopped_reason, "time_budget_reached");
        assert_eq!(rep.jobs_attempted, 0);
        assert_eq!(rep.skipped_completed, 0);
        assert!(!crunch_ledger_path(&cfg.out_dir).exists());
        let _ = fs::remove_dir_all(&cfg.out_dir);
    }
}
