use crate::composer::{cross_check_candidate_against_registry, StackCollisionFinding};
use crate::privacy;
use crate::registry::{
    duplicate_item_ids, redacted_ids, validate_and_load, write_hub_index, HubIndex, LoadedRegistry,
};
use crate::tempdir::TempDirGuard;
use crate::schema::{
    ComputedReceiptStats, Layer, ReadinessCheck, Receipt, StrategyManifest,
    RECEIPT_SCHEMA_VERSION, STRATEGY_SCHEMA_VERSION,
};
use crate::stats::compute_receipt_stats;
use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncOutcome {
    pub source: String,
    pub synced_at: String,
    pub strategies_loaded: usize,
    pub active_champions: usize,
    pub receipts_loaded: usize,
    pub hot_reloaded: bool,
    pub updated_files: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UploadAuditResult {
    pub valid: bool,
    pub ready_to_merge: bool,
    pub pr_tier: String, // "tier:receipt-only" | "tier:new-strategy" | "tier:composite-champion"
    pub beats_incumbent_champion: Option<bool>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub privacy_findings: Vec<String>,
    pub readiness_checklist: Vec<ReadinessCheck>,
    pub strategy_id: Option<String>,
    pub strategy_sha256: Option<String>,
    pub strategy_slot: Option<String>,
    pub receipt_stats: Option<ComputedReceiptStats>,
    pub cross_check_findings: Vec<StackCollisionFinding>,
    pub pr_title: String,
    pub pr_body_markdown: String,
    pub cli_submit_command: String,
    /// Outcome of `--open-pr` (branch, commit, and whether `gh pr create` succeeded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pr_status: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrGatekeeperReport {
    pub pass: bool,
    pub pr_tier: String,
    pub requires_maintainer_review: bool,
    pub changed_files: Vec<String>,
    pub checklist: Vec<ReadinessCheck>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub scorecard_markdown: String,
}

/// Validates and hot-reloads the LocalDyno registry either from local disk (e.g. after `git pull`)
/// or by downloading verified manifests from a remote hub base URL (e.g. raw.githubusercontent.com).
///
/// A remote sync stages the exact final dataset first: every local strategy and receipt, then the
/// remote frames, strategies, and the receipts `hub.json` references on top. Only if that staged
/// set validates is anything copied into the live `registry/`.
pub async fn sync_registry(root: &Path, remote_hub_url: Option<&str>) -> Result<(LoadedRegistry, SyncOutcome)> {
    let mut updated_files = 0usize;
    let source = match remote_hub_url.filter(|u| !u.trim().is_empty()) {
        Some(base) => {
            let base_trim = base.trim_end_matches('/');
            let client = Client::builder()
                .timeout(Duration::from_secs(30))
                .build()?;

            let hub_text = fetch_text(&client, &format!("{base_trim}/docs/data/hub.json")).await?;
            let remote_hub: HubIndex =
                serde_json::from_str(&hub_text).context("invalid remote hub.json")?;

            let stage = TempDirGuard::new("sync")?;
            let stage_dir = stage.path();
            let (stage_strats, stage_recs) = (
                stage_dir.join("registry").join("strategies"),
                stage_dir.join("registry").join("receipts"),
            );
            fs::create_dir_all(stage_dir.join("prompts"))?;
            fs::create_dir_all(&stage_strats)?;
            fs::create_dir_all(&stage_recs)?;

            // 1. Local-only strategies, receipts, and registry side files, so the staged set is
            //    exactly what `registry/` will hold after the promote.
            copy_dir_files(&root.join("registry"), &stage_dir.join("registry"))?;
            copy_dir_files(&root.join("registry").join("strategies"), &stage_strats)?;
            copy_dir_files(&root.join("registry").join("receipts"), &stage_recs)?;

            // 2. Remote frames, strategies, and every receipt hub.json references.
            let frames_text = fetch_text(&client, &format!("{base_trim}/prompts/frames.yaml")).await?;
            fs::write(stage_dir.join("prompts").join("frames.yaml"), &frames_text)?;
            let mut remote_files: Vec<(&str, &Path)> = Vec::new();
            for s in &remote_hub.strategies {
                remote_files.push((s.file.as_str(), &stage_strats));
                for r in &s.receipts {
                    remote_files.push((r.file.as_str(), &stage_recs));
                }
            }
            // Every hub-listed file must be safe and fetchable: a partial sync is never promoted.
            let live_strats = root.join("registry").join("strategies");
            let live_recs = root.join("registry").join("receipts");
            let mut promoted_pairs: Vec<(PathBuf, PathBuf)> = Vec::new();
            for (file, dest_dir) in remote_files {
                let name = registry_file_name(file).ok_or_else(|| {
                    anyhow!(
                        "remote hub.json lists an unsafe registry path '{}'",
                        privacy::redact_if_private(file)
                    )
                })?;
                let url = format!("{base_trim}/{}", file.trim_start_matches('/'));
                let body = fetch_text(&client, &url).await?;
                if dest_dir == stage_recs.as_path() {
                    reject_duplicate_remote_items(name, &body)?;
                }
                let staged_path = dest_dir.join(name);
                fs::write(&staged_path, body)?;
                let live_dir = if dest_dir == stage_recs.as_path() {
                    &live_recs
                } else {
                    &live_strats
                };
                promoted_pairs.push((staged_path, live_dir.join(name)));
                updated_files += 1;
            }

            let (_staged_reg, stage_report) = validate_and_load(stage_dir)?;
            if !stage_report.is_ok() {
                return Err(anyhow!(
                    "remote sync rejected by validator ({} errors): {}",
                    stage_report.errors.len(),
                    stage_report.errors.join("; ")
                ));
            }

            // 3. Promote ONLY the newly fetched remote files into the live registry so concurrent
            //    local-only edits made while downloading are never clobbered.
            fs::create_dir_all(root.join("prompts"))?;
            fs::create_dir_all(&live_strats)?;
            fs::create_dir_all(&live_recs)?;
            fs::copy(
                stage_dir.join("prompts").join("frames.yaml"),
                root.join("prompts").join("frames.yaml"),
            )?;
            for (staged_file, live_file) in promoted_pairs {
                fs::copy(staged_file, live_file)?;
            }
            base_trim.to_string()
        }
        None => "local-registry-disk".to_string(),
    };

    let (loaded, report) = validate_and_load(root)?;
    if !report.is_ok() {
        return Err(anyhow!(
            "registry reload failed validation: {}",
            report.errors.join("; ")
        ));
    }

    let outcome = SyncOutcome {
        source,
        synced_at: Utc::now().to_rfc3339(),
        strategies_loaded: loaded.hub.meta.total_strategies,
        active_champions: loaded.hub.meta.active_champions,
        receipts_loaded: loaded.hub.meta.total_receipts,
        hot_reloaded: true,
        updated_files,
    };
    Ok((loaded, outcome))
}

/// Incoming remote receipts must count each paired item once. Checked-in history only warns
/// (see `validate_and_load`), but nothing new is promoted with duplicate ids.
fn reject_duplicate_remote_items(name: &str, body: &str) -> Result<()> {
    let Ok(receipt) = serde_json::from_str::<Receipt>(body) else {
        return Ok(()); // the staged validator reports parse errors
    };
    let dupes = duplicate_item_ids(&receipt);
    if dupes.is_empty() {
        return Ok(());
    }
    Err(anyhow!(
        "remote receipt {name} has duplicate paired item ids {:?}: each item must be counted once",
        redacted_ids(&dupes)
    ))
}

async fn fetch_text(client: &Client, url: &str) -> Result<String> {
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("failed fetching {url}"))?;
    if !resp.status().is_success() {
        return Err(anyhow!("remote hub returned HTTP {} for {url}", resp.status()));
    }
    Ok(resp.text().await?)
}

/// The bare file name of a hub-listed `registry/strategies/*.yaml` or `registry/receipts/*.json`
/// path. Anything else (other directories, `..`, absolute paths) is refused.
fn registry_file_name(file: &str) -> Option<&str> {
    let rel = file.trim_start_matches('/');
    let name = rel
        .strip_prefix("registry/strategies/")
        .or_else(|| rel.strip_prefix("registry/receipts/"))?;
    let safe = !name.is_empty()
        && name != ".."
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    safe.then_some(name)
}

/// Copies the regular files (not subdirectories) of `src` into `dst`; a missing `src` is a no-op.
fn copy_dir_files(src: &Path, dst: &Path) -> Result<()> {
    if !src.is_dir() {
        return Ok(());
    }
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            fs::copy(entry.path(), dst.join(entry.file_name()))?;
        }
    }
    Ok(())
}

/// Audits an uploaded `strategy.yaml` and/or `receipt.json` right inside the Rust backend
/// (used by BOTH the browser Submit Studio AND `localdyno submit`).
pub fn audit_submission(
    registry: &LoadedRegistry,
    strategy_yaml: Option<&str>,
    receipt_json: Option<&str>,
) -> UploadAuditResult {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let mut privacy_findings = Vec::new();
    let mut parsed_strategy: Option<StrategyManifest> = None;
    let mut parsed_receipt: Option<Receipt> = None;
    let mut receipt_stats: Option<ComputedReceiptStats> = None;
    let mut cross_check_findings: Vec<StackCollisionFinding> = Vec::new();

    if strategy_yaml.map(|s| s.trim().is_empty()).unwrap_or(true)
        && receipt_json.map(|s| s.trim().is_empty()).unwrap_or(true)
    {
        errors.push("Provide at least a strategy.yaml manifest or a receipt.json file.".into());
    }

    if let Some(raw_yaml) = strategy_yaml.filter(|s| !s.trim().is_empty()) {
        for pf in privacy::scan_text(raw_yaml) {
            privacy_findings.push(format!("strategy.yaml [{}]: {}", pf.rule, pf.snippet));
        }
        match serde_yaml::from_str::<StrategyManifest>(raw_yaml) {
            Ok(m) => {
                if m.schema_version != STRATEGY_SCHEMA_VERSION {
                    errors.push(format!(
                        "strategy.yaml schema_version '{}' must be '{}'",
                        privacy::redact_if_private(&m.schema_version),
                        STRATEGY_SCHEMA_VERSION
                    ));
                }
                if m.authors.is_empty() {
                    errors.push("strategy.yaml must list at least one author for leaderboard attribution.".into());
                }
                if m.slot.layer == Layer::ProxyDag && m.dag.is_none() {
                    errors.push("proxy_dag strategy must include a typed declarative `dag` block.".into());
                }
                if let Some(dag) = &m.dag {
                    let ids: Vec<&str> = dag.nodes.iter().map(|n| n.id.as_str()).collect();
                    if !ids.contains(&dag.output.as_str()) {
                        errors.push(format!(
                            "dag.output '{}' does not match any declared node id",
                            privacy::redact_if_private(&dag.output)
                        ));
                    }
                }
                parsed_strategy = Some(m);
            }
            Err(err) => errors.push(format!("Invalid strategy.yaml: {err}")),
        }
    }

    if let Some(raw_json) = receipt_json.filter(|s| !s.trim().is_empty()) {
        for pf in privacy::scan_text(raw_json) {
            privacy_findings.push(format!("receipt.json [{}]: {}", pf.rule, pf.snippet));
        }
        match serde_json::from_str::<Receipt>(raw_json) {
            Ok(r) => {
                if r.schema_version != RECEIPT_SCHEMA_VERSION {
                    errors.push(format!(
                        "receipt.json schema_version '{}' must be '{}'",
                        privacy::redact_if_private(&r.schema_version),
                        RECEIPT_SCHEMA_VERSION
                    ));
                }
                if let Some(m) = parsed_strategy.as_ref().filter(|m| m.id != r.strategy_id) {
                    errors.push(format!(
                        "receipt.json strategy_id '{}' does not match strategy.yaml id '{}'",
                        privacy::redact_if_private(&r.strategy_id),
                        privacy::redact_if_private(&m.id)
                    ));
                }
                let dupes = redacted_ids(&duplicate_item_ids(&r));
                if !dupes.is_empty() {
                    errors.push(format!(
                        "receipt.json has duplicate paired item ids {dupes:?}: each item must be counted once"
                    ));
                }
                let strat_ref = parsed_strategy
                    .as_ref()
                    .or_else(|| registry.manifests.get(&r.strategy_id));
                if strat_ref.is_none() {
                    warnings.push(format!(
                        "strategy_id '{}' is not yet in registry/ — include its strategy.yaml in the same PR.",
                        privacy::redact_if_private(&r.strategy_id)
                    ));
                }
                let stats = compute_receipt_stats(&r, strat_ref);
                if stats.n_items < 10 {
                    warnings.push(format!(
                        "Small sample size (n={}); recommend >= 30 paired items for Champion promotion.",
                        stats.n_items
                    ));
                }
                if stats.infra_error_count > 0 {
                    warnings.push(format!(
                        "{} of {} items hit a grader infrastructure error (not a model failure); verdict forced to inconclusive.",
                        stats.infra_error_count, stats.n_items
                    ));
                }
                if stats.provisional {
                    warnings.push(
                        "Provisional receipt: it reuses its sweep-selection (pilot) items and cannot dethrone a confirmed Champion. Re-run with a larger eval pack for a held-out confirmation.".into(),
                    );
                }
                receipt_stats = Some(stats);
                parsed_receipt = Some(r);
            }
            Err(err) => errors.push(format!("Invalid receipt.json: {err}")),
        }
    }

    if !privacy_findings.is_empty() {
        errors.push(format!(
            "Privacy gate failed ({} local paths/private IPs/tokens detected). Scrub before uploading.",
            privacy_findings.len()
        ));
    }

    // Run Cross-Check against ALL incumbent Champions in the hub!
    if let Some(m) = &parsed_strategy {
        let speed_only = matches!(m.slot.layer, Layer::EngineKernel | Layer::QuantRecipe)
            && receipt_stats
                .as_ref()
                .and_then(|s| s.tok_s_delta_pct)
                .map(|d| d > 0.0)
                .unwrap_or(false);
        let has_quality_guard = receipt_stats
            .as_ref()
            .map(|s| s.n_items > 0 && !s.cap_guard_failed && s.negative_controls_ok)
            .unwrap_or(false);
        cross_check_findings = cross_check_candidate_against_registry(
            registry,
            &m.id,
            &m.slot.layer,
            &m.conflicts_with,
            &m.layer_params,
            speed_only,
            has_quality_guard,
        );
        for f in &cross_check_findings {
            if f.severity == "blocker" {
                warnings.push(format!("Cross-check blocker: {}", f.detail));
            }
        }
    }

    let sid = parsed_strategy
        .as_ref()
        .map(|s| privacy::redact_if_private(&s.id))
        .or_else(|| {
            parsed_receipt
                .as_ref()
                .map(|r| privacy::redact_if_private(&r.strategy_id))
        });

    let pr_title = match (&parsed_strategy, &parsed_receipt) {
        (Some(s), Some(r)) => format!(
            "feat(registry): add {} + paired receipt ({})",
            privacy::redact_if_private(&s.id),
            privacy::redact_if_private(&r.fingerprint.model_id)
        ),
        (Some(s), None) => format!(
            "feat(registry): add strategy {}",
            privacy::redact_if_private(&s.id)
        ),
        (None, Some(r)) => format!(
            "data(receipt): reproduce {} on {}",
            privacy::redact_if_private(&r.strategy_id),
            privacy::redact_if_private(&r.fingerprint.model_id)
        ),
        (None, None) => "feat(registry): LocalDyno submission".into(),
    };

    let pr_body_markdown = privacy::redact_if_private(&build_pr_scorecard_md(
        parsed_strategy.as_ref(),
        parsed_receipt.as_ref(),
        receipt_stats.as_ref(),
        &cross_check_findings,
    ));

    let cli_submit_command = match (&parsed_strategy, &parsed_receipt) {
        (Some(s), Some(r)) => format!(
            "localdyno submit --strategy {}.yaml --receipt {}.json --open-pr",
            privacy::redact_if_private(&s.id),
            privacy::redact_if_private(&r.receipt_id)
        ),
        (None, Some(r)) => format!("localdyno submit --receipt {}.json --open-pr", r.receipt_id),
        (Some(s), None) => format!("localdyno submit --strategy {}.yaml --open-pr", s.id),
        _ => "localdyno submit --receipt local_runs/repro_*.json --open-pr".into(),
    };

    // Determine if this candidate beats the current slot Champion & compute PR tier + explicit Gate Checklist
    let beats_incumbent_champion = match (&parsed_strategy, &receipt_stats) {
        (Some(m), Some(st)) => {
            let slot_id = m.slot.canonical_id();
            let inc_acc = registry
                .hub
                .slots
                .iter()
                .find(|s| s.slot_id == slot_id)
                .and_then(|s| s.champion_acc)
                .unwrap_or(0.0);
            Some(st.candidate_acc > inc_acc + 1e-9 && st.delta_pp > 0.0)
        }
        _ => None,
    };

    let pr_tier = if parsed_strategy.is_none() && parsed_receipt.is_some() {
        "tier:receipt-only".to_string()
    } else if parsed_strategy
        .as_ref()
        .map(|s| s.lineage.derived_from.len() >= 2)
        .unwrap_or(false)
        && beats_incumbent_champion.unwrap_or(false)
    {
        "tier:composite-champion".to_string()
    } else {
        "tier:new-strategy".to_string()
    };

    let has_blocker_collision = cross_check_findings.iter().any(|c| c.severity == "blocker");
    let schema_ok = errors
        .iter()
        .all(|e| !e.contains("schema_version") && !e.contains("Invalid ") && !e.contains("dag."));
    let privacy_ok = privacy_findings.is_empty();
    let infra_errors = receipt_stats
        .as_ref()
        .map(|s| s.infra_error_count)
        .unwrap_or(0);
    let paired_ok = receipt_stats.as_ref().map(|s| s.n_items > 0).unwrap_or(true)
        && infra_errors == 0;
    let sample_30_ok = receipt_stats.as_ref().map(|s| s.n_items >= 30).unwrap_or(false);
    let guards_ok = receipt_stats
        .as_ref()
        .map(|s| !s.cap_guard_failed && s.negative_controls_ok)
        .unwrap_or(true);
    let attribution_ok = parsed_strategy
        .as_ref()
        .map(|s| !s.authors.is_empty())
        .or_else(|| parsed_receipt.as_ref().map(|r| !r.submitter.github.trim().is_empty()))
        .unwrap_or(false);

    let readiness_checklist = vec![
        ReadinessCheck {
            gate: "1. Schema & Declarative DAG Safety".into(),
            passed: schema_ok && errors.is_empty(),
            required: true,
            detail: if schema_ok {
                "Strictly typed YAML/JSON schema (zero executable scripts) verified.".into()
            } else {
                "Schema or DAG structural error detected — fix before PR.".into()
            },
            fix_hint: if schema_ok {
                None
            } else {
                Some("Inspect GET /schemas/strategy-v1.json and GET /schemas/receipt-v1.json".into())
            },
        },
        ReadinessCheck {
            gate: "2. Privacy & Zero-PII Gate".into(),
            passed: privacy_ok,
            required: true,
            detail: if privacy_ok {
                "Zero local usernames, home paths, private LAN/Tailscale IPs, or tokens.".into()
            } else {
                format!("{} private strings detected and blocked.", privacy_findings.len())
            },
            fix_hint: if privacy_ok {
                None
            } else {
                Some("Replace local host paths/IPs with generic hardware chip names before submitting.".into())
            },
        },
        ReadinessCheck {
            gate: "3. Paired A-vs-B McNemar Receipt".into(),
            passed: paired_ok && parsed_receipt.is_some(),
            required: true,
            detail: match &receipt_stats {
                Some(st) if st.infra_error_count > 0 => format!(
                    "{} of {} paired items hit a grader infrastructure error — setup failures are not model failures, so this receipt proves nothing yet.",
                    st.infra_error_count, st.n_items
                ),
                Some(st) => format!(
                    "n={} paired items recomputed (base {:.1}% -> cand {:.1}%, {:+.1} pp, p={:.4}{}){}.",
                    st.n_items,
                    st.baseline_acc * 100.0,
                    st.candidate_acc * 100.0,
                    st.delta_pp,
                    st.mcnemar_p,
                    st.multiplicity_adjusted_p
                        .map(|adj| format!(", sweep-adjusted p<={adj:.4}"))
                        .unwrap_or_default(),
                    if st.provisional { " [PROVISIONAL: pilot items reused]" } else { "" }
                ),
                None => "No receipt.json attached yet — paired evidence required for leaderboard promotion.".into(),
            },
            fix_hint: if infra_errors > 0 {
                Some("Install Python 3 on PATH, keep scripts/code_sandbox_eval.py intact, then re-run the lab command (it preflights the grader).".into())
            } else if parsed_receipt.is_some() {
                if !sample_30_ok {
                    Some("Recommended: run >= 30 paired items for statistical power & Champion promotion.".into())
                } else {
                    None
                }
            } else {
                Some("Run `localdyno lab reproduce --endpoint <URL>` or `localdyno lab stack-sweep` to generate a paired receipt.".into())
            },
        },
        ReadinessCheck {
            gate: "4. Negative-Control & Cap-Rate Guard".into(),
            passed: guards_ok,
            required: true,
            detail: if guards_ok {
                "Truncation cap-guard clean and negative controls passed.".into()
            } else {
                "Cap-guard or negative control failed — recorded honestly, blocked from Champion crown.".into()
            },
            fix_hint: if guards_ok {
                None
            } else {
                Some("Check max_tokens truncation rate and paired control arm.".into())
            },
        },
        ReadinessCheck {
            gate: "5. Champion Cross-Check & Speed-vs-Quality Guard".into(),
            passed: !has_blocker_collision,
            required: true,
            detail: if !has_blocker_collision {
                "Zero blocking collisions against incumbent Champions; Speed-vs-Quality guard clean.".into()
            } else {
                "Collision or missing quality guard detected against an active Champion.".into()
            },
            fix_hint: if !has_blocker_collision {
                None
            } else {
                Some("Declare `conflicts_with` or attach paired accuracy receipt to pass Speed-vs-Quality guard.".into())
            },
        },
        ReadinessCheck {
            gate: "6. Attribution & Co-Author Lineage".into(),
            passed: attribution_ok,
            required: true,
            detail: if attribution_ok {
                "Author/submitter GitHub attribution present (lineage co-credit auto-computed).".into()
            } else {
                "Missing author/submitter attribution.".into()
            },
            fix_hint: if attribution_ok {
                None
            } else {
                Some("Add `authors: [{ name, github }]` and `lineage.derived_from` for composite stacks.".into())
            },
        },
    ];

    let ready_to_merge = errors.is_empty()
        && readiness_checklist
            .iter()
            .filter(|c| c.required)
            .all(|c| c.passed);

    UploadAuditResult {
        valid: errors.is_empty(),
        ready_to_merge,
        pr_tier,
        beats_incumbent_champion,
        errors,
        warnings,
        privacy_findings,
        readiness_checklist,
        strategy_id: sid,
        strategy_sha256: parsed_strategy.as_ref().map(|s| s.canonical_sha256()),
        strategy_slot: parsed_strategy.as_ref().map(|s| s.slot.canonical_id()),
        receipt_stats,
        cross_check_findings,
        pr_title,
        pr_body_markdown,
        cli_submit_command,
        pr_status: None,
    }
}

fn build_pr_scorecard_md(
    strategy: Option<&StrategyManifest>,
    receipt: Option<&Receipt>,
    stats: Option<&ComputedReceiptStats>,
    cross_checks: &[StackCollisionFinding],
) -> String {
    let mut md = String::from("## LocalDyno Verified Submission Scorecard\n\n");
    if let Some(s) = strategy {
        md.push_str(&format!(
            "- **Strategy:** `{}` (`{}`)\n- **4-Axis Slot:** `{}`\n- **SHA256:** `{}`\n",
            s.id,
            s.title,
            s.slot.canonical_id(),
            &s.canonical_sha256()[..12]
        ));
    }
    if let (Some(r), Some(st)) = (receipt, stats) {
        md.push_str(&format!(
            "- **Model / Rig:** `{}` on `{}` (`{}`)\n- **Paired Score:** `{}/{}` (`{:.1}%`) -> **`{}/{}` (`{:.1}%`, `{:+.1} pp`)**\n- **McNemar / Cost:** `+{}/-{}` (`p={:.4}`), Wilson 95% CI `[{:.1}%, {:.1}%]`, `{:.2}x` tokens\n- **Auto-Computed Verdict:** `{}`\n",
            r.fingerprint.model_id,
            r.fingerprint.hardware_chip,
            r.fingerprint.engine,
            st.baseline_ok,
            st.n_items,
            st.baseline_acc * 100.0,
            st.candidate_ok,
            st.n_items,
            st.candidate_acc * 100.0,
            st.delta_pp,
            st.n01_improved,
            st.n10_regressed,
            st.mcnemar_p,
            st.wilson_95_low * 100.0,
            st.wilson_95_high * 100.0,
            st.tok_ratio,
            st.verdict
        ));
    }
    if !cross_checks.is_empty() {
        md.push_str("\n### Cross-Stack Audit Findings\n");
        for f in cross_checks {
            md.push_str(&format!(
                "- **[{}]** `{}` vs `{}`: {}\n",
                f.severity.to_uppercase(),
                f.strategy_a,
                f.strategy_b,
                f.detail
            ));
        }
    }
    md.push_str("\n_Generated & verified locally by `localdyno submit` — zero private paths or IPs._\n");
    md
}

/// Stages validated strategy/receipt files into `registry/`, rebuilds `docs/data/hub.json`,
/// and optionally opens a GitHub PR via `gh pr create` when `--open-pr` is requested.
pub fn execute_cli_submit(
    root: &Path,
    strategy_path: Option<&Path>,
    receipt_path: Option<&Path>,
    open_pr: bool,
) -> Result<UploadAuditResult> {
    let (loaded, _) = validate_and_load(root)?;
    let s_raw = match strategy_path {
        Some(p) => Some(fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?),
        None => None,
    };
    let r_raw = match receipt_path {
        Some(p) => Some(fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?),
        None => None,
    };

    let mut audit = audit_submission(&loaded, s_raw.as_deref(), r_raw.as_deref());
    if !audit.valid {
        return Err(anyhow!(
            "submission failed validation:\n  - {}",
            audit.errors.join("\n  - ")
        ));
    }

    let mut copied: Vec<PathBuf> = Vec::new();
    if let (Some(src), Some(raw)) = (strategy_path, s_raw.as_deref()) {
        let name = src
            .file_name()
            .ok_or_else(|| anyhow!("invalid strategy path"))?;
        let dst = root.join("registry").join("strategies").join(name);
        fs::create_dir_all(dst.parent().unwrap())?;
        fs::write(&dst, raw)?;
        copied.push(dst);
    }
    if let (Some(src), Some(raw)) = (receipt_path, r_raw.as_deref()) {
        let name = src
            .file_name()
            .ok_or_else(|| anyhow!("invalid receipt path"))?;
        let dst = root.join("registry").join("receipts").join(name);
        fs::create_dir_all(dst.parent().unwrap())?;
        fs::write(&dst, raw)?;
        copied.push(dst);
    }

    // Re-validate full registry and rebuild hub.json
    let (reloaded, rep) = validate_and_load(root)?;
    if !rep.is_ok() {
        return Err(anyhow!(
            "full registry re-validation failed after staging: {}",
            rep.errors.join("; ")
        ));
    }
    let _ = write_hub_index(root, &reloaded.hub)?;

    if open_pr {
        let branch = format!(
            "submit/{}-{}",
            audit
                .strategy_id
                .as_deref()
                .unwrap_or("receipt")
                .replace('_', "-"),
            Utc::now().format("%Y%m%d-%H%M")
        );
        audit.pr_status = Some(open_pr_branch(root, &branch, &audit, &copied, None)?);
    }

    Ok(audit)
}

/// Bundles an entire directory of validated crunch/lab outputs (`*.yaml` + `*.json` receipts,
/// ignoring `crunch_batch_manifest.json`) into ONE clean staged PR instead of spamming separate PRs!
pub fn execute_batch_dir_submit(
    root: &Path,
    dir: &Path,
    check_only: bool,
    open_pr: bool,
) -> Result<UploadAuditResult> {
    if !dir.exists() || !dir.is_dir() {
        return Err(anyhow!("batch submit directory '{}' does not exist", dir.display()));
    }
    let (loaded, _) = validate_and_load(root)?;
    let mut strat_files: Vec<PathBuf> = Vec::new();
    let mut rec_files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if !p.is_file() {
            continue;
        }
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name == "crunch_batch_manifest.json" {
            continue;
        }
        match p.extension().and_then(|s| s.to_str()) {
            Some("yaml") | Some("yml") => strat_files.push(p),
            Some("json") => rec_files.push(p),
            _ => {}
        }
    }
    strat_files.sort();
    rec_files.sort();
    if strat_files.is_empty() && rec_files.is_empty() {
        return Err(anyhow!("no .yaml strategies or .json receipts found in {}", dir.display()));
    }

    // Pair each strategy with the receipt that names it, so its paired-evidence gate is judged on
    // real evidence; leftover receipts are audited on their own.
    let mut receipts: Vec<(PathBuf, String, Option<String>)> = Vec::new();
    for rp in &rec_files {
        let raw = fs::read_to_string(rp)?;
        let sid = serde_json::from_str::<serde_json::Value>(&raw)
            .ok()
            .and_then(|v| v.get("strategy_id")?.as_str().map(String::from));
        receipts.push((rp.clone(), raw, sid));
    }
    let mut used = vec![false; receipts.len()];
    let mut audits: Vec<(PathBuf, UploadAuditResult)> = Vec::new();
    for sp in &strat_files {
        let raw = fs::read_to_string(sp)?;
        let sid = serde_yaml::from_str::<serde_yaml::Value>(&raw)
            .ok()
            .and_then(|v| v.get("id")?.as_str().map(String::from));
        let paired = receipts
            .iter()
            .enumerate()
            .find(|(i, r)| !used[*i] && sid.is_some() && r.2 == sid)
            .map(|(i, _)| i);
        if let Some(i) = paired {
            used[i] = true;
        }
        let receipt_raw = paired.map(|i| receipts[i].1.as_str());
        audits.push((sp.clone(), audit_submission(&loaded, Some(&raw), receipt_raw)));
    }
    for ((rp, raw, _), was_used) in receipts.iter().zip(&used) {
        if !was_used {
            audits.push((rp.clone(), audit_submission(&loaded, None, Some(raw))));
        }
    }

    let mut summary = merge_batch_audits(audits);
    summary.pr_tier = if strat_files.is_empty() {
        "tier:receipt-only".into()
    } else {
        "tier:composite-champion".into()
    };
    summary.pr_title = format!(
        "data(crunch): batch submit {} strategies + {} verified receipts",
        strat_files.len(),
        rec_files.len()
    );
    summary.cli_submit_command = format!("localdyno submit --dir {} --open-pr", dir.display());

    if !summary.valid || check_only {
        return Ok(summary);
    }

    let mut staged: Vec<PathBuf> = Vec::new();
    for (files, sub) in [(&strat_files, "strategies"), (&rec_files, "receipts")] {
        for src in files {
            let dst = root.join("registry").join(sub).join(src.file_name().unwrap());
            fs::create_dir_all(dst.parent().unwrap())?;
            fs::copy(src, &dst)?;
            staged.push(dst);
        }
    }

    let (reloaded, rep) = validate_and_load(root)?;
    if !rep.is_ok() {
        return Err(anyhow!(
            "batch staging failed full registry validation: {}",
            rep.errors.join("; ")
        ));
    }
    let _ = write_hub_index(root, &reloaded.hub)?;

    if open_pr {
        let branch = format!("crunch/batch-{}", Utc::now().format("%Y%m%d-%H%M"));
        let label = summary.pr_tier.clone();
        summary.pr_status = Some(open_pr_branch(root, &branch, &summary, &staged, Some(&label))?);
    }

    Ok(summary)
}

/// One batch verdict from per-file audits: errors, warnings, and findings are concatenated, and
/// every readiness gate passes only if it passed for every audited file.
fn merge_batch_audits(audits: Vec<(PathBuf, UploadAuditResult)>) -> UploadAuditResult {
    let total = audits.len();
    let mut iter = audits.into_iter();
    let (first_path, mut summary) = iter.next().expect("batch has at least one file");
    summary.errors = summary
        .errors
        .iter()
        .map(|e| format!("{}: {e}", first_path.display()))
        .collect();
    let mut failed_in: Vec<usize> = summary
        .readiness_checklist
        .iter()
        .map(|c| usize::from(!c.passed))
        .collect();
    for (path, a) in iter {
        summary.errors.extend(a.errors.iter().map(|e| format!("{}: {e}", path.display())));
        summary.warnings.extend(a.warnings);
        summary.privacy_findings.extend(a.privacy_findings);
        summary.cross_check_findings.extend(a.cross_check_findings);
        for (i, gate) in a.readiness_checklist.iter().enumerate() {
            if let Some(count) = failed_in.get_mut(i) {
                *count += usize::from(!gate.passed);
            }
        }
    }
    for (gate, failures) in summary.readiness_checklist.iter_mut().zip(&failed_in) {
        gate.passed = *failures == 0;
        gate.detail = if gate.passed {
            format!("Passed for all {total} audited file(s).")
        } else {
            format!("Failed for {failures} of {total} audited file(s).")
        };
    }
    summary.valid = summary.errors.is_empty();
    summary.ready_to_merge = summary.valid
        && summary
            .readiness_checklist
            .iter()
            .filter(|c| c.required)
            .all(|c| c.passed);
    summary
}

/// Commits exactly `staged` (plus `docs/data/hub.json` and `CREDITS.md`) on a new `branch` and asks
/// `gh` to open a PR. Never `git add registry/`, so unrelated local edits stay out of the PR. Every
/// child process's output is captured: nothing reaches this process's stdout (MCP JSON-RPC safe).
fn open_pr_branch(
    root: &Path,
    branch: &str,
    audit: &UploadAuditResult,
    staged: &[PathBuf],
    label: Option<&str>,
) -> Result<String> {
    let run = |program: &str, args: &[&str]| -> Result<std::process::Output> {
        Command::new(program)
            .current_dir(root)
            .args(args)
            .output()
            .with_context(|| format!("failed to start {program}"))
    };
    let git = |args: &[&str]| -> Result<()> {
        let out = run("git", args)?;
        if !out.status.success() {
            return Err(anyhow!(
                "git {} failed: {}",
                args.first().unwrap_or(&""),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(())
    };
    let mut paths: Vec<String> = staged
        .iter()
        .map(|p| p.strip_prefix(root).unwrap_or(p).to_string_lossy().replace('\\', "/"))
        .collect();
    paths.push("docs/data/hub.json".into());
    if root.join("CREDITS.md").exists() {
        paths.push("CREDITS.md".into());
    }
    git(&["checkout", "-b", branch])?;
    let mut add_args = vec!["add", "--"];
    add_args.extend(paths.iter().map(String::as_str));
    git(&add_args)?;
    // `--only` commits exactly these paths, so anything the user had staged earlier stays out.
    let mut commit_args = vec!["commit", "--only", "-m", audit.pr_title.as_str(), "--"];
    commit_args.extend(paths.iter().map(String::as_str));
    git(&commit_args)?;
    let mut gh_args = vec!["pr", "create", "--title", &audit.pr_title, "--body", &audit.pr_body_markdown];
    if let Some(l) = label {
        gh_args.extend(["--label", l]);
    }
    Ok(match run("gh", &gh_args) {
        Ok(out) if out.status.success() => format!("Opened GitHub Pull Request on branch {branch}."),
        _ => format!(
            "Committed locally on branch {branch}. Push and open the PR with: git push -u origin {branch} && gh pr create --title \"{}\" --fill",
            audit.pr_title
        ),
    })
}

/// Automated GitHub Actions PR Gatekeeper (`localdyno pr-check`):
/// Classifies the PR risk tier from changed files, runs strict schema/privacy/McNemar/index checks,
/// and generates a structured Scorecard comment for maintainers!
pub fn run_pr_gatekeeper_check(root: &Path, base_ref: Option<&str>) -> Result<PrGatekeeperReport> {
    let (loaded, report) = validate_and_load(root)?;
    let changed_files: Vec<String> = if let Some(base) = base_ref {
        Command::new("git")
            .current_dir(root)
            .args(["diff", "--name-only", &format!("{base}...HEAD")])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .map(|l| l.trim().replace('\\', "/"))
                    .filter(|l| !l.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let touches_core = changed_files.iter().any(|f| {
        f.starts_with("src/")
            || f.starts_with(".github/")
            || f == "Cargo.toml"
            || f == "Cargo.lock"
            || f == "docs/index.html"
    });
    let touches_strategies = changed_files
        .iter()
        .any(|f| f.starts_with("registry/strategies/"));
    let credits_in_sync = crate::registry::check_credits_models_sync(root, &loaded.hub).unwrap_or(false);
    let receipt_only = !changed_files.is_empty()
        && !touches_core
        && !touches_strategies
        && credits_in_sync
        && changed_files.iter().all(|f| {
            f.starts_with("registry/receipts/") || f == "docs/data/hub.json" || f == "CREDITS.md"
        });

    let has_composite_win = changed_files.iter().any(|f| {
        if let Some(stem) = f
            .strip_prefix("registry/strategies/")
            .and_then(|s| s.strip_suffix(".yaml"))
        {
            loaded
                .hub
                .strategies
                .iter()
                .any(|s| s.id == stem && s.derived_from.len() >= 2 && s.is_champion)
        } else {
            false
        }
    });

    let pr_tier = if touches_core {
        "tier:core-code".to_string()
    } else if receipt_only {
        "tier:receipt-only".to_string()
    } else if has_composite_win {
        "tier:composite-champion".to_string()
    } else {
        "tier:new-strategy".to_string()
    };

    // Check docs/data/hub.json sync
    let hub_path = root.join("docs").join("data").join("hub.json");
    let hub_in_sync = if hub_path.exists() {
        let on_disk = fs::read_to_string(&hub_path)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
        let fresh = serde_json::to_string_pretty(&loaded.hub)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
        match (on_disk, fresh) {
            (Some(mut d), Some(mut f)) => {
                if let Some(m) = d.get_mut("meta").and_then(|v| v.as_object_mut()) {
                    m.remove("generated_at");
                }
                if let Some(m) = f.get_mut("meta").and_then(|v| v.as_object_mut()) {
                    m.remove("generated_at");
                }
                d == f
            }
            _ => false,
        }
    } else {
        false
    };

    let mut errors = report.errors.clone();
    // Same bar as `localdyno validate --strict`: warnings block too.
    let strict_clean = report.is_ok() && report.warnings.is_empty();
    if report.is_ok() && !report.warnings.is_empty() {
        errors.push(format!(
            "`validate --strict` fails on {} warning(s): {}",
            report.warnings.len(),
            report.warnings.join("; ")
        ));
    }
    if !hub_in_sync {
        errors.push("docs/data/hub.json is out of sync with registry/ — run `localdyno build-index`.".into());
    }
    if !credits_in_sync {
        errors.push("CREDITS.md evaluated models table is out of sync with registry/ — run `localdyno build-index`.".into());
    }
    let index_in_sync = hub_in_sync && credits_in_sync;
    let pass = errors.is_empty();
    let requires_maintainer_review = pr_tier != "tier:receipt-only";

    let checklist = vec![
        ReadinessCheck {
            gate: "Registry Schema, DAG & Privacy (`validate --strict`)".into(),
            passed: strict_clean,
            required: true,
            detail: format!(
                "{} strategies, {} receipts checked ({} errors, {} warnings)",
                report.strategies_checked,
                report.receipts_checked,
                report.errors.len(),
                report.warnings.len()
            ),
            fix_hint: if strict_clean {
                None
            } else {
                Some("Run `localdyno validate --strict` locally to inspect errors and warnings.".into())
            },
        },
        ReadinessCheck {
            gate: "Hub Index & Model Credits Sync (`build-index --check`)".into(),
            passed: index_in_sync,
            required: true,
            detail: if index_in_sync {
                "docs/data/hub.json and CREDITS.md match registry/ deterministically.".into()
            } else {
                "docs/data/hub.json or CREDITS.md drift detected.".into()
            },
            fix_hint: if index_in_sync {
                None
            } else {
                Some("Run `localdyno build-index` and commit docs/data/hub.json and CREDITS.md.".into())
            },
        },
        ReadinessCheck {
            gate: "PR Risk Tier & CODEOWNERS Gate".into(),
            passed: true,
            required: true,
            detail: format!(
                "Classified as `{pr_tier}` ({}).",
                if requires_maintainer_review {
                    "requires maintainer sign-off before merge"
                } else {
                    "receipt-only reproduction — lowest-risk fast-track review"
                }
            ),
            fix_hint: None,
        },
    ];

    let mut md = format!(
        "## LocalDyno Automated PR Gatekeeper — {}\n\n- **PR Tier:** `{}`\n- **Maintainer Sign-Off:** {}\n- **Registry Totals:** {} strategies · {} active Champions across {} slots · {} receipts · {} open untested bounties\n\n### Gate Checks\n",
        if pass { "PASS" } else { "BLOCKED" },
        pr_tier,
        if requires_maintainer_review { "Required (`CODEOWNERS`)" } else { "Fast-track receipt-only review" },
        loaded.hub.meta.total_strategies,
        loaded.hub.meta.active_champions,
        loaded.hub.meta.total_slots,
        loaded.hub.meta.total_receipts,
        loaded.hub.meta.untested_bounties,
    );
    for c in &checklist {
        md.push_str(&format!(
            "- [{}] **{}** — {}\n",
            if c.passed { "x" } else { " " },
            c.gate,
            c.detail
        ));
    }
    if !errors.is_empty() {
        md.push_str("\n### Blocking Errors\n");
        for e in &errors {
            md.push_str(&format!("- `{e}`\n"));
        }
    }

    Ok(PrGatekeeperReport {
        pass,
        pr_tier,
        requires_maintainer_review,
        changed_files,
        checklist,
        errors,
        warnings: report.warnings,
        scorecard_markdown: md,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::ReadinessCheck;

    fn repo_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    fn registry() -> LoadedRegistry {
        validate_and_load(repo_root()).unwrap().0
    }

    /// A checked-in strategy file and one receipt file for it, as raw text.
    fn strategy_and_receipt(reg: &LoadedRegistry) -> (String, String) {
        let s = reg.hub.strategies.iter().find(|s| !s.receipts.is_empty()).unwrap();
        let read = |rel: &str| fs::read_to_string(repo_root().join(rel)).unwrap();
        (read(&s.file), read(&s.receipts[0].file))
    }

    #[test]
    fn hub_listed_files_must_stay_inside_registry_dirs() {
        assert_eq!(registry_file_name("registry/strategies/wild-a1.yaml"), Some("wild-a1.yaml"));
        assert_eq!(registry_file_name("/registry/receipts/r_1.json"), Some("r_1.json"));
        for bad in [
            "registry/strategies/../../etc/passwd",
            "registry/receipts/..",
            "registry/receipts/a/b.json",
            "docs/index.html",
            "registry/strategies/",
        ] {
            assert_eq!(registry_file_name(bad), None, "{bad}");
        }
    }

    #[test]
    fn audit_rejects_mismatched_strategy_ids_and_duplicate_items() {
        let reg = registry();
        let (yaml, json) = strategy_and_receipt(&reg);
        let clean = audit_submission(&reg, Some(&yaml), Some(&json));
        assert!(clean.errors.iter().all(|e| !e.contains("does not match") && !e.contains("duplicate")));

        let mut receipt: serde_json::Value = serde_json::from_str(&json).unwrap();
        receipt["strategy_id"] = "SOMETHING-ELSE".into();
        let mismatched = audit_submission(&reg, Some(&yaml), Some(&receipt.to_string()));
        assert!(mismatched.errors.iter().any(|e| e.contains("does not match")), "{:?}", mismatched.errors);

        let mut receipt: serde_json::Value = serde_json::from_str(&json).unwrap();
        let first = receipt["items"][0].clone();
        receipt["items"].as_array_mut().unwrap().push(first);
        let duped = audit_submission(&reg, None, Some(&receipt.to_string()));
        assert!(duped.errors.iter().any(|e| e.contains("duplicate paired item ids")), "{:?}", duped.errors);
        assert!(!duped.valid);
    }

    #[test]
    fn audit_diagnostics_never_echo_secrets_embedded_in_ids() {
        let reg = registry();
        let (yaml, json) = strategy_and_receipt(&reg);
        let secret = format!("{}{}", "ghp_", "Z".repeat(30));
        let mut receipt: serde_json::Value = serde_json::from_str(&json).unwrap();
        receipt["strategy_id"] = format!("leak-{secret}").into();
        receipt["items"][0]["id"] = format!("item-{secret}").into();
        let first = receipt["items"][0].clone();
        receipt["items"].as_array_mut().unwrap().push(first);
        let audit = audit_submission(&reg, Some(&yaml), Some(&receipt.to_string()));
        let all = audit.errors.iter().chain(&audit.warnings).chain(&audit.privacy_findings);
        for line in all {
            assert!(!line.contains(&secret), "leaked secret in: {line}");
        }
        assert!(audit.errors.iter().any(|e| e.contains("does not match")), "{:?}", audit.errors);
        assert!(audit.errors.iter().any(|e| e.contains("duplicate paired item ids")), "{:?}", audit.errors);
    }

    #[test]
    fn batch_gates_pass_only_when_every_file_passes() {
        let reg = registry();
        let (yaml, json) = strategy_and_receipt(&reg);
        let good = audit_submission(&reg, Some(&yaml), Some(&json));
        let mut bad = good.clone();
        bad.readiness_checklist[0] = ReadinessCheck {
            passed: false,
            ..bad.readiness_checklist[0].clone()
        };
        // Order must not matter: the old code inherited every gate from the last file.
        for order in [vec![bad.clone(), good.clone()], vec![good.clone(), bad.clone()]] {
            let merged = merge_batch_audits(
                order.into_iter().map(|a| (PathBuf::from("x.json"), a)).collect(),
            );
            assert!(!merged.readiness_checklist[0].passed);
            assert!(merged.readiness_checklist[0].detail.contains("1 of 2"));
            assert!(!merged.ready_to_merge);
        }
    }

    /// Serves this repository's files over HTTP, like a raw GitHub hub.
    async fn serve_repo() -> String {
        serve_repo_with(std::collections::HashMap::new()).await
    }

    /// Like `serve_repo`, but `overrides` replaces a path's body (`None` = HTTP 404).
    async fn serve_repo_with(overrides: std::collections::HashMap<String, Option<String>>) -> String {
        use axum::extract::Path as UrlPath;
        let overrides = std::sync::Arc::new(overrides);
        let app = axum::Router::new().route(
            "/*path",
            axum::routing::get(move |UrlPath(path): UrlPath<String>| {
                let overrides = overrides.clone();
                async move {
                    let body = match overrides.get(&path) {
                        Some(o) => o.clone(),
                        None => fs::read_to_string(repo_root().join(&path)).ok(),
                    };
                    match body {
                        Some(body) => (axum::http::StatusCode::OK, body),
                        None => (axum::http::StatusCode::NOT_FOUND, String::new()),
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn remote_sync_fetches_receipts_and_keeps_local_only_files() {
        // Local registry starts with strategies only: every receipt must come from the remote hub.
        let local = strategies_only_root("sync_test_root");
        let root = local.path();
        let local_note = root.join("registry/receipts/README.local");
        fs::write(&local_note, "local-only file").unwrap();

        let base = serve_repo().await;
        let (loaded, outcome) = sync_registry(root, Some(&base)).await.unwrap();
        let expected = fs::read_dir(repo_root().join("registry/receipts")).unwrap().count();
        let synced = fs::read_dir(root.join("registry/receipts"))
            .unwrap()
            .filter(|e| e.as_ref().unwrap().path().extension().is_some_and(|x| x == "json"))
            .count();
        assert_eq!(synced, expected, "every hub-listed receipt is fetched");
        assert_eq!(loaded.hub.meta.total_receipts, registry().hub.meta.total_receipts);
        assert!(outcome.updated_files > 0);
        assert!(local_note.exists(), "local-only files survive a sync");
    }

    /// A local root holding strategies only, so any synced receipt must come from the remote.
    fn strategies_only_root(tag: &str) -> TempDirGuard {
        let local = TempDirGuard::new(tag).unwrap();
        let root = local.path();
        fs::create_dir_all(root.join("prompts")).unwrap();
        fs::copy(repo_root().join("prompts/frames.yaml"), root.join("prompts/frames.yaml")).unwrap();
        copy_dir_files(&repo_root().join("registry"), &root.join("registry")).unwrap();
        copy_dir_files(&repo_root().join("registry/strategies"), &root.join("registry/strategies")).unwrap();
        fs::create_dir_all(root.join("registry/receipts")).unwrap();
        local
    }

    fn first_hub_receipt_path() -> String {
        let hub: HubIndex =
            serde_json::from_str(&fs::read_to_string(repo_root().join("docs/data/hub.json")).unwrap()).unwrap();
        let file = &hub.strategies.iter().find_map(|s| s.receipts.first()).unwrap().file;
        file.trim_start_matches('/').to_string()
    }

    #[tokio::test]
    async fn remote_sync_fails_hard_on_a_missing_receipt_and_promotes_nothing() {
        let local = strategies_only_root("sync_missing");
        let missing = first_hub_receipt_path();
        let base = serve_repo_with([(missing, None)].into_iter().collect()).await;
        let err = sync_registry(local.path(), Some(&base)).await.unwrap_err().to_string();
        assert!(err.contains("404"), "{err}");
        let promoted = fs::read_dir(local.path().join("registry/receipts")).unwrap().count();
        assert_eq!(promoted, 0, "a failed sync must not promote a partial receipt set");
    }

    #[tokio::test]
    async fn remote_sync_rejects_duplicate_item_ids_in_incoming_receipts() {
        let local = strategies_only_root("sync_dupes");
        let path = first_hub_receipt_path();
        let mut receipt: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(repo_root().join(&path)).unwrap()).unwrap();
        let items = receipt["items"].as_array_mut().unwrap();
        let first = items[0].clone();
        items.push(first);
        let base = serve_repo_with([(path, Some(receipt.to_string()))].into_iter().collect()).await;
        let err = sync_registry(local.path(), Some(&base)).await.unwrap_err().to_string();
        assert!(err.contains("duplicate paired item ids"), "{err}");
        assert_eq!(fs::read_dir(local.path().join("registry/receipts")).unwrap().count(), 0);
    }
}
