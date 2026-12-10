use crate::composer::{cross_check_candidate_against_registry, StackCollisionFinding};
use crate::privacy;
use crate::registry::{validate_and_load, write_hub_index, HubIndex, LoadedRegistry};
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
/// Staged validation guarantees invalid/unsafe manifests NEVER enter the live proxy.
pub async fn sync_registry(root: &Path, remote_hub_url: Option<&str>) -> Result<(LoadedRegistry, SyncOutcome)> {
    let mut updated_files = 0usize;
    let source = match remote_hub_url.filter(|u| !u.trim().is_empty()) {
        Some(base) => {
            let base_trim = base.trim_end_matches('/');
            let client = Client::builder()
                .timeout(Duration::from_secs(30))
                .build()?;

            // 1. Fetch hub.json manifest from remote hub
            let hub_url = format!("{base_trim}/docs/data/hub.json");
            let hub_resp = client
                .get(&hub_url)
                .send()
                .await
                .with_context(|| format!("failed fetching {hub_url}"))?;
            if !hub_resp.status().is_success() {
                return Err(anyhow!("remote hub returned HTTP {} for {hub_url}", hub_resp.status()));
            }
            let hub_text = hub_resp.text().await?;
            let remote_hub: HubIndex =
                serde_json::from_str(&hub_text).context("invalid remote hub.json")?;

            // 2. Stage into a temporary directory and validate BEFORE touching live registry/
            let stage = std::env::temp_dir().join(format!(
                "localdyno_sync_{}",
                Utc::now().timestamp_millis()
            ));
            fs::create_dir_all(stage.join("prompts"))?;
            fs::create_dir_all(stage.join("registry").join("strategies"))?;
            fs::create_dir_all(stage.join("registry").join("receipts"))?;

            // Fetch prompts/frames.yaml
            let frames_url = format!("{base_trim}/prompts/frames.yaml");
            let frames_text = client.get(&frames_url).send().await?.text().await?;
            fs::write(stage.join("prompts").join("frames.yaml"), &frames_text)?;

            // Fetch each strategy YAML listed in hub.json and verify privacy + schema
            for s in &remote_hub.strategies {
                if s.file.is_empty() {
                    continue;
                }
                let s_url = format!("{base_trim}/{}", s.file.trim_start_matches('/'));
                let resp = client.get(&s_url).send().await?;
                if resp.status().is_success() {
                    let body = resp.text().await?;
                    let fname = Path::new(&s.file)
                        .file_name()
                        .ok_or_else(|| anyhow!("bad strategy filename {}", s.file))?;
                    fs::write(stage.join("registry").join("strategies").join(fname), body)?;
                    updated_files += 1;
                }
            }

            // Copy existing local receipts so staged validation is complete
            let local_rec_dir = root.join("registry").join("receipts");
            if local_rec_dir.exists() {
                for entry in fs::read_dir(&local_rec_dir)? {
                    let p = entry?.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("json") {
                        if let Some(name) = p.file_name() {
                            let _ = fs::copy(&p, stage.join("registry").join("receipts").join(name));
                        }
                    }
                }
            }

            let (_staged_reg, stage_report) = validate_and_load(&stage)?;
            if !stage_report.is_ok() {
                let _ = fs::remove_dir_all(&stage);
                return Err(anyhow!(
                    "remote sync rejected by validator ({} errors): {}",
                    stage_report.errors.len(),
                    stage_report.errors.join("; ")
                ));
            }

            // Atomic promote into local registry/
            fs::create_dir_all(root.join("prompts"))?;
            fs::create_dir_all(root.join("registry").join("strategies"))?;
            fs::copy(
                stage.join("prompts").join("frames.yaml"),
                root.join("prompts").join("frames.yaml"),
            )?;
            for entry in fs::read_dir(stage.join("registry").join("strategies"))? {
                let p = entry?.path();
                if let Some(name) = p.file_name() {
                    fs::copy(&p, root.join("registry").join("strategies").join(name))?;
                }
            }
            let _ = fs::remove_dir_all(&stage);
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
                        m.schema_version, STRATEGY_SCHEMA_VERSION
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
                            dag.output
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
                        r.schema_version, RECEIPT_SCHEMA_VERSION
                    ));
                }
                let strat_ref = parsed_strategy
                    .as_ref()
                    .or_else(|| registry.manifests.get(&r.strategy_id));
                if strat_ref.is_none() {
                    warnings.push(format!(
                        "strategy_id '{}' is not yet in registry/ — include its strategy.yaml in the same PR.",
                        r.strategy_id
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
        .map(|s| s.id.clone())
        .or_else(|| parsed_receipt.as_ref().map(|r| r.strategy_id.clone()));

    let pr_title = match (&parsed_strategy, &parsed_receipt) {
        (Some(s), Some(r)) => format!(
            "feat(registry): add {} + paired receipt ({})",
            s.id, r.fingerprint.model_id
        ),
        (Some(s), None) => format!("feat(registry): add strategy {}", s.id),
        (None, Some(r)) => format!(
            "data(receipt): reproduce {} on {}",
            r.strategy_id, r.fingerprint.model_id
        ),
        (None, None) => "feat(registry): LocalDyno submission".into(),
    };

    let pr_body_markdown = build_pr_scorecard_md(
        parsed_strategy.as_ref(),
        parsed_receipt.as_ref(),
        receipt_stats.as_ref(),
        &cross_check_findings,
    );

    let cli_submit_command = match (&parsed_strategy, &parsed_receipt) {
        (Some(s), Some(r)) => format!(
            "localdyno submit --strategy {}.yaml --receipt {}.json --open-pr",
            s.id, r.receipt_id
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

    let audit = audit_submission(&loaded, s_raw.as_deref(), r_raw.as_deref());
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
        let run_git = |args: &[&str]| -> Result<()> {
            let st = Command::new("git").current_dir(root).args(args).status()?;
            if !st.success() {
                return Err(anyhow!("git {:?} exited with {st}", args));
            }
            Ok(())
        };
        run_git(&["checkout", "-b", &branch])?;
        if root.join("CREDITS.md").exists() {
            run_git(&["add", "registry/", "docs/data/hub.json", "CREDITS.md"])?;
        } else {
            run_git(&["add", "registry/", "docs/data/hub.json"])?;
        }
        run_git(&["commit", "-m", &audit.pr_title])?;
        let gh_st = Command::new("gh")
            .current_dir(root)
            .args([
                "pr",
                "create",
                "--title",
                &audit.pr_title,
                "--body",
                &audit.pr_body_markdown,
            ])
            .status();
        match gh_st {
            Ok(s) if s.success() => println!("Opened GitHub Pull Request cleanly on branch {branch}!"),
            _ => println!(
                "Committed locally on branch {branch}. Push & open PR with:\n  git push -u origin {branch}\n  gh pr create --title \"{}\" --fill",
                audit.pr_title
            ),
        }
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

    let mut all_errors = Vec::new();
    let mut all_warnings = Vec::new();
    let mut all_privacy = Vec::new();
    let mut all_cross = Vec::new();
    let mut last_audit: Option<UploadAuditResult> = None;

    for sp in &strat_files {
        let raw = fs::read_to_string(sp)?;
        let a = audit_submission(&loaded, Some(&raw), None);
        all_errors.extend(a.errors.iter().map(|e| format!("{}: {e}", sp.display())));
        all_warnings.extend(a.warnings.clone());
        all_privacy.extend(a.privacy_findings.clone());
        all_cross.extend(a.cross_check_findings.clone());
        last_audit = Some(a);
    }
    for rp in &rec_files {
        let raw = fs::read_to_string(rp)?;
        let a = audit_submission(&loaded, None, Some(&raw));
        all_errors.extend(a.errors.iter().map(|e| format!("{}: {e}", rp.display())));
        all_warnings.extend(a.warnings.clone());
        all_privacy.extend(a.privacy_findings.clone());
        last_audit = Some(a);
    }

    let mut summary = last_audit.unwrap();
    summary.errors = all_errors;
    summary.warnings = all_warnings;
    summary.privacy_findings = all_privacy;
    summary.cross_check_findings = all_cross;
    summary.valid = summary.errors.is_empty();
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

    for sp in &strat_files {
        let dst = root.join("registry").join("strategies").join(sp.file_name().unwrap());
        fs::create_dir_all(dst.parent().unwrap())?;
        fs::copy(sp, dst)?;
    }
    for rp in &rec_files {
        let dst = root.join("registry").join("receipts").join(rp.file_name().unwrap());
        fs::create_dir_all(dst.parent().unwrap())?;
        fs::copy(rp, dst)?;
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
        let run_git = |args: &[&str]| -> Result<()> {
            let st = Command::new("git").current_dir(root).args(args).status()?;
            if !st.success() {
                return Err(anyhow!("git {:?} exited with {st}", args));
            }
            Ok(())
        };
        run_git(&["checkout", "-b", &branch])?;
        if root.join("CREDITS.md").exists() {
            run_git(&["add", "registry/", "docs/data/hub.json", "CREDITS.md"])?;
        } else {
            run_git(&["add", "registry/", "docs/data/hub.json"])?;
        }
        run_git(&["commit", "-m", &summary.pr_title])?;
        let _ = Command::new("gh")
            .current_dir(root)
            .args([
                "pr",
                "create",
                "--title",
                &summary.pr_title,
                "--body",
                &summary.pr_body_markdown,
                "--label",
                &summary.pr_tier,
            ])
            .status();
    }

    Ok(summary)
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
            passed: report.is_ok(),
            required: true,
            detail: format!(
                "{} strategies, {} receipts checked ({} errors, {} warnings)",
                report.strategies_checked,
                report.receipts_checked,
                report.errors.len(),
                report.warnings.len()
            ),
            fix_hint: if report.is_ok() {
                None
            } else {
                Some("Run `localdyno validate --strict` locally to inspect errors.".into())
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
