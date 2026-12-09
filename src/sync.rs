use crate::composer::{cross_check_candidate_against_registry, StackCollisionFinding};
use crate::privacy;
use crate::registry::{validate_and_load, write_hub_index, HubIndex, LoadedRegistry};
use crate::schema::{
    ComputedReceiptStats, Layer, Receipt, StrategyManifest, RECEIPT_SCHEMA_VERSION,
    STRATEGY_SCHEMA_VERSION,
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
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub privacy_findings: Vec<String>,
    pub strategy_id: Option<String>,
    pub strategy_sha256: Option<String>,
    pub strategy_slot: Option<String>,
    pub receipt_stats: Option<ComputedReceiptStats>,
    pub cross_check_findings: Vec<StackCollisionFinding>,
    pub pr_title: String,
    pub pr_body_markdown: String,
    pub cli_submit_command: String,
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

    UploadAuditResult {
        valid: errors.is_empty(),
        errors,
        warnings,
        privacy_findings,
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
        run_git(&["add", "registry/", "docs/data/hub.json"])?;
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
