//! Automated Community Repo & Lab-Log Scout (`localdyno scout`).
//!
//! Scans configured GitHub repos (from `registry/scout_watchlist.yaml` or `--repo owner/name`)
//! and local AI lab folders (`--path <dir>`) to extract claimed **Wins** AND **Honest Kills /
//! Dead Ends** from structured JSON experiment catalogs, Markdown benchmark tables, and
//! research/autoresearch logs.
//!
//! Scientific quarantine rule:
//! - Scouted entries are ALWAYS quarantined in `registry/scout_intake.json` with
//!   `verified_in_localdyno: false` until reproduced via LocalDyno's paired A-vs-B harness
//!   and 6-Gate PR Scorecard. They NEVER pollute live Champions directly.
//! - Every extracted string is scrubbed through `privacy::scan_text` so zero local paths,
//!   private IPs, or tokens ever enter `registry/scout_intake.json`.

use crate::privacy;
use crate::registry::LoadedRegistry;
use crate::schema::{
    ComputeTier, ContributorRef, ContributorRole, ControlRequirements, DagNode, DagOp, DagSpec,
    PriorArtRef, Layer, ModelClass, SlotKey, StrategyManifest, TaskDomain, ZombieLineage,
    STRATEGY_SCHEMA_VERSION,
};
use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use regex::Regex;
use reqwest::header::{ACCEPT, AUTHORIZATION, HeaderMap, HeaderValue, USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

pub const WATCHLIST_SCHEMA_VERSION: &str = "localdyno-scout-watchlist-v1";
pub const INTAKE_SCHEMA_VERSION: &str = "localdyno-scout-intake-v1";
const MAX_LEADS_PER_NON_CATALOG_REPO: usize = 12;
const MAX_CATALOG_LEADS_PER_REPO: usize = 40;
const MAX_FETCH_BYTES: usize = 768 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoutWatchlist {
    #[serde(default = "default_watchlist_schema")]
    pub schema_version: String,
    #[serde(default)]
    pub repos: Vec<WatchRepo>,
}

fn default_watchlist_schema() -> String {
    WATCHLIST_SCHEMA_VERSION.to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchRepo {
    pub repo: String,
    #[serde(default)]
    pub author: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_handle: Option<String>,
    #[serde(default)]
    pub focus_layers: Vec<Layer>,
    #[serde(default)]
    pub log_paths: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScoutLead {
    pub id: String,
    pub repo: String,
    pub repo_url: String,
    pub author: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_handle: Option<String>,
    pub license: String,
    pub source_file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commit_sha: Option<String>,
    pub title: String,
    /// `"win_claim"` | `"kill_claim"` | `"idea"`
    pub claim_kind: String,
    /// `"untested"` | `"in_silicon_ledger"` | `"already_verified"`
    pub registry_status: String,
    /// `"all_models_proxy"` (proxy_dag / sampling — testable on any model today)
    /// or `"opt_in_quant_or_hook"` (quant_recipe / whitebox_hooks — optional community audit).
    #[serde(default = "default_portability")]
    pub portability: String,
    pub inferred_layer: Layer,
    pub inferred_domain: TaskDomain,
    pub metrics_snippet: String,
    pub suggested_matchup: String,
    pub recommended_command: String,
    #[serde(default)]
    pub verified_in_localdyno: bool,
    pub scanned_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoutIntakeFile {
    #[serde(default = "default_intake_schema")]
    pub schema_version: String,
    pub updated_at: String,
    pub repos_scanned: usize,
    pub leads: Vec<ScoutLead>,
}

fn default_intake_schema() -> String {
    INTAKE_SCHEMA_VERSION.to_string()
}

fn default_portability() -> String {
    "all_models_proxy".to_string()
}

fn portability_for(layer: &Layer) -> &'static str {
    match layer {
        Layer::ProxyDag | Layer::Sampling => "all_models_proxy",
        _ => "opt_in_quant_or_hook",
    }
}

fn portability_rank(p: &str) -> u8 {
    match p {
        "all_models_proxy" => 0,
        _ => 1,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoScanSummary {
    pub repo: String,
    pub license: String,
    pub files_inspected: usize,
    pub leads_found: usize,
    pub win_claims: usize,
    pub kill_claims: usize,
    pub new_untested: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoutReport {
    pub scanned_at: String,
    pub repos_attempted: usize,
    pub repos_succeeded: usize,
    pub total_leads: usize,
    pub win_claims: usize,
    pub kill_claims: usize,
    pub new_untested: usize,
    pub in_silicon_ledger: usize,
    pub already_verified: usize,
    pub wrote_intake_path: Option<PathBuf>,
    pub repo_summaries: Vec<RepoScanSummary>,
    pub leads: Vec<ScoutLead>,
}

pub fn load_watchlist(root: &Path) -> Result<ScoutWatchlist> {
    let p = root.join("registry").join("scout_watchlist.yaml");
    if !p.exists() {
        return Ok(ScoutWatchlist {
            schema_version: WATCHLIST_SCHEMA_VERSION.into(),
            repos: Vec::new(),
        });
    }
    let raw = fs::read_to_string(&p)
        .with_context(|| format!("failed reading watchlist {}", p.display()))?;
    let wl: ScoutWatchlist = serde_yaml::from_str(&raw)
        .with_context(|| format!("invalid YAML in {}", p.display()))?;
    Ok(wl)
}

pub fn load_scout_intake(root: &Path) -> Vec<ScoutLead> {
    let p = root.join("registry").join("scout_intake.json");
    if !p.exists() {
        return Vec::new();
    }
    fs::read_to_string(&p)
        .ok()
        .and_then(|s| serde_json::from_str::<ScoutIntakeFile>(&s).ok())
        .map(|f| f.leads)
        .unwrap_or_default()
}

pub fn write_scout_intake(root: &Path, repos_scanned: usize, leads: &[ScoutLead]) -> Result<PathBuf> {
    let out = root.join("registry").join("scout_intake.json");
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = ScoutIntakeFile {
        schema_version: INTAKE_SCHEMA_VERSION.into(),
        updated_at: Utc::now().to_rfc3339(),
        repos_scanned,
        leads: leads.to_vec(),
    };
    let json = serde_json::to_string_pretty(&file)?;
    fs::write(&out, format!("{json}\n"))?;
    Ok(out)
}

fn detect_github_token() -> Option<String> {
    for var in ["GITHUB_TOKEN", "GH_TOKEN"] {
        if let Ok(tok) = std::env::var(var) {
            let t = tok.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    // Optional silent fallback to `gh auth token` for 5,000 req/hr public GitHub reads
    Command::new("gh")
        .args(["auth", "token"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn build_http_client() -> Result<reqwest::Client> {
    let mut headers = HeaderMap::new();
    headers.insert(USER_AGENT, HeaderValue::from_static("LocalDyno-Scout/0.1"));
    headers.insert(
        ACCEPT,
        HeaderValue::from_static("application/vnd.github+json"),
    );
    if let Some(tok) = detect_github_token() {
        if let Ok(val) = HeaderValue::from_str(&format!("Bearer {tok}")) {
            headers.insert(AUTHORIZATION, val);
        }
    }
    Ok(reqwest::Client::builder()
        .default_headers(headers)
        .timeout(Duration::from_secs(20))
        .build()?)
}

/// Normalizes `https://github.com/owner/repo` or `owner/repo` into `owner/repo`.
pub fn normalize_repo_slug(input: &str) -> Option<String> {
    let trimmed = input
        .trim()
        .trim_end_matches('/')
        .trim_end_matches(".git");
    let stripped = trimmed
        .strip_prefix("https://github.com/")
        .or_else(|| trimmed.strip_prefix("http://github.com/"))
        .or_else(|| trimmed.strip_prefix("github.com/"))
        .unwrap_or(trimmed);
    let mut parts = stripped.split('/');
    let owner = parts.next()?.trim();
    let repo = parts.next()?.trim();
    if owner.is_empty() || repo.is_empty() || parts.next().is_some() {
        return None;
    }
    Some(format!("{owner}/{repo}"))
}

#[derive(Debug, Clone)]
struct RawLead {
    ext_id: Option<String>,
    title: String,
    claim_kind: String, // win_claim | kill_claim | idea
    metrics_snippet: String,
    source_file: String,
    layer_hint: Option<Layer>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchedExistingEntry {
    pub title: String,
    pub registry_status: String,
    pub claim_kind: String,
    pub source_file: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportScoutOutput {
    pub report: ScoutReport,
    pub already_verified_count: usize,
    pub in_silicon_ledger_count: usize,
    pub engine_kernel_leads_filtered_count: usize,
    pub sample_already_matched: Vec<MatchedExistingEntry>,
    pub sample_engine_kernel_leads: Vec<String>,
}

struct FinalizedBatch {
    leads: Vec<ScoutLead>,
    already_verified_count: usize,
    in_silicon_ledger_count: usize,
    engine_kernel_filtered_count: usize,
    matched_samples: Vec<MatchedExistingEntry>,
    engine_kernel_samples: Vec<String>,
}

/// Runs automated scanning across requested targets (`--watchlist`, `--repo`, and/or `--path`).
pub async fn run_scout(
    registry: &LoadedRegistry,
    repo_overrides: &[String],
    local_paths: &[PathBuf],
    use_watchlist: bool,
    max_repos: usize,
    write_intake: bool,
) -> Result<ScoutReport> {
    let out = run_scout_inner(
        registry,
        repo_overrides,
        local_paths,
        use_watchlist,
        max_repos,
        write_intake,
        false,
    )
    .await?;
    Ok(out.report)
}

/// Rich repo-import scan used by `localdyno_import_repo`: scans full JSON catalogs + `writeups/*.md`
/// without truncating before dedup, and reports exact counts of already-imported experiments and
/// filtered engine-kernel speed climbs alongside net-new leads.
pub async fn run_scout_for_import(
    registry: &LoadedRegistry,
    repo_overrides: &[String],
    local_paths: &[PathBuf],
) -> Result<ImportScoutOutput> {
    run_scout_inner(registry, repo_overrides, local_paths, false, 1, false, true).await
}

async fn run_scout_inner(
    registry: &LoadedRegistry,
    repo_overrides: &[String],
    local_paths: &[PathBuf],
    use_watchlist: bool,
    max_repos: usize,
    write_intake: bool,
    import_mode: bool,
) -> Result<ImportScoutOutput> {
    let scanned_at = Utc::now().to_rfc3339();
    let client = build_http_client()?;

    let mut targets: Vec<WatchRepo> = Vec::new();
    let mut seen_slugs: HashSet<String> = HashSet::new();

    if use_watchlist || (repo_overrides.is_empty() && local_paths.is_empty()) {
        let wl = load_watchlist(&registry.root)?;
        for r in wl.repos {
            if r.enabled {
                let key = r.repo.to_ascii_lowercase();
                if seen_slugs.insert(key) {
                    targets.push(r);
                }
            }
        }
    }

    for raw in repo_overrides {
        let slug = normalize_repo_slug(raw)
            .ok_or_else(|| anyhow!("invalid GitHub repo slug '{raw}' (expected owner/repo)"))?;
        if seen_slugs.insert(slug.to_ascii_lowercase()) {
            let owner = slug.split('/').next().unwrap_or("community").to_string();
            targets.push(WatchRepo {
                repo: slug,
                author: owner,
                x_handle: None,
                focus_layers: Vec::new(),
                log_paths: vec!["README.md".into()],
                notes: None,
                enabled: true,
            });
        }
    }

    if max_repos > 0 && targets.len() > max_repos {
        targets.truncate(max_repos);
    }

    // Build lookup indexes against existing verified registry + legacy Silicon Ledger
    let existing_strategy_ids: HashSet<String> = registry
        .hub
        .strategies
        .iter()
        .map(|s| s.id.to_ascii_lowercase())
        .collect();
    let existing_strategy_titles: Vec<(String, String)> = registry
        .hub
        .strategies
        .iter()
        .map(|s| (s.id.clone(), s.title.to_ascii_lowercase()))
        .collect();
    let ledger_ids: HashSet<String> = registry
        .hub
        .legacy_catalog
        .iter()
        .map(|e| e.id.to_ascii_lowercase())
        .collect();

    let mut all_leads: Vec<ScoutLead> = Vec::new();
    let mut repo_summaries: Vec<RepoScanSummary> = Vec::new();
    let mut repos_succeeded = 0usize;
    let mut total_already_verified = 0usize;
    let mut total_in_silicon_ledger = 0usize;
    let mut total_engine_kernel_filtered = 0usize;
    let mut sample_already_matched: Vec<MatchedExistingEntry> = Vec::new();
    let mut sample_engine_kernel_leads: Vec<String> = Vec::new();

    // 1. Scan remote GitHub repos
    for target in &targets {
        match scan_github_repo(&client, target, import_mode).await {
            Ok((license, sha, files_inspected, raw_leads)) => {
                repos_succeeded += 1;
                let batch = finalize_repo_leads(
                    target,
                    &license,
                    sha.as_deref(),
                    raw_leads,
                    &existing_strategy_ids,
                    &existing_strategy_titles,
                    &ledger_ids,
                    registry,
                    &scanned_at,
                );
                total_already_verified += batch.already_verified_count;
                total_in_silicon_ledger += batch.in_silicon_ledger_count;
                total_engine_kernel_filtered += batch.engine_kernel_filtered_count;
                for m in batch.matched_samples {
                    if sample_already_matched.len() < 20 {
                        sample_already_matched.push(m);
                    }
                }
                for k in batch.engine_kernel_samples {
                    if sample_engine_kernel_leads.len() < 20 {
                        sample_engine_kernel_leads.push(k);
                    }
                }
                let converted = batch.leads;
                let win_claims = converted.iter().filter(|l| l.claim_kind == "win_claim").count();
                let kill_claims = converted.iter().filter(|l| l.claim_kind == "kill_claim").count();
                let new_untested = converted.iter().filter(|l| l.registry_status == "untested").count();
                repo_summaries.push(RepoScanSummary {
                    repo: target.repo.clone(),
                    license,
                    files_inspected,
                    leads_found: converted.len(),
                    win_claims,
                    kill_claims,
                    new_untested,
                    error: None,
                });
                all_leads.extend(converted);
            }
            Err(err) => {
                repo_summaries.push(RepoScanSummary {
                    repo: target.repo.clone(),
                    license: "Unknown".into(),
                    files_inspected: 0,
                    leads_found: 0,
                    win_claims: 0,
                    kill_claims: 0,
                    new_untested: 0,
                    error: Some(err.to_string()),
                });
            }
        }
    }

    // 2. Scan local repo folders (`--path <dir>`)
    for dir in local_paths {
        let dir_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("local-lab")
            .to_string();
        let watch = WatchRepo {
            repo: infer_local_repo_slug(dir).unwrap_or_else(|| format!("local/{dir_name}")),
            author: infer_local_author(dir).unwrap_or_else(|| "Local Researcher".into()),
            x_handle: None,
            focus_layers: Vec::new(),
            log_paths: Vec::new(),
            notes: None,
            enabled: true,
        };
        match scan_local_dir(dir, &watch, import_mode) {
            Ok((license, sha, files_inspected, raw_leads)) => {
                repos_succeeded += 1;
                let batch = finalize_repo_leads(
                    &watch,
                    &license,
                    sha.as_deref(),
                    raw_leads,
                    &existing_strategy_ids,
                    &existing_strategy_titles,
                    &ledger_ids,
                    registry,
                    &scanned_at,
                );
                total_already_verified += batch.already_verified_count;
                total_in_silicon_ledger += batch.in_silicon_ledger_count;
                total_engine_kernel_filtered += batch.engine_kernel_filtered_count;
                for m in batch.matched_samples {
                    if sample_already_matched.len() < 20 {
                        sample_already_matched.push(m);
                    }
                }
                for k in batch.engine_kernel_samples {
                    if sample_engine_kernel_leads.len() < 20 {
                        sample_engine_kernel_leads.push(k);
                    }
                }
                let converted = batch.leads;
                let win_claims = converted.iter().filter(|l| l.claim_kind == "win_claim").count();
                let kill_claims = converted.iter().filter(|l| l.claim_kind == "kill_claim").count();
                let new_untested = converted.iter().filter(|l| l.registry_status == "untested").count();
                repo_summaries.push(RepoScanSummary {
                    repo: watch.repo.clone(),
                    license,
                    files_inspected,
                    leads_found: converted.len(),
                    win_claims,
                    kill_claims,
                    new_untested,
                    error: None,
                });
                all_leads.extend(converted);
            }
            Err(err) => {
                repo_summaries.push(RepoScanSummary {
                    repo: watch.repo,
                    license: "Unknown".into(),
                    files_inspected: 0,
                    leads_found: 0,
                    win_claims: 0,
                    kill_claims: 0,
                    new_untested: 0,
                    error: Some(err.to_string()),
                });
            }
        }
    }

    // Deduplicate by lead ID (latest scan wins), sort: untested first -> win_claim/kill_claim -> repo -> id
    let mut dedup: BTreeMap<String, ScoutLead> = BTreeMap::new();
    for lead in all_leads {
        dedup.insert(lead.id.clone(), lead);
    }
    let mut leads: Vec<ScoutLead> = dedup.into_values().collect();
    leads.sort_by(|a, b| {
        portability_rank(&a.portability)
            .cmp(&portability_rank(&b.portability))
            .then_with(|| status_rank(&a.registry_status).cmp(&status_rank(&b.registry_status)))
            .then_with(|| claim_rank(&a.claim_kind).cmp(&claim_rank(&b.claim_kind)))
            .then_with(|| a.repo.cmp(&b.repo))
            .then_with(|| a.id.cmp(&b.id))
    });

    // If `--write` was requested on a targeted scan (`--repo` or `--path` without `--watchlist`),
    // merge cleanly into existing `scout_intake.json` so we don't wipe previously scouted repos!
    let wrote_intake_path = if write_intake {
        let merged = if !use_watchlist && (!repo_overrides.is_empty() || !local_paths.is_empty()) {
            let mut by_id: BTreeMap<String, ScoutLead> = load_scout_intake(&registry.root)
                .into_iter()
                .map(|l| (l.id.clone(), l))
                .collect();
            for l in &leads {
                by_id.insert(l.id.clone(), l.clone());
            }
            let mut m: Vec<ScoutLead> = by_id.into_values().collect();
            m.sort_by(|a, b| {
                portability_rank(&a.portability)
                    .cmp(&portability_rank(&b.portability))
                    .then_with(|| status_rank(&a.registry_status).cmp(&status_rank(&b.registry_status)))
                    .then_with(|| claim_rank(&a.claim_kind).cmp(&claim_rank(&b.claim_kind)))
                    .then_with(|| a.repo.cmp(&b.repo))
                    .then_with(|| a.id.cmp(&b.id))
            });
            m
        } else {
            leads.clone()
        };
        let unique_repos: HashSet<&str> = merged.iter().map(|l| l.repo.as_str()).collect();
        Some(write_scout_intake(
            &registry.root,
            unique_repos.len().max(repos_succeeded),
            &merged,
        )?)
    } else {
        None
    };

    let win_claims = leads.iter().filter(|l| l.claim_kind == "win_claim").count();
    let kill_claims = leads.iter().filter(|l| l.claim_kind == "kill_claim").count();
    let new_untested = leads.iter().filter(|l| l.registry_status == "untested").count();
    let in_silicon_ledger = leads
        .iter()
        .filter(|l| l.registry_status == "in_silicon_ledger")
        .count();
    let already_verified = leads
        .iter()
        .filter(|l| l.registry_status == "already_verified")
        .count();

    Ok(ImportScoutOutput {
        report: ScoutReport {
            scanned_at,
            repos_attempted: targets.len() + local_paths.len(),
            repos_succeeded,
            total_leads: leads.len(),
            win_claims,
            kill_claims,
            new_untested,
            in_silicon_ledger: if import_mode {
                total_in_silicon_ledger
            } else {
                in_silicon_ledger
            },
            already_verified: if import_mode {
                total_already_verified
            } else {
                already_verified
            },
            wrote_intake_path,
            repo_summaries,
            leads,
        },
        already_verified_count: total_already_verified,
        in_silicon_ledger_count: total_in_silicon_ledger,
        engine_kernel_leads_filtered_count: total_engine_kernel_filtered,
        sample_already_matched,
        sample_engine_kernel_leads,
    })
}

fn status_rank(s: &str) -> u8 {
    match s {
        "untested" => 0,
        "in_silicon_ledger" => 1,
        _ => 2,
    }
}

fn claim_rank(s: &str) -> u8 {
    match s {
        "win_claim" => 0,
        "kill_claim" => 1,
        _ => 2,
    }
}

async fn scan_github_repo(
    client: &reqwest::Client,
    target: &WatchRepo,
    import_mode: bool,
) -> Result<(String, Option<String>, usize, Vec<RawLead>)> {
    let meta_url = format!("https://api.github.com/repos/{}", target.repo);
    let resp = client.get(&meta_url).send().await?;
    if !resp.status().is_success() {
        return Err(anyhow!(
            "GitHub API {} returned {}",
            target.repo,
            resp.status()
        ));
    }
    let meta: Value = resp.json().await?;
    let branch = meta
        .get("default_branch")
        .and_then(|v| v.as_str())
        .unwrap_or("main")
        .to_string();
    let mut license = meta
        .get("license")
        .and_then(|l| l.get("spdx_id"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && *s != "NOASSERTION")
        .unwrap_or("Unresolved")
        .to_string();

    if license == "Unresolved" {
        for lic_name in ["LICENSE", "LICENSE.md", "LICENSE.txt"] {
            let lic_url = format!(
                "https://raw.githubusercontent.com/{}/{}/{}",
                target.repo, branch, lic_name
            );
            if let Ok(lr) = client.get(&lic_url).send().await {
                if lr.status().is_success() {
                    if let Ok(txt) = lr.text().await {
                        let parsed = detect_license_text(&txt);
                        if parsed != "Unresolved" {
                            license = parsed;
                            break;
                        }
                    }
                }
            }
        }
    }

    // Fetch shallow recursive tree to locate experiment logs, benchmark tables, and JSON catalogs
    let tree_url = format!(
        "https://api.github.com/repos/{}/git/trees/{}?recursive=1",
        target.repo, branch
    );
    let mut commit_sha: Option<String> = None;
    let mut candidate_paths: Vec<String> = Vec::new();
    if let Ok(tr) = client.get(&tree_url).send().await {
        if tr.status().is_success() {
            if let Ok(tj) = tr.json::<Value>().await {
                commit_sha = tj
                    .get("sha")
                    .and_then(|v| v.as_str())
                    .map(|s| s.chars().take(7).collect());
                if let Some(arr) = tj.get("tree").and_then(|v| v.as_array()) {
                    let all_paths: Vec<String> = arr
                        .iter()
                        .filter(|e| e.get("type").and_then(|v| v.as_str()) == Some("blob"))
                        .filter_map(|e| e.get("path").and_then(|v| v.as_str()).map(String::from))
                        .collect();
                    candidate_paths = select_interesting_files(&all_paths, &target.log_paths, import_mode);
                }
            }
        }
    }
    if candidate_paths.is_empty() {
        candidate_paths = if target.log_paths.is_empty() {
            vec!["README.md".into()]
        } else {
            target.log_paths.clone()
        };
    }

    let mut raw_leads: Vec<RawLead> = Vec::new();
    let mut inspected = 0usize;
    let mut saw_structured_catalog = false;

    let max_files = if import_mode { 16 } else { 6 };
    for rel in candidate_paths.into_iter().take(max_files) {
        let raw_url = format!(
            "https://raw.githubusercontent.com/{}/{}/{}",
            target.repo, branch, rel
        );
        let Ok(fr) = client.get(&raw_url).send().await else {
            continue;
        };
        if !fr.status().is_success() {
            continue;
        }
        let Ok(bytes) = fr.bytes().await else {
            continue;
        };
        if bytes.len() > MAX_FETCH_BYTES {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        inspected += 1;
        let extracted = extract_leads_from_file(&rel, &text, import_mode);
        if rel.ends_with(".json") && !extracted.is_empty() {
            saw_structured_catalog = true;
        }
        raw_leads.extend(extracted);
    }

    // Fallback to repo description if no structured benchmark table/catalog was found
    if raw_leads.is_empty() {
        if let Some(desc) = meta.get("description").and_then(|v| v.as_str()) {
            let desc_t = desc.trim();
            if !desc_t.is_empty() {
                raw_leads.push(RawLead {
                    ext_id: None,
                    title: target
                        .repo
                        .split('/')
                        .nth(1)
                        .unwrap_or(&target.repo)
                        .to_string(),
                    claim_kind: "idea".into(),
                    metrics_snippet: desc_t.to_string(),
                    source_file: "README.md".into(),
                    layer_hint: target.focus_layers.first().cloned(),
                });
            }
        }
    }

    let cap = if saw_structured_catalog {
        MAX_CATALOG_LEADS_PER_REPO
    } else {
        MAX_LEADS_PER_NON_CATALOG_REPO
    };
    raw_leads.truncate(cap);
    Ok((license, commit_sha, inspected, raw_leads))
}

fn scan_local_dir(
    dir: &Path,
    watch: &WatchRepo,
    import_mode: bool,
) -> Result<(String, Option<String>, usize, Vec<RawLead>)> {
    if !dir.is_dir() {
        return Err(anyhow!("local scout path is not a directory: {}", dir.display()));
    }
    let license = detect_local_license(dir);
    let sha = Command::new("git")
        .current_dir(dir)
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut rel_files: Vec<String> = Vec::new();
    collect_local_files(dir, dir, 0, &mut rel_files);
    let canon_root = fs::canonicalize(dir)?;
    let selected = select_interesting_files(&rel_files, &watch.log_paths, import_mode);

    let mut raw_leads = Vec::new();
    let mut inspected = 0usize;
    let mut saw_catalog = false;
    let max_files = if import_mode { 24 } else { 8 };

    for rel in selected.into_iter().take(max_files) {
        let full = dir.join(&rel);
        // Never follow a link (or a hint path) out of the chosen repo root.
        if !is_inside_root(&canon_root, &full) {
            continue;
        }
        let Ok(meta) = fs::metadata(&full) else {
            continue;
        };
        if meta.len() as usize > MAX_FETCH_BYTES {
            continue;
        }
        let Ok(text) = fs::read_to_string(&full) else {
            continue;
        };
        inspected += 1;
        let extracted = extract_leads_from_file(&rel, &text, import_mode);
        if rel.ends_with(".json") && !extracted.is_empty() {
            saw_catalog = true;
        }
        raw_leads.extend(extracted);
    }

    if !import_mode {
        let cap = if saw_catalog {
            MAX_CATALOG_LEADS_PER_REPO
        } else {
            MAX_LEADS_PER_NON_CATALOG_REPO
        };
        raw_leads.truncate(cap);
    }
    Ok((license, sha, inspected, raw_leads))
}

fn collect_local_files(root: &Path, cur: &Path, depth: usize, out: &mut Vec<String>) {
    if depth > 3 {
        return;
    }
    let Ok(rd) = fs::read_dir(cur) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().to_string();
        if matches!(
            name.as_str(),
            ".git" | "target" | "node_modules" | "__pycache__" | ".venv"
        ) || is_symlink(&p)
        {
            continue;
        }
        if p.is_dir() {
            collect_local_files(root, &p, depth + 1, out);
        } else if let Ok(rel) = p.strip_prefix(root) {
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
}

fn select_interesting_files(all_paths: &[String], hints: &[String], include_writeups: bool) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |p: &str| {
        if seen.insert(p.to_ascii_lowercase()) {
            out.push(p.to_string());
        }
    };

    for h in hints {
        if all_paths.iter().any(|p| p.eq_ignore_ascii_case(h)) {
            push(h);
        }
    }

    let priority_names = [
        "docs/data/experiments.json",
        "experiments.json",
        "benchmarks.json",
        "experiments/testing_queue.md",
        "experiment_log.md",
        "experiments.md",
        "benchmarks.md",
        "results.md",
        "evals.md",
        "lab_log.md",
        "readme.md",
    ];
    for pat in priority_names {
        for p in all_paths {
            if p.eq_ignore_ascii_case(pat) {
                push(p);
            }
        }
    }

    // Also include markdown logs in `experiments/`, `docs/`, or (in import mode) `writeups/` / `reports/`
    for p in all_paths {
        let low = p.to_ascii_lowercase();
        if low.ends_with(".md")
            && (low.contains("experiment")
                || low.contains("benchmark")
                || low.contains("result")
                || low.contains("queue")
                || low.contains("kill")
                || low.contains("ablation")
                || (include_writeups
                    && (low.starts_with("writeups/")
                        || low.starts_with("reports/")
                        || low.starts_with("notes/")
                        || low.contains("wave"))))
        {
            push(p);
        }
    }

    out
}

/// Extracts wins, kills, and benchmark ideas from a JSON catalog or Markdown log/README.
fn extract_leads_from_file(rel_path: &str, text: &str, full_catalog: bool) -> Vec<RawLead> {
    let low = rel_path.to_ascii_lowercase();
    if low.ends_with(".json") {
        extract_from_json_catalog(rel_path, text, full_catalog)
    } else if low.ends_with(".md") || low.ends_with(".txt") {
        extract_from_markdown(rel_path, text)
    } else {
        Vec::new()
    }
}

fn extract_from_json_catalog(rel_path: &str, text: &str, full_catalog: bool) -> Vec<RawLead> {
    let Ok(val) = serde_json::from_str::<Value>(text) else {
        return Vec::new();
    };
    let arr = val
        .as_array()
        .or_else(|| val.get("catalog").and_then(|v| v.as_array()))
        .or_else(|| val.get("experiments").and_then(|v| v.as_array()))
        .or_else(|| val.get("entries").and_then(|v| v.as_array()));
    let Some(items) = arr else {
        return Vec::new();
    };

    let mut wins = Vec::new();
    let mut kills = Vec::new();
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let id = obj
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let name = obj
            .get("name")
            .or_else(|| obj.get("title"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let result = obj
            .get("result")
            .or_else(|| obj.get("summary"))
            .or_else(|| obj.get("note"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if name.is_empty() && result.is_empty() {
            continue;
        }
        let status_raw = obj
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let cat_raw = obj
            .get("cat")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let claim_kind = if cat_raw == "kill"
            || status_raw.contains("kill")
            || status_raw.contains("fail")
            || status_raw.contains("reject")
            || status_raw.contains("revert")
            || status_raw.contains("discard")
        {
            "kill_claim"
        } else if cat_raw == "win"
            || status_raw.contains("win")
            || status_raw.contains("pass")
            || status_raw.contains("patch")
            || status_raw.contains("proven")
        {
            "win_claim"
        } else {
            "idea"
        };

        let layer_hint = obj
            .get("layer")
            .and_then(|v| v.as_str())
            .and_then(parse_layer_hint);

        let full_title = match &id {
            Some(eid) if !name.to_ascii_lowercase().starts_with(&eid.to_ascii_lowercase()) => {
                format!("{eid}: {name}")
            }
            _ => name.to_string(),
        };

        let lead = RawLead {
            ext_id: id,
            title: clean_snippet(&full_title, 110),
            claim_kind: claim_kind.to_string(),
            metrics_snippet: clean_snippet(result, 240),
            source_file: rel_path.to_string(),
            layer_hint,
        };
        if claim_kind == "kill_claim" {
            kills.push(lead);
        } else if claim_kind == "win_claim" {
            wins.push(lead);
        }
    }

    // Interleave most recent/high-signal wins and kills cleanly (so both Wins AND Kills surface!)
    let mut out = Vec::new();
    let max_each = if full_catalog {
        usize::MAX
    } else {
        MAX_CATALOG_LEADS_PER_REPO / 2
    };
    for l in wins.into_iter().rev().take(max_each) {
        out.push(l);
    }
    for l in kills.into_iter().rev().take(max_each) {
        out.push(l);
    }
    out
}

fn extract_from_markdown(rel_path: &str, text: &str) -> Vec<RawLead> {
    let mut out: Vec<RawLead> = Vec::new();
    let mut seen_titles: HashSet<String> = HashSet::new();

    let metric_re = Regex::new(
        r"(?i)(\b\d+(?:\.\d+)?\s*(?:tok/s|bpw|kld|kl\b|ms|us|gb/s|tb/s|pp|%|x\b|×)|\b(?:gpqa|aime|livecodebench|bfcl|gsm8k|niah|needle|mcnemar|bit-exact|perplexity|ppl)\b)",
    )
    .unwrap();
    let kill_re = Regex::new(
        r"(?i)\b(honest kill|kill|failed|fail|rejected|reverted|discarded|dead end|dead-end|worse|regressed|regression|no gain|lost to|never 4-bit)\b",
    )
    .unwrap();
    let win_re = Regex::new(
        r"(?i)(?:\b(?:verified win|proven win|pass \(win\)|breakthrough|speedup|faster|beats|beat|improved|gain|pass@\d+)\b|\+\d+(?:\.\d+)?\s*(?:pp|%|points|pts)\b|-\d+(?:\.\d+)?%\s*(?:kl|latency|sync|tax)\b|\b100%\s*(?:bit-exact|needle|top-1)\b)",
    )
    .unwrap();
    let exp_id_re = Regex::new(r"\b((?:EXP|WILD|PR|BENCH)-[A-Za-z0-9_.-]+)\b").unwrap();

    // 1. Parse Markdown tables first (highest signal-to-noise!)
    let mut in_table_header = false;
    for line in text.lines() {
        let t = line.trim();
        if !t.starts_with('|') || !t.ends_with('|') {
            in_table_header = false;
            continue;
        }
        let cells: Vec<String> = t
            .trim_matches('|')
            .split('|')
            .map(|c| strip_md_formatting(c.trim()))
            .collect();
        if cells.len() < 2 {
            continue;
        }
        if cells.iter().all(|c| {
            !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' '))
        }) {
            in_table_header = true;
            continue;
        }
        if !in_table_header {
            continue;
        }

        let joined = cells.join(" | ");
        let has_metric = metric_re.is_match(&joined);
        let is_kill = kill_re.is_match(&joined);
        let is_win = win_re.is_match(&joined);
        if !has_metric && !is_kill && !is_win {
            continue;
        }
        // Skip bare baseline comparison rows (e.g. `| AIME 2025 | Baseline | ... |`)
        if cells.len() >= 2 && cells[1].eq_ignore_ascii_case("baseline") {
            continue;
        }
        // Skip badge / license / link / year / config-key / generic-header rows
        let low_first = cells[0].to_ascii_lowercase();
        let is_pure_date_or_num = cells[0]
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '-' | '/' | '.' | ' '));
        let is_size_range = cells[0]
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, 'b' | 'B' | '-' | '–' | '/' | '.' | ' '));
        let is_snake_param = cells[0].contains('_')
            && !cells[0].contains(' ')
            && !cells[0].chars().any(|c| c.is_ascii_uppercase());
        if is_pure_date_or_num
            || is_size_range
            || is_snake_param
            || matches!(
                low_first.as_str(),
                "total"
                    | "license"
                    | "project"
                    | "author"
                    | "hardware"
                    | "gpu"
                    | "model"
                    | "metric"
                    | "parameter"
                    | "option"
                    | "flag"
                    | "setting"
                    | "command"
                    | "column"
                    | "decode tokens/sec"
                    | "concurrent aggregate tokens/sec"
                    | "throughput"
                    | "latency"
                    | "broad evidence"
                    | "gsm8k"
                    | "aime 2024"
                    | "aime 2025"
                    | "imo 2025"
                    | "math500"
                    | "math-500"
                    | "gpqa"
                    | "gpqa-diamond"
                    | "livecodebench"
                    | "livecodebench v5/v6"
            )
            || cells[0].len() < 3
        {
            continue;
        }

        let ext_id = exp_id_re
            .captures(&joined)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string());
        let title = if cells.len() >= 2 && ext_id.as_deref() == Some(cells[0].as_str()) {
            format!("{}: {}", cells[0], cells[1])
        } else {
            cells[0].clone()
        };
        let title_clean = clean_snippet(&title, 110)
            .trim_end_matches([':', '-', '—', '–'])
            .trim()
            .to_string();
        if title_clean.len() < 4 || !seen_titles.insert(title_clean.to_ascii_lowercase()) {
            continue;
        }

        let claim_kind = if is_kill && !joined.to_ascii_lowercase().contains("pass (win)") {
            "kill_claim"
        } else if is_win {
            "win_claim"
        } else {
            "idea"
        };

        out.push(RawLead {
            ext_id,
            title: title_clean,
            claim_kind: claim_kind.into(),
            metrics_snippet: clean_snippet(&joined, 240),
            source_file: rel_path.to_string(),
            layer_hint: None,
        });
    }

    // 2. Parse high-signal bullet items (`- **Title**: ...` or `* **Title** — ...`) when table leads are sparse
    if out.len() < 6 {
        let bullet_re = Regex::new(r"^\s*[-*]\s+\*\*([^*]{4,90})\*\*[:\s—–-]+(.+)$").unwrap();
        for line in text.lines() {
            let Some(caps) = bullet_re.captures(line) else {
                continue;
            };
            let title = clean_snippet(&strip_md_formatting(caps.get(1).unwrap().as_str()), 100)
                .trim_end_matches([':', '-', '—', '–'])
                .trim()
                .to_string();
            let body = clean_snippet(&strip_md_formatting(caps.get(2).unwrap().as_str()), 240);
            let combined = format!("{title} {body}");
            let is_kill = kill_re.is_match(&combined);
            let is_win = win_re.is_match(&combined);
            let has_metric = metric_re.is_match(&combined);
            if !has_metric && !is_kill && !is_win {
                continue;
            }
            if !seen_titles.insert(title.to_ascii_lowercase()) {
                continue;
            }
            let ext_id = exp_id_re
                .captures(&combined)
                .and_then(|c| c.get(1))
                .map(|m| m.as_str().to_string());
            let claim_kind = if is_kill {
                "kill_claim"
            } else if is_win {
                "win_claim"
            } else {
                "idea"
            };
            out.push(RawLead {
                ext_id,
                title,
                claim_kind: claim_kind.into(),
                metrics_snippet: body,
                source_file: rel_path.to_string(),
                layer_hint: None,
            });
            if out.len() >= MAX_LEADS_PER_NON_CATALOG_REPO {
                break;
            }
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn finalize_repo_leads(
    target: &WatchRepo,
    license: &str,
    commit_sha: Option<&str>,
    raw_leads: Vec<RawLead>,
    existing_strategy_ids: &HashSet<String>,
    existing_strategy_titles: &[(String, String)],
    ledger_ids: &HashSet<String>,
    registry: &LoadedRegistry,
    scanned_at: &str,
) -> FinalizedBatch {
    let repo_url = if target.repo.starts_with("local/") {
        format!("local://{}", target.repo)
    } else {
        format!("https://github.com/{}", target.repo)
    };
    let repo_slug = slugify_kebab(&target.repo);
    let mut out = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut seen_matched = HashSet::new();
    let mut already_verified_count = 0usize;
    let mut in_silicon_ledger_count = 0usize;
    let mut engine_kernel_filtered_count = 0usize;
    let mut matched_samples = Vec::new();
    let mut engine_kernel_samples = Vec::new();

    for (idx, rl) in raw_leads.into_iter().enumerate() {
        // Privacy hygiene gate: strip any accidental private path/IP before storing
        let title_safe = redact_if_private(&rl.title);
        let snippet_safe = redact_if_private(&rl.metrics_snippet);
        let source_safe = redact_if_private(&rl.source_file);
        if title_safe.is_empty() {
            continue;
        }

        let ext_low = rl.ext_id.as_deref().map(|s| s.to_ascii_lowercase());
        let title_low = title_safe.to_ascii_lowercase();

        let already_verified = ext_low
            .as_deref()
            .map(|eid| {
                existing_strategy_ids.contains(&eid.replace('_', "-"))
                    || existing_strategy_titles
                        .iter()
                        .any(|(_, st)| contains_token(st, eid))
            })
            .unwrap_or(false)
            || existing_strategy_titles
                .iter()
                .any(|(sid, st)| sid == &slugify_kebab(&title_safe) || st == &title_low);

        let in_ledger = !already_verified
            && ext_low
                .as_deref()
                .map(|eid| ledger_ids.contains(eid))
                .unwrap_or(false);

        let registry_status = if already_verified {
            "already_verified"
        } else if in_ledger {
            "in_silicon_ledger"
        } else {
            "untested"
        };

        // Entries already imported into the 203-Run Archive or verified on the Leaderboard
        // already have their own dedicated tabs — keep Repo Scout focused on net-new leads,
        // while tracking exact match counts for `localdyno_import_repo`.
        if registry_status != "untested" {
            let match_key = ext_low.clone().unwrap_or_else(|| title_low.clone());
            if seen_matched.insert(match_key) {
                if already_verified {
                    already_verified_count += 1;
                } else {
                    in_silicon_ledger_count += 1;
                }
                if matched_samples.len() < 20 {
                    matched_samples.push(MatchedExistingEntry {
                        title: title_safe,
                        registry_status: registry_status.into(),
                        claim_kind: rl.claim_kind,
                        source_file: source_safe,
                    });
                }
            }
            continue;
        }

        let combined = format!("{title_safe} {snippet_safe}");
        let inferred_layer = rl
            .layer_hint
            .or_else(|| infer_layer(&combined))
            .or_else(|| infer_layer_from_filename(&source_safe))
            .or_else(|| target.focus_layers.first().cloned())
            .unwrap_or(Layer::ProxyDag);

        // Engine kernels are hardware/engine-specific (belong upstream in TensorFold/vLLM/llama.cpp),
        // never portable across all models in LocalDyno's Repo Scout.
        if inferred_layer == Layer::EngineKernel {
            engine_kernel_filtered_count += 1;
            if engine_kernel_samples.len() < 20 {
                engine_kernel_samples.push(format!("{title_safe} ({source_safe})"));
            }
            continue;
        }
        // If the watchlist restricts focus_layers for this repo, honor that scope cleanly.
        if !target.focus_layers.is_empty() && !target.focus_layers.contains(&inferred_layer) {
            continue;
        }
        // Filter out non-portable hardware compatibility tables, offline quantizer conversion
        // microbenchmarks, and generic README boilerplate rows.
        if is_scout_noise(&title_safe, &snippet_safe, &inferred_layer) {
            continue;
        }

        let inferred_domain = infer_domain(&combined);
        let portability = portability_for(&inferred_layer).to_string();

        let leaf_slug = rl
            .ext_id
            .as_deref()
            .map(slugify_kebab)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                let s = slugify_kebab(&title_safe);
                let short: String = s.chars().take(28).collect();
                format!("{short}-{:02}", idx + 1)
            });
        let raw_id = format!("scout-{repo_slug}-{leaf_slug}");
        let id = truncate_slug(&raw_id, 63);
        if !seen_ids.insert(id.clone()) {
            continue;
        }

        let suggested_matchup = suggest_matchup(
            &inferred_layer,
            &inferred_domain,
            &rl.claim_kind,
            registry,
        );
        let recommended_command = if inferred_layer == Layer::ProxyDag {
            format!("localdyno scout --draft {id} --out-dir local_runs/drafts")
        } else {
            format!("localdyno scout --draft {id} --out-dir local_runs/drafts && localdyno tune --upstream http://127.0.0.1:8890/v1")
        };

        out.push(ScoutLead {
            id,
            repo: target.repo.clone(),
            repo_url: repo_url.clone(),
            author: if target.author.trim().is_empty() {
                target.repo.split('/').next().unwrap_or("community").into()
            } else {
                target.author.clone()
            },
            x_handle: target.x_handle.clone(),
            license: license.to_string(),
            source_file: source_safe,
            commit_sha: commit_sha.map(String::from),
            title: title_safe,
            claim_kind: rl.claim_kind,
            registry_status: registry_status.into(),
            portability,
            inferred_layer,
            inferred_domain,
            metrics_snippet: snippet_safe,
            suggested_matchup,
            recommended_command,
            verified_in_localdyno: already_verified,
            scanned_at: scanned_at.to_string(),
        });
    }

    FinalizedBatch {
        leads: out,
        already_verified_count,
        in_silicon_ledger_count,
        engine_kernel_filtered_count,
        matched_samples,
        engine_kernel_samples,
    }
}

fn suggest_matchup(
    layer: &Layer,
    domain: &TaskDomain,
    claim_kind: &str,
    registry: &LoadedRegistry,
) -> String {
    let champ = registry
        .hub
        .strategies
        .iter()
        .find(|s| s.is_champion && &s.slot.layer == layer && &s.slot.task_domain == domain)
        .or_else(|| {
            registry
                .hub
                .strategies
                .iter()
                .find(|s| s.is_champion && &s.slot.layer == layer)
        });
    match (claim_kind, champ) {
        ("kill_claim", Some(c)) => format!(
            "Archive as Honest Kill & test Zombie-Synergy (Kill+Kill / Kill+Proven) against Champion `{}`",
            c.id
        ),
        ("kill_claim", None) => {
            "Reproduce cleanly as an Honest Kill to prevent wasted community GPU hours & feed Zombie Lab".into()
        }
        (_, Some(c)) => format!(
            "Head-to-head & synergy stack check vs Champion `{}` ({})",
            c.id, c.slot.layer
        ),
        (_, None) => format!("Claim open `{layer}` / `{domain}` slot via paired A-vs-B eval"),
    }
}

/// Generates a strictly valid starter `strategy.yaml` draft from any scouted lead ID.
pub fn emit_draft_strategy(root: &Path, lead_id: &str, out_dir: &Path) -> Result<(PathBuf, ScoutLead)> {
    let leads = load_scout_intake(root);
    let lead = leads
        .into_iter()
        .find(|l| l.id == lead_id)
        .ok_or_else(|| {
            anyhow!(
                "scout lead '{lead_id}' not found in registry/scout_intake.json — run `localdyno scout --watchlist --write` first"
            )
        })?;

    let strat_id = truncate_slug(&lead.id.replacen("scout-", "draft-", 1), 60);
    if !is_safe_slug(&strat_id) {
        return Err(anyhow!(
            "scout lead id '{}' is not a safe file name (allowed: letters, digits, '.', '_', '-'; no '..')",
            lead.id
        ));
    }
    let is_proxy = lead.inferred_layer == Layer::ProxyDag;
    let tier = match lead.inferred_layer {
        Layer::ProxyDag => ComputeTier::TwoToThreeX,
        Layer::Sampling => ComputeTier::ZeroExtraFlops,
        _ => ComputeTier::ZeroExtraFlops,
    };

    let dag = if is_proxy {
        Some(DagSpec {
            output: "candidate".into(),
            nodes: vec![DagNode {
                id: "candidate".into(),
                depends_on: Vec::new(),
                op: DagOp::ChatCall {
                    upstream: crate::schema::UpstreamSlot::Primary,
                    fresh_kv: true,
                    system_prompt_id: Some("ortho_forward_v1".into()),
                    system_prompt: None,
                    user_template: None,
                    params: crate::schema::CallParams {
                        reasoning_effort: Some("low".into()),
                        temperature: Some(0.2),
                        top_p: None,
                        max_tokens: Some(8192),
                        seed: Some(42),
                        extra: BTreeMap::new(),
                        bypass_provider_routing: false,
                    },
                    extract: None,
                },
            }],
        })
    } else {
        None
    };

    let mut layer_params = BTreeMap::new();
    if !is_proxy {
        layer_params.insert("source_repo".into(), Value::String(lead.repo.clone()));
        layer_params.insert("source_file".into(), Value::String(lead.source_file.clone()));
        layer_params.insert("scout_lead_id".into(), Value::String(lead.id.clone()));
    }

    let manifest = StrategyManifest {
        schema_version: STRATEGY_SCHEMA_VERSION.into(),
        id: strat_id.clone(),
        version: "0.1.0".into(),
        title: format!("DRAFT ({}): {}", lead.repo, lead.title),
        plain_summary: format!(
            "Scouted {} from {} ({}): {}. UNVERIFIED until paired LocalDyno eval passes.",
            lead.claim_kind, lead.repo, lead.license, lead.metrics_snippet
        ),
        engineer_summary: format!(
            "Auto-scaffolded from scout lead `{}` ({} @ {}). Suggested matchup: {}",
            lead.id, lead.repo, lead.source_file, lead.suggested_matchup
        ),
        slot: SlotKey {
            layer: lead.inferred_layer.clone(),
            model_class: ModelClass::Universal,
            task_domain: lead.inferred_domain.clone(),
            compute_tier: tier,
        },
        subsystem: None,
        authors: vec![ContributorRef {
            name: "Community Reproducer".into(),
            github: "community".into(),
            x_handle: None,
            role: ContributorRole::Reproducer,
        }],
        inspired_by: vec![PriorArtRef {
            title: lead.title.clone(),
            author: lead.author.clone(),
            url: lead.repo_url.clone(),
            license: lead.license.clone(),
        }],
        lineage: ZombieLineage::default(),
        conflicts_with: Vec::new(),
        tags: vec!["scout_draft".into(), lead.claim_kind.clone()],
        controls: ControlRequirements {
            baseline_arm: "single_low".into(),
            require_negative_control: matches!(lead.inferred_layer, Layer::WhiteboxHooks),
            min_paired_items: 30,
            guard_domains: Vec::new(),
        },
        dag,
        layer_params,
        declared_status: if lead.claim_kind == "kill_claim" {
            Some("kill".into())
        } else {
            None
        },
    };

    fs::create_dir_all(out_dir)?;
    let out_path = out_dir.join(format!("{strat_id}.yaml"));
    if is_symlink(&out_path) {
        return Err(anyhow!("refusing to write draft through a symlink: {}", out_path.display()));
    }
    let canon_dir = fs::canonicalize(out_dir)?;
    if out_path.parent().map(fs::canonicalize).transpose()?.as_deref() != Some(canon_dir.as_path()) {
        return Err(anyhow!("draft path escapes the output directory"));
    }
    fs::write(&out_path, serde_yaml::to_string(&manifest)?)?;
    Ok((out_path, lead))
}

fn parse_layer_hint(s: &str) -> Option<Layer> {
    match s.trim().to_ascii_lowercase().as_str() {
        "proxy_dag" | "proxy" | "orchestration" => Some(Layer::ProxyDag),
        "sampling" | "grammar" => Some(Layer::Sampling),
        "whitebox_hooks" | "whitebox" | "steering" => Some(Layer::WhiteboxHooks),
        "quant_recipe" | "quant" | "kv_cache" => Some(Layer::QuantRecipe),
        "engine_kernel" | "kernel" | "spec_decode" => Some(Layer::EngineKernel),
        _ => None,
    }
}

fn is_scout_noise(title: &str, snippet: &str, layer: &Layer) -> bool {
    let t = title.trim().to_ascii_lowercase();
    let s = snippet.to_ascii_lowercase();
    let both = format!("{t} {s}");

    // Drop generic README headings, model-spec rows, and setup boilerplate
    let boilerplate_titles = [
        "installation",
        "quickstart",
        "quick start",
        "getting started",
        "usage",
        "prerequisites",
        "requirements",
        "citation",
        "acknowledg",
        "contributing",
        "changelog",
        "roadmap",
        "supported models",
        "model size",
        "parameters",
        "context length",
        "training examples",
        "training data",
        "release date",
        "download",
        "links",
        "resources",
        "paper",
        "blog",
        "huggingface",
        "checkpoint",
        "base model",
        "baseline",
        "average",
        "mean",
        "instant improvements",
        "about 3× smaller",
        "about 3x smaller",
        "compatibility",
        "nice surprise",
    ];
    if boilerplate_titles.iter().any(|b| t == *b || t.starts_with(&format!("{b} "))) {
        return true;
    }

    // Drop GPU / OS / hardware-compatibility matrix rows and offline kernel/conversion benches
    let hardware_or_kernel_noise = [
        "high-bandwidth hbm",
        "unified-memory arm64",
        "windows-on-arm",
        "apple silicon",
        "quantize_tiles",
        "moe conversion",
        "--chunk ",
        "conversion time",
        "calibration time",
        "compile time",
        "build time",
        "allreduce",
        "nccl",
        "roce",
        "sm_120",
        "sm_121",
        "ptx ",
        "nvcc",
        "cutlass",
        "cublas",
        "triton kernel",
        "cuda kernel",
        "megakernel",
        "fp4 gemm",
        "gemv",
        "tflops",
        "gb/s",
        "tb/s",
        "cmp 170hx",
        "rtx 4090",
        "rtx 5090",
        "rtx pro 6000",
        "h100",
        "h200",
        "b200",
        "a100",
    ];
    if hardware_or_kernel_noise.iter().any(|k| t.contains(k)) {
        return true;
    }
    let hard_kernel_body = [
        "quantize_tiles",
        "2-layer moe conversion",
        "allreduce",
        "nccl",
        "roce",
        "cutlass",
        "cublaslt",
        "ptx",
        "megakernel",
        "cuda kernel",
        "triton kernel",
        "gemm kernel",
        "gemv kernel",
        "gddr7",
        "300 w",
        "300.0 w",
        "mhz",
        "tma-prefetch",
        "tma prefetch",
        "clocksurge",
        "cmos-zeroboost",
        "kv-interleaved",
        "1x a100",
        "3x a100",
        "8x h100",
    ];
    if hard_kernel_body.iter().any(|k| both.contains(k)) {
        return true;
    }

    // For optional quant_recipe leads, require an actual quality/KL/accuracy/KV signal
    // (drop pure offline quantizer speed / file-size rows).
    if *layer == Layer::QuantRecipe {
        let has_quality_signal = [
            "kl",
            "kld",
            "ppl",
            "perplexity",
            "gpqa",
            "aime",
            "math",
            "code",
            "needle",
            "niah",
            "accuracy",
            "loss",
            "kv",
            "k8v8",
            "kv4",
            "fp8",
            "bpw",
            "pass",
            "kill",
            "falsif",
            "degrad",
            "regress",
        ]
        .iter()
        .any(|k| both.contains(k));
        if !has_quality_signal {
            return true;
        }
    }

    false
}

fn infer_layer_from_filename(path: &str) -> Option<Layer> {
    let low = path.to_ascii_lowercase();
    if low.contains("speed_climb")
        || low.contains("speed-climb")
        || low.contains("tensorfold")
        || low.contains("mindgit")
        || low.contains("greenctx")
        || low.contains("blackwell-kernel")
        || low.contains("pingpong")
        || low.contains("sm120")
        || low.contains("sm121")
        || low.contains("paged-moe")
        || low.contains("freeride")
        || low.contains("draft-head")
        || low.contains("speculative")
        || low.contains("anchor-protected-prefill")
    {
        Some(Layer::EngineKernel)
    } else if low.contains("exl3") || low.contains("nvfp4") || low.contains("quant") {
        Some(Layer::QuantRecipe)
    } else {
        None
    }
}

fn infer_layer(text: &str) -> Option<Layer> {
    let low = text.to_ascii_lowercase();
    // 1. Detect engine-specific CUDA/assembly/silicon/kernel work first so Scout cleanly prunes it
    if low.contains("cuda")
        || low.contains("kernel")
        || low.contains("sm_120")
        || low.contains("sm_121")
        || low.contains("roce")
        || low.contains("dflash")
        || low.contains("drafter")
        || low.contains("pdl")
        || low.contains("allreduce")
        || low.contains("triton")
        || low.contains("cutlass")
        || low.contains("cublaslt")
        || low.contains("gddr7")
        || low.contains("dsmem")
        || low.contains("splitk")
        || low.contains("split-k")
        || low.contains("grace-")
        || low.contains("uma-rans")
        || low.contains("tma-prefetch")
        || low.contains("tma prefetch")
        || low.contains("clocksurge")
        || low.contains("cmos-zeroboost")
        || low.contains("kv-interleaved")
        || low.contains("pin-spec")
        || low.contains("clamp-spec")
        || low.contains("shadow-draft")
        || low.contains("wht-permute")
        || low.contains("coalescence-swap")
        || low.contains("gemm")
        || low.contains("gemv")
        || low.contains("flashattention")
        || low.contains("flash-attn")
        || low.contains("llm.asm")
        || low.contains("patch 0")
        || low.contains("p2p")
        || low.contains("ping-pong")
        || low.contains("pingpong")
        || low.contains("dspark")
        || low.contains("nvidia-smi")
        || low.contains("clock-surf")
        || low.contains("vram")
        || low.contains("single-token decode")
        || low.contains("token verify")
        || low.contains("us window")
        || low.contains("prefill")
        || low.contains("geo_all")
        || low.contains("geo_json")
        || low.contains("tf_inkling")
        || low.contains("greenctx")
        || low.contains("mind-git")
        || low.contains("mindgit")
        || low.contains("ddr5")
        || low.contains("engram")
        || low.contains("swa-")
        || low.contains("sm120")
        || low.contains("sm121")
        || low.contains("layer mse")
        || low.contains("tensorfold")
        || low.contains("speed climb")
        || low.contains("speed-climb")
        || low.contains("gathers")
    {
        Some(Layer::EngineKernel)
    // 2. Portable sampling / constrained decoding
    } else if low.contains("grammar")
        || low.contains("cfg")
        || low.contains("xgrammar")
        || low.contains("llguidance")
        || low.contains("constrained decoding")
        || low.contains("shortlist")
        || low.contains("min-p")
        || low.contains("min_p")
        || low.contains("adaptive sampling")
        || low.contains("xtc")
        || low.contains("dry penalty")
        || low.contains("temperature")
        || low.contains("logit")
    {
        Some(Layer::Sampling)
    // 3. Portable proxy / test-time compute / prompt & multi-call strategies
    } else if low.contains("test-time")
        || low.contains("best-of-n")
        || low.contains("best of n")
        || low.contains("bon")
        || low.contains("self-consistency")
        || low.contains("beam search")
        || low.contains("mcts")
        || low.contains("budget forcing")
        || low.contains("verifier")
        || low.contains("prm")
        || low.contains("critic")
        || low.contains("triad")
        || low.contains("arbiter")
        || low.contains("judge")
        || low.contains("fresh-kv")
        || low.contains("detox")
        || low.contains("reflection")
        || low.contains("plansearch")
        || low.contains("moa")
        || low.contains("mixture of agents")
        || low.contains("debate")
        || low.contains("majority")
        || low.contains("vote")
        || low.contains("early stop")
        || low.contains("early-stop")
        || low.contains("rerank")
        || low.contains("fuzzer")
        || low.contains("race")
        || low.contains("router")
        || low.contains("agent")
        || low.contains("cot")
        || low.contains("chain-of-thought")
        || low.contains("prompt")
        || low.contains("dvts")
        || low.contains("pvg")
        || low.contains("leap")
        || low.contains("mars")
        || low.contains("cepo")
        || low.contains("z3")
    {
        Some(Layer::ProxyDag)
    // 4. White-box / activation-level hooks
    } else if low.contains("steering")
        || low.contains("layer scaling")
        || low.contains("gate bias")
        || low.contains("gdn")
        || low.contains("loop")
        || low.contains("whitebox")
        || low.contains("residual stream")
    {
        Some(Layer::WhiteboxHooks)
    // 5. Quant / KV-cache quality recipes
    } else if low.contains("bpw")
        || low.contains("kv4")
        || low.contains("k8v8")
        || low.contains("kv cache")
        || low.contains("kv-cache")
        || low.contains("exl3")
        || low.contains("nvfp4")
        || low.contains("fp8")
        || low.contains("quant")
        || low.contains("int3")
        || low.contains("int4")
        || low.contains("int6")
        || low.contains("int8")
        || low.contains("fp32")
        || low.contains("fp4")
        || low.contains("bf16")
        || low.contains("row-residual")
        || low.contains("gguf")
        || low.contains("trellis")
        || low.contains("kl=")
        || low.contains("kld")
    {
        Some(Layer::QuantRecipe)
    } else if low.contains("tok/s") || low.contains("gb/s") || low.contains("tflops") {
        Some(Layer::EngineKernel)
    } else {
        None
    }
}

fn infer_domain(text: &str) -> TaskDomain {
    let low = text.to_ascii_lowercase();
    if low.contains("gpqa") || low.contains("science") {
        TaskDomain::ScienceMcq
    } else if low.contains("aime") || low.contains("math") || low.contains("gsm8k") {
        TaskDomain::OlympiadMath
    } else if low.contains("livecodebench") || low.contains("coding") || low.contains("code") || low.contains("fuzzer") {
        TaskDomain::HardCoding
    } else if low.contains("bfcl") || low.contains("tool") || low.contains("json") || low.contains("grammar") {
        TaskDomain::ToolCalling
    } else if low.contains("sycophan") || low.contains("pushback") {
        TaskDomain::AntiSycophancy
    } else if low.contains("needle") || low.contains("niah") || low.contains("longctx") || low.contains("long-context") || low.contains("128k") || low.contains("32k") || low.contains("kv") {
        TaskDomain::LongContext
    } else {
        TaskDomain::General
    }
}

fn strip_md_formatting(s: &str) -> String {
    // Convert markdown links `[label](url)` -> `label`
    let link_re = Regex::new(r"\[([^\]]+)\]\([^)]+\)").unwrap();
    let no_links = link_re.replace_all(s, "$1");
    no_links
        .replace("**", "")
        .replace("__", "")
        .replace('`', "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn clean_snippet(s: &str, max_chars: usize) -> String {
    let cleaned = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.chars().count() <= max_chars {
        cleaned
    } else {
        format!(
            "{}...",
            cleaned.chars().take(max_chars.saturating_sub(3)).collect::<String>()
        )
    }
}

fn redact_if_private(s: &str) -> String {
    if privacy::scan_text(s).is_empty() {
        s.to_string()
    } else {
        "[redacted local path/IP from external log]".to_string()
    }
}

fn slugify_kebab(s: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

/// A single path segment of `[A-Za-z0-9._-]` that is not `.` or `..`.
pub(crate) fn is_safe_slug(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && !s.contains("..")
        && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// True for symlinks and Windows junctions (checked without following them).
pub(crate) fn is_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

/// True when `path` resolves (links followed) to a location under the canonical `canon_root`.
pub(crate) fn is_inside_root(canon_root: &Path, path: &Path) -> bool {
    fs::canonicalize(path)
        .map(|p| p.starts_with(canon_root))
        .unwrap_or(false)
}

/// `needle` occurs in `hay` with no ASCII letter or digit directly before or after it, so
/// `exp-22` matches "exp-22: trial" but never "exp-224".
fn contains_token(hay: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let is_word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    hay.match_indices(needle).any(|(i, m)| {
        !is_word(hay[..i].chars().next_back()) && !is_word(hay[i + m.len()..].chars().next())
    })
}

/// Shortens `s` to at most `max_len` characters, cutting only on UTF-8 character boundaries.
fn truncate_slug(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        return s.to_string();
    }
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    let suffix = hex::encode(&h.finalize()[..3]);
    let cut = max_len.saturating_sub(7);
    let head: String = s.chars().take(cut).collect();
    let prefix = head.trim_end_matches(['-', '_']);
    format!("{prefix}-{suffix}")
}

fn detect_license_text(raw: &str) -> String {
    let head: String = raw.chars().take(700).collect();
    let low = head.to_ascii_lowercase();
    if low.contains("apache license") {
        return "Apache-2.0".into();
    }
    if low.contains("mit license")
        || low.contains("permission is hereby granted, free of charge")
    {
        return "MIT".into();
    }
    if low.contains("bsd 3-clause") {
        return "BSD-3-Clause".into();
    }
    if low.contains("gnu general public license") {
        return "GPL".into();
    }
    "Unresolved".into()
}

/// License files larger than this are not license files worth reading.
const MAX_LICENSE_BYTES: u64 = 256 * 1024;

fn detect_local_license(dir: &Path) -> String {
    let Ok(canon_root) = fs::canonicalize(dir) else {
        return "Unresolved".into();
    };
    for name in ["LICENSE", "LICENSE.md", "LICENSE.txt"] {
        let p = dir.join(name);
        // Same rules as the file scan: no links, nothing outside the repo, regular files only.
        if is_symlink(&p) || !is_inside_root(&canon_root, &p) {
            continue;
        }
        let Ok(meta) = fs::metadata(&p) else {
            continue;
        };
        if !meta.is_file() || meta.len() > MAX_LICENSE_BYTES {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(&p) {
            let parsed = detect_license_text(&raw);
            if parsed != "Unresolved" {
                return parsed;
            }
        }
    }
    "Unresolved".into()
}

fn infer_local_repo_slug(dir: &Path) -> Option<String> {
    let out = Command::new("git")
        .current_dir(dir)
        .args(["remote", "get-url", "origin"])
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let url = String::from_utf8(out.stdout).ok()?;
    let trimmed = url.trim();
    if let Some(ssh) = trimmed.strip_prefix("git@github.com:") {
        normalize_repo_slug(ssh)
    } else {
        normalize_repo_slug(trimmed)
    }
}

fn infer_local_author(dir: &Path) -> Option<String> {
    infer_local_repo_slug(dir).and_then(|s| s.split('/').next().map(String::from))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_slugs_are_single_plain_segments() {
        for ok in ["draft-wild-a1", "exp_22.v2", "A-1"] {
            assert!(is_safe_slug(ok), "{ok}");
        }
        for bad in ["", ".", "..", "a/b", r"a\b", "../x", "a..b", "x y", "C:evil"] {
            assert!(!is_safe_slug(bad), "{bad}");
        }
    }

    #[test]
    fn truncate_slug_never_splits_a_utf8_character() {
        let long = "é".repeat(80);
        let out = truncate_slug(&long, 20);
        assert!(out.chars().count() <= 20, "{out}");
        assert!(out.starts_with('é'));
        assert_eq!(truncate_slug("short", 20), "short");
    }

    #[test]
    fn local_license_detection_skips_oversized_and_non_file_entries() {
        let dir = std::env::temp_dir().join(format!("localdyno_lic_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("LICENSE")).unwrap(); // a directory, not a file
        let mut big = String::from("MIT License\n");
        big.push_str(&"x".repeat(MAX_LICENSE_BYTES as usize + 1));
        fs::write(dir.join("LICENSE.md"), big).unwrap();
        assert_eq!(detect_local_license(&dir), "Unresolved");
        fs::write(dir.join("LICENSE.txt"), "MIT License").unwrap();
        assert_eq!(detect_local_license(&dir), "MIT");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn external_ids_match_on_token_boundaries_only() {
        assert!(contains_token("exp-22: early exit", "exp-22"));
        assert!(contains_token("see (exp-22)", "exp-22"));
        assert!(!contains_token("exp-224 retest", "exp-22"));
        assert!(!contains_token("xexp-22", "exp-22"));
        assert!(!contains_token("anything", ""));
    }

    #[test]
    fn drafts_refuse_lead_ids_that_would_leave_the_out_dir() {
        let root = std::env::temp_dir().join(format!("localdyno_scout_draft_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("registry")).unwrap();
        let mut intake: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("registry/scout_intake.json")).unwrap(),
        )
        .unwrap();
        let mut lead = intake["leads"][0].clone();
        lead["id"] = "scout-../../escape".into();
        intake["leads"] = serde_json::json!([lead]);
        fs::write(root.join("registry/scout_intake.json"), intake.to_string()).unwrap();

        let out = root.join("drafts");
        let err = emit_draft_strategy(&root, "scout-../../escape", &out).unwrap_err().to_string();
        assert!(err.contains("not a safe file name"), "{err}");
        assert!(!root.join("escape.yaml").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn local_scans_skip_symlinks_out_of_the_repo() {
        let base = std::env::temp_dir().join(format!("localdyno_scout_links_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let (repo, outside) = (base.join("repo"), base.join("outside"));
        fs::create_dir_all(&repo).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(outside.join("experiments.md"), "secret").unwrap();
        fs::write(repo.join("notes.md"), "ok").unwrap();
        std::os::unix::fs::symlink(&outside, repo.join("linked")).unwrap();
        let mut files = Vec::new();
        collect_local_files(&repo, &repo, 0, &mut files);
        assert_eq!(files, ["notes.md"]);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn extracts_wins_and_kills_from_markdown_tables_and_json_catalogs() {
        let md = r#"
| ID | Codename | Status | Measured Result |
|---|---|---|---|
| `EXP-147` | **PAGEGAUGE-CANCEL** | `PASS (WIN)` | Slashed KL -45.6% (0.001567 -> 0.000852, 100% Needle) |
| `EXP-148` | **DELTAS-DRIFT-EVICT** | `KILL` | Spearman rho=-0.3197, clean falsification |
"#;
        let leads = extract_leads_from_file("experiments/TESTING_QUEUE.md", md, false);
        assert_eq!(leads.len(), 2);
        assert_eq!(leads[0].claim_kind, "win_claim");
        assert_eq!(leads[0].ext_id.as_deref(), Some("EXP-147"));
        assert_eq!(leads[1].claim_kind, "kill_claim");
        assert_eq!(leads[1].ext_id.as_deref(), Some("EXP-148"));

        let js = r#"{"catalog":[
            {"id":"EXP-900","name":"Fast Kernel","cat":"win","status":"PROVEN WIN","result":"+18% tok/s bit-exact","layer":"engine_kernel"},
            {"id":"EXP-901","name":"Bad Hook","cat":"kill","status":"HONEST KILL","result":"-4.2pp GPQA regression","layer":"whitebox_hooks"}
        ]}"#;
        let jleads = extract_leads_from_file("docs/data/experiments.json", js, false);
        assert_eq!(jleads.len(), 2);
        assert!(jleads.iter().any(|l| l.ext_id.as_deref() == Some("EXP-900") && l.claim_kind == "win_claim"));
        assert!(jleads.iter().any(|l| l.ext_id.as_deref() == Some("EXP-901") && l.claim_kind == "kill_claim"));
    }

    #[test]
    fn prunes_engine_kernels_and_hardware_table_noise() {
        assert_eq!(
            infer_layer("Fused CUDA kernel + PDL +18% tok/s on sm_120"),
            Some(Layer::EngineKernel)
        );
        assert_eq!(
            infer_layer("Best-of-N with MCTS and verifier reranking on AIME"),
            Some(Layer::ProxyDag)
        );
        assert_eq!(
            infer_layer("XGrammar portable CFG constrained decoding for JSON"),
            Some(Layer::Sampling)
        );
        assert!(is_scout_noise(
            "High-Bandwidth HBM GPUs (CMP 170HX / A100)",
            "Supported GPUs table",
            &Layer::QuantRecipe
        ));
        assert!(is_scout_noise(
            "quantize_tiles K=2 (4,608 tiles, mcg)",
            "12.4 ms conversion benchmark",
            &Layer::QuantRecipe
        ));
        assert!(!is_scout_noise(
            "Budget Forcing (Wait continuation)",
            "+7.2 pp on AIME 2024 across models",
            &Layer::ProxyDag
        ));
        assert_eq!(portability_for(&Layer::ProxyDag), "all_models_proxy");
        assert_eq!(portability_for(&Layer::Sampling), "all_models_proxy");
        assert_eq!(portability_for(&Layer::QuantRecipe), "opt_in_quant_or_hook");
    }

    #[test]
    fn normalizes_github_urls_and_slugs() {
        assert_eq!(
            normalize_repo_slug("https://github.com/ZReich/local-ai-lab.git").as_deref(),
            Some("ZReich/local-ai-lab")
        );
        assert_eq!(
            normalize_repo_slug("skytinstone/hybridquant/").as_deref(),
            Some("skytinstone/hybridquant")
        );
        assert!(normalize_repo_slug("not-a-repo").is_none());
    }
}
