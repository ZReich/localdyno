//! Zero-Drift Deterministic Publication Engine (`src/publication.rs`).
//!
//! Renders all auto-maintained README statistics and dark-obsidian SVG charts directly from the
//! validated `HubIndex` whenever `localdyno build-index` runs, and verifies byte-exact sync under
//! `localdyno build-index --check`:
//! - `docs/assets/readme/auto-evidence.svg` — Verdict breakdown by task domain (honest separation
//!   of Verified Wins, Domain Splits, Honest Kills, Control Rejected, Saturated, Inconclusive).
//! - `docs/assets/readme/auto-cost-quality.svg` — Accuracy delta (pp) vs. measured token multiplier
//!   scatterplot (excludes unmeasured telemetry and non-token `bpw` recipes).
//! - `docs/assets/readme/auto-transfer.svg` — Cross-lab transfer matrix across evaluated frontier
//!   model families (Z.AI, Alibaba, Thinking Machines, DeepSeek).
//! - `docs/assets/readme/auto-paired-effects.svg` — Paired accuracy delta forest plot with 90% CIs,
//!   `+n01/−n10` flips, exact `n`, and exact McNemar `p` (includes negative controls/kills).
//! - `README.md`, `docs/benchmarks.md`, and `docs/how-it-works.md` marker-bounded blocks
//!   (`AUTO-STATS`, `AUTO-MATURITY`, `AUTO-KILLS`, `AUTO-LIMITS`).
//!
//! Determinism invariants:
//! - Zero wall-clock timestamps inside any SVG or README auto-stats block.
//! - Stable sorting, fixed decimal formatting, normalized LF endings, strict XML escaping.
//! - Canonical Registry Content SHA-256 derived purely from sorted strategy/receipt summaries.

use crate::registry::{HubIndex, StrategySummary};
use crate::schema::{Verdict, VerificationLevel};
use anyhow::{anyhow, Result};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

pub const AUTO_STATS_START: &str = "<!-- LOCALDYNO:AUTO-STATS:START -->";
pub const AUTO_STATS_END: &str = "<!-- LOCALDYNO:AUTO-STATS:END -->";
pub const AUTO_MATURITY_START: &str = "<!-- LOCALDYNO:AUTO-MATURITY:START -->";
pub const AUTO_MATURITY_END: &str = "<!-- LOCALDYNO:AUTO-MATURITY:END -->";
pub const AUTO_MECHANISMS_START: &str = "<!-- LOCALDYNO:AUTO-MECHANISMS:START -->";
pub const AUTO_MECHANISMS_END: &str = "<!-- LOCALDYNO:AUTO-MECHANISMS:END -->";
pub const AUTO_KILLS_START: &str = "<!-- LOCALDYNO:AUTO-KILLS:START -->";
pub const AUTO_KILLS_END: &str = "<!-- LOCALDYNO:AUTO-KILLS:END -->";
pub const AUTO_LIMITS_START: &str = "<!-- LOCALDYNO:AUTO-LIMITS:START -->";
pub const AUTO_LIMITS_END: &str = "<!-- LOCALDYNO:AUTO-LIMITS:END -->";

#[derive(Debug, Clone)]
pub struct PublicationArtifacts {
    pub registry_sha12: String,
    pub auto_stats_markdown: String,
    pub auto_maturity_markdown: String,
    pub auto_mechanisms_markdown: String,
    pub auto_kills_markdown: String,
    pub auto_limits_markdown: String,
    pub svgs: BTreeMap<String, String>,
}

/// Computes a deterministic 12-hex content digest over the validated registry (excluding `generated_at`),
/// covering both strategy manifests and canonical receipt outcomes so any evidence edit changes the digest.
pub fn canonical_registry_sha12(hub: &HubIndex) -> String {
    let mut h = Sha256::new();
    let mut ids: Vec<&StrategySummary> = hub.strategies.iter().collect();
    ids.sort_by(|a, b| a.id.cmp(&b.id));
    for s in ids {
        h.update(s.id.as_bytes());
        h.update(b":");
        h.update(s.sha256.as_bytes());
        h.update(b":");
        h.update(s.verdict.to_string().as_bytes());
        h.update(b":");
        h.update(s.receipt_count.to_string().as_bytes());
        let mut recs: Vec<&crate::registry::VerifiedReceiptRecord> = s.receipts.iter().collect();
        recs.sort_by(|a, b| a.receipt.receipt_id.cmp(&b.receipt.receipt_id));
        for r in recs {
            h.update(b"|");
            h.update(r.receipt.receipt_id.as_bytes());
            h.update(b":");
            h.update(r.receipt.fingerprint.model_id.as_bytes());
            h.update(b":");
            h.update(r.receipt.benchmark.dataset_id.as_bytes());
            h.update(b":");
            h.update(r.computed.n_items.to_string().as_bytes());
            h.update(b":");
            h.update(r.computed.baseline_ok.to_string().as_bytes());
            h.update(b":");
            h.update(r.computed.n01_improved.to_string().as_bytes());
            h.update(b":");
            h.update(r.computed.n10_regressed.to_string().as_bytes());
            h.update(b":");
            h.update(r.computed.verdict.to_string().as_bytes());
        }
        h.update(b";");
    }
    hex::encode(h.finalize())[..12].to_string()
}

/// Renders all 4 obsidian SVGs + the README auto-stats markdown block in memory.
pub fn render_publication_artifacts(hub: &HubIndex) -> PublicationArtifacts {
    let sha12 = canonical_registry_sha12(hub);
    let mut svgs = BTreeMap::new();
    svgs.insert("auto-evidence.svg".into(), render_evidence_svg(hub, &sha12));
    svgs.insert(
        "auto-cost-quality.svg".into(),
        render_cost_quality_svg(hub, &sha12),
    );
    svgs.insert("auto-transfer.svg".into(), render_transfer_svg(hub, &sha12));
    svgs.insert(
        "auto-paired-effects.svg".into(),
        render_paired_effects_svg(hub, &sha12),
    );
    let auto_stats_markdown = render_readme_auto_stats_block(hub, &sha12);
    let auto_maturity_markdown = render_readme_auto_maturity_block(hub);
    let auto_mechanisms_markdown = render_auto_mechanisms_block();
    let auto_kills_markdown = render_readme_auto_kills_block(hub);
    let auto_limits_markdown = render_readme_auto_limits_block(hub);
    PublicationArtifacts {
        registry_sha12: sha12,
        auto_stats_markdown,
        auto_maturity_markdown,
        auto_mechanisms_markdown,
        auto_kills_markdown,
        auto_limits_markdown,
        svgs,
    }
}

fn apply_readme_marker_blocks(existing: &str, artifacts: &PublicationArtifacts) -> Result<String> {
    let mut updated = existing.to_string();
    let pairs = [
        (
            AUTO_STATS_START,
            AUTO_STATS_END,
            artifacts.auto_stats_markdown.as_str(),
        ),
        (
            AUTO_MATURITY_START,
            AUTO_MATURITY_END,
            artifacts.auto_maturity_markdown.as_str(),
        ),
        (
            AUTO_MECHANISMS_START,
            AUTO_MECHANISMS_END,
            artifacts.auto_mechanisms_markdown.as_str(),
        ),
        (
            AUTO_KILLS_START,
            AUTO_KILLS_END,
            artifacts.auto_kills_markdown.as_str(),
        ),
        (
            AUTO_LIMITS_START,
            AUTO_LIMITS_END,
            artifacts.auto_limits_markdown.as_str(),
        ),
    ];
    for (start, end, body) in pairs {
        if updated.contains(start) || updated.contains(end) {
            updated = replace_marker_block(&updated, start, end, body)?;
        }
    }
    Ok(updated)
}

const SYNCED_MARKDOWN_FILES: &[&str] = &[
    "README.md",
    "docs/benchmarks.md",
    "docs/how-it-works.md",
];

/// Writes `docs/assets/readme/auto-*.svg` and updates all auto-synced marker blocks across
/// `README.md`, `docs/benchmarks.md`, and `docs/how-it-works.md`.
pub fn sync_publication_artifacts(root: &Path, hub: &HubIndex) -> Result<Vec<String>> {
    let artifacts = render_publication_artifacts(hub);
    let mut changed = Vec::new();
    let svg_dir = root.join("docs").join("assets").join("readme");
    fs::create_dir_all(&svg_dir)?;

    for (name, content) in &artifacts.svgs {
        let p = svg_dir.join(name);
        let cur = fs::read_to_string(&p)
            .ok()
            .map(|s| s.replace("\r\n", "\n"));
        if cur.as_deref() != Some(content.as_str()) {
            fs::write(&p, content)?;
            changed.push(format!("docs/assets/readme/{name}"));
        }
    }

    for rel in SYNCED_MARKDOWN_FILES {
        let md_path = root.join(rel);
        if md_path.exists() {
            let existing = fs::read_to_string(&md_path)?;
            let updated = apply_readme_marker_blocks(&existing, &artifacts)?;
            if existing.replace("\r\n", "\n") != updated.replace("\r\n", "\n") {
                fs::write(&md_path, updated)?;
                changed.push((*rel).into());
            }
        }
    }
    Ok(changed)
}

/// Verifies byte-exact sync of all 4 `auto-*.svg` files and all auto-synced markdown blocks
/// without writing anything to disk. Returns a list of drift diagnostics (empty = PASS).
pub fn check_publication_sync(root: &Path, hub: &HubIndex) -> Result<Vec<String>> {
    let artifacts = render_publication_artifacts(hub);
    let mut drifts = Vec::new();
    let svg_dir = root.join("docs").join("assets").join("readme");

    for (name, expected) in &artifacts.svgs {
        let p = svg_dir.join(name);
        if !p.exists() {
            drifts.push(format!(
                "docs/assets/readme/{name} is missing; run `localdyno build-index`"
            ));
            continue;
        }
        let disk = fs::read_to_string(&p)?.replace("\r\n", "\n");
        if disk != *expected {
            drifts.push(format!(
                "docs/assets/readme/{name} is out of sync with registry/; run `localdyno build-index`"
            ));
        }
    }

    for rel in SYNCED_MARKDOWN_FILES {
        let md_path = root.join(rel);
        if md_path.exists() {
            let existing = fs::read_to_string(&md_path)?;
            let expected = apply_readme_marker_blocks(&existing, &artifacts)?;
            if existing.replace("\r\n", "\n") != expected.replace("\r\n", "\n") {
                drifts.push(format!(
                    "{rel} auto-synced blocks are out of sync with registry/; run `localdyno build-index`"
                ));
            }
        }
    }
    Ok(drifts)
}

fn replace_marker_block(
    existing: &str,
    start_marker: &str,
    end_marker: &str,
    body: &str,
) -> Result<String> {
    let starts: Vec<_> = existing.match_indices(start_marker).collect();
    let ends: Vec<_> = existing.match_indices(end_marker).collect();
    if starts.len() != 1 || ends.len() != 1 {
        return Err(anyhow!(
            "invalid marker count for {start_marker} / {end_marker} (found {} starts, {} ends)",
            starts.len(),
            ends.len()
        ));
    }
    let start_idx = starts[0].0;
    let end_idx = ends[0].0;
    if end_idx < start_idx {
        return Err(anyhow!("reversed markers {start_marker} / {end_marker}"));
    }
    let after_start = start_idx + start_marker.len();
    let eol = if existing.contains("\r\n") { "\r\n" } else { "\n" };
    let body_eol = if eol == "\r\n" {
        body.replace('\n', "\r\n")
    } else {
        body.to_string()
    };
    let mut out = String::with_capacity(existing.len() + body_eol.len() + 16);
    out.push_str(&existing[..after_start]);
    out.push_str(eol);
    out.push_str(&body_eol);
    out.push_str(eol);
    out.push_str(&existing[end_idx..]);
    Ok(out)
}

struct RegistryBreakdown {
    item_verified_receipts: usize,
    legacy_receipts: usize,
    timed_receipts: usize,
    verified_wins: usize,
    p_lt_005_wins: usize,
    honest_kills: usize,
    control_rejected: usize,
    saturated: usize,
    domain_splits: usize,
    inconclusive: usize,
    zombie_total: usize,
    zombie_wins: usize,
    zombie_inconclusive: usize,
    zombie_kills: usize,
    total_verified_tokens: u64,
    unique_submitters: usize,
}

fn compute_breakdown(hub: &HubIndex) -> RegistryBreakdown {
    let mut b = RegistryBreakdown {
        item_verified_receipts: 0,
        legacy_receipts: 0,
        timed_receipts: 0,
        verified_wins: 0,
        p_lt_005_wins: 0,
        honest_kills: 0,
        control_rejected: 0,
        saturated: 0,
        domain_splits: 0,
        inconclusive: 0,
        zombie_total: 0,
        zombie_wins: 0,
        zombie_inconclusive: 0,
        zombie_kills: 0,
        total_verified_tokens: 0,
        unique_submitters: 0,
    };
    let mut submitters = BTreeSet::new();
    for s in &hub.strategies {
        if s.is_zombie_synergy {
            b.zombie_total += 1;
            match s.verdict {
                Verdict::VerifiedWin => b.zombie_wins += 1,
                Verdict::Inconclusive | Verdict::DomainSplit => b.zombie_inconclusive += 1,
                Verdict::HonestKill | Verdict::ControlRejected | Verdict::Saturated => {
                    b.zombie_kills += 1
                }
            }
        }
        match s.verdict {
            Verdict::VerifiedWin => {
                b.verified_wins += 1;
                if s.best_mcnemar_p.map(|p| p < 0.05).unwrap_or(false) {
                    b.p_lt_005_wins += 1;
                }
            }
            Verdict::HonestKill => b.honest_kills += 1,
            Verdict::ControlRejected => b.control_rejected += 1,
            Verdict::Saturated => b.saturated += 1,
            Verdict::DomainSplit => b.domain_splits += 1,
            Verdict::Inconclusive => b.inconclusive += 1,
        }
        for r in &s.receipts {
            submitters.insert(r.receipt.submitter.github.to_ascii_lowercase());
            if r.receipt.verification_level == VerificationLevel::ItemVerified {
                b.item_verified_receipts += 1;
            } else {
                b.legacy_receipts += 1;
            }
            if r.computed.has_wall_timing {
                b.timed_receipts += 1;
            }
            for it in &r.receipt.items {
                b.total_verified_tokens = b
                    .total_verified_tokens
                    .saturating_add(it.baseline_tok as u64)
                    .saturating_add(it.candidate_tok as u64);
            }
        }
    }
    b.unique_submitters = submitters.len();
    b
}

fn named_frontier_labs(hub: &HubIndex) -> Vec<String> {
    hub.evaluated_orgs
        .iter()
        .filter(|o| !o.org_name.to_ascii_lowercase().starts_with("other"))
        .map(|o| o.org_name.clone())
        .collect()
}

fn render_readme_auto_stats_block(hub: &HubIndex, sha12: &str) -> String {
    let b = compute_breakdown(hub);
    let total_kills = b.honest_kills + b.control_rejected + b.saturated;
    let other_verdicts = b.domain_splits + b.inconclusive;
    let labs = named_frontier_labs(hub).len();
    let native_count = crate::pipeline::NATIVE_MECHANISMS.len();
    format!(
        "| | |\n\
         | :--- | :--- |\n\
         | Strategies on record | {} |\n\
         | Verified wins | {} ({} with p < 0.05) |\n\
         | Published failures | {} |\n\
         | Split or inconclusive | {} |\n\
         | Compiled Rust mechanisms | {} |\n\
         | Paired test runs | {}, covering {} scored questions |\n\
         | Models tested | {} model families |\n\
         | Independent contributors | {} |\n\
         \n\
         Generated from `registry/` by `localdyno build-index` (digest `{sha12}`). CI fails if this table drifts.",
        hub.meta.total_strategies,
        b.verified_wins,
        b.p_lt_005_wins,
        total_kills,
        other_verdicts,
        native_count,
        hub.meta.total_receipts,
        format_commas(hub.meta.total_paired_items),
        labs,
        b.unique_submitters,
    )
}

fn render_readme_auto_maturity_block(hub: &HubIndex) -> String {
    let b = compute_breakdown(hub);
    let total_kills = b.honest_kills + b.control_rejected + b.saturated;
    let native_count = crate::pipeline::NATIVE_MECHANISMS.len();
    let cross_model_3plus = hub
        .strategies
        .iter()
        .filter(|s| s.verdict == Verdict::VerifiedWin && crate::frontier::count_verified_win_families(s) >= 3)
        .count();
    format!(
        "Not every strategy in the registry runs the same way. All **{} strategies** fall across **5 maturity levels** so you can separate compiled proxy code from research-stage blueprints:\n\
         \n\
         | Maturity Level | What It Means | Current Count |\n\
         | :--- | :--- | :--- |\n\
         | **1. Research Verified** | Paired A-vs-B JSON receipt passes all 6 CI gates (exact McNemar p, Wilson CI, negative-control and privacy checks). | **{} Verified Wins** (+ **{} published failures** archived) |\n\
         | **2. Faithfully Wired YAML DAG** | Every declared DAG node is reachable via real executable ops in `localdyno serve` (no unimplemented `depends_on` placeholders). | **{} / {}** strategies |\n\
         | **3. Native Rust Implemented** | Compiled Rust mechanism wired directly into the proxy with deterministic unit and integration tests. | **{} mechanisms** (listed in the table above) |\n\
         | **4. Live Proxy Certified** | End-to-end paired receipt and live GPU certification run through the compiled HTTP `localdyno serve --chain` binary. | **48/48 vs 42/48** (`2.16x` faster wall) + **`lab certify` live GPU gates** |\n\
         | **5. Cross-Model Reproduced** | Independent verified-win receipts on models from 3 or more unrelated model families. | **{} strategies** across 3+ model families |",
        hub.meta.total_strategies,
        b.verified_wins,
        total_kills,
        hub.meta.proxy_executable_strategies,
        hub.meta.total_strategies,
        native_count,
        cross_model_3plus,
    )
}

fn render_auto_mechanisms_block() -> String {
    let mut lines = vec![
        "| Plain Name | Research Codename | Activation | Source File |".to_string(),
        "| :--- | :--- | :--- | :--- |".to_string(),
    ];
    for m in crate::pipeline::NATIVE_MECHANISMS {
        lines.push(format!(
            "| {} | `{}` | {} | [`{}`](../{}) |",
            m.name, m.codename, m.activation, m.source, m.source
        ));
    }
    lines.join("\n")
}

fn render_readme_auto_kills_block(hub: &HubIndex) -> String {
    let b = compute_breakdown(hub);
    let total_kills = b.honest_kills + b.control_rejected + b.saturated;
    format!(
        "**Registry Kill Ledger ({} published failures):** `{}` honest kills | `{}` control rejections | `{}` saturated. All failures are published with the same contributor credit as wins.\n\
         \n\
         **Zombie Synergies (`{}` experiments -> `{}` Verified Wins, `{}` inconclusive/split, `{}` kill):** Failed solo ideas are not always dead ends. Several pairs of killed or weak solo mechanisms flipped into verified wins when composed, and `localdyno lab zombie-sweep` searches for new pairs automatically.",
        total_kills,
        b.honest_kills,
        b.control_rejected,
        b.saturated,
        b.zombie_total,
        b.zombie_wins,
        b.zombie_inconclusive,
        b.zombie_kills,
    )
}

fn render_readme_auto_limits_block(hub: &HubIndex) -> String {
    let b = compute_breakdown(hub);
    let named_labs = named_frontier_labs(hub);
    let labs_list = if named_labs.is_empty() {
        "none yet".into()
    } else {
        named_labs.join(", ")
    };
    let contributor_line = if b.unique_submitters <= 1 {
        format!(
            "- **One contributor.** All {} test runs came from the author's hardware. Independent reproductions on other machines, engines and models are the most useful thing you can contribute.",
            hub.meta.total_receipts
        )
    } else {
        format!(
            "- **{} contributors.** {} test runs so far. More independent reproductions on other machines, engines and models are still the most useful contribution.",
            b.unique_submitters, hub.meta.total_receipts
        )
    };
    format!(
        "{contributor_line}\n\
         - **{} model families.** {labs_list}. That is enough to see patterns and too few to promise results on your model.\n\
         - **Timing coverage.** {} of {} test runs recorded per-question wall time. Older runs recorded only pass or fail and token counts.",
        named_labs.len(),
        b.timed_receipts,
        hub.meta.total_receipts,
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// 4 DETERMINISTIC OBSIDIAN SVG RENDERERS
// ─────────────────────────────────────────────────────────────────────────────

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn format_commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

/// Chart 1: Horizontal stacked verdict bars by task domain.
fn render_evidence_svg(hub: &HubIndex, sha12: &str) -> String {
    let mut by_domain: BTreeMap<String, [usize; 6]> = BTreeMap::new();
    for s in &hub.strategies {
        let key = s.slot.task_domain.to_string();
        let entry = by_domain.entry(key).or_insert([0; 6]);
        let idx = match s.verdict {
            Verdict::VerifiedWin => 0,
            Verdict::DomainSplit => 1,
            Verdict::HonestKill => 2,
            Verdict::ControlRejected => 3,
            Verdict::Saturated => 4,
            Verdict::Inconclusive => 5,
        };
        entry[idx] += 1;
    }

    let mut rows: Vec<(String, [usize; 6], usize)> = by_domain
        .into_iter()
        .map(|(k, v)| {
            let tot: usize = v.iter().sum();
            (k, v, tot)
        })
        .collect();
    rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let max_tot = rows.iter().map(|r| r.2).max().unwrap_or(1).max(1);
    let row_h = 34usize;
    let height = 130 + rows.len() * row_h;
    let bar_x = 188.0f64;
    let bar_w = 720.0f64;
    let colors = [
        "#10B981", // VerifiedWin
        "#38BDF8", // DomainSplit
        "#EF4444", // HonestKill
        "#F97316", // ControlRejected
        "#64748B", // Saturated
        "#A855F7", // Inconclusive
    ];

    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1120 {height}\" width=\"1120\" height=\"{height}\" role=\"img\" aria-label=\"LocalDyno Live Evidence Breakdown by Task Domain\">\n\
         <rect x=\"0.5\" y=\"0.5\" width=\"1119\" height=\"{}\" rx=\"14\" fill=\"#080A0F\" stroke=\"#1E2430\"/>\n\
         <text x=\"28\" y=\"34\" fill=\"#10B981\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10.5\" font-weight=\"600\" letter-spacing=\"1.1\">AUTO-GENERATED EVIDENCE LEDGER · REGISTRY {sha12} · {} STRATEGIES · {} RECEIPTS</text>\n\
         <text x=\"28\" y=\"58\" fill=\"#F8FAFC\" font-family=\"Inter,-apple-system,Segoe UI,sans-serif\" font-size=\"18\" font-weight=\"650\">Verified Wins vs. Honest Kills &amp; Control Rejections by Task Domain</text>\n\
         <g transform=\"translate(28, 74)\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10\">\n\
           <rect x=\"0\" y=\"0\" width=\"10\" height=\"10\" rx=\"2\" fill=\"#10B981\"/><text x=\"15\" y=\"9\" fill=\"#D4D8E1\">Verified Win</text>\n\
           <rect x=\"122\" y=\"0\" width=\"10\" height=\"10\" rx=\"2\" fill=\"#38BDF8\"/><text x=\"137\" y=\"9\" fill=\"#D4D8E1\">Domain Split</text>\n\
           <rect x=\"246\" y=\"0\" width=\"10\" height=\"10\" rx=\"2\" fill=\"#EF4444\"/><text x=\"261\" y=\"9\" fill=\"#D4D8E1\">Honest Kill</text>\n\
           <rect x=\"362\" y=\"0\" width=\"10\" height=\"10\" rx=\"2\" fill=\"#F97316\"/><text x=\"377\" y=\"9\" fill=\"#D4D8E1\">Control Rejected</text>\n\
           <rect x=\"512\" y=\"0\" width=\"10\" height=\"10\" rx=\"2\" fill=\"#64748B\"/><text x=\"527\" y=\"9\" fill=\"#D4D8E1\">Saturated</text>\n\
           <rect x=\"618\" y=\"0\" width=\"10\" height=\"10\" rx=\"2\" fill=\"#A855F7\"/><text x=\"633\" y=\"9\" fill=\"#D4D8E1\">Inconclusive</text>\n\
         </g>\n",
        height - 1,
        hub.meta.total_strategies,
        hub.meta.total_receipts
    );

    for (i, (dom, counts, tot)) in rows.iter().enumerate() {
        let y = 104 + i * row_h;
        svg.push_str(&format!(
            "<text x=\"28\" y=\"{}\" fill=\"#E2E8F0\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"11.5\">{}</text>\n",
            y + 15,
            xml_escape(dom)
        ));
        svg.push_str(&format!(
            "<rect x=\"{bar_x:.0}\" y=\"{y}\" width=\"{bar_w:.0}\" height=\"20\" rx=\"4\" fill=\"#111622\"/>\n"
        ));
        let mut cursor = bar_x;
        for (c_idx, &cnt) in counts.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let seg_w = (cnt as f64 / max_tot as f64) * bar_w;
            svg.push_str(&format!(
                "<rect x=\"{cursor:.1}\" y=\"{y}\" width=\"{seg_w:.1}\" height=\"20\" rx=\"2\" fill=\"{}\"/>\n",
                colors[c_idx]
            ));
            cursor += seg_w;
        }
        let kills = counts[2] + counts[3] + counts[4];
        svg.push_str(&format!(
            "<text x=\"922\" y=\"{}\" fill=\"#94A3B8\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10.5\">{tot} total ({}W / {kills}K)</text>\n",
            y + 14,
            counts[0]
        ));
    }
    svg.push_str("</svg>\n");
    svg
}

/// Chart 2: Paired Accuracy Delta (pp) vs. Measured Token Cost Multiplier (token-unit strategies only).
fn render_cost_quality_svg(hub: &HubIndex, sha12: &str) -> String {
    let mut pts: Vec<(&StrategySummary, f64, f64)> = hub
        .strategies
        .iter()
        .filter(|s| s.cost_unit == "tok" && s.has_token_telemetry)
        .filter_map(|s| {
            let d = s.best_delta_pp?;
            let tr = s.best_tok_ratio?;
            if tr.is_finite() && d.is_finite() && tr > 0.0 {
                Some((s, tr.clamp(0.02, 8.0), d.clamp(-60.0, 100.0)))
            } else {
                None
            }
        })
        .collect();
    pts.sort_by(|a, b| a.0.id.cmp(&b.0.id));

    let x0 = 84.0f64;
    let x1 = 1076.0f64;
    let y0 = 96.0f64;
    let y1 = 366.0f64;
    let map_x = |tr: f64| -> f64 {
        // Log-scale from 0.02x to 8.0x so sub-1x speedups and heavy multi-call plays both read cleanly!
        let lo = (0.02f64).ln();
        let hi = (8.0f64).ln();
        let t = ((tr.ln() - lo) / (hi - lo)).clamp(0.0, 1.0);
        x0 + t * (x1 - x0)
    };
    let map_y = |d: f64| -> f64 {
        let t = ((d - (-60.0)) / (100.0 - (-60.0))).clamp(0.0, 1.0);
        y1 - t * (y1 - y0)
    };

    let x_1x = map_x(1.0);
    let y_0pp = map_y(0.0);

    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1120 420\" width=\"1120\" height=\"420\" role=\"img\" aria-label=\"Accuracy Delta vs Measured Token Cost Multiplier\">\n\
         <rect x=\"0.5\" y=\"0.5\" width=\"1119\" height=\"419\" rx=\"14\" fill=\"#080A0F\" stroke=\"#1E2430\"/>\n\
         <text x=\"28\" y=\"34\" fill=\"#10B981\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10.5\" font-weight=\"600\" letter-spacing=\"1.1\">AUTO-GENERATED COST VS. QUALITY · REGISTRY {sha12} · {} MEASURED TOKEN-UNIT STRATEGIES</text>\n\
         <text x=\"28\" y=\"58\" fill=\"#F8FAFC\" font-family=\"Inter,-apple-system,Segoe UI,sans-serif\" font-size=\"18\" font-weight=\"650\">Paired Accuracy Delta (pp) vs. Token Cost Multiplier (Log Scale)</text>\n\
         <rect x=\"{x0:.0}\" y=\"{y0:.0}\" width=\"{:.0}\" height=\"{:.0}\" rx=\"6\" fill=\"#0C1018\" stroke=\"#1D2432\"/>\n\
         <rect x=\"{x0:.0}\" y=\"{y0:.0}\" width=\"{:.1}\" height=\"{:.1}\" fill=\"#10B981\" fill-opacity=\"0.055\"/>\n\
         <text x=\"{:.0}\" y=\"{:.0}\" fill=\"#10B981\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"9.5\" opacity=\"0.85\">FASTER + SMARTER (&lt;= 1.0x tok, &gt;= 0pp)</text>\n",
        pts.len(),
        x1 - x0,
        y1 - y0,
        x_1x - x0,
        y_0pp - y0,
        x0 + 10.0,
        y0 + 16.0
    );

    // Reference grid lines
    for &tick in &[0.05f64, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0] {
        let gx = map_x(tick);
        let dash = if (tick - 1.0).abs() < 1e-6 {
            "stroke=\"#475569\" stroke-dasharray=\"4 3\""
        } else {
            "stroke=\"#1A2130\""
        };
        svg.push_str(&format!(
            "<line x1=\"{gx:.1}\" y1=\"{y0:.0}\" x2=\"{gx:.1}\" y2=\"{y1:.0}\" {dash}/>\n\
             <text x=\"{gx:.1}\" y=\"{:.0}\" text-anchor=\"middle\" fill=\"#8E97A8\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"9.5\">{tick:.2}x</text>\n",
            y1 + 16.0
        ));
    }
    for &dy in &[-40.0f64, -20.0, 0.0, 25.0, 50.0, 75.0, 100.0] {
        let gy = map_y(dy);
        let dash = if dy.abs() < 1e-6 {
            "stroke=\"#475569\" stroke-dasharray=\"4 3\""
        } else {
            "stroke=\"#1A2130\""
        };
        svg.push_str(&format!(
            "<line x1=\"{x0:.0}\" y1=\"{gy:.1}\" x2=\"{x1:.0}\" y2=\"{gy:.1}\" {dash}/>\n\
             <text x=\"{:.0}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"#8E97A8\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"9.5\">{:+.0}pp</text>\n",
            x0 - 8.0,
            gy + 3.0,
            dy
        ));
    }

    // Plot points
    for (s, tr, d) in &pts {
        let cx = map_x(*tr);
        let cy = map_y(*d);
        let (fill, stroke, r) = if s.is_zombie_synergy && s.verdict == Verdict::VerifiedWin {
            ("#F59E0B", "#FEF3C7", 5.5)
        } else if s.is_champion {
            ("#10B981", "#ECFDF5", 6.0)
        } else if s.verdict == Verdict::VerifiedWin {
            ("#10B981", "#064E3B", 4.3)
        } else if matches!(s.verdict, Verdict::HonestKill | Verdict::ControlRejected) {
            ("#EF4444", "#7F1D1D", 4.0)
        } else {
            ("#64748B", "#1E293B", 3.5)
        };
        svg.push_str(&format!(
            "<circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"{r:.1}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1.2\" opacity=\"0.9\"/>\n"
        ));
    }

    svg.push_str(
        "<text x=\"28\" y=\"404\" fill=\"#64748B\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"9.5\">Legend: Large Emerald = Active Champion · Green = Verified Win · Amber = Zombie Win · Red = Kill/Control Rejected · Excludes untimed/bpw-only entries</text>\n\
         </svg>\n",
    );
    svg
}

/// Chart 3: Cross-Lab Transfer Matrix (top multi-lab strategies × evaluated Frontier Labs).
fn render_transfer_svg(hub: &HubIndex, sha12: &str) -> String {
    let labs: Vec<(&str, &str)> = vec![
        ("Z.AI", "glm"),
        ("Alibaba", "qwen"),
        ("Thinking Machines", "inkling"),
        ("DeepSeek", "deepseek"),
    ];

    let mut rows: Vec<(&StrategySummary, Vec<Option<(f64, Verdict)>>, usize)> = Vec::new();
    for s in &hub.strategies {
        let mut cells: Vec<Option<(f64, Verdict)>> = vec![None; labs.len()];
        for r in &s.receipts {
            let m = r.receipt.fingerprint.model_id.to_ascii_lowercase();
            for (li, (_, pat)) in labs.iter().enumerate() {
                if m.contains(pat) {
                    let cand = (r.computed.delta_pp, r.computed.verdict.clone());
                    let replace = match &cells[li] {
                        None => true,
                        Some((prev_d, _)) => cand.0 > *prev_d,
                    };
                    if replace {
                        cells[li] = Some(cand);
                    }
                }
            }
        }
        let lab_hits = cells.iter().filter(|c| c.is_some()).count();
        if lab_hits >= 2 {
            rows.push((s, cells, lab_hits));
        }
    }
    rows.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| {
                b.0.best_delta_pp
                    .unwrap_or(0.0)
                    .partial_cmp(&a.0.best_delta_pp.unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.0.id.cmp(&b.0.id))
    });
    rows.truncate(14);

    let row_h = 30usize;
    let height = 148 + rows.len().max(1) * row_h;
    let col_x = [400usize, 575, 750, 925];

    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1120 {height}\" width=\"1120\" height=\"{height}\" role=\"img\" aria-label=\"Cross-Lab Transfer Matrix\">\n\
         <rect x=\"0.5\" y=\"0.5\" width=\"1119\" height=\"{}\" rx=\"14\" fill=\"#080A0F\" stroke=\"#1E2430\"/>\n\
         <text x=\"28\" y=\"34\" fill=\"#10B981\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10.5\" font-weight=\"600\" letter-spacing=\"1.1\">AUTO-GENERATED CROSS-LAB TRANSFER MATRIX · REGISTRY {sha12} · {} MULTI-LAB STRATEGIES</text>\n\
         <text x=\"28\" y=\"58\" fill=\"#F8FAFC\" font-family=\"Inter,-apple-system,Segoe UI,sans-serif\" font-size=\"18\" font-weight=\"650\">Strategies Verified Across 2–4 Frontier Labs (Paired Delta per Model Family)</text>\n\
         <text x=\"28\" y=\"92\" fill=\"#8E97A8\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10\" font-weight=\"600\">STRATEGY</text>\n",
        height - 1,
        rows.len()
    );

    for (li, (lname, _)) in labs.iter().enumerate() {
        svg.push_str(&format!(
            "<text x=\"{}\" y=\"92\" text-anchor=\"middle\" fill=\"#CBD5E1\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10.5\" font-weight=\"600\">{}</text>\n",
            col_x[li] + 76,
            xml_escape(lname)
        ));
    }

    for (ri, (s, cells, hits)) in rows.iter().enumerate() {
        let y = 104 + ri * row_h;
        let label = format!("{} ({hits}/4)", s.id.chars().take(34).collect::<String>());
        svg.push_str(&format!(
            "<text x=\"28\" y=\"{}\" fill=\"#E2E8F0\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10.5\">{}</text>\n",
            y + 16,
            xml_escape(&label)
        ));
        for (li, cell) in cells.iter().enumerate() {
            let x = col_x[li];
            match cell {
                Some((delta, verdict)) => {
                    let (bg, fg, stroke) = match verdict {
                        Verdict::VerifiedWin => ("#0D241C", "#34D399", "#10B981"),
                        Verdict::HonestKill | Verdict::ControlRejected => {
                            ("#2A1215", "#F87171", "#EF4444")
                        }
                        _ => ("#151B28", "#CBD5E1", "#334155"),
                    };
                    svg.push_str(&format!(
                        "<rect x=\"{x}\" y=\"{y}\" width=\"152\" height=\"22\" rx=\"4\" fill=\"{bg}\" stroke=\"{stroke}\" stroke-opacity=\"0.45\"/>\n\
                         <text x=\"{}\" y=\"{}\" text-anchor=\"middle\" fill=\"{fg}\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10.5\" font-weight=\"600\">{:+.1}pp</text>\n",
                        x + 76,
                        y + 15,
                        delta
                    ));
                }
                None => {
                    svg.push_str(&format!(
                        "<rect x=\"{x}\" y=\"{y}\" width=\"152\" height=\"22\" rx=\"4\" fill=\"#0D1118\" stroke=\"#1B2230\"/>\n\
                         <text x=\"{}\" y=\"{}\" text-anchor=\"middle\" fill=\"#475569\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10\">untested</text>\n",
                        x + 76,
                        y + 15
                    ));
                }
            }
        }
    }

    svg.push_str(&format!(
        "<text x=\"28\" y=\"{}\" fill=\"#64748B\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"9.5\">Note: Shows cross-model transfer across labs; independent multi-contributor replication requires external community PR receipts.</text>\n</svg>\n",
        height - 14
    ));
    svg
}

/// Chart 4: Paired Accuracy Delta Forest Plot (top wins + top honest kills with 90% CIs).
fn render_paired_effects_svg(hub: &HubIndex, sha12: &str) -> String {
    let mut wins: Vec<&StrategySummary> = hub
        .strategies
        .iter()
        .filter(|s| s.verdict == Verdict::VerifiedWin && s.primary_n_items >= 20 && s.best_delta_pp.unwrap_or(0.0) > 1.0)
        .collect();
    wins.sort_by(|a, b| {
        b.best_delta_pp
            .unwrap_or(0.0)
            .partial_cmp(&a.best_delta_pp.unwrap_or(0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    wins.truncate(10);

    let mut kills: Vec<&StrategySummary> = hub
        .strategies
        .iter()
        .filter(|s| matches!(s.verdict, Verdict::HonestKill | Verdict::ControlRejected) && s.primary_n_items >= 20 && s.best_delta_pp.unwrap_or(0.0) < -1.0)
        .collect();
    kills.sort_by(|a, b| {
        a.best_delta_pp
            .unwrap_or(0.0)
            .partial_cmp(&b.best_delta_pp.unwrap_or(0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    kills.truncate(4);

    let mut rows: Vec<&StrategySummary> = Vec::new();
    rows.extend(wins);
    rows.extend(kills);

    let row_h = 28usize;
    let height = 148 + rows.len().max(1) * row_h;
    let x0 = 330.0f64;
    let x1 = 835.0f64;
    let map_x = |d: f64| -> f64 {
        let t = ((d.clamp(-60.0, 100.0) + 60.0) / 160.0).clamp(0.0, 1.0);
        x0 + t * (x1 - x0)
    };
    let zero_x = map_x(0.0);

    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1120 {height}\" width=\"1120\" height=\"{height}\" role=\"img\" aria-label=\"Paired Accuracy Delta Forest Plot with 90% Confidence Intervals\">\n\
         <rect x=\"0.5\" y=\"0.5\" width=\"1119\" height=\"{}\" rx=\"14\" fill=\"#080A0F\" stroke=\"#1E2430\"/>\n\
         <text x=\"28\" y=\"34\" fill=\"#10B981\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10.5\" font-weight=\"600\" letter-spacing=\"1.1\">AUTO-GENERATED PAIRED EFFECTS FOREST PLOT · REGISTRY {sha12} · 90% PAIRED CI</text>\n\
         <text x=\"28\" y=\"58\" fill=\"#F8FAFC\" font-family=\"Inter,-apple-system,Segoe UI,sans-serif\" font-size=\"18\" font-weight=\"650\">Largest Verified Lifts &amp; Honest Kills (n &gt;= 20, Paired Flips + Exact McNemar p)</text>\n\
         <line x1=\"{zero_x:.1}\" y1=\"86\" x2=\"{zero_x:.1}\" y2=\"{}\" stroke=\"#475569\" stroke-dasharray=\"4 3\"/>\n",
        height - 1,
        height - 34
    );

    for &tick in &[-50.0f64, -25.0, 0.0, 25.0, 50.0, 75.0, 100.0] {
        let tx = map_x(tick);
        svg.push_str(&format!(
            "<text x=\"{tx:.1}\" y=\"82\" text-anchor=\"middle\" fill=\"#8E97A8\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"9.5\">{:+.0}pp</text>\n",
            tick
        ));
    }

    for (i, s) in rows.iter().enumerate() {
        let y = 98 + i * row_h;
        let cy = (y + 10) as f64;
        let d = s.best_delta_pp.unwrap_or(0.0);
        let lo = s.best_ci90_low.unwrap_or(d);
        let hi = s.best_ci90_high.unwrap_or(d);
        let px = map_x(d);
        let plo = map_x(lo);
        let phi = map_x(hi);
        let color = if d >= 0.0 { "#10B981" } else { "#EF4444" };
        let short_id: String = s.id.chars().take(36).collect();
        let p_val = s.best_mcnemar_p.unwrap_or(1.0);
        let p_str = if p_val < 0.0001 {
            format!("p={p_val:.1e}")
        } else {
            format!("p={p_val:.4}")
        };
        svg.push_str(&format!(
            "<text x=\"28\" y=\"{}\" fill=\"#E2E8F0\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10.5\">{}</text>\n\
             <line x1=\"{plo:.1}\" y1=\"{cy:.1}\" x2=\"{phi:.1}\" y2=\"{cy:.1}\" stroke=\"{color}\" stroke-width=\"2.2\" opacity=\"0.85\"/>\n\
             <circle cx=\"{px:.1}\" cy=\"{cy:.1}\" r=\"4.5\" fill=\"{color}\"/>\n\
             <text x=\"852\" y=\"{}\" fill=\"{color}\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"10\">{:+.1}pp (+{}/-{}, n={}, {p_str})</text>\n",
            y + 14,
            xml_escape(&short_id),
            y + 14,
            d,
            s.best_n01,
            s.best_n10,
            s.primary_n_items
        ));
    }

    svg.push_str(&format!(
        "<text x=\"28\" y=\"{}\" fill=\"#64748B\" font-family=\"JetBrains Mono,Consolas,monospace\" font-size=\"9.5\">Includes both public benchmarks and custom stress suites; see README Provenance Tiers and registry/receipts/ for per-item logs.</text>\n</svg>\n",
        height - 12
    ));
    svg
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_replacement_rejects_duplicate_and_reversed_markers() {
        let dup = format!("{AUTO_STATS_START}\na\n{AUTO_STATS_START}\n{AUTO_STATS_END}");
        assert!(replace_marker_block(&dup, AUTO_STATS_START, AUTO_STATS_END, "x").is_err());

        let rev = format!("{AUTO_STATS_END}\na\n{AUTO_STATS_START}");
        assert!(replace_marker_block(&rev, AUTO_STATS_START, AUTO_STATS_END, "x").is_err());

        let ok = format!("head\n{AUTO_STATS_START}\nold\n{AUTO_STATS_END}\ntail");
        let rep = replace_marker_block(&ok, AUTO_STATS_START, AUTO_STATS_END, "new").unwrap();
        assert_eq!(rep, format!("head\n{AUTO_STATS_START}\nnew\n{AUTO_STATS_END}\ntail"));
    }

    #[test]
    fn readme_auto_blocks_stay_plain_and_docs_have_no_mojibake() {
        let (loaded, report) = crate::registry::validate_and_load(Path::new(".")).unwrap();
        assert!(report.is_ok());
        let a = render_publication_artifacts(&loaded.hub);
        for block in [&a.auto_stats_markdown, &a.auto_limits_markdown] {
            assert!(block.is_ascii(), "README auto block must be ASCII:\n{block}");
            assert!(
                block.lines().all(|l| l.len() <= 240),
                "README auto block line too long"
            );
            for banned in ["WILD-", "BLOCK", "Zombie", "Champion", "proxy-executable"] {
                assert!(
                    !block.contains(banned),
                    "README auto block contains banned jargon '{banned}'"
                );
            }
        }
        assert!(
            a.auto_maturity_markdown.is_ascii()
                && a.auto_mechanisms_markdown.is_ascii()
                && a.auto_kills_markdown.is_ascii(),
            "docs auto blocks must remain pure ASCII"
        );
        for rel in [
            "README.md",
            "AGENTS.md",
            "CONTRIBUTING.md",
            "CREDITS.md",
            "docs/hosted-providers.md",
            "docs/how-it-works.md",
            "docs/benchmarks.md",
            "docs/configuration.md",
            "docs/architecture.md",
        ] {
            let p = Path::new(rel);
            if p.exists() {
                let text = fs::read_to_string(p).unwrap();
                for bad in ["Ã", "â€", "Â·", "Âµ", "â†", "â‰"] {
                    assert!(
                        !text.contains(bad),
                        "{rel} contains UTF-8 mojibake sequence '{bad}'"
                    );
                }
                assert!(
                    !text.contains("running!)"),
                    "{rel} contains stale in-progress placeholder 'running!)'"
                );
            }
        }
        let readme = fs::read_to_string("README.md").unwrap();
        assert!(
            readme.contains("https://zreich.github.io/localdyno/"),
            "README.md must link prominently to the live Hub HTML"
        );
        assert!(
            readme.contains("docs/hosted-providers.md"),
            "README.md must link to docs/hosted-providers.md"
        );
        assert!(
            !readme.contains("30 mechanisms are compiled"),
            "README.md must not carry stale hardcoded mechanism counts"
        );
    }
}
