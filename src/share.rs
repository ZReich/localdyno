//! Shareable Dyno Card: a self-contained 800x420 SVG (no external fonts or images) summarising one
//! strategy's verified evidence. Served by `localdyno share` and `GET /dyno/card/:id`.

use crate::privacy;
use crate::registry::{LoadedRegistry, StrategySummary, VerifiedReceiptRecord};
use crate::schema::{ComputedReceiptStats, Receipt, TypedMeasurement, Verdict};
use crate::stats::compute_receipt_stats;
use anyhow::{anyhow, Context, Result};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

const WIDTH: f64 = 800.0;
const MARGIN: f64 = 32.0;
const RIGHT: f64 = WIDTH - MARGIN;

const SANS: &str = "'Segoe UI','Helvetica Neue',Helvetica,Arial,sans-serif";
const MONO: &str = "'Cascadia Mono','SF Mono',Consolas,'Courier New',monospace";

const INK: &str = "#f6efe7";
const MUTED: &str = "#a8978a";
const DIM: &str = "#6f625a";
const COPPER: &str = "#ffb86b";
const GOOD: &str = "#5ee0a0";
const BAD: &str = "#ff7a6b";
const AMBER: &str = "#f5c15b";
const NEUTRAL: &str = "#b9aca1";
const ZOMBIE: &str = "#b7e36a";

/// Resolves `target` (a registered strategy id, or a path to a receipt JSON) and renders its card.
/// Returns `(strategy_id, svg)`.
pub fn card_for_target(registry: &LoadedRegistry, target: &str) -> Result<(String, String)> {
    let find = |id: &str| registry.hub.strategies.iter().find(|s| s.id == id);
    let path = Path::new(target);
    if !path.is_file() {
        let summary = find(target).ok_or_else(|| {
            anyhow!("'{target}' is neither a registered strategy id nor a receipt file (see `localdyno slots`)")
        })?;
        return Ok((
            summary.id.clone(),
            render_dyno_card(summary, summary.receipts.first()),
        ));
    }

    let raw = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let receipt: Receipt =
        serde_json::from_str(&raw).with_context(|| format!("invalid receipt JSON in {target}"))?;
    let summary = find(&receipt.strategy_id).ok_or_else(|| {
        anyhow!(
            "receipt references strategy '{}' which is not in the registry",
            receipt.strategy_id
        )
    })?;
    let (lab_ids, is_dual_rig) =
        crate::registry::canonical_lab_ids_for_model(&receipt.fingerprint.model_id);
    let record = VerifiedReceiptRecord {
        // File name only: the card and JSON output must never echo a local directory.
        file: path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        computed: compute_receipt_stats(&receipt, Some(&summary.manifest)),
        receipt,
        lab_ids,
        is_dual_rig,
    };
    Ok((summary.id.clone(), render_dyno_card(summary, Some(&record))))
}

/// Renders the Obsidian & Molten-Copper Dyno Card for `summary`, using `record` as its evidence.
pub fn render_dyno_card(summary: &StrategySummary, record: Option<&VerifiedReceiptRecord>) -> String {
    let stats = record.map(|r| &r.computed);
    let verdict = stats.map(|s| &s.verdict).unwrap_or(&summary.verdict);
    let mut svg = String::with_capacity(8 * 1024);

    svg.push_str(concat!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="800" height="420" viewBox="0 0 800 420" role="img">"##,
        r##"<defs>"##,
        r##"<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1a1411"/><stop offset="0.55" stop-color="#0f0d0e"/><stop offset="1" stop-color="#09090b"/></linearGradient>"##,
        r##"<linearGradient id="copper" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ffc98a"/><stop offset="0.5" stop-color="#e8823f"/><stop offset="1" stop-color="#a8481f"/></linearGradient>"##,
        r##"<radialGradient id="glow" cx="0.86" cy="0.08" r="0.75"><stop offset="0" stop-color="#e8823f" stop-opacity="0.22"/><stop offset="1" stop-color="#e8823f" stop-opacity="0"/></radialGradient>"##,
        r##"<clipPath id="card"><rect width="800" height="420" rx="20"/></clipPath>"##,
        r##"</defs>"##,
        r##"<g clip-path="url(#card)">"##,
        r##"<rect width="800" height="420" fill="url(#bg)"/>"##,
        r##"<rect width="800" height="420" fill="url(#glow)"/>"##,
        r##"<path d="M-10 404 C 190 392, 430 322, 810 92" fill="none" stroke="url(#copper)" stroke-width="2" opacity="0.13"/>"##,
        r##"<path d="M-10 372 C 220 330, 470 300, 810 250" fill="none" stroke="url(#copper)" stroke-width="1.2" opacity="0.08"/>"##,
        r##"</g>"##,
        r##"<rect x="0.75" y="0.75" width="798.5" height="418.5" rx="19.25" fill="none" stroke="url(#copper)" stroke-width="1.5" opacity="0.85"/>"##,
    ));
    let _ = write!(
        svg,
        "<title>{}</title>",
        esc(&format!("LocalDyno Dyno Card: {}", truncate(&summary.title, 90)))
    );

    emblem(&mut svg);
    header_badges(&mut svg, summary, verdict, stats);
    title_block(&mut svg, summary);
    slot_chips(&mut svg, summary);
    match stats {
        Some(s) => {
            accuracy_block(&mut svg, s);
            stat_rows(&mut svg, s);
            flips_block(&mut svg, s);
        }
        None => text(
            &mut svg,
            MARGIN,
            246.0,
            "NO PAIRED RECEIPT YET",
            &format!(r#"font-family="{SANS}" font-size="26" font-weight="700" fill="{DIM}" letter-spacing="2""#),
        ),
    }
    footer(&mut svg, summary, record);
    svg.push_str("</svg>\n");
    svg
}

fn emblem(svg: &mut String) {
    let _ = write!(
        svg,
        concat!(
            r##"<g transform="translate(32,24)">"##,
            r##"<rect width="34" height="34" rx="9" fill="#1c1512" stroke="url(#copper)" stroke-width="1.2"/>"##,
            r##"<path d="M7 23 A10 10 0 0 1 27 23" fill="none" stroke="url(#copper)" stroke-width="2.6" stroke-linecap="round"/>"##,
            r##"<line x1="17" y1="22" x2="23.6" y2="12.4" stroke="#ffe6cc" stroke-width="2" stroke-linecap="round"/>"##,
            r##"<circle cx="17" cy="22" r="2.4" fill="#ffb86b"/>"##,
            r##"</g>"##,
            r##"<text x="78" y="41" font-family="{sans}" font-size="15" font-weight="700" letter-spacing="3" fill="{ink}">LOCALDYNO</text>"##,
            r##"<text x="78" y="56" font-family="{sans}" font-size="9" font-weight="600" letter-spacing="2.4" fill="{muted}">DYNO CARD</text>"##,
        ),
        sans = SANS,
        ink = INK,
        muted = MUTED,
    );
}

/// Verdict / Champion / Zombie / Provisional pills, laid out right-to-left along the header.
fn header_badges(
    svg: &mut String,
    summary: &StrategySummary,
    verdict: &Verdict,
    stats: Option<&ComputedReceiptStats>,
) {
    let (verdict_label, verdict_color) = match verdict {
        Verdict::VerifiedWin => ("VERIFIED WIN", GOOD),
        Verdict::DomainSplit => ("DOMAIN SPLIT", AMBER),
        Verdict::Saturated => ("SATURATED", NEUTRAL),
        Verdict::HonestKill => ("HONEST KILL", BAD),
        Verdict::ControlRejected => ("CONTROL REJECTED", BAD),
        Verdict::Inconclusive => ("INCONCLUSIVE", NEUTRAL),
    };
    let mut x = RIGHT;
    if summary.is_zombie_synergy {
        x -= pill(svg, x, 30.0, "ZOMBIE SYNERGY", PillStyle::Outline(ZOMBIE)) + 6.0;
    }
    if summary.is_champion {
        x -= pill(svg, x, 30.0, "CHAMPION", PillStyle::Copper) + 6.0;
    }
    if let Some(stage_pill) = pipeline_stage_pill(&summary.id) {
        x -= pill(svg, x, 30.0, stage_pill, PillStyle::Outline(COPPER)) + 6.0;
    }
    x -= pill(svg, x, 30.0, verdict_label, PillStyle::Outline(verdict_color)) + 6.0;
    if stats.map(|s| s.provisional).unwrap_or(false) {
        pill(svg, x, 30.0, "PROVISIONAL", PillStyle::Dashed(AMBER));
    }
}

fn pipeline_stage_pill(strategy_id: &str) -> Option<&'static str> {
    let id = strategy_id.to_ascii_lowercase();
    if id.contains("z93") {
        Some("STAGE 1 · PREFIX")
    } else if id.contains("z65") || id.contains("z72") || id.contains("z92") {
        Some("STAGE 2 · MEMORY")
    } else if id.contains("z57b") || id.contains("z74b") || id.contains("z79") || id.contains("z82") {
        Some("STAGE 3 · DECODE")
    } else if id.contains("z89") || id.contains("z71") {
        Some("STAGE 4 · COMPILER")
    } else {
        None
    }
}

fn title_block(svg: &mut String, summary: &StrategySummary) {
    text(
        svg,
        MARGIN,
        104.0,
        &fit_text(&summary.title, 22.0, RIGHT - MARGIN),
        &format!(r#"font-family="{SANS}" font-size="22" font-weight="700" fill="{INK}""#),
    );
    text(
        svg,
        MARGIN,
        126.0,
        &format!("{} · v{}", truncate(&summary.id, 64), truncate(&summary.version, 16)),
        &format!(r#"font-family="{MONO}" font-size="12" fill="{COPPER}""#),
    );
}

/// The 4-axis slot as labelled chips, wrapping to a second row if they would overflow the card.
fn slot_chips(svg: &mut String, summary: &StrategySummary) {
    let slot = &summary.slot;
    let axes = [
        ("LAYER", slot.layer.to_string()),
        ("MODEL", slot.model_class.to_string()),
        ("DOMAIN", slot.task_domain.to_string()),
        ("TIER", slot.compute_tier.to_string()),
    ];
    let (mut x, mut y) = (MARGIN, 140.0);
    for (label, value) in axes {
        let width = label.len() as f64 * 6.4 + value.len() as f64 * 6.7 + 28.0;
        if x + width > RIGHT {
            x = MARGIN;
            y += 26.0;
        }
        let _ = write!(
            svg,
            concat!(
                r##"<rect x="{x:.1}" y="{y:.1}" width="{w:.1}" height="22" rx="6" fill="#ffffff" fill-opacity="0.04" stroke="#ffffff" stroke-opacity="0.10"/>"##,
                r##"<text x="{tx:.1}" y="{ty:.1}" font-family="{sans}" font-size="9" font-weight="700" letter-spacing="1.2" fill="{dim}">{label}"##,
                r##"<tspan dx="7" font-family="{mono}" font-size="11" font-weight="400" letter-spacing="0" fill="{ink}">{value}</tspan></text>"##,
            ),
            x = x,
            y = y,
            w = width,
            tx = x + 10.0,
            ty = y + 15.0,
            sans = SANS,
            mono = MONO,
            dim = MUTED,
            ink = INK,
            label = label,
            value = esc(&value),
        );
        x += width + 8.0;
    }
}

fn accuracy_block(svg: &mut String, s: &ComputedReceiptStats) {
    label(svg, MARGIN, 200.0, "CANDIDATE ACCURACY");
    text(
        svg,
        MARGIN - 3.0,
        262.0,
        &format!("{:.1}%", s.candidate_acc * 100.0),
        &format!(r#"font-family="{SANS}" font-size="64" font-weight="800" letter-spacing="-1.5" fill="{INK}""#),
    );
    let delta_color = if s.delta_pp > 0.05 {
        GOOD
    } else if s.delta_pp < -0.05 {
        BAD
    } else {
        NEUTRAL
    };
    let _ = write!(
        svg,
        concat!(
            r##"<text x="{x}" y="290" font-family="{sans}" font-size="22" font-weight="700" fill="{color}">{delta} pp"##,
            r##"<tspan dx="10" font-size="12" font-weight="400" fill="{muted}">vs {base:.1}% ({comp})</tspan></text>"##,
        ),
        x = MARGIN,
        sans = SANS,
        color = delta_color,
        delta = signed_delta(s.delta_pp),
        muted = MUTED,
        base = s.baseline_acc * 100.0,
        comp = esc(&truncate(&s.baseline_label, 14)),
    );
    // Crisp paired Before -> After dumbbell track on shared 0-100% scale
    let track_x = MARGIN;
    let track_w = 256.0;
    let track_y = 313.0;
    let bx = track_x + (s.baseline_acc.clamp(0.0, 1.0) * track_w);
    let cx = track_x + (s.candidate_acc.clamp(0.0, 1.0) * track_w);
    let (seg_x, seg_w) = if cx >= bx {
        (bx, (cx - bx).max(1.5))
    } else {
        (cx, (bx - cx).max(1.5))
    };
    let _ = write!(
        svg,
        concat!(
            r##"<rect x="{tx}" y="{ty}" width="{tw}" height="5" rx="2.5" fill="#ffffff" fill-opacity="0.09"/>"##,
            r##"<rect x="{sx:.1}" y="{ty}" width="{sw:.1}" height="5" rx="2.5" fill="{color}" opacity="0.88"/>"##,
            r##"<circle cx="{bx:.1}" cy="{cy:.1}" r="4.5" fill="#171412" stroke="{muted}" stroke-width="2"/>"##,
            r##"<circle cx="{cx:.1}" cy="{cy:.1}" r="5.5" fill="{color}" stroke="#09090b" stroke-width="1.5"/>"##,
            r##"<text x="{tx}" y="{ly:.1}" font-family="{mono}" font-size="9.5" fill="{dim}">0%</text>"##,
            r##"<text x="{mx:.1}" y="{ly:.1}" text-anchor="middle" font-family="{mono}" font-size="9.5" fill="{dim}">50%</text>"##,
            r##"<text x="{rx:.1}" y="{ly:.1}" text-anchor="end" font-family="{mono}" font-size="9.5" fill="{dim}">100%</text>"##,
        ),
        tx = track_x,
        ty = track_y,
        tw = track_w,
        sx = seg_x,
        sw = seg_w,
        color = delta_color,
        bx = bx,
        cx = cx,
        cy = track_y + 2.5,
        muted = MUTED,
        ly = track_y + 18.0,
        mx = track_x + track_w * 0.5,
        rx = track_x + track_w,
        mono = MONO,
        dim = DIM,
    );
}

/// `+6.1` / `-3.4` / `+0.0`: the signed accuracy delta exactly as the card prints it.
pub fn signed_delta(delta_pp: f64) -> String {
    format!("{:+.1}", if delta_pp.abs() < 0.05 { 0.0 } else { delta_pp })
}

fn stat_rows(svg: &mut String, s: &ComputedReceiptStats) {
    let p_value = match s.multiplicity_adjusted_p {
        Some(adj) => format!("{} (adj {})", fmt_p(s.mcnemar_p), fmt_p(adj)),
        None => fmt_p(s.mcnemar_p),
    };
    let wall_str = s
        .wall_ratio
        .map(|w| format!("{w:.2}×"))
        .unwrap_or_else(|| "—".to_string());
    let rows = [
        (
            "90% DELTA CI",
            format!("[{:+.1}, {:+.1} pp]", s.paired_delta_ci90_low, s.paired_delta_ci90_high),
        ),
        ("McNEMAR p", p_value),
        ("PAIRED ITEMS", format!("n = {}", s.n_items)),
        ("COST · WALL", format!("{} · {}", cost_text(s), wall_str)),
    ];
    let (x0, x1) = (318.0, 556.0);
    for (i, (name, value)) in rows.iter().enumerate() {
        let y = 204.0 + i as f64 * 29.0;
        label(svg, x0, y, name);
        let _ = write!(
            svg,
            r##"<text x="{x1}" y="{y}" text-anchor="end" font-family="{MONO}" font-size="13.5" fill="{INK}">{}</text>"##,
            esc(value),
        );
        let _ = write!(
            svg,
            r##"<line x1="{x0}" y1="{ly}" x2="{x1}" y2="{ly}" stroke="#ffffff" stroke-opacity="0.07"/>"##,
            ly = y + 9.0,
        );
    }
}

/// Real typed cost: token ratio for proxy strategies, bit-width transition for quant / KV recipes.
fn cost_text(s: &ComputedReceiptStats) -> String {
    if s.cost_unit == "bpw" {
        if let Some(m) = s.measurements.iter().find(|m| m.unit == "bpw") {
            return format!("{} → {} bpw", fmt_num(m.baseline), fmt_num(m.candidate));
        }
    }
    if s.avg_baseline_tok <= 0.0 {
        return "n/a".to_string();
    }
    format!("{:.2}× tok", s.tok_ratio)
}

/// Diverging `+n01 / -n10` bar plus up to two typed measurements not already shown as the cost.
fn flips_block(svg: &mut String, s: &ComputedReceiptStats) {
    let (left, right) = (588.0, RIGHT);
    let center = (left + right) / 2.0;
    let half = (right - left) / 2.0;
    let scale = s.n01_improved.max(s.n10_regressed).max(1) as f64;
    let win_w = half * s.n01_improved as f64 / scale;
    let loss_w = half * s.n10_regressed as f64 / scale;

    label(svg, left, 200.0, "PAIRED FLIPS");
    let _ = write!(
        svg,
        concat!(
            r##"<text x="{left}" y="221" font-family="{sans}" font-size="13" font-weight="700" fill="{bad}">-{n10}<tspan dx="5" font-size="10" font-weight="400" fill="{muted}">regressed</tspan></text>"##,
            r##"<text x="{right}" y="221" text-anchor="end" font-family="{sans}" font-size="13" font-weight="700" fill="{good}"><tspan font-size="10" font-weight="400" fill="{muted}">improved</tspan><tspan dx="5">+{n01}</tspan></text>"##,
            r##"<rect x="{left}" y="229" width="{track_w}" height="14" rx="4" fill="#ffffff" fill-opacity="0.05"/>"##,
            r##"<rect x="{loss_x:.1}" y="229" width="{loss_w:.1}" height="14" rx="3" fill="{bad}"/>"##,
            r##"<rect x="{center}" y="229" width="{win_w:.1}" height="14" rx="3" fill="{good}"/>"##,
            r##"<rect x="{axis_x}" y="225" width="1.5" height="22" fill="{ink}"/>"##,
        ),
        left = left,
        right = right,
        sans = SANS,
        bad = BAD,
        good = GOOD,
        muted = MUTED,
        ink = INK,
        n10 = s.n10_regressed,
        n01 = s.n01_improved,
        track_w = right - left,
        loss_x = center - loss_w,
        loss_w = loss_w,
        center = center,
        win_w = win_w,
        axis_x = center - 0.75,
    );

    let extras = s
        .measurements
        .iter()
        .filter(|m| !(s.cost_unit == "bpw" && m.unit == "bpw"))
        .take(2);
    for (i, m) in extras.enumerate() {
        let y = 264.0 + i as f64 * 30.0;
        text(
            svg,
            left,
            y,
            &truncate(&m.label, 30).to_uppercase(),
            &format!(r#"font-family="{SANS}" font-size="9" font-weight="700" letter-spacing="0.5" fill="{MUTED}""#),
        );
        text(
            svg,
            left,
            y + 14.0,
            &measurement_text(m),
            &format!(r#"font-family="{MONO}" font-size="11.5" fill="{}""#, measurement_color(m)),
        );
    }
}

fn measurement_text(m: &TypedMeasurement) -> String {
    format!("{} → {} {}", fmt_num(m.baseline), fmt_num(m.candidate), m.unit)
}

fn measurement_color(m: &TypedMeasurement) -> &'static str {
    let improved = if m.lower_is_better {
        m.candidate < m.baseline
    } else {
        m.candidate > m.baseline
    };
    if improved {
        GOOD
    } else if m.candidate == m.baseline {
        INK
    } else {
        BAD
    }
}

fn footer(svg: &mut String, summary: &StrategySummary, record: Option<&VerifiedReceiptRecord>) {
    let _ = write!(
        svg,
        r##"<line x1="{MARGIN}" y1="322" x2="{RIGHT}" y2="322" stroke="url(#copper)" stroke-opacity="0.35"/>"##
    );
    let (model, rig) = match record {
        Some(r) => (
            privacy_safe(&r.receipt.fingerprint.model_id),
            privacy_safe(&r.receipt.fingerprint.hardware_chip),
        ),
        None => ("untested".to_string(), "untested".to_string()),
    };
    for (i, (name, value)) in [("MODEL", model), ("RIG", rig)].iter().enumerate() {
        let y = 345.0 + i as f64 * 18.0;
        label(svg, MARGIN, y, name);
        text(
            svg,
            MARGIN + 52.0,
            y,
            &truncate(value, 50),
            &format!(r#"font-family="{SANS}" font-size="12" fill="{INK}""#),
        );
    }

    if summary.reproduction_count == 0 {
        pill(svg, RIGHT, 330.0, "UNREPLICATED · SINGLE RIG", PillStyle::Dashed(COPPER));
    } else {
        pill(
            svg,
            RIGHT,
            330.0,
            &format!("REPRODUCED ×{}", summary.reproduction_count),
            PillStyle::Outline(GOOD),
        );
    }

    if let Some(author) = summary.authors.first() {
        let gh = privacy_safe(&author.github);
        let credit = match author.x_handle.as_deref() {
            Some(xh) if !xh.trim().is_empty() => {
                let clean_x = privacy_safe(xh.trim().trim_start_matches('@'));
                format!("@{gh} · on X @{clean_x}")
            }
            _ => format!("@{gh}"),
        };
        text(
            svg,
            RIGHT,
            364.0,
            &truncate(&credit, 38),
            &format!(r#"text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{MUTED}""#),
        );
    }

    let command = if summary.executable_in_proxy {
        format!("localdyno lab reproduce --endpoint <URL> --strategy {}", summary.id)
    } else {
        format!(
            "localdyno tune --upstream <URL>   # composes this {} layer into your stack",
            summary.slot.layer
        )
    };
    let _ = write!(
        svg,
        concat!(
            r##"<rect x="{x}" y="374" width="{w}" height="28" rx="7" fill="#000000" fill-opacity="0.42" stroke="url(#copper)" stroke-opacity="0.45"/>"##,
            r##"<text x="{tx}" y="392.5" font-family="{mono}" font-size="11.5" fill="{ink}"><tspan fill="{copper}">$ </tspan>{cmd}</text>"##,
        ),
        x = MARGIN,
        w = RIGHT - MARGIN,
        tx = MARGIN + 12.0,
        mono = MONO,
        ink = INK,
        copper = COPPER,
        cmd = esc(&truncate(&command, 100)),
    );
}

enum PillStyle {
    Outline(&'static str),
    Dashed(&'static str),
    Copper,
}

/// Draws a pill whose right edge sits at `right`; returns its width so callers can stack leftwards.
fn pill(svg: &mut String, right: f64, y: f64, caption: &str, style: PillStyle) -> f64 {
    let width = caption.chars().count() as f64 * 7.0 + 20.0;
    let x = right - width;
    let (rect_paint, text_fill) = match style {
        PillStyle::Outline(c) => (
            format!(r#"fill="{c}" fill-opacity="0.12" stroke="{c}" stroke-opacity="0.9""#),
            c,
        ),
        PillStyle::Dashed(c) => (
            format!(r#"fill="{c}" fill-opacity="0.06" stroke="{c}" stroke-dasharray="4 3""#),
            c,
        ),
        PillStyle::Copper => (r#"fill="url(#copper)""#.to_string(), "#1a0f08"),
    };
    let _ = write!(
        svg,
        concat!(
            r##"<rect x="{x:.1}" y="{y}" width="{w:.1}" height="22" rx="11" {paint}/>"##,
            r##"<text x="{cx:.1}" y="{ty}" text-anchor="middle" font-family="{sans}" font-size="10" font-weight="700" letter-spacing="0.8" fill="{fill}">{caption}</text>"##,
        ),
        x = x,
        y = y,
        w = width,
        paint = rect_paint,
        cx = x + width / 2.0,
        ty = y + 14.8,
        sans = SANS,
        fill = text_fill,
        caption = esc(caption),
    );
    width
}

fn label(svg: &mut String, x: f64, y: f64, caption: &str) {
    text(
        svg,
        x,
        y,
        caption,
        &format!(r#"font-family="{SANS}" font-size="9.5" font-weight="700" letter-spacing="1.4" fill="{MUTED}""#),
    );
}

fn text(svg: &mut String, x: f64, y: f64, content: &str, attrs: &str) {
    let _ = write!(svg, r#"<text x="{x}" y="{y}" {attrs}>{}</text>"#, esc(content));
}

fn esc(raw: &str) -> String {
    raw.chars()
        .filter(|c| !c.is_control())
        .fold(String::with_capacity(raw.len()), |mut out, c| {
            match c {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '"' => out.push_str("&quot;"),
                '\'' => out.push_str("&#39;"),
                other => out.push(other),
            }
            out
        })
}

fn truncate(raw: &str, max_chars: usize) -> String {
    if raw.chars().count() <= max_chars {
        return raw.to_string();
    }
    let kept: String = raw.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{}…", kept.trim_end())
}

/// Truncates `raw` so it fits `max_px` at `font_px` in a bold sans face, using per-class glyph widths
/// (the card cannot measure text, and a caps-heavy title is far wider than a lowercase one).
fn fit_text(raw: &str, font_px: f64, max_px: f64) -> String {
    let em = |c: char| match c {
        'A'..='Z' => 0.68,
        'a'..='z' => 0.55,
        '0'..='9' => 0.58,
        ' ' => 0.28,
        _ => 0.40,
    };
    let budget = max_px / font_px;
    let mut used = 0.0;
    for (kept, c) in raw.chars().enumerate() {
        used += em(c);
        if used > budget {
            return truncate(raw, kept);
        }
    }
    raw.to_string()
}

/// Model / rig strings are echoed onto a public image, so anything tripping the privacy gate is withheld.
fn privacy_safe(raw: &str) -> String {
    if privacy::scan_text(raw).is_empty() {
        raw.to_string()
    } else {
        "[redacted]".to_string()
    }
}

fn fmt_p(p: f64) -> String {
    if p < 0.0001 {
        "<0.0001".to_string()
    } else {
        format!("{p:.4}")
    }
}

/// Shortest faithful rendering of a measured value (`2`, `1.75`, `0.001789`, `133.6`).
fn fmt_num(v: f64) -> String {
    format!("{v}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::validate_and_load;

    fn registry() -> LoadedRegistry {
        validate_and_load(Path::new(env!("CARGO_MANIFEST_DIR")))
            .expect("registry loads")
            .0
    }

    #[test]
    fn wild_a6_card_shows_title_delta_and_evidence() {
        let reg = registry();
        let (id, svg) = card_for_target(&reg, "wild-a6-ortho-triad").unwrap();
        let summary = reg.hub.strategies.iter().find(|s| s.id == id).unwrap();
        let stats = &summary.receipts[0].computed;

        assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains(r#"width="800" height="420""#));
        assert!(svg.contains("WILD-A6"));
        assert_eq!(signed_delta(stats.delta_pp), "+6.1");
        assert!(svg.contains("+6.1 pp"));
        assert!(svg.contains(&format!("n = {}", stats.n_items)));
        assert!(svg.contains(&format!("+{}", stats.n01_improved)));
        assert!(svg.contains(&format!("-{}", stats.n10_regressed)));
        assert!(svg.contains("90% DELTA CI") && svg.contains("McNEMAR p") && svg.contains("COST · WALL"));
        assert!(svg.contains("<circle") && svg.contains("vs "));
        assert!(svg.contains("localdyno lab reproduce --endpoint &lt;URL&gt; --strategy wild-a6-ortho-triad"));
        assert!(svg.contains("CHAMPION") == summary.is_champion);
        // Self-contained: no external fetches of any kind.
        assert!(!svg.contains("href") && !svg.contains("<image") && !svg.contains("@import"));
    }

    #[test]
    fn unreplicated_strategies_carry_the_single_rig_watermark() {
        let reg = registry();
        for summary in &reg.hub.strategies {
            let svg = render_dyno_card(summary, summary.receipts.first());
            assert_eq!(
                svg.contains("UNREPLICATED · SINGLE RIG"),
                summary.reproduction_count == 0,
                "{}",
                summary.id
            );
            assert_eq!(svg.contains("REPRODUCED ×"), summary.reproduction_count > 0);
            assert!(privacy::scan_text(&svg).is_empty(), "{} leaks", summary.id);
        }
    }

    #[test]
    fn bit_width_recipes_show_bpw_cost_never_tokens() {
        let reg = registry();
        let (_, svg) = card_for_target(&reg, "exp-165-needle-triad-zombie-win").unwrap();
        assert!(svg.contains("2 → 1.75 bpw"), "{svg}");
        assert!(svg.contains("0.001819 → 0.001789 kld"));
        assert!(!svg.contains("× tok"));
        assert!(svg.contains("ZOMBIE SYNERGY"));
    }

    #[test]
    fn hostile_text_is_escaped_truncated_and_redacted() {
        let reg = registry();
        let mut summary = reg.hub.strategies[0].clone();
        summary.title = format!("<script>alert(1)</script> & \"quotes\" {}", "x".repeat(200));
        let mut record = summary.receipts.first().cloned().expect("has a receipt");
        record.receipt.fingerprint.hardware_chip = format!("rig at 192.168.{}.{}", 1, 20);
        let svg = render_dyno_card(&summary, Some(&record));
        assert!(!svg.contains("<script>"));
        assert!(svg.contains("&lt;script&gt;"));
        assert!(svg.contains("[redacted]"));
        assert!(!svg.contains(&"x".repeat(80)));
    }

    #[test]
    fn titles_are_fitted_by_estimated_width_not_character_count() {
        assert_eq!(fit_text("short title", 22.0, 736.0), "short title");
        let caps = fit_text(&"W".repeat(100), 22.0, 736.0);
        let lower = fit_text(&"i".repeat(100), 22.0, 736.0);
        assert!(caps.ends_with('…') && lower.ends_with('…'));
        assert!(caps.chars().count() < lower.chars().count());
        assert!(caps.chars().count() <= 49, "caps title must stay inside the 736px text column");
    }

    #[test]
    fn unknown_targets_are_rejected() {
        assert!(card_for_target(&registry(), "no-such-strategy").is_err());
    }
}
