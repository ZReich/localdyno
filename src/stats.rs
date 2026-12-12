use crate::schema::{
    ComputedReceiptStats, DomainStat, PairedItem, Receipt, StrategyManifest, SummaryMetrics,
    TypedMeasurement, Verdict, VerificationLevel,
};
use std::collections::BTreeMap;

/// Lanczos approximation to ln(Gamma(z)) for positive real z (accurate to ~15 digits).
fn lgamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let g = 7.0;
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + g + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

/// Exact two-sided McNemar p-value via binomial tail sum in log-space.
pub fn exact_mcnemar_p(n01: usize, n10: usize) -> f64 {
    let n = n01 + n10;
    if n == 0 {
        return 1.0;
    }
    let k = n01.min(n10);
    let ln_n_fact = lgamma((n + 1) as f64);
    let n_ln2 = (n as f64) * std::f64::consts::LN_2;
    let mut tail = 0.0;
    for i in 0..=k {
        let ln_c = ln_n_fact - lgamma((i + 1) as f64) - lgamma((n - i + 1) as f64);
        tail += (ln_c - n_ln2).exp();
    }
    (2.0 * tail).min(1.0)
}

/// Wilson score 95% confidence interval for a binomial proportion `ok / n`.
pub fn wilson_ci_95(ok: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let z = 1.959963984540054;
    let z2 = z * z;
    let nf = n as f64;
    let p = (ok as f64) / nf;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) / nf) + z2 / (4.0 * nf * nf)).sqrt();
    ((center - half).max(0.0), (center + half).min(1.0))
}

/// Calibrated 90% paired confidence interval on `delta_pp = (n01 - n10) / n * 100`.
/// Uses Agresti-Min (+1/+1) discordant pseudocounts (`n' = n + 2`) so sparse discordances
/// (including `0/0` flips at `n = 12`) preserve >= 90% coverage while staying sharp at larger `n`.
pub fn paired_delta_ci90(n01: usize, n10: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let nf = (n as f64) + 2.0;
    let p01 = ((n01 as f64) + 1.0) / nf;
    let p10 = ((n10 as f64) + 1.0) / nf;
    let d = p01 - p10;
    let var_d = ((p01 + p10) - d * d).max(1.0 / (nf * nf));
    let se = (var_d / nf).sqrt();
    let z90 = 1.6448536269514722;
    let lo = ((d - z90 * se) * 100.0).clamp(-100.0, 100.0);
    let hi = ((d + z90 * se) * 100.0).clamp(-100.0, 100.0);
    (lo, hi)
}

/// Human-readable comparator label derived strictly from `benchmark.baseline_arm`.
/// Never overwrites stock-baseline paired stats with `parent_comparator` (which applies only to `parent_*` fields),
/// and never mislabels non-stock arms like `wild_p1_baseline` as "Stock".
pub fn format_baseline_label(baseline_arm: &str) -> String {
    let raw = baseline_arm.trim();
    if raw.is_empty() {
        return "Stock".to_string();
    }
    let lower = raw.to_ascii_lowercase();
    let references_named_strategy = lower.contains("wild_")
        || lower.contains("wild-")
        || lower.contains("exp_")
        || lower.contains("exp-")
        || lower.contains("stack_")
        || lower.contains("stack-");
    if !references_named_strategy
        && (lower == "stock"
            || lower == "baseline"
            || lower == "default"
            || lower == "raw"
            || lower == "direct"
            || lower == "single"
            || lower == "std_chat"
            || lower.starts_with("stock_")
            || lower.starts_with("stock-")
            || lower.starts_with("single_")
            || lower.starts_with("single-")
            || lower.starts_with("std_")
            || lower.starts_with("verbose_")
            || lower.starts_with("baseline_")
            || lower.starts_with("unmodified")
            || lower.starts_with("standard")
            || lower.starts_with("bare_")
            || lower.contains("stock_baseline")
            || lower.contains("single_pass")
            || lower.contains("single_low")
            || lower.contains("single_high")
            || lower.contains("single_med")
            || lower.contains("greedy")
            || lower.contains("bf16")
            || lower.contains("fp8")
            || lower.contains("exl3"))
    {
        return "Stock".to_string();
    }
    // Pretty-print named strategy comparators like `wild_p1_baseline` -> `WILD-P1`
    let stripped = lower
        .strip_suffix("_baseline")
        .or_else(|| lower.strip_suffix("-baseline"))
        .unwrap_or(&lower);
    if stripped.starts_with("wild_") || stripped.starts_with("exp_") {
        return stripped.to_ascii_uppercase().replace('_', "-");
    }
    raw.to_string()
}

/// Raw paired counts gathered from either item-level evidence or a legacy summary block.
struct Tally {
    n: usize,
    baseline_ok: usize,
    candidate_ok: usize,
    n01: usize,
    n10: usize,
    avg_baseline_tok: f64,
    avg_candidate_tok: f64,
    baseline_trunc_pct: f64,
    candidate_trunc_pct: f64,
    has_wall_timing: bool,
    avg_baseline_ms: Option<f64>,
    avg_candidate_ms: Option<f64>,
    wall_ratio: Option<f64>,
    avg_tool_ready_ms: Option<f64>,
    infra_error_count: usize,
    /// Some graded item has baseline tokens but no candidate tokens (and no `candidate_cache_hit`):
    /// the candidate side of the token comparison is missing, not free.
    candidate_tok_missing: bool,
    /// At least one non-infra item explicitly attested a `0`-token local cache hit.
    any_candidate_cache_hit: bool,
    domain_breakdown: Vec<DomainStat>,
}

fn tally_legacy_summary(s: &SummaryMetrics) -> Tally {
    Tally {
        n: s.n_items,
        baseline_ok: s.baseline_correct,
        candidate_ok: s.candidate_correct,
        n01: s.n01_improved,
        n10: s.n10_regressed,
        avg_baseline_tok: s.avg_baseline_tok,
        avg_candidate_tok: s.avg_candidate_tok,
        baseline_trunc_pct: s.baseline_trunc_pct,
        candidate_trunc_pct: s.candidate_trunc_pct,
        has_wall_timing: false,
        avg_baseline_ms: None,
        avg_candidate_ms: None,
        wall_ratio: None,
        avg_tool_ready_ms: None,
        infra_error_count: 0,
        candidate_tok_missing: false,
        any_candidate_cache_hit: false,
        domain_breakdown: Vec::new(),
    }
}

/// Items flagged `infra_error` stay in every denominator but never count as a pass, fail, or flip:
/// a grader that could not run says nothing about the model.
fn tally_items(items: &[PairedItem]) -> Tally {
    let n = items.len();
    let mut t = Tally {
        n,
        baseline_ok: 0,
        candidate_ok: 0,
        n01: 0,
        n10: 0,
        avg_baseline_tok: 0.0,
        avg_candidate_tok: 0.0,
        baseline_trunc_pct: 0.0,
        candidate_trunc_pct: 0.0,
        has_wall_timing: false,
        avg_baseline_ms: None,
        avg_candidate_ms: None,
        wall_ratio: None,
        avg_tool_ready_ms: None,
        infra_error_count: 0,
        candidate_tok_missing: false,
        any_candidate_cache_hit: false,
        domain_breakdown: Vec::new(),
    };
    let mut sum_b_tok = 0u64;
    let mut sum_c_tok = 0u64;
    let mut b_trunc = 0usize;
    let mut c_trunc = 0usize;
    let mut sum_b_ms = 0u128;
    let mut sum_c_ms = 0u128;
    let mut timed_items = 0usize;
    let mut non_infra_items = 0usize;
    let mut sum_tool_ready_ms = 0u128;
    let mut tool_ready_count = 0usize;
    let mut domains: BTreeMap<String, DomainStat> = BTreeMap::new();

    for it in items {
        sum_b_tok += it.baseline_tok as u64;
        sum_c_tok += it.candidate_tok as u64;
        b_trunc += it.baseline_trunc as usize;
        c_trunc += it.candidate_trunc as usize;

        let dom = domains.entry(it.domain.clone()).or_insert_with(|| DomainStat {
            domain: it.domain.clone(),
            n_items: 0,
            baseline_ok: 0,
            candidate_ok: 0,
            delta_pp: 0.0,
            n01: 0,
            n10: 0,
        });
        dom.n_items += 1;
        if it.infra_error {
            t.infra_error_count += 1;
            continue;
        }
        non_infra_items += 1;
        if it.candidate_cache_hit {
            t.any_candidate_cache_hit = true;
        }
        if it.baseline_tok > 0 && it.candidate_tok == 0 && !it.candidate_cache_hit {
            t.candidate_tok_missing = true;
        }
        if it.baseline_ms > 0 && (it.candidate_ms > 0 || it.candidate_cache_hit) {
            sum_b_ms += it.baseline_ms as u128;
            sum_c_ms += it.candidate_ms as u128;
            timed_items += 1;
        }
        if let Some(tr) = it.tool_ready_ms {
            if tr > 0 {
                sum_tool_ready_ms += tr as u128;
                tool_ready_count += 1;
            }
        }
        let improved = !it.baseline_ok && it.candidate_ok;
        let regressed = it.baseline_ok && !it.candidate_ok;
        t.baseline_ok += it.baseline_ok as usize;
        t.candidate_ok += it.candidate_ok as usize;
        t.n01 += improved as usize;
        t.n10 += regressed as usize;
        dom.baseline_ok += it.baseline_ok as usize;
        dom.candidate_ok += it.candidate_ok as usize;
        dom.n01 += improved as usize;
        dom.n10 += regressed as usize;
    }

    if n > 0 {
        let nf = n as f64;
        t.avg_baseline_tok = sum_b_tok as f64 / nf;
        t.avg_candidate_tok = sum_c_tok as f64 / nf;
        t.baseline_trunc_pct = (b_trunc as f64 / nf) * 100.0;
        t.candidate_trunc_pct = (c_trunc as f64 / nf) * 100.0;
    }
    // Require complete positive timing across all non-infra items so missing `0ms` fields are NEVER imputed as fast.
    if non_infra_items > 0 && timed_items == non_infra_items && sum_b_ms > 0 {
        let avg_b = sum_b_ms as f64 / timed_items as f64;
        let avg_c = sum_c_ms as f64 / timed_items as f64;
        t.has_wall_timing = true;
        t.avg_baseline_ms = Some(avg_b);
        t.avg_candidate_ms = Some(avg_c);
        t.wall_ratio = Some(avg_c / avg_b);
    }
    if tool_ready_count > 0 {
        t.avg_tool_ready_ms = Some(sum_tool_ready_ms as f64 / tool_ready_count as f64);
    }
    t.domain_breakdown = domains
        .into_values()
        .map(|mut d| {
            d.delta_pp =
                ((d.candidate_ok as f64 - d.baseline_ok as f64) / d.n_items.max(1) as f64) * 100.0;
            d
        })
        .collect();
    t
}

/// Cost ratio and its unit. Token counts win when present; a receipt with no token counts but a typed
/// bit-width measurement (quant / KV recipes) reports the bit-width ratio in `bpw` instead.
/// `None` means the baseline has token counts but the candidate's are missing: the ratio is
/// unavailable, never a free `0.0x` efficiency win.
pub fn cost_ratio_and_unit(
    avg_baseline_tok: f64,
    avg_candidate_tok: f64,
    measurements: &[TypedMeasurement],
) -> (Option<f64>, &'static str) {
    if avg_baseline_tok > 0.0 {
        let ratio = (avg_candidate_tok > 0.0).then(|| avg_candidate_tok / avg_baseline_tok);
        return (ratio, "tok");
    }
    measurements
        .iter()
        .find(|m| m.unit == "bpw" && m.baseline > 0.0)
        .map(|m| (Some(m.candidate / m.baseline), "bpw"))
        .unwrap_or((Some(1.0), "tok"))
}

/// Bonferroni upper bound on the family-wise p-value for a candidate selected out of `trials` sweep candidates.
pub fn multiplicity_adjusted_p(mcnemar_p: f64, trials: Option<usize>) -> Option<f64> {
    trials
        .filter(|t| *t > 1)
        .map(|t| (mcnemar_p * t as f64).min(1.0))
}

/// Deterministically recomputes all verification stats & verdict from raw receipt evidence.
/// Never trusts prose claims — always derives numbers from item-level paired outcomes.
pub fn compute_receipt_stats(
    receipt: &Receipt,
    strategy: Option<&StrategyManifest>,
) -> ComputedReceiptStats {
    let require_neg = strategy
        .map(|s| s.controls.require_negative_control)
        .unwrap_or(false);
    let negative_controls_ok = if require_neg {
        !receipt.negative_controls.is_empty() && receipt.negative_controls.iter().all(|c| c.passed)
    } else {
        receipt.negative_controls.iter().all(|c| c.passed)
    };

    let legacy = receipt
        .summary_override
        .as_ref()
        .filter(|_| {
            receipt.verification_level == VerificationLevel::LegacySummary
                && receipt.items.is_empty()
        });
    let t = match legacy {
        Some(s) => tally_legacy_summary(s),
        None => tally_items(&receipt.items),
    };

    let acc = |ok: usize| if t.n > 0 { ok as f64 / t.n as f64 } else { 0.0 };
    let baseline_acc = acc(t.baseline_ok);
    let candidate_acc = acc(t.candidate_ok);
    let delta_pp = (candidate_acc - baseline_acc) * 100.0;
    let (wilson_95_low, wilson_95_high) = wilson_ci_95(t.candidate_ok, t.n);
    let mcnemar_p = exact_mcnemar_p(t.n01, t.n10);
    let (measured_ratio, cost_unit) =
        cost_ratio_and_unit(t.avg_baseline_tok, t.avg_candidate_tok, &receipt.measurements);
    let measured_ratio = if !t.candidate_tok_missing
        && measured_ratio.is_none()
        && t.avg_baseline_tok > 0.0
        && t.avg_candidate_tok == 0.0
        && t.any_candidate_cache_hit
    {
        Some(0.0)
    } else {
        measured_ratio.filter(|_| !t.candidate_tok_missing)
    };
    // Reported as neutral 1.0x when unavailable; `has_token_telemetry` tells readers it is unmeasured.
    let tok_ratio = measured_ratio.unwrap_or(1.0);
    let trunc_delta_pp = t.candidate_trunc_pct - t.baseline_trunc_pct;
    let cap_guard_failed = trunc_delta_pp > 5.0;

    let classified = classify_verdict(
        baseline_acc,
        candidate_acc,
        delta_pp,
        t.n01,
        t.n10,
        mcnemar_p,
        measured_ratio,
        cap_guard_failed,
        negative_controls_ok,
        &t.domain_breakdown,
        strategy,
    );
    // A run whose grader broke proves nothing in either direction: no win, and no kill either.
    let verdict = if t.infra_error_count > 0 && classified != Verdict::ControlRejected {
        Verdict::Inconclusive
    } else {
        classified
    };

    let (paired_delta_ci90_low, paired_delta_ci90_high) = paired_delta_ci90(t.n01, t.n10, t.n);
    let baseline_label = format_baseline_label(&receipt.benchmark.baseline_arm);
    // Derive `wall_ratio` EXCLUSIVELY from paired end-to-end item wall times (`baseline_ms`/`candidate_ms`).
    // Keep TTFT, tool_ready_ms, and throughput deltas cleanly separate so an untimed proxy never fakes speed!
    let has_wall_timing = t.has_wall_timing;
    let wall_ratio = t.wall_ratio;
    let has_token_telemetry =
        t.avg_baseline_tok > 0.0 && t.avg_candidate_tok > 0.0 && !t.candidate_tok_missing;
    let avg_tool_ready_ms = t.avg_tool_ready_ms.or_else(|| {
        receipt
            .measurements
            .iter()
            .find(|m| m.kind == "tool_ready_ms" && m.candidate > 0.0)
            .map(|m| m.candidate)
    });
    let is_underpowered = t.n < 20 || ((t.n01 + t.n10) < 4 && mcnemar_p > 0.10) || mcnemar_p > 0.15;

    ComputedReceiptStats {
        n_items: t.n,
        baseline_ok: t.baseline_ok,
        candidate_ok: t.candidate_ok,
        baseline_acc,
        candidate_acc,
        delta_pp,
        wilson_95_low,
        wilson_95_high,
        n01_improved: t.n01,
        n10_regressed: t.n10,
        mcnemar_p,
        avg_baseline_tok: t.avg_baseline_tok,
        avg_candidate_tok: t.avg_candidate_tok,
        tok_ratio,
        baseline_trunc_pct: t.baseline_trunc_pct,
        candidate_trunc_pct: t.candidate_trunc_pct,
        trunc_delta_pp,
        cap_guard_failed,
        negative_controls_ok,
        domain_breakdown: t.domain_breakdown,
        verdict,
        tok_s_delta_pct: receipt
            .summary_override
            .as_ref()
            .and_then(|s| s.tok_s_delta_pct),
        cost_unit: cost_unit.to_string(),
        measurements: receipt.measurements.clone(),
        infra_error_count: t.infra_error_count,
        provisional: receipt.provisional,
        multiplicity_adjusted_p: multiplicity_adjusted_p(mcnemar_p, receipt.sweep_trials_count),
        baseline_label,
        has_wall_timing,
        has_token_telemetry,
        avg_baseline_ms: t.avg_baseline_ms,
        avg_candidate_ms: t.avg_candidate_ms,
        wall_ratio,
        avg_tool_ready_ms,
        paired_delta_ci90_low,
        paired_delta_ci90_high,
        is_underpowered,
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_verdict(
    baseline_acc: f64,
    candidate_acc: f64,
    delta_pp: f64,
    n01: usize,
    n10: usize,
    _mcnemar_p: f64,
    tok_ratio: Option<f64>,
    cap_guard_failed: bool,
    negative_controls_ok: bool,
    domains: &[DomainStat],
    strategy: Option<&StrategyManifest>,
) -> Verdict {
    if !negative_controls_ok {
        return Verdict::ControlRejected;
    }

    // Explicit author-declared kill stays HonestKill if evidence is negative/flat/over-budget.
    let declared_kill = strategy
        .and_then(|s| s.declared_status.as_deref())
        .map(|s| s.eq_ignore_ascii_case("kill") || s.eq_ignore_ascii_case("honest_kill"))
        .unwrap_or(false);

    // Efficiency win: matches accuracy (delta >= -0.2pp) while cutting tokens >= 15%.
    // Unmeasured candidate tokens can never claim it.
    let efficiency_win = delta_pp >= -0.2 && tok_ratio.is_some_and(|r| r <= 0.85);

    // Saturated accuracy ceiling (baseline >= 97% and flat accuracy) still counts as a
    // VerifiedWin when the candidate delivers a lossless efficiency win (>= 15% token cut)
    // without failing the truncation cap guard or being an author-declared kill.
    if baseline_acc >= 0.97
        && (candidate_acc - baseline_acc).abs() < 0.015
        && !(efficiency_win && !cap_guard_failed && !declared_kill)
    {
        return Verdict::Saturated;
    }

    // Detect sharp cross-domain tradeoff (e.g., WILD-D1: +5/-1 GPQA vs +1/-4 AIME).
    // Requires >= 3 net flips in opposite directions across >= 15-item domains so single-item noise doesn't false-trigger.
    if !declared_kill && domains.len() >= 2 {
        let has_win = domains
            .iter()
            .any(|d| d.n_items >= 15 && d.delta_pp >= 3.0 && d.n01 >= d.n10 + 3);
        let has_loss = domains
            .iter()
            .any(|d| d.n_items >= 15 && d.delta_pp <= -3.0 && d.n10 >= d.n01 + 3);
        if has_win && has_loss {
            return Verdict::DomainSplit;
        }
    }

    if cap_guard_failed {
        return Verdict::HonestKill;
    }

    let tok_ratio = tok_ratio.unwrap_or(1.0);
    // Accuracy win: requires meaningful positive net flips (guards against +4/-3 noise flips).
    let accuracy_win = (n01 >= n10 + 2 && delta_pp >= 1.5)
        || (n01 >= 2 && n10 == 0)
        || (n01 > n10 && delta_pp >= 5.0);

    if declared_kill && !accuracy_win && !efficiency_win {
        return Verdict::HonestKill;
    }

    if (accuracy_win || efficiency_win) && !declared_kill {
        Verdict::VerifiedWin
    } else if delta_pp <= 0.0 || n10 >= n01 || (tok_ratio > 1.35 && delta_pp < 1.5) || declared_kill {
        Verdict::HonestKill
    } else {
        Verdict::Inconclusive
    }
}

/// Pareto dominance check inside a 4-axis slot:
/// `a` dominates `b` iff `a` achieves at least `b`'s accuracy at <= `b`'s token ratio,
/// with at least one strictly better metric.
pub fn pareto_dominates(a_acc: f64, a_tok_ratio: f64, b_acc: f64, b_tok_ratio: f64) -> bool {
    let acc_ge = a_acc >= b_acc - 1e-9;
    let tok_le = a_tok_ratio <= b_tok_ratio + 1e-9;
    let strictly_better = (a_acc > b_acc + 1e-4) || (a_tok_ratio < b_tok_ratio - 1e-3);
    acc_ge && tok_le && strictly_better
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_mcnemar_matches_overnight_notebook() {
        // WILD-A6 GPQA-59: +11/-1 -> p = 0.0063
        let p_a6_59 = exact_mcnemar_p(11, 1);
        assert!((p_a6_59 - 0.00634765625).abs() < 1e-7, "got {p_a6_59}");

        // WILD-A6 GPQA-198: +14/-2 -> p = 0.0042
        let p_a6_198 = exact_mcnemar_p(14, 2);
        assert!((p_a6_198 - 0.0041809082).abs() < 1e-7, "got {p_a6_198}");

        // WILD-A2 GPQA-59: +9/-0 -> p = 0.0039
        let p_a2 = exact_mcnemar_p(9, 0);
        assert!((p_a2 - 0.00390625).abs() < 1e-7, "got {p_a2}");

        // WILD-A1 GPQA-59: +8/-1 -> p = 0.0391
        let p_a1 = exact_mcnemar_p(8, 1);
        assert!((p_a1 - 0.0390625).abs() < 1e-7, "got {p_a1}");
    }

    #[test]
    fn wilson_ci_sane() {
        let (lo, hi) = wilson_ci_95(173, 198);
        assert!(lo > 0.81 && lo < 0.83);
        assert!(hi > 0.91 && hi < 0.92);
    }

    /// `wins` improved items, `same` items both arms pass, plus `infra` items whose grader broke.
    fn receipt_with(wins: usize, same: usize, infra: usize) -> Receipt {
        let item = |id: String, b: bool, c: bool, infra_error: bool| {
            serde_json::json!({
                "id": id, "baseline_ok": b, "candidate_ok": c,
                "baseline_tok": 100, "candidate_tok": 150, "infra_error": infra_error
            })
        };
        let mut items = Vec::new();
        items.extend((0..wins).map(|i| item(format!("win_{i}"), false, true, false)));
        items.extend((0..same).map(|i| item(format!("same_{i}"), true, true, false)));
        // A broken grader reports both arms as "not ok"; without the flag these would look like failures.
        items.extend((0..infra).map(|i| item(format!("infra_{i}"), false, false, true)));
        serde_json::from_value(serde_json::json!({
            "receipt_id": "t", "strategy_id": "s", "created_at": "2026-01-01T00:00:00Z",
            "submitter": { "name": "T", "github": "t" },
            "fingerprint": { "engine": "e", "model_id": "m", "hardware_chip": "h" },
            "benchmark": { "dataset_id": "d", "baseline_arm": "a", "candidate_arm": "b" },
            "items": items
        }))
        .unwrap()
    }

    #[test]
    fn infra_errors_block_verified_win_and_keep_the_denominator() {
        let clean = compute_receipt_stats(&receipt_with(6, 14, 0), None);
        assert_eq!(clean.verdict, Verdict::VerifiedWin);
        assert_eq!(clean.infra_error_count, 0);

        let broken = compute_receipt_stats(&receipt_with(6, 14, 2), None);
        assert_eq!(broken.infra_error_count, 2);
        assert_eq!(broken.n_items, 22, "infra-error items stay in the denominator");
        assert_eq!((broken.n01_improved, broken.n10_regressed), (6, 0));
        assert_eq!((broken.baseline_ok, broken.candidate_ok), (14, 20));
        assert_eq!(broken.verdict, Verdict::Inconclusive);
    }

    /// Identical accuracy (no flips), so only token efficiency could make this a win.
    fn flat_receipt(candidate_tok: Vec<u64>) -> Receipt {
        let items: Vec<_> = candidate_tok
            .iter()
            .enumerate()
            .map(|(i, c)| {
                serde_json::json!({
                    "id": format!("q{i}"), "baseline_ok": i % 2 == 0, "candidate_ok": i % 2 == 0,
                    "baseline_tok": 100, "candidate_tok": c
                })
            })
            .collect();
        let mut r = receipt_with(0, 0, 0);
        r.items = serde_json::from_value(serde_json::json!(items)).unwrap();
        r
    }

    #[test]
    fn missing_candidate_tokens_never_fake_an_efficiency_win() {
        let measured = compute_receipt_stats(&flat_receipt(vec![50; 20]), None);
        assert_eq!(measured.verdict, Verdict::VerifiedWin, "a real 0.5x is an efficiency win");
        assert!(measured.has_token_telemetry);

        for missing in [vec![0; 20], [vec![50; 10], vec![0; 10]].concat()] {
            let st = compute_receipt_stats(&flat_receipt(missing), None);
            assert_ne!(st.verdict, Verdict::VerifiedWin, "0-token candidate is unmeasured, not free");
            assert!(!st.has_token_telemetry);
            assert_eq!(st.tok_ratio, 1.0);
        }
    }

    #[test]
    fn infra_errors_never_certify_a_kill_either() {
        // Every item failed to grade: this says nothing about the model.
        let all_broken = compute_receipt_stats(&receipt_with(0, 0, 10), None);
        assert_eq!(all_broken.verdict, Verdict::Inconclusive);
        assert_eq!(all_broken.n10_regressed, 0);
    }

    #[test]
    fn sweep_receipts_report_a_bonferroni_adjusted_p() {
        let mut receipt = receipt_with(6, 14, 0);
        let single = compute_receipt_stats(&receipt, None);
        assert_eq!(single.multiplicity_adjusted_p, None);
        assert!(!single.provisional);

        receipt.sweep_trials_count = Some(8);
        receipt.provisional = true;
        let swept = compute_receipt_stats(&receipt, None);
        let adj = swept.multiplicity_adjusted_p.unwrap();
        assert!((adj - (swept.mcnemar_p * 8.0)).abs() < 1e-12, "got {adj}");
        assert!(swept.provisional);

        assert_eq!(multiplicity_adjusted_p(0.4, Some(12)), Some(1.0));
        assert_eq!(multiplicity_adjusted_p(0.4, Some(1)), None);
    }

    #[test]
    fn bit_width_cost_is_reported_in_bpw_not_tokens() {
        let bpw = TypedMeasurement {
            kind: "kv_bitwidth_bpw".into(),
            unit: "bpw".into(),
            label: "KV cache bit-width".into(),
            baseline: 2.0,
            candidate: 1.75,
            lower_is_better: true,
            workload: None,
        };
        let measured = [bpw];
        assert_eq!(cost_ratio_and_unit(0.0, 0.0, &measured), (Some(0.875), "bpw"));
        // Real token counts always win over a measurement.
        assert_eq!(cost_ratio_and_unit(100.0, 250.0, &measured), (Some(2.5), "tok"));
        assert_eq!(cost_ratio_and_unit(0.0, 0.0, &[]), (Some(1.0), "tok"));
        assert_eq!(cost_ratio_and_unit(100.0, 0.0, &[]), (None, "tok"), "missing candidate tokens");
    }

    #[test]
    fn lossless_efficiency_win_on_saturated_baseline_is_verified_win() {
        let make_100pct = |cand_tok: u64, cand_trunc: bool| -> Receipt {
            let items: Vec<_> = (0..36)
                .map(|i| {
                    serde_json::json!({
                        "id": format!("m{i}"),
                        "baseline_ok": true,
                        "candidate_ok": true,
                        "baseline_tok": 10000,
                        "candidate_tok": cand_tok,
                        "candidate_trunc": cand_trunc
                    })
                })
                .collect();
            let mut r = receipt_with(0, 0, 0);
            r.items = serde_json::from_value(serde_json::json!(items)).unwrap();
            r
        };

        // 36/36 vs 36/36 with 43.5x token reduction -> VerifiedWin (e.g. WILD-Z57b CARBON PAPER).
        let fast = compute_receipt_stats(&make_100pct(230, false), None);
        assert_eq!(fast.verdict, Verdict::VerifiedWin);

        // 36/36 vs 36/36 with no meaningful token reduction -> still Saturated.
        let flat = compute_receipt_stats(&make_100pct(9500, false), None);
        assert_eq!(flat.verdict, Verdict::Saturated);

        // Unmeasured 0-token candidate on a 100% baseline -> stays Saturated, never fakes a win.
        let unmeasured = compute_receipt_stats(&make_100pct(0, false), None);
        assert_eq!(unmeasured.verdict, Verdict::Saturated);

        // Truncation cap guard failure blocks promotion to VerifiedWin.
        let capped = compute_receipt_stats(&make_100pct(230, true), None);
        assert_eq!(capped.verdict, Verdict::Saturated);

        // Explicit declared_kill blocks promotion to VerifiedWin.
        let declared_kill_strategy: StrategyManifest = serde_json::from_value(serde_json::json!({
            "id": "k",
            "version": "1.0.0",
            "title": "k",
            "plain_summary": "k",
            "engineer_summary": "k",
            "slot": {
                "layer": "proxy_dag",
                "model_class": "universal",
                "task_domain": "hard_coding",
                "compute_tier": "single_low"
            },
            "authors": [],
            "declared_status": "honest_kill"
        }))
        .unwrap();
        assert_eq!(
            classify_verdict(
                1.0,
                1.0,
                0.0,
                0,
                0,
                1.0,
                Some(0.023),
                false,
                true,
                &[],
                Some(&declared_kill_strategy),
            ),
            Verdict::Saturated
        );
    }

    #[test]
    fn explicit_candidate_cache_hit_honors_zero_tok_and_zero_ms_without_spoofing() {
        // Simulates WILD-Z92: 36 GPU-scored items + 12 explicit 0-token / 0-ms local cache hits
        // on a 100% saturated baseline (48/48 -> 48/48).
        let items: Vec<_> = (0..48)
            .map(|i| {
                let hit = i >= 36;
                serde_json::json!({
                    "id": format!("z92_{i}"),
                    "baseline_ok": true,
                    "candidate_ok": true,
                    "baseline_tok": 1000,
                    "candidate_tok": if hit { 0 } else { 500 },
                    "baseline_ms": 2000,
                    "candidate_ms": if hit { 0 } else { 900 },
                    "candidate_cache_hit": hit
                })
            })
            .collect();
        let mut r = receipt_with(0, 0, 0);
        r.items = serde_json::from_value(serde_json::json!(items)).unwrap();
        let st = compute_receipt_stats(&r, None);
        assert!(st.has_token_telemetry, "explicit cache hits must preserve token telemetry");
        assert!(st.has_wall_timing, "explicit 0ms cache hits must preserve full wall timing");
        assert!((st.tok_ratio - 0.375).abs() < 1e-6, "got {}", st.tok_ratio);
        assert!((st.wall_ratio.unwrap() - 0.3375).abs() < 1e-6, "got {:?}", st.wall_ratio);
        assert_eq!(st.verdict, Verdict::VerifiedWin);
    }

    #[test]
    fn pareto_dominance_checks() {
        assert!(pareto_dominates(0.874, 2.3, 0.814, 4.0));
        assert!(!pareto_dominates(0.859, 1.8, 0.874, 2.3)); // trade-off: neither dominates
    }
}
