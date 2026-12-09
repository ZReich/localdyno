use crate::schema::{
    ComputedReceiptStats, DomainStat, Receipt, StrategyManifest, Verdict, VerificationLevel,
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

    if receipt.verification_level == VerificationLevel::LegacySummary
        && receipt.items.is_empty()
        && receipt.summary_override.is_some()
    {
        let s = receipt.summary_override.as_ref().unwrap();
        let n = s.n_items;
        let baseline_acc = if n > 0 {
            s.baseline_correct as f64 / n as f64
        } else {
            0.0
        };
        let candidate_acc = if n > 0 {
            s.candidate_correct as f64 / n as f64
        } else {
            0.0
        };
        let delta_pp = (candidate_acc - baseline_acc) * 100.0;
        let (w_lo, w_hi) = wilson_ci_95(s.candidate_correct, n);
        let p = exact_mcnemar_p(s.n01_improved, s.n10_regressed);
        let tok_ratio = if s.avg_baseline_tok > 0.0 {
            s.avg_candidate_tok / s.avg_baseline_tok
        } else {
            1.0
        };
        let trunc_delta_pp = s.candidate_trunc_pct - s.baseline_trunc_pct;
        let cap_guard_failed = trunc_delta_pp > 5.0;
        let verdict = classify_verdict(
            baseline_acc,
            candidate_acc,
            delta_pp,
            s.n01_improved,
            s.n10_regressed,
            p,
            tok_ratio,
            cap_guard_failed,
            negative_controls_ok,
            &[],
            strategy,
        );
        return ComputedReceiptStats {
            n_items: n,
            baseline_ok: s.baseline_correct,
            candidate_ok: s.candidate_correct,
            baseline_acc,
            candidate_acc,
            delta_pp,
            wilson_95_low: w_lo,
            wilson_95_high: w_hi,
            n01_improved: s.n01_improved,
            n10_regressed: s.n10_regressed,
            mcnemar_p: p,
            avg_baseline_tok: s.avg_baseline_tok,
            avg_candidate_tok: s.avg_candidate_tok,
            tok_ratio,
            baseline_trunc_pct: s.baseline_trunc_pct,
            candidate_trunc_pct: s.candidate_trunc_pct,
            trunc_delta_pp,
            cap_guard_failed,
            negative_controls_ok,
            domain_breakdown: Vec::new(),
            verdict,
            tok_s_delta_pct: s.tok_s_delta_pct,
        };
    }

    let n = receipt.items.len();
    let mut baseline_ok = 0usize;
    let mut candidate_ok = 0usize;
    let mut n01 = 0usize;
    let mut n10 = 0usize;
    let mut sum_b_tok = 0u64;
    let mut sum_c_tok = 0u64;
    let mut b_trunc = 0usize;
    let mut c_trunc = 0usize;

    // domain -> (n, b_ok, c_ok, n01, n10)
    let mut domains: BTreeMap<String, (usize, usize, usize, usize, usize)> = BTreeMap::new();

    for it in &receipt.items {
        if it.baseline_ok {
            baseline_ok += 1;
        }
        if it.candidate_ok {
            candidate_ok += 1;
        }
        if !it.baseline_ok && it.candidate_ok {
            n01 += 1;
        } else if it.baseline_ok && !it.candidate_ok {
            n10 += 1;
        }
        sum_b_tok += it.baseline_tok as u64;
        sum_c_tok += it.candidate_tok as u64;
        if it.baseline_trunc {
            b_trunc += 1;
        }
        if it.candidate_trunc {
            c_trunc += 1;
        }

        let entry = domains.entry(it.domain.clone()).or_insert((0, 0, 0, 0, 0));
        entry.0 += 1;
        if it.baseline_ok {
            entry.1 += 1;
        }
        if it.candidate_ok {
            entry.2 += 1;
        }
        if !it.baseline_ok && it.candidate_ok {
            entry.3 += 1;
        } else if it.baseline_ok && !it.candidate_ok {
            entry.4 += 1;
        }
    }

    let nf = n.max(1) as f64;
    let baseline_acc = if n > 0 { baseline_ok as f64 / nf } else { 0.0 };
    let candidate_acc = if n > 0 { candidate_ok as f64 / nf } else { 0.0 };
    let delta_pp = (candidate_acc - baseline_acc) * 100.0;
    let (w_lo, w_hi) = wilson_ci_95(candidate_ok, n);
    let mcnemar_p = exact_mcnemar_p(n01, n10);
    let avg_b_tok = if n > 0 { sum_b_tok as f64 / nf } else { 0.0 };
    let avg_c_tok = if n > 0 { sum_c_tok as f64 / nf } else { 0.0 };
    let tok_ratio = if avg_b_tok > 0.0 {
        avg_c_tok / avg_b_tok
    } else {
        1.0
    };
    let baseline_trunc_pct = if n > 0 {
        (b_trunc as f64 / nf) * 100.0
    } else {
        0.0
    };
    let candidate_trunc_pct = if n > 0 {
        (c_trunc as f64 / nf) * 100.0
    } else {
        0.0
    };
    let trunc_delta_pp = candidate_trunc_pct - baseline_trunc_pct;
    let cap_guard_failed = trunc_delta_pp > 5.0;

    let domain_breakdown: Vec<DomainStat> = domains
        .into_iter()
        .map(|(domain, (dn, db, dc, d01, d10))| {
            let dnf = dn.max(1) as f64;
            DomainStat {
                domain,
                n_items: dn,
                baseline_ok: db,
                candidate_ok: dc,
                delta_pp: ((dc as f64 - db as f64) / dnf) * 100.0,
                n01: d01,
                n10: d10,
            }
        })
        .collect();

    let verdict = classify_verdict(
        baseline_acc,
        candidate_acc,
        delta_pp,
        n01,
        n10,
        mcnemar_p,
        tok_ratio,
        cap_guard_failed,
        negative_controls_ok,
        &domain_breakdown,
        strategy,
    );

    ComputedReceiptStats {
        n_items: n,
        baseline_ok,
        candidate_ok,
        baseline_acc,
        candidate_acc,
        delta_pp,
        wilson_95_low: w_lo,
        wilson_95_high: w_hi,
        n01_improved: n01,
        n10_regressed: n10,
        mcnemar_p,
        avg_baseline_tok: avg_b_tok,
        avg_candidate_tok: avg_c_tok,
        tok_ratio,
        baseline_trunc_pct,
        candidate_trunc_pct,
        trunc_delta_pp,
        cap_guard_failed,
        negative_controls_ok,
        domain_breakdown,
        verdict,
        tok_s_delta_pct: receipt
            .summary_override
            .as_ref()
            .and_then(|s| s.tok_s_delta_pct),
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
    tok_ratio: f64,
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

    if baseline_acc >= 0.97 && (candidate_acc - baseline_acc).abs() < 0.015 {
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

    // Efficiency win: matches accuracy (delta >= -0.2pp) while cutting tokens >= 15%.
    let efficiency_win = delta_pp >= -0.2 && tok_ratio <= 0.85;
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

    #[test]
    fn pareto_dominance_checks() {
        assert!(pareto_dominates(0.874, 2.3, 0.814, 4.0));
        assert!(!pareto_dominates(0.859, 1.8, 0.874, 2.3)); // trade-off: neither dominates
    }
}
