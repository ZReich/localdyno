//! `BLOCK4-A2` Equation Salvage (Native Rust, `<1ms` CPU — hardened per Astra 6.3 audit):
//!
//! When a reasoning model exhausts its token budget mid-derivation (`finish_reason == "length"`),
//! **Equation Salvage** deterministically:
//! 1. Strictly NO-OPs on clean stops (`finish_reason != "length"` — zero clean-stop overrides!).
//! 2. Discards the potentially truncated final line and prose noise from the stranded trace.
//! 3. Parses complete assignment grammar (`Var = <expr> [= <expr> ...] [unit]`), normalizing
//!    Unicode minus (`−`/`–`), preserving scientific notation (`-1.2e-12`), rejecting unsupported
//!    exponentiation (`**`/`^`) and division-by-zero (`1/0`), separating trailing units BEFORE
//!    arithmetic evaluation (`2 + 3 J -> 5 J`), and validating chained equalities cleanly without
//!    corrupting prose (`Set x = 1`).
//! 4. Separates `recalculated` (independently evaluated arithmetic) from `parsed_literal` and
//!    builds a compact fresh-KV continuation ledger.

use crate::openai::ChatMessage;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Instant;

const MAX_SALVAGE_ENTRIES: usize = 24;
const MAX_SCAN_LINES: usize = 512;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SalvagedEquation {
    pub variable: String,
    pub value: f64,
    pub formatted_value: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    pub raw_line: String,
    pub recalculated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EquationSalvageReport {
    pub triggered: bool,
    pub salvaged_count: usize,
    pub discarded_truncated_tail: bool,
    pub equations: Vec<SalvagedEquation>,
    pub ledger_block: String,
    pub wall_us: u64,
}

fn assign_head_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s*(?:[-*•]\s*)?([A-Za-z][A-Za-z0-9_]{0,23})\s*(?::=|=|≈)\s*(.+)$").unwrap()
    })
}

fn trailing_unit_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Matches a clean physical unit at the end of a segment (never starting with digits or bare `/0`)
        Regex::new(r"^(.*?)\s+([A-Za-z°Ωµμ%][A-Za-z0-9°Ωµμ%/^\-\*\.]{0,14})\s*$").unwrap()
    })
}

fn clean_line_wrappers(line: &str) -> String {
    // Normalize Unicode minus/en-dash explicitly; strip LaTeX/backtick wrappers WITHOUT
    // destroying arithmetic `**` exponentiation syntax!
    let mut s = line
        .replace('\u{2212}', "-")
        .replace('\u{2013}', "-")
        .replace('`', "");
    // Strip markdown bold only when wrapping non-operator text (e.g. `**KE = 5 J**`), NOT `2**3`
    if s.starts_with("**") && s.ends_with("**") && s.len() > 4 {
        s = s[2..s.len() - 2].to_string();
    }
    for pat in ["\\(", "\\)", "\\[", "\\]", "$$", "$", "\\approx", "\\text{", "}"] {
        if pat == "\\approx" {
            s = s.replace(pat, " = ");
        } else {
            s = s.replace(pat, "");
        }
    }
    s.trim().trim_end_matches(['.', ',']).trim().to_string()
}

/// Evaluates simple safe constant arithmetic (`+`, `-`, `*`, `/`, parentheses) requiring FULL
/// consumption of the expression. Rejects `**`, `^`, division by zero, NaN, Inf, and non-numeric tokens.
pub fn eval_simple_const_expr(expr: &str) -> Option<(f64, bool)> {
    let trimmed = expr.trim();
    if trimmed.is_empty() || trimmed.len() > 80 {
        return None;
    }
    if trimmed.contains("**") || trimmed.contains('^') {
        return None;
    }
    let bytes = trimmed.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        let ok = b.is_ascii_digit()
            || matches!(b, b'+' | b'-' | b'*' | b'/' | b'.' | b'(' | b')' | b' ');
        let is_sci = (b == b'e' || b == b'E')
            && i > 0
            && bytes[i - 1].is_ascii_digit()
            && i + 1 < bytes.len()
            && (bytes[i + 1].is_ascii_digit() || matches!(bytes[i + 1], b'+' | b'-'));
        if !ok && !is_sci {
            return None;
        }
    }
    let tokens = tokenize_expr(trimmed)?;
    if tokens.is_empty() {
        return None;
    }
    let has_binary_op = has_real_arithmetic_op(&tokens);
    let mut pos = 0usize;
    let val = parse_add_sub(&tokens, &mut pos, 0)?;
    if pos == tokens.len() && val.is_finite() {
        Some((val, has_binary_op))
    } else {
        None
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
}

fn has_real_arithmetic_op(toks: &[Tok]) -> bool {
    // A single leading unary `-` or `+` on a literal (`-1.2e-12`) is NOT an arithmetic calculation!
    let mut num_count = 0usize;
    let mut op_count = 0usize;
    for t in toks {
        match t {
            Tok::Num(_) => num_count += 1,
            Tok::Plus | Tok::Minus | Tok::Star | Tok::Slash => op_count += 1,
            _ => {}
        }
    }
    num_count >= 2 && op_count >= 1
}

fn tokenize_expr(s: &str) -> Option<Vec<Tok>> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b' ' | b'\t' => i += 1,
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                    i += 1;
                }
                if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                    i += 1;
                    if i < b.len() && matches!(b[i], b'+' | b'-') {
                        i += 1;
                    }
                    let exp_start = i;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i == exp_start {
                        return None;
                    }
                }
                let n: f64 = s[start..i].parse().ok()?;
                if !n.is_finite() {
                    return None;
                }
                out.push(Tok::Num(n));
            }
            _ => return None,
        }
    }
    Some(out)
}

fn parse_add_sub(toks: &[Tok], pos: &mut usize, depth: usize) -> Option<f64> {
    if depth > 16 {
        return None;
    }
    let mut lhs = parse_mul_div(toks, pos, depth + 1)?;
    while *pos < toks.len() {
        match toks[*pos] {
            Tok::Plus => {
                *pos += 1;
                lhs += parse_mul_div(toks, pos, depth + 1)?;
            }
            Tok::Minus => {
                *pos += 1;
                lhs -= parse_mul_div(toks, pos, depth + 1)?;
            }
            _ => break,
        }
    }
    Some(lhs)
}

fn parse_mul_div(toks: &[Tok], pos: &mut usize, depth: usize) -> Option<f64> {
    if depth > 16 {
        return None;
    }
    let mut lhs = parse_unary(toks, pos, depth + 1)?;
    while *pos < toks.len() {
        match toks[*pos] {
            Tok::Star => {
                *pos += 1;
                lhs *= parse_unary(toks, pos, depth + 1)?;
            }
            Tok::Slash => {
                *pos += 1;
                let rhs = parse_unary(toks, pos, depth + 1)?;
                if rhs == 0.0 || !rhs.is_finite() {
                    return None;
                }
                lhs /= rhs;
            }
            _ => break,
        }
    }
    Some(lhs)
}

fn parse_unary(toks: &[Tok], pos: &mut usize, depth: usize) -> Option<f64> {
    if depth > 16 || *pos >= toks.len() {
        return None;
    }
    match toks[*pos] {
        Tok::Plus => {
            *pos += 1;
            parse_unary(toks, pos, depth + 1)
        }
        Tok::Minus => {
            *pos += 1;
            Some(-parse_unary(toks, pos, depth + 1)?)
        }
        Tok::LParen => {
            *pos += 1;
            let v = parse_add_sub(toks, pos, depth + 1)?;
            if *pos >= toks.len() || toks[*pos] != Tok::RParen {
                return None;
            }
            *pos += 1;
            Some(v)
        }
        Tok::Num(n) => {
            *pos += 1;
            Some(n)
        }
        _ => None,
    }
}

fn is_stopword_var(var: &str) -> bool {
    matches!(
        var.to_ascii_lowercase().as_str(),
        "step" | "stage" | "part" | "case" | "note" | "line" | "page" | "item" | "fig" | "eq"
            | "answer" | "final" | "result" | "therefore" | "thus" | "so" | "let" | "given"
            | "where" | "when" | "if" | "for" | "the" | "and" | "set"
    )
}

fn is_likely_truncated_line(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() {
        return false;
    }
    let last = t.chars().last().unwrap_or(' ');
    matches!(last, '+' | '-' | '*' | '/' | '=' | '(' | '[' | '{' | ',' | '^' | '\\')
}

/// Preserves exact round-trip precision for tiny scientific values like `-1.2e-12` (never rounds them to `0`!).
fn format_clean_number(v: f64) -> String {
    if v == 0.0 {
        return "0".to_owned();
    }
    let abs = v.abs();
    if !(1e-4..1e6).contains(&abs) {
        return format!("{v:e}");
    }
    if (v - v.round()).abs() < 1e-11 {
        return format!("{}", v.round() as i64);
    }
    v.to_string()
}

/// Separates an optional trailing physical unit cleanly BEFORE evaluating arithmetic.
fn split_expr_and_unit(seg: &str) -> (&str, Option<String>) {
    let t = seg.trim();
    if let Some(cap) = trailing_unit_regex().captures(t) {
        let head = cap.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let unit = cap.get(2).map(|m| m.as_str().trim()).unwrap_or("");
        // Only accept unit if the remaining head evaluates cleanly as arithmetic/number
        // AND the unit is not a stopword or pure operator.
        if !head.is_empty() && !unit.is_empty() && !is_stopword_var(unit) {
            if eval_simple_const_expr(head).is_some() {
                return (head, Some(unit.to_string()));
            }
        }
    }
    (t, None)
}

/// Parses a single complete assignment clause `Var = seg1 [= seg2 ...]` strictly.
fn parse_complete_clause(clause: &str) -> Option<SalvagedEquation> {
    let cleaned = clean_line_wrappers(clause);
    if cleaned.is_empty() || is_likely_truncated_line(&cleaned) {
        return None;
    }
    let cap = assign_head_regex().captures(&cleaned)?;
    let var = cap[1].trim();
    if is_stopword_var(var) {
        return None;
    }
    let rhs_full = cap[2].trim();
    if rhs_full.is_empty() || is_likely_truncated_line(rhs_full) {
        return None;
    }

    // Split chained equalities `KE = 0.5 * 4 * 1000 = 1999 J`
    let segments: Vec<&str> = rhs_full.split('=').map(str::trim).collect();
    if segments.iter().any(|s| s.is_empty()) {
        return None;
    }

    let mut evaluated: Vec<(f64, bool, Option<String>)> = Vec::new();
    for seg in &segments {
        let (expr_part, unit) = split_expr_and_unit(seg);
        if let Some((val, is_arith)) = eval_simple_const_expr(expr_part) {
            evaluated.push((val, is_arith, unit));
        } else if segments.len() == 1 {
            // Single RHS failed full expression parse (e.g. `1/0`, `2**3`, prose) -> reject strictly!
            return None;
        }
    }

    if evaluated.is_empty() {
        return None;
    }

    // Collect terminal unit from the rightmost segment if present.
    let unit = evaluated
        .iter()
        .rev()
        .find_map(|(_, _, u)| u.clone());

    // If there is an independently evaluable arithmetic expression segment (`0.5 * 4 * 1000`),
    // ensure multiple arithmetic expressions don't contradict each other, and use the exact
    // recalculated arithmetic result (fixing downstream model arithmetic slips like `1999` -> `2000`!).
    let arith_vals: Vec<f64> = evaluated
        .iter()
        .filter(|(_, is_arith, _)| *is_arith)
        .map(|(v, _, _)| *v)
        .collect();

    let (chosen_val, recalculated) = if !arith_vals.is_empty() {
        let first = arith_vals[0];
        if arith_vals
            .iter()
            .any(|v| (v - first).abs() > 1e-6 * first.abs().max(1.0))
        {
            // Conflicting arithmetic expressions in the same chain -> reject!
            return None;
        }
        // Reject inconsistent literal chains with >= 2 distinct trailing literals (`3*3 = 8 = 7`)!
        let lit_vals: Vec<f64> = evaluated
            .iter()
            .filter(|(_, is_arith, _)| !*is_arith)
            .map(|(v, _, _)| *v)
            .collect();
        if lit_vals.len() >= 2 {
            let l0 = lit_vals[0];
            if lit_vals
                .iter()
                .any(|v| (v - l0).abs() > 1e-6 * l0.abs().max(1.0))
            {
                return None;
            }
        }
        (first, true)
    } else {
        // Pure literal chain (`x = 8 = 7` -> reject conflict; `x = -1.2e-12` -> keep literal!)
        let first = evaluated[0].0;
        if evaluated
            .iter()
            .any(|(v, _, _)| (v - first).abs() > 1e-6 * first.abs().max(1.0))
        {
            return None;
        }
        (first, false)
    };

    Some(SalvagedEquation {
        variable: var.to_string(),
        value: chosen_val,
        formatted_value: format_clean_number(chosen_val),
        unit,
        raw_line: clause.trim().chars().take(120).collect(),
        recalculated,
    })
}

/// Extracts complete finite intermediate equations from a stranded (`finish_reason == "length"`)
/// reasoning/content trace in `<1ms` CPU. Returns `triggered = false` on clean stops!
pub fn salvage_equations_from_trace(
    finish_reason: &str,
    reasoning: Option<&str>,
    content: &str,
    force_extract: bool,
) -> EquationSalvageReport {
    let t0 = Instant::now();
    if !force_extract && !finish_reason.eq_ignore_ascii_case("length") {
        return EquationSalvageReport {
            triggered: false,
            salvaged_count: 0,
            discarded_truncated_tail: false,
            equations: Vec::new(),
            ledger_block: String::new(),
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    let mut raw_lines: Vec<&str> = Vec::new();
    if let Some(r) = reasoning {
        for l in r.lines().map(str::trim).filter(|l| !l.is_empty()) {
            raw_lines.push(l);
            if raw_lines.len() >= MAX_SCAN_LINES {
                break;
            }
        }
    }
    if raw_lines.len() < MAX_SCAN_LINES {
        for l in content.lines().map(str::trim).filter(|l| !l.is_empty()) {
            raw_lines.push(l);
            if raw_lines.len() >= MAX_SCAN_LINES {
                break;
            }
        }
    }

    if raw_lines.is_empty() {
        return EquationSalvageReport {
            triggered: false,
            salvaged_count: 0,
            discarded_truncated_tail: false,
            equations: Vec::new(),
            ledger_block: String::new(),
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    // On token exhaustion (`finish_reason == "length"`), ALWAYS discard the final line because it
    // may have been cut mid-digit (even if the cut char happens to be a digit like `123` of `1234`!).
    let mut discarded_truncated_tail = false;
    let safe_lines: &[&str] = if finish_reason.eq_ignore_ascii_case("length") && !force_extract {
        discarded_truncated_tail = true;
        if raw_lines.len() >= 2 {
            &raw_lines[..raw_lines.len() - 1]
        } else {
            &[]
        }
    } else if is_likely_truncated_line(raw_lines[raw_lines.len() - 1]) {
        discarded_truncated_tail = true;
        &raw_lines[..raw_lines.len() - 1]
    } else {
        &raw_lines[..]
    };

    let mut by_var: BTreeMap<String, SalvagedEquation> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();

    for &orig_line in safe_lines {
        if is_likely_truncated_line(orig_line) {
            continue;
        }
        // Split multi-assignment lines like `v = 2, y = 4` or `a = 1; b = 2` cleanly!
        for clause in orig_line.split([';', ',']) {
            if let Some(eq) = parse_complete_clause(clause) {
                if !by_var.contains_key(&eq.variable) {
                    if order.len() >= MAX_SALVAGE_ENTRIES {
                        continue;
                    }
                    order.push(eq.variable.clone());
                }
                by_var.insert(eq.variable.clone(), eq);
            }
        }
    }

    let equations: Vec<SalvagedEquation> = order
        .into_iter()
        .filter_map(|k| by_var.remove(&k))
        .collect();

    // Prevent false triggering on stray prose (e.g. a single bare `x = 1` without units or arithmetic).
    let strong_math_signal = equations.len() >= 2
        || equations
            .iter()
            .any(|e| e.recalculated || e.unit.is_some());
    if equations.is_empty() || (!force_extract && !strong_math_signal) {
        return EquationSalvageReport {
            triggered: false,
            salvaged_count: 0,
            discarded_truncated_tail,
            equations: Vec::new(),
            ledger_block: String::new(),
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    let mut ledger = String::from("[BLOCK4-A2 EQUATION SALVAGE LEDGER]\n");
    for eq in &equations {
        let unit_part = eq
            .unit
            .as_deref()
            .map(|u| format!(" {u}"))
            .unwrap_or_default();
        let tag = if eq.recalculated {
            " [recalculated]"
        } else {
            " [parsed]"
        };
        ledger.push_str(&format!(
            "- {} = {}{}{}\n",
            eq.variable, eq.formatted_value, unit_part, tag
        ));
    }

    EquationSalvageReport {
        triggered: true,
        salvaged_count: equations.len(),
        discarded_truncated_tail,
        equations,
        ledger_block: ledger,
        wall_us: t0.elapsed().as_micros() as u64,
    }
}

/// Builds a clean fresh-KV continuation message list starting directly from the verified
/// equation ledger (no truncated prose, no broken arithmetic tail!).
pub fn build_salvage_continuation_messages(
    original_messages: &[ChatMessage],
    report: &EquationSalvageReport,
) -> Vec<ChatMessage> {
    let mut out = original_messages.to_vec();
    let guidance = format!(
        "{}\nYour previous pass hit the token limit mid-derivation. Do NOT repeat the earlier algebra above. Start directly from the salvaged intermediate values in the ledger, verify the remaining steps concisely, and output the final answer.",
        report.ledger_block.trim_end()
    );
    out.push(ChatMessage::text("user", guidance));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_stop_and_single_line_prose_never_trigger_equation_salvage() {
        let rep = salvage_equations_from_trace("stop", Some("KE = 2000 J"), "Answer: 2000 J", false);
        assert!(!rep.triggered);
        let prose = salvage_equations_from_trace("length", None, "Set x = 1", false);
        assert!(!prose.triggered);
    }

    #[test]
    fn astra_adversarial_math_cases_are_handled_strictly() {
        let trace = "\
a = -1.2e-12\n\
b = 1/0\n\
c = 2 + 3 J\n\
d = \u{2212}4\n\
f = 3*3 = 8 = 7 J\n\
j = 2**3\n\
v = 2, y = 4\n\
KE = 0.5 * 4 * 1000 = 1999 J\n\
v_final = sqrt(2 *";
        let rep = salvage_equations_from_trace("length", Some(trace), "", false);
        assert!(rep.triggered);
        assert!(rep.discarded_truncated_tail);
        let map: BTreeMap<String, &SalvagedEquation> = rep
            .equations
            .iter()
            .map(|e| (e.variable.clone(), e))
            .collect();
        // a = -1.2e-12 preserved (NOT rounded to 0!)
        assert_eq!(map["a"].formatted_value, "-1.2e-12");
        assert!(!map["a"].recalculated);
        // b = 1/0 REJECTED!
        assert!(!map.contains_key("b"));
        // c = 2 + 3 J -> 5 J recalculated!
        assert_eq!(map["c"].formatted_value, "5");
        assert_eq!(map["c"].unit.as_deref(), Some("J"));
        assert!(map["c"].recalculated);
        // d = −4 -> -4
        assert_eq!(map["d"].formatted_value, "-4");
        // f = 3*3 = 8 = 7 J inconsistent literal chain -> REJECTED!
        assert!(!map.contains_key("f"));
        // j = 2**3 unsupported exponentiation -> REJECTED!
        assert!(!map.contains_key("j"));
        // v = 2, y = 4 parsed separately!
        assert_eq!(map["v"].formatted_value, "2");
        assert_eq!(map["y"].formatted_value, "4");
        // KE recalculated 1999 -> 2000 J!
        assert_eq!(map["KE"].formatted_value, "2000");
        assert!(map["KE"].recalculated);
        // Truncated tail excluded!
        assert!(!map.contains_key("v_final"));
    }
}
