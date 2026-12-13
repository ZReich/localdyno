//! Wave 5 — Strictly Zero-Gold-Answer Formal Verifiers & Zero-FLOP Micro-Polishers (`<1ms` CPU):
//!
//! Every verifier in this module evaluates ONLY the request's own constraints + the model's output
//! with **ZERO precomputed answer key** and **ZERO solution leakage** in repair witnesses:
//!
//! - **Tier 1 (Compiler & SQL):**
//!   - `BLOCK8-N26`: Exact DAG-memoized Hindley-Milner Robinson type-unification & occurs-check verifier.
//!   - `BLOCK8-N38`: Exact CFG `NULLABLE`/`FIRST`/`FOLLOW`, nullable-prefix left-recursion, `LL(1)`
//!     conflict & fail-closed bounded language-equivalence verifier.
//!   - `BLOCK8-N35`: Hard SQLite/SQL static window-frame (`LAST_VALUE` frame-end, balanced-paren
//!     comment/string-aware lexer) and unguarded `WITH RECURSIVE` cycle verifier (wired live on
//!     `Workload::SqlAnalytics`).
//! - **Tier 2 (Networking, Packaging & Distributed Systems):**
//!   - `BLOCK8-N58`: Exact IPv4 VLSM subnet partitioning (host-bit alignment, parent containment,
//!     RFC 3021 `/31` & `/32` support, minimal prefix capacity, pairwise disjointness).
//!   - `BLOCK8-N36`: Strict SemVer 2.0.0 dependency SAT (full prerelease precedence, `||` OR groups,
//!     overflow-safe `^`/`~`) & fail-closed transitive CVE ban-range verifier.
//!   - `BLOCK8-N53`: Kleppmann fencing-token + CAS linearizability & Dynamo vector-clock partial-order
//!     / pointwise-max merge verifier.
//! - **Tier 3 (2-Stage Zero-FLOP Polisher -> Selective Witness Escalation):**
//!   - `BLOCK8-N50`/`N54`/`N56`: Stage-1 bounded (`<=6`-step) deterministic CPU micro-polisher for
//!     3-SAT, Graph Coloring, and Bin Packing (`u128` overflow-safe) at `1.000x` tokens, escalating
//!     to Stage-2 ONLY with a minimal 1-line exact deficit/conflict witness if a residual constraint
//!     remains violated.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::OnceLock;
use std::time::Instant;

const MAX_ITEMS: usize = 256;
const MAX_GRAMMAR_STEPS: usize = 512;
const MAX_UNIFY_STEPS: usize = 4096;
const MAX_DEREF_STEPS: usize = 512;
const MAX_DAG_VISITS: usize = 16_384;
const MAX_LANG_STRINGS: usize = 1024;
const MAX_LANG_PARTIALS: usize = 1024;
const MAX_LANG_ROUNDS: usize = 32;
const MAX_SAT_LITERALS: usize = 4096;
const MAX_GRAPH_EDGES: usize = 2048;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FormalStatus {
    Pass,
    PolishedPass,
    Violation,
    NotApplicable,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormalVerifyResult {
    pub verifier: String,
    pub status: FormalStatus,
    pub passed: bool,
    pub witness: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polished_solution: Option<Value>,
    pub polish_steps: usize,
    pub wall_us: u64,
}

// ─────────────────────────────────────────────────────────────────────────────
// TIER 1A · BLOCK8-N26 HINDLEY-MILNER TYPE UNIFICATION + OCCURS-CHECK (DAG-SAFE)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
enum Ty {
    Var(String),
    Con(String, Vec<Ty>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum UnifyErr {
    OccursCycle(String),
    ConstructorMismatch(String),
    ResourceLimit(String),
}

fn parse_ty(s: &str) -> Result<Ty, String> {
    let chars: Vec<char> = s.chars().collect();
    let mut pos = 0usize;
    let t = parse_ty_inner(&chars, &mut pos, 0)?;
    skip_ws(&chars, &mut pos);
    if pos != chars.len() {
        return Err(format!("trailing tokens in type '{s}'"));
    }
    Ok(t)
}

fn skip_ws(chars: &[char], pos: &mut usize) {
    while *pos < chars.len() && chars[*pos].is_whitespace() {
        *pos += 1;
    }
}

fn parse_ident(chars: &[char], pos: &mut usize) -> Result<String, String> {
    skip_ws(chars, pos);
    let start = *pos;
    while *pos < chars.len()
        && (chars[*pos].is_ascii_alphanumeric() || matches!(chars[*pos], '_' | '\''))
    {
        *pos += 1;
    }
    if *pos == start {
        return Err("expected type identifier".into());
    }
    Ok(chars[start..*pos].iter().collect())
}

fn parse_ty_inner(chars: &[char], pos: &mut usize, depth: usize) -> Result<Ty, String> {
    if depth > 24 {
        return Err("type nesting too deep".into());
    }
    let lhs = parse_ty_atom(chars, pos, depth + 1)?;
    skip_ws(chars, pos);
    if *pos + 1 < chars.len() && chars[*pos] == '-' && chars[*pos + 1] == '>' {
        *pos += 2;
        let rhs = parse_ty_inner(chars, pos, depth + 1)?;
        return Ok(Ty::Con("Fn".into(), vec![lhs, rhs]));
    }
    Ok(lhs)
}

fn parse_ty_atom(chars: &[char], pos: &mut usize, depth: usize) -> Result<Ty, String> {
    skip_ws(chars, pos);
    if *pos < chars.len() && chars[*pos] == '(' {
        *pos += 1;
        let inner = parse_ty_inner(chars, pos, depth + 1)?;
        skip_ws(chars, pos);
        if *pos >= chars.len() || chars[*pos] != ')' {
            return Err("unclosed '(' in type".into());
        }
        *pos += 1;
        return Ok(inner);
    }
    let name = parse_ident(chars, pos)?;
    skip_ws(chars, pos);
    if *pos < chars.len() && matches!(chars[*pos], '<' | '[') {
        let close = if chars[*pos] == '<' { '>' } else { ']' };
        *pos += 1;
        let mut args = Vec::new();
        loop {
            skip_ws(chars, pos);
            if *pos < chars.len() && chars[*pos] == close {
                *pos += 1;
                break;
            }
            args.push(parse_ty_inner(chars, pos, depth + 1)?);
            skip_ws(chars, pos);
            if *pos < chars.len() && chars[*pos] == ',' {
                *pos += 1;
                continue;
            }
            if *pos < chars.len() && chars[*pos] == close {
                *pos += 1;
                break;
            }
            return Err(format!(
                "expected ',' or '{close}' in type constructor '{name}'"
            ));
        }
        return Ok(Ty::Con(name, args));
    }
    // Lowercase leading char or `'a` denotes a type variable; uppercase denotes a concrete constructor.
    let first = name.chars().next().unwrap_or('A');
    if first.is_ascii_lowercase() || first == '\'' {
        Ok(Ty::Var(name))
    } else {
        Ok(Ty::Con(name, Vec::new()))
    }
}

/// Follows variable alias chains lazily without expanding subtrees (O(chain_len), cycle-safe).
fn deref_shallow<'a>(mut ty: &'a Ty, subst: &'a BTreeMap<String, Ty>) -> Result<&'a Ty, UnifyErr> {
    let mut visiting: BTreeSet<&str> = BTreeSet::new();
    let mut steps = 0usize;
    while let Ty::Var(v) = ty {
        if !visiting.insert(v.as_str()) {
            return Err(UnifyErr::OccursCycle(format!(
                "occurs-check cycle on type variable '{v}'"
            )));
        }
        steps += 1;
        if steps > MAX_DEREF_STEPS {
            return Err(UnifyErr::ResourceLimit(
                "variable alias dereference limit exceeded".into(),
            ));
        }
        match subst.get(v) {
            Some(next) => ty = next,
            None => break,
        }
    }
    Ok(ty)
}

/// DAG-memoized occurs-check: visits each shared type variable at most once (prevents 2^N blowup).
fn occurs_dag<'a>(
    target: &str,
    ty: &'a Ty,
    subst: &'a BTreeMap<String, Ty>,
    visited_vars: &mut BTreeSet<&'a str>,
    active_vars: &mut BTreeSet<&'a str>,
    budget: &mut usize,
) -> Result<bool, UnifyErr> {
    if *budget == 0 {
        return Err(UnifyErr::ResourceLimit(
            "occurs-check DAG visit budget exceeded".into(),
        ));
    }
    *budget -= 1;

    match ty {
        Ty::Var(v) => {
            if v == target {
                return Ok(true);
            }
            if active_vars.contains(v.as_str()) {
                return Err(UnifyErr::OccursCycle(format!(
                    "occurs-check cycle on type variable '{v}'"
                )));
            }
            if visited_vars.contains(v.as_str()) {
                return Ok(false);
            }
            if let Some(next) = subst.get(v) {
                active_vars.insert(v.as_str());
                let found = occurs_dag(target, next, subst, visited_vars, active_vars, budget)?;
                active_vars.remove(v.as_str());
                if found {
                    return Ok(true);
                }
            }
            visited_vars.insert(v.as_str());
            Ok(false)
        }
        Ty::Con(_, args) => {
            for a in args {
                if occurs_dag(target, a, subst, visited_vars, active_vars, budget)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
    }
}

/// Checks whether a candidate substitution map contains any directed occurs-check cycle using
/// O(V + E) 3-color DFS (no depth-heuristic false positives on long acyclic alias chains!).
fn check_subst_acyclic(subst: &BTreeMap<String, Ty>) -> Result<(), UnifyErr> {
    // 0 = unvisited (absent), 1 = active on DFS stack, 2 = verified acyclic
    let mut color: BTreeMap<&str, u8> = BTreeMap::new();
    let mut budget = MAX_DAG_VISITS;

    fn dfs_ty<'a>(
        ty: &'a Ty,
        subst: &'a BTreeMap<String, Ty>,
        color: &mut BTreeMap<&'a str, u8>,
        budget: &mut usize,
    ) -> Result<(), UnifyErr> {
        if *budget == 0 {
            return Err(UnifyErr::ResourceLimit(
                "substitution acyclicity check budget exceeded".into(),
            ));
        }
        *budget -= 1;
        match ty {
            Ty::Var(v) => {
                if let Some((k, next)) = subst.get_key_value(v.as_str()) {
                    match color.get(k.as_str()).copied().unwrap_or(0) {
                        1 => {
                            return Err(UnifyErr::OccursCycle(format!(
                                "candidate substitution has infinite occurs-check cycle on '{k}'"
                            )));
                        }
                        2 => return Ok(()),
                        _ => {
                            color.insert(k.as_str(), 1);
                            dfs_ty(next, subst, color, budget)?;
                            color.insert(k.as_str(), 2);
                        }
                    }
                }
                Ok(())
            }
            Ty::Con(_, args) => {
                for a in args {
                    dfs_ty(a, subst, color, budget)?;
                }
                Ok(())
            }
        }
    }

    for (k, v) in subst {
        if color.get(k.as_str()).copied().unwrap_or(0) == 0 {
            color.insert(k.as_str(), 1);
            dfs_ty(v, subst, &mut color, &mut budget)?;
            color.insert(k.as_str(), 2);
        }
    }
    Ok(())
}

/// Lazily checks `apply(a, subst) == apply(b, subst)` on a shared DAG without expanding exponential
/// term trees (`x1 = Pair<x0,x0>, ..., x30 = Pair<x29,x29>`).
fn eq_under_subst_dag<'a>(
    raw_a: &'a Ty,
    raw_b: &'a Ty,
    subst: &'a BTreeMap<String, Ty>,
    seen_equal: &mut BTreeSet<(usize, usize)>,
    budget: &mut usize,
) -> Result<bool, UnifyErr> {
    if *budget == 0 {
        return Err(UnifyErr::ResourceLimit(
            "substitution equality verification budget exceeded".into(),
        ));
    }
    *budget -= 1;

    let a = deref_shallow(raw_a, subst)?;
    let b = deref_shallow(raw_b, subst)?;
    if std::ptr::eq(a, b) {
        return Ok(true);
    }
    let pa = a as *const Ty as usize;
    let pb = b as *const Ty as usize;
    let key = if pa <= pb { (pa, pb) } else { (pb, pa) };
    if seen_equal.contains(&key) {
        return Ok(true);
    }
    match (a, b) {
        (Ty::Var(v1), Ty::Var(v2)) => Ok(v1 == v2),
        (Ty::Con(n1, a1), Ty::Con(n2, a2)) => {
            if n1 != n2 || a1.len() != a2.len() {
                return Ok(false);
            }
            for (x, y) in a1.iter().zip(a2.iter()) {
                if !eq_under_subst_dag(x, y, subst, seen_equal, budget)? {
                    return Ok(false);
                }
            }
            seen_equal.insert(key);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// DAG-safe Robinson unification: binds variables without eager subtree cloning, so exponential
/// sharing chains (`x_i = Pair<x_{i-1}, x_{i-1}>`) unify in O(N^2) node visits and O(N) memory.
fn robinson_unify(equations: &[(Ty, Ty)]) -> Result<BTreeMap<String, Ty>, UnifyErr> {
    let mut subst: BTreeMap<String, Ty> = BTreeMap::new();
    let mut work: VecDeque<(Ty, Ty)> = equations.iter().cloned().collect();
    let mut steps = 0usize;
    let mut visit_budget = MAX_DAG_VISITS;

    while let Some((raw_l, raw_r)) = work.pop_front() {
        steps += 1;
        if steps > MAX_UNIFY_STEPS {
            return Err(UnifyErr::ResourceLimit(
                "unification step limit exceeded".into(),
            ));
        }
        let l = deref_shallow(&raw_l, &subst)?.clone();
        let r = deref_shallow(&raw_r, &subst)?.clone();
        match (l, r) {
            (Ty::Var(v1), Ty::Var(v2)) if v1 == v2 => continue,
            (Ty::Var(v), t) | (t, Ty::Var(v)) => {
                let mut visited = BTreeSet::new();
                let mut active = BTreeSet::new();
                if occurs_dag(&v, &t, &subst, &mut visited, &mut active, &mut visit_budget)? {
                    return Err(UnifyErr::OccursCycle(format!(
                        "occurs-check cycle on type variable '{v}'"
                    )));
                }
                subst.insert(v, t);
            }
            (Ty::Con(n1, a1), Ty::Con(n2, a2)) => {
                if n1 != n2 || a1.len() != a2.len() {
                    return Err(UnifyErr::ConstructorMismatch(format!(
                        "constructor mismatch: {n1}/{} vs {n2}/{}",
                        a1.len(),
                        a2.len()
                    )));
                }
                for (x, y) in a1.into_iter().zip(a2.into_iter()) {
                    work.push_back((x, y));
                }
            }
        }
    }
    Ok(subst)
}

#[derive(Debug, Clone, Deserialize)]
pub struct HmUnifyReq {
    /// Type equations like `["List<a> = List<Int>", "a -> b = Int -> Bool"]`.
    pub equations: Vec<String>,
    /// Candidate claims unsatisfiable / occurs-check failure.
    #[serde(default)]
    pub claimed_unsat: bool,
    /// Candidate substitution mapping `var -> type_str`.
    #[serde(default)]
    pub substitution: BTreeMap<String, String>,
}

/// Zero-gold Hindley-Milner Robinson unification verifier (`BLOCK8-N26`).
pub fn verify_hm_unification(req: &HmUnifyReq) -> FormalVerifyResult {
    let t0 = Instant::now();
    if req.equations.is_empty() || req.equations.len() > MAX_ITEMS {
        return FormalVerifyResult {
            verifier: "block8_n26_hm_unify".into(),
            status: FormalStatus::NotApplicable,
            passed: false,
            witness: Some("equations list empty or exceeds limit".into()),
            polished_solution: None,
            polish_steps: 0,
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    let mut parsed_eqs = Vec::with_capacity(req.equations.len());
    for (idx, eq) in req.equations.iter().enumerate() {
        let Some((lhs_s, rhs_s)) = eq.split_once('=') else {
            return FormalVerifyResult {
                verifier: "block8_n26_hm_unify".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(format!("equation #{idx} missing '=': {eq}")),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        };
        let (Ok(l), Ok(r)) = (parse_ty(lhs_s), parse_ty(rhs_s)) else {
            return FormalVerifyResult {
                verifier: "block8_n26_hm_unify".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(format!("malformed type syntax in equation #{idx}: {eq}")),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        };
        parsed_eqs.push((l, r));
    }

    let exact_res = robinson_unify(&parsed_eqs);
    if let Err(UnifyErr::ResourceLimit(msg)) = &exact_res {
        return FormalVerifyResult {
            verifier: "block8_n26_hm_unify".into(),
            status: FormalStatus::NotApplicable,
            passed: false,
            witness: Some(format!("unification verification aborted: {msg}")),
            polished_solution: None,
            polish_steps: 0,
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    if req.claimed_unsat {
        return match exact_res {
            Err(UnifyErr::OccursCycle(_)) | Err(UnifyErr::ConstructorMismatch(_)) => {
                FormalVerifyResult {
                    verifier: "block8_n26_hm_unify".into(),
                    status: FormalStatus::Pass,
                    passed: true,
                    witness: None,
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                }
            }
            Err(UnifyErr::ResourceLimit(msg)) => FormalVerifyResult {
                verifier: "block8_n26_hm_unify".into(),
                status: FormalStatus::NotApplicable,
                passed: false,
                witness: Some(format!("unification verification aborted: {msg}")),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            },
            Ok(_) => FormalVerifyResult {
                verifier: "block8_n26_hm_unify".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(
                    "claimed UNSAT/occurs-check, but a finite unifier exists for all equations"
                        .into(),
                ),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            },
        };
    }

    if let Err(unsat_err) = exact_res {
        let unsat_reason = match unsat_err {
            UnifyErr::OccursCycle(s) | UnifyErr::ConstructorMismatch(s) => s,
            UnifyErr::ResourceLimit(s) => {
                return FormalVerifyResult {
                    verifier: "block8_n26_hm_unify".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some(format!("unification verification aborted: {s}")),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        };
        return FormalVerifyResult {
            verifier: "block8_n26_hm_unify".into(),
            status: FormalStatus::Violation,
            passed: false,
            witness: Some(format!(
                "equations are NOT unifiable ({unsat_reason}); candidate substitution cannot satisfy them"
            )),
            polished_solution: None,
            polish_steps: 0,
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    if req.substitution.len() > MAX_ITEMS {
        return FormalVerifyResult {
            verifier: "block8_n26_hm_unify".into(),
            status: FormalStatus::NotApplicable,
            passed: false,
            witness: Some("candidate substitution exceeds maximum variable limit".into()),
            polished_solution: None,
            polish_steps: 0,
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    // Verify candidate substitution keys + parsed types + O(V+E) acyclicity + DAG-memoized equality.
    let mut cand_subst = BTreeMap::new();
    for (k, v_str) in &req.substitution {
        let key_trim = k.trim();
        match parse_ty(key_trim) {
            Ok(Ty::Var(var_name)) => match parse_ty(v_str) {
                Ok(t) => {
                    cand_subst.insert(var_name, t);
                }
                Err(e) => {
                    return FormalVerifyResult {
                        verifier: "block8_n26_hm_unify".into(),
                        status: FormalStatus::Violation,
                        passed: false,
                        witness: Some(format!("invalid candidate type for '{k}': {e}")),
                        polished_solution: None,
                        polish_steps: 0,
                        wall_us: t0.elapsed().as_micros() as u64,
                    };
                }
            },
            _ => {
                return FormalVerifyResult {
                    verifier: "block8_n26_hm_unify".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(format!(
                        "invalid substitution key '{k}': must be a type variable identifier"
                    )),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        }
    }

    if let Err(err) = check_subst_acyclic(&cand_subst) {
        return match err {
            UnifyErr::OccursCycle(msg) | UnifyErr::ConstructorMismatch(msg) => FormalVerifyResult {
                verifier: "block8_n26_hm_unify".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(msg),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            },
            UnifyErr::ResourceLimit(msg) => FormalVerifyResult {
                verifier: "block8_n26_hm_unify".into(),
                status: FormalStatus::NotApplicable,
                passed: false,
                witness: Some(msg),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            },
        };
    }

    let mut seen_equal: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut eq_budget = MAX_DAG_VISITS;
    for (idx, (l, r)) in parsed_eqs.iter().enumerate() {
        match eq_under_subst_dag(l, r, &cand_subst, &mut seen_equal, &mut eq_budget) {
            Ok(true) => {}
            Ok(false) => {
                return FormalVerifyResult {
                    verifier: "block8_n26_hm_unify".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(format!(
                        "equation #{idx} ('{}') is unsatisfied under candidate substitution",
                        req.equations[idx]
                    )),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
            Err(UnifyErr::OccursCycle(msg)) | Err(UnifyErr::ConstructorMismatch(msg)) => {
                return FormalVerifyResult {
                    verifier: "block8_n26_hm_unify".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(format!("equation #{idx}: {msg}")),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
            Err(UnifyErr::ResourceLimit(msg)) => {
                return FormalVerifyResult {
                    verifier: "block8_n26_hm_unify".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some(format!("equation #{idx} verification aborted: {msg}")),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        }
    }

    FormalVerifyResult {
        verifier: "block8_n26_hm_unify".into(),
        status: FormalStatus::Pass,
        passed: true,
        witness: None,
        polished_solution: None,
        polish_steps: 0,
        wall_us: t0.elapsed().as_micros() as u64,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TIER 1A · BLOCK8-N38 CFG FIRST/FOLLOW, LEFT-RECURSION & LL(1) VERIFIER
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct CfgGrammar {
    start: String,
    nonterminals: BTreeSet<String>,
    prods: BTreeMap<String, Vec<Vec<String>>>,
}

fn parse_cfg(text: &str) -> Result<CfgGrammar, String> {
    let mut start = String::new();
    let mut nonterminals = BTreeSet::new();
    let mut prods: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let Some((lhs_raw, rhs_raw)) = line.split_once("->").or_else(|| line.split_once("::="))
        else {
            return Err(format!("malformed production line: {line}"));
        };
        let lhs = lhs_raw.trim().to_string();
        if lhs.is_empty() {
            return Err("empty LHS nonterminal".into());
        }
        if start.is_empty() {
            start = lhs.clone();
        }
        nonterminals.insert(lhs.clone());
        if nonterminals.len() > MAX_ITEMS {
            return Err("grammar exceeds maximum nonterminal limit".into());
        }
        let entry = prods.entry(lhs).or_default();
        for alt in rhs_raw.split('|') {
            let toks: Vec<String> = alt
                .split_whitespace()
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect();
            if toks.is_empty()
                || (toks.len() == 1
                    && matches!(toks[0].as_str(), "eps" | "ε" | "epsilon" | "EPS"))
            {
                entry.push(Vec::new()); // epsilon production
            } else {
                entry.push(toks);
            }
        }
    }
    if nonterminals.is_empty() {
        return Err("empty CFG grammar".into());
    }
    Ok(CfgGrammar {
        start,
        nonterminals,
        prods,
    })
}

enum Ll1Check {
    Clean,
    Violation(String),
    NonConvergent(String),
}

/// Detects direct or indirect left recursion via nullable-prefix left-corner graph DFS.
fn detect_left_recursion(g: &CfgGrammar, nullable: &BTreeSet<String>) -> Option<String> {
    let mut edges: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (lhs, alts) in &g.prods {
        let adj = edges.entry(lhs.as_str()).or_default();
        for rhs in alts {
            for sym in rhs {
                if g.nonterminals.contains(sym) {
                    adj.insert(sym.as_str());
                    if !nullable.contains(sym) {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
    }

    // 0 = unvisited, 1 = on stack, 2 = done
    let mut color: BTreeMap<&str, u8> = BTreeMap::new();

    fn dfs<'a>(
        u: &'a str,
        edges: &BTreeMap<&'a str, BTreeSet<&'a str>>,
        color: &mut BTreeMap<&'a str, u8>,
    ) -> Option<String> {
        color.insert(u, 1);
        if let Some(nbrs) = edges.get(u) {
            for &v in nbrs {
                match color.get(v).copied().unwrap_or(0) {
                    1 => {
                        return Some(format!(
                            "left recursion detected: nonterminal '{v}' can derive itself as a leftmost symbol (via '{u}')"
                        ));
                    }
                    0 => {
                        if let Some(hit) = dfs(v, edges, color) {
                            return Some(hit);
                        }
                    }
                    _ => {}
                }
            }
        }
        color.insert(u, 2);
        None
    }

    for nt in &g.nonterminals {
        if color.get(nt.as_str()).copied().unwrap_or(0) == 0 {
            if let Some(hit) = dfs(nt.as_str(), &edges, &mut color) {
                return Some(hit);
            }
        }
    }
    None
}

fn check_ll1_and_left_recursion(g: &CfgGrammar) -> Ll1Check {
    let mut nullable: BTreeSet<String> = BTreeSet::new();
    let mut first: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut follow: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for nt in &g.nonterminals {
        first.insert(nt.clone(), BTreeSet::new());
        follow.insert(nt.clone(), BTreeSet::new());
    }
    if let Some(f) = follow.get_mut(&g.start) {
        f.insert("$".into());
    }

    // Fixed-point NULLABLE + FIRST (explicit convergence check)
    let mut converged = false;
    for _ in 0..MAX_GRAMMAR_STEPS {
        let mut changed = false;
        for (lhs, alts) in &g.prods {
            for rhs in alts {
                let mut all_null = true;
                for sym in rhs {
                    if g.nonterminals.contains(sym) {
                        let s_first = first.get(sym).cloned().unwrap_or_default();
                        let l_first = first.get_mut(lhs).unwrap();
                        for t in s_first {
                            if l_first.insert(t) {
                                changed = true;
                            }
                        }
                        if !nullable.contains(sym) {
                            all_null = false;
                            break;
                        }
                    } else {
                        if first.get_mut(lhs).unwrap().insert(sym.clone()) {
                            changed = true;
                        }
                        all_null = false;
                        break;
                    }
                }
                if all_null && nullable.insert(lhs.clone()) {
                    changed = true;
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return Ll1Check::NonConvergent(
            "NULLABLE/FIRST fixed-point did not converge within step budget".into(),
        );
    }

    // Explicit direct & indirect nullable-prefix left-recursion check
    if let Some(lr_witness) = detect_left_recursion(g, &nullable) {
        return Ll1Check::Violation(lr_witness);
    }

    // Fixed-point FOLLOW (explicit convergence check)
    let mut follow_converged = false;
    for _ in 0..MAX_GRAMMAR_STEPS {
        let mut changed = false;
        for (lhs, alts) in &g.prods {
            let lhs_follow = follow.get(lhs).cloned().unwrap_or_default();
            for rhs in alts {
                for i in 0..rhs.len() {
                    let sym = &rhs[i];
                    if !g.nonterminals.contains(sym) {
                        continue;
                    }
                    let mut suffix_nullable = true;
                    for next in &rhs[i + 1..] {
                        if g.nonterminals.contains(next) {
                            let nf = first.get(next).cloned().unwrap_or_default();
                            let sf = follow.get_mut(sym).unwrap();
                            for t in nf {
                                if sf.insert(t) {
                                    changed = true;
                                }
                            }
                            if !nullable.contains(next) {
                                suffix_nullable = false;
                                break;
                            }
                        } else {
                            if follow.get_mut(sym).unwrap().insert(next.clone()) {
                                changed = true;
                            }
                            suffix_nullable = false;
                            break;
                        }
                    }
                    if suffix_nullable {
                        let sf = follow.get_mut(sym).unwrap();
                        for t in &lhs_follow {
                            if sf.insert(t.clone()) {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            follow_converged = true;
            break;
        }
    }
    if !follow_converged {
        return Ll1Check::NonConvergent(
            "FOLLOW fixed-point did not converge within step budget".into(),
        );
    }

    // Check LL(1) table collisions (early return on first conflict to bound CPU)
    for (lhs, alts) in &g.prods {
        let mut table: BTreeMap<String, usize> = BTreeMap::new();
        for (ai, rhs) in alts.iter().enumerate() {
            let mut predict = BTreeSet::new();
            let mut rhs_null = true;
            for sym in rhs {
                if g.nonterminals.contains(sym) {
                    if let Some(sf) = first.get(sym) {
                        predict.extend(sf.iter().cloned());
                    }
                    if !nullable.contains(sym) {
                        rhs_null = false;
                        break;
                    }
                } else {
                    predict.insert(sym.clone());
                    rhs_null = false;
                    break;
                }
            }
            if rhs_null {
                if let Some(lf) = follow.get(lhs) {
                    predict.extend(lf.iter().cloned());
                }
            }
            for lookahead in predict {
                if let Some(&prev_ai) = table.get(&lookahead) {
                    return Ll1Check::Violation(format!(
                        "LL(1) conflict at M[{lhs}, '{lookahead}']: productions #{prev_ai} and #{ai} collide"
                    ));
                }
                table.insert(lookahead, ai);
            }
        }
    }
    Ll1Check::Clean
}

/// Generates ALL terminal strings of length <= `max_len`.
/// Fails CLOSED (`Err`) if any completeness cap or iteration limit is reached — never silently
/// drops strings from the language comparison!
fn bounded_language(g: &CfgGrammar, max_len: usize) -> Result<BTreeSet<Vec<String>>, String> {
    let mut lang: BTreeMap<String, BTreeSet<Vec<String>>> = BTreeMap::new();
    for nt in &g.nonterminals {
        lang.insert(nt.clone(), BTreeSet::new());
    }
    let mut converged = false;
    for _ in 0..MAX_LANG_ROUNDS {
        let mut changed = false;
        for (lhs, alts) in &g.prods {
            let mut new_strs: BTreeSet<Vec<String>> = BTreeSet::new();
            for rhs in alts {
                let mut partials: BTreeSet<Vec<String>> = BTreeSet::new();
                partials.insert(Vec::new());
                for sym in rhs {
                    let mut next_partials: BTreeSet<Vec<String>> = BTreeSet::new();
                    if g.nonterminals.contains(sym) {
                        let choices = lang.get(sym).cloned().unwrap_or_default();
                        for p in &partials {
                            for c in &choices {
                                if p.len() + c.len() <= max_len {
                                    let mut comb = p.clone();
                                    comb.extend(c.iter().cloned());
                                    next_partials.insert(comb);
                                    if next_partials.len() > MAX_LANG_PARTIALS {
                                        return Err(format!(
                                            "bounded language partial set exceeded {MAX_LANG_PARTIALS} strings for '{lhs}'"
                                        ));
                                    }
                                }
                            }
                        }
                    } else {
                        for p in &partials {
                            if p.len() + 1 <= max_len {
                                let mut comb = p.clone();
                                comb.push(sym.clone());
                                next_partials.insert(comb);
                                if next_partials.len() > MAX_LANG_PARTIALS {
                                    return Err(format!(
                                        "bounded language partial set exceeded {MAX_LANG_PARTIALS} strings for '{lhs}'"
                                    ));
                                }
                            }
                        }
                    }
                    partials = next_partials;
                    if partials.is_empty() {
                        break;
                    }
                }
                new_strs.extend(partials);
            }
            let entry = lang.get_mut(lhs).unwrap();
            for s in new_strs {
                if !entry.contains(&s) {
                    if entry.len() >= MAX_LANG_STRINGS {
                        return Err(format!(
                            "bounded language for '{lhs}' exceeded {MAX_LANG_STRINGS} strings (cannot prove exact equivalence)"
                        ));
                    }
                    entry.insert(s);
                    changed = true;
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(format!(
            "bounded language enumeration did not converge within {MAX_LANG_ROUNDS} rounds"
        ));
    }
    Ok(lang.remove(&g.start).unwrap_or_default())
}

#[derive(Debug, Clone, Deserialize)]
pub struct CfgLl1Req {
    /// Candidate grammar to check for LL(1) compliance.
    pub candidate_grammar: String,
    /// Optional original grammar to check bounded language equivalence (`len <= 5`) against!
    #[serde(default)]
    pub original_grammar: Option<String>,
}

/// Zero-gold CFG `LL(1)` conflict, left-recursion & bounded language-equivalence verifier (`BLOCK8-N38`).
pub fn verify_cfg_ll1(req: &CfgLl1Req) -> FormalVerifyResult {
    let t0 = Instant::now();
    let cand = match parse_cfg(&req.candidate_grammar) {
        Ok(g) => g,
        Err(e) => {
            return FormalVerifyResult {
                verifier: "block8_n38_cfg_ll1".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(format!("candidate grammar parse error: {e}")),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
    };

    match check_ll1_and_left_recursion(&cand) {
        Ll1Check::Clean => {}
        Ll1Check::Violation(witness) => {
            return FormalVerifyResult {
                verifier: "block8_n38_cfg_ll1".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(witness),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
        Ll1Check::NonConvergent(msg) => {
            return FormalVerifyResult {
                verifier: "block8_n38_cfg_ll1".into(),
                status: FormalStatus::NotApplicable,
                passed: false,
                witness: Some(msg),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
    }

    if let Some(ref orig_src) = req.original_grammar {
        let orig = match parse_cfg(orig_src) {
            Ok(g) => g,
            Err(e) => {
                return FormalVerifyResult {
                    verifier: "block8_n38_cfg_ll1".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some(format!("original grammar parse error: {e}")),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        };
        let l_orig = match bounded_language(&orig, 5) {
            Ok(l) => l,
            Err(msg) => {
                return FormalVerifyResult {
                    verifier: "block8_n38_cfg_ll1".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some(format!("original grammar equivalence check aborted: {msg}")),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        };
        let l_cand = match bounded_language(&cand, 5) {
            Ok(l) => l,
            Err(msg) => {
                return FormalVerifyResult {
                    verifier: "block8_n38_cfg_ll1".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some(format!("candidate grammar equivalence check aborted: {msg}")),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        };
        if let Some(missing) = l_orig.difference(&l_cand).next() {
            return FormalVerifyResult {
                verifier: "block8_n38_cfg_ll1".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(format!(
                    "language mismatch: valid string '{}' from original grammar is REJECTED by rewritten grammar",
                    if missing.is_empty() {
                        "ε".into()
                    } else {
                        missing.join(" ")
                    }
                )),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
        if let Some(extra) = l_cand.difference(&l_orig).next() {
            return FormalVerifyResult {
                verifier: "block8_n38_cfg_ll1".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(format!(
                    "language mismatch: invalid string '{}' not in original grammar is ACCEPTED by rewritten grammar",
                    if extra.is_empty() {
                        "ε".into()
                    } else {
                        extra.join(" ")
                    }
                )),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
    }

    FormalVerifyResult {
        verifier: "block8_n38_cfg_ll1".into(),
        status: FormalStatus::Pass,
        passed: true,
        witness: None,
        polished_solution: None,
        polish_steps: 0,
        wall_us: t0.elapsed().as_micros() as u64,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TIER 1B · BLOCK8-N35 HARD SQL WINDOW-FRAME & RECURSIVE-CTE STATIC GUARD
// ─────────────────────────────────────────────────────────────────────────────

fn sql_fence_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)```(?:sql|sqlite|postgres|postgresql)?\s*(.*?)```").unwrap()
    })
}

fn cte_depth_guard_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(depth|hops|level|step|iter|dist|distance|len|length)\s*<=?").unwrap()
    })
}

fn numeric_frame_bound_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\b\d+\s+(PRECEDING|FOLLOWING)\b").unwrap())
}

fn extract_sql_candidate(text: &str) -> Option<String> {
    if let Some(cap) = sql_fence_regex().captures(text) {
        let inner = cap[1].trim();
        if !inner.is_empty() {
            return Some(inner.to_string());
        }
    }
    let up = text.to_ascii_uppercase();
    if up.contains("SELECT ") && (up.contains(" FROM ") || up.contains("WITH RECURSIVE")) {
        return Some(text.trim().to_string());
    }
    None
}

/// Strips SQL `--` line comments, `/* ... */` block comments, `'...'` string literals, and
/// `"..."` quoted identifiers while simultaneously verifying quote/comment/parenthesis balance!
fn strip_sql_comments_strings_and_check_balance(sql: &str) -> Result<String, String> {
    let bytes = sql.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut depth: i32 = 0;

    while i < bytes.len() {
        let b = bytes[i];
        // Line comment `-- ...`
        if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
            out.push(b' ');
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */`
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            out.push(b' ');
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err("SQL syntax violation: unclosed block comment '/*'".into());
            }
            continue;
        }
        // Single-quoted string literal `'...'` (with `''` escapes)
        if b == b'\'' {
            out.extend_from_slice(b"''");
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\'' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err("SQL syntax violation: unclosed string literal".into());
            }
            continue;
        }
        // Double-quoted identifier `"..."` (with `""` escapes)
        if b == b'"' {
            out.push(b'"');
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'"' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                        out.extend_from_slice(b"\"\"");
                        i += 2;
                        continue;
                    }
                    out.push(b'"');
                    i += 1;
                    closed = true;
                    break;
                }
                out.push(bytes[i]);
                i += 1;
            }
            if !closed {
                return Err("SQL syntax violation: unclosed quoted identifier".into());
            }
            continue;
        }
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth < 0 {
                return Err("SQL syntax violation: unmatched closing ')'".into());
            }
        }
        out.push(b);
        i += 1;
    }

    if depth != 0 {
        return Err("SQL syntax violation: unclosed parenthesis '('".into());
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn find_matching_paren(bytes: &[u8], open_idx: usize) -> Option<usize> {
    if bytes.get(open_idx) != Some(&b'(') {
        return None;
    }
    let mut depth = 0i32;
    for (idx, &b) in bytes.iter().enumerate().skip(open_idx) {
        if b == b'(' {
            depth += 1;
        } else if b == b')' {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}

/// Extracts every `OVER (<window_spec>)` attached to a `LAST_VALUE(<expr>)` call using balanced
/// parenthesis scanning so nested expressions like `LAST_VALUE(COALESCE(a, b))` are handled cleanly!
fn extract_last_value_window_specs(up_clean_sql: &str) -> Vec<String> {
    let bytes = up_clean_sql.as_bytes();
    let needle = b"LAST_VALUE";
    let mut specs = Vec::new();
    let mut i = 0usize;

    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let prev_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
            let after_kw = i + needle.len();
            let next_ok = after_kw >= bytes.len() || !is_ident_byte(bytes[after_kw]);
            if prev_ok && next_ok {
                let mut p = after_kw;
                while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                    p += 1;
                }
                if let Some(arg_close) = find_matching_paren(bytes, p) {
                    let mut q = arg_close + 1;
                    while q < bytes.len() && bytes[q].is_ascii_whitespace() {
                        q += 1;
                    }
                    // Skip optional `IGNORE NULLS` / `RESPECT NULLS` / `FILTER (...)` before `OVER`
                    if bytes[q..].starts_with(b"IGNORE") || bytes[q..].starts_with(b"RESPECT") {
                        while q < bytes.len() && !bytes[q..].starts_with(b"OVER") {
                            q += 1;
                        }
                    }
                    if bytes[q..].starts_with(b"OVER") {
                        let after_over = q + 4;
                        let over_ok = after_over >= bytes.len() || !is_ident_byte(bytes[after_over]);
                        if over_ok {
                            let mut w = after_over;
                            while w < bytes.len() && bytes[w].is_ascii_whitespace() {
                                w += 1;
                            }
                            if let Some(win_close) = find_matching_paren(bytes, w) {
                                specs.push(up_clean_sql[w + 1..win_close].to_string());
                                i = win_close + 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }
    specs
}

/// Zero-gold Hard SQL static verifier (`BLOCK8-N35`):
/// Catches `LAST_VALUE` default frame-end trap (with balanced-paren & comment/string stripping),
/// `WITH RECURSIVE` unguarded cycle hazard, and unmatched parentheses/quotes in `<100us` CPU.
pub fn verify_hard_sql_static(prompt_context: &str, response_text: &str) -> FormalVerifyResult {
    let t0 = Instant::now();
    let Some(sql) = extract_sql_candidate(response_text) else {
        return FormalVerifyResult {
            verifier: "block8_n35_sql_guard".into(),
            status: FormalStatus::NotApplicable,
            passed: true,
            witness: None,
            polished_solution: None,
            polish_steps: 0,
            wall_us: t0.elapsed().as_micros() as u64,
        };
    };

    // 1. Strip comments/strings and verify balanced quotes, comments, and parentheses
    let clean_sql = match strip_sql_comments_strings_and_check_balance(&sql) {
        Ok(s) => s,
        Err(msg) => {
            return FormalVerifyResult {
                verifier: "block8_n35_sql_guard".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(msg),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
    };

    let up_sql = clean_sql.to_ascii_uppercase();
    let up_prompt = prompt_context.to_ascii_uppercase();

    // 2. Classic `LAST_VALUE(...) OVER (ORDER BY ...)` default frame-end trap!
    // SQL defaults to `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`, so `LAST_VALUE` returns
    // the CURRENT row instead of the partition's last row unless `UNBOUNDED FOLLOWING` is specified.
    // Respect intentional sliding/running windows (`CURRENT ROW`, `RUNNING`, numeric `N PRECEDING`).
    let prompt_wants_running_window = up_prompt.contains("CURRENT ROW")
        || up_prompt.contains("RUNNING")
        || up_prompt.contains("CUMULATIVE")
        || up_prompt.contains("SLIDING")
        || up_prompt.contains("MOVING WINDOW");

    if !prompt_wants_running_window {
        for window_spec in extract_last_value_window_specs(&up_sql) {
            let has_order_by = window_spec.contains("ORDER BY");
            let has_unbounded_following = window_spec.contains("UNBOUNDED FOLLOWING");
            let has_explicit_numeric_frame = numeric_frame_bound_regex().is_match(&window_spec);
            if has_order_by && !has_unbounded_following && !has_explicit_numeric_frame {
                return FormalVerifyResult {
                    verifier: "block8_n35_sql_guard".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(
                        "SQL window-frame trap: LAST_VALUE(...) OVER (... ORDER BY ...) defaults to frame end CURRENT ROW; specify `ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING` to read the partition's true last value"
                            .into(),
                    ),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        }
    }

    // 3. Unguarded `WITH RECURSIVE ... UNION ALL` infinite-cycle hazard on graph/cycle prompts!
    if up_sql.contains("WITH RECURSIVE") && up_sql.contains("UNION ALL") {
        let graph_or_cycle_prompt = up_prompt.contains("CYCLE")
            || up_prompt.contains("GRAPH")
            || up_prompt.contains("SHORTEST")
            || up_prompt.contains("HOPS")
            || up_prompt.contains("PATH");
        let has_cycle_guard = up_sql.contains("INSTR(")
            || up_sql.contains("STRPOS(")
            || up_sql.contains("LOCATE(")
            || up_sql.contains("NOT LIKE")
            || up_sql.contains("NOT IN")
            || up_sql.contains("POSITION(")
            || up_sql.contains("ARRAY_POSITION(")
            || up_sql.contains("ANY(")
            || up_sql.contains("CYCLE ")
            || cte_depth_guard_regex().is_match(&up_sql);
        if graph_or_cycle_prompt && !has_cycle_guard {
            return FormalVerifyResult {
                verifier: "block8_n35_sql_guard".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(
                    "Recursive CTE infinite-cycle hazard: `WITH RECURSIVE ... UNION ALL` on graph/path traversal lacks a visited-path check (`INSTR(path, ...)=0` / `NOT LIKE`) or depth bound"
                        .into(),
                ),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
    }

    FormalVerifyResult {
        verifier: "block8_n35_sql_guard".into(),
        status: FormalStatus::Pass,
        passed: true,
        witness: None,
        polished_solution: None,
        polish_steps: 0,
        wall_us: t0.elapsed().as_micros() as u64,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TIER 2A · BLOCK8-N58 IPv4 VLSM SUBNET PARTITIONING & CIDR ALIGNMENT CHECKER
// ─────────────────────────────────────────────────────────────────────────────

fn parse_cidr(cidr: &str) -> Result<(u32, u8, u32, u32), String> {
    let (ip_s, pfx_s) = cidr
        .trim()
        .split_once('/')
        .ok_or_else(|| format!("CIDR missing '/prefix': {cidr}"))?;
    let pfx_trim = pfx_s.trim();
    if pfx_trim.len() > 1 && pfx_trim.starts_with('0') {
        return Err(format!("leading zero in prefix length '{cidr}'"));
    }
    let pfx: u8 = pfx_trim
        .parse()
        .map_err(|_| format!("invalid prefix length in '{cidr}'"))?;
    if pfx > 32 {
        return Err(format!("prefix /{pfx} out of range 0..=32"));
    }
    let octs: Vec<&str> = ip_s.trim().split('.').collect();
    if octs.len() != 4 {
        return Err(format!("invalid IPv4 address '{ip_s}'"));
    }
    let mut ip: u32 = 0;
    for o in octs {
        if o.len() > 1 && o.starts_with('0') {
            return Err(format!("leading zero in IPv4 octet '{o}' in '{cidr}'"));
        }
        let v: u8 = o
            .parse()
            .map_err(|_| format!("invalid IPv4 octet '{o}' in '{cidr}'"))?;
        ip = (ip << 8) | (v as u32);
    }
    let mask: u32 = if pfx == 0 { 0 } else { !0u32 << (32 - pfx) };
    if (ip & !mask) != 0 {
        return Err(format!(
            "misaligned network address '{cidr}': host bits are non-zero"
        ));
    }
    let size_minus_1 = !mask;
    Ok((ip, pfx, ip, ip.saturating_add(size_minus_1)))
}

/// Usable host capacity for an IPv4 CIDR prefix (supports RFC 3021 `/31` = 2 and `/32` = 1).
fn usable_hosts(pfx: u8) -> u64 {
    match pfx {
        32 => 1,
        31 => 2,
        0..=30 => (1u64 << (32 - pfx)) - 2,
        _ => 0,
    }
}

/// Tightest valid IPv4 prefix that fits `hosts` usable addresses; returns `None` for 0 or
/// `> 2^32 - 2` (`4_294_967_294`), which cannot be satisfied by any IPv4 CIDR block.
fn minimal_vlsm_prefix(hosts: u32) -> Option<u8> {
    match hosts {
        0 => None,
        1 => Some(32),
        2 => Some(31),
        h => (0u8..=30).rev().find(|&pfx| usable_hosts(pfx) >= h as u64),
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VlsmReq {
    pub parent_cidr: String,
    pub required_hosts: Vec<u32>,
    pub allocated_cidrs: Vec<String>,
    #[serde(default = "default_true")]
    pub enforce_minimal_prefix: bool,
}

fn default_true() -> bool {
    true
}

/// Zero-gold IPv4 VLSM subnet alignment, containment, capacity & disjointness checker (`BLOCK8-N58`).
pub fn verify_vlsm_subnets(req: &VlsmReq) -> FormalVerifyResult {
    let t0 = Instant::now();
    let (_, _, p_start, p_end) = match parse_cidr(&req.parent_cidr) {
        Ok(p) => p,
        Err(e) => {
            return FormalVerifyResult {
                verifier: "block8_n58_vlsm_cidr".into(),
                status: FormalStatus::NotApplicable,
                passed: false,
                witness: Some(format!("invalid parent_cidr: {e}")),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
    };
    if req.required_hosts.is_empty()
        || req.required_hosts.len() > MAX_ITEMS
        || req.required_hosts.len() != req.allocated_cidrs.len()
    {
        return FormalVerifyResult {
            verifier: "block8_n58_vlsm_cidr".into(),
            status: FormalStatus::Violation,
            passed: false,
            witness: Some(format!(
                "subnet count mismatch or invalid size: required {} subnets, got {}",
                req.required_hosts.len(),
                req.allocated_cidrs.len()
            )),
            polished_solution: None,
            polish_steps: 0,
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    let mut ranges: Vec<(u32, u32, usize, &str)> = Vec::with_capacity(req.allocated_cidrs.len());
    for (idx, (&hosts, cidr)) in req
        .required_hosts
        .iter()
        .zip(req.allocated_cidrs.iter())
        .enumerate()
    {
        let Some(min_pfx) = minimal_vlsm_prefix(hosts) else {
            return FormalVerifyResult {
                verifier: "block8_n58_vlsm_cidr".into(),
                status: FormalStatus::NotApplicable,
                passed: false,
                witness: Some(format!(
                    "subnet #{idx}: impossible IPv4 host requirement {hosts} (valid range: 1..=4294967294)"
                )),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        };
        let (_, pfx, s, e) = match parse_cidr(cidr) {
            Ok(v) => v,
            Err(err) => {
                return FormalVerifyResult {
                    verifier: "block8_n58_vlsm_cidr".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(format!("subnet #{idx} ({cidr}): {err}")),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        };
        if s < p_start || e > p_end {
            return FormalVerifyResult {
                verifier: "block8_n58_vlsm_cidr".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(format!(
                    "subnet #{idx} ({cidr}) falls outside parent block {}",
                    req.parent_cidr
                )),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
        if usable_hosts(pfx) < hosts as u64 {
            return FormalVerifyResult {
                verifier: "block8_n58_vlsm_cidr".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(format!(
                    "subnet #{idx} ({cidr}) too small for {hosts} usable hosts (has {}, needs /{min_pfx} or wider)",
                    usable_hosts(pfx)
                )),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
        if req.enforce_minimal_prefix && pfx < min_pfx {
            return FormalVerifyResult {
                verifier: "block8_n58_vlsm_cidr".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(format!(
                    "subnet #{idx} ({cidr}) over-allocated for {hosts} hosts (tightest VLSM prefix is /{min_pfx})"
                )),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
        ranges.push((s, e, idx, cidr.as_str()));
    }

    ranges.sort_by_key(|r| (r.0, r.1));
    for w in ranges.windows(2) {
        if w[1].0 <= w[0].1 {
            return FormalVerifyResult {
                verifier: "block8_n58_vlsm_cidr".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(format!(
                    "overlapping subnets: #{} ({}) overlaps #{} ({})",
                    w[0].2, w[0].3, w[1].2, w[1].3
                )),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }
    }

    FormalVerifyResult {
        verifier: "block8_n58_vlsm_cidr".into(),
        status: FormalStatus::Pass,
        passed: true,
        witness: None,
        polished_solution: None,
        polish_steps: 0,
        wall_us: t0.elapsed().as_micros() as u64,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TIER 2B · BLOCK8-N36 SEMVER 2.0.0 DEPENDENCY SAT & CVE CHECKER
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
enum PreIdent {
    Num(u64),
    AlphaNum(String),
}

impl Ord for PreIdent {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (PreIdent::Num(a), PreIdent::Num(b)) => a.cmp(b),
            // SemVer 2.0.0 §11.4.3: numeric identifiers always have lower precedence than non-numeric.
            (PreIdent::Num(_), PreIdent::AlphaNum(_)) => Ordering::Less,
            (PreIdent::AlphaNum(_), PreIdent::Num(_)) => Ordering::Greater,
            (PreIdent::AlphaNum(a), PreIdent::AlphaNum(b)) => a.cmp(b),
        }
    }
}

impl PartialOrd for PreIdent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SemVer {
    major: u64,
    minor: u64,
    patch: u64,
    pre: Vec<PreIdent>,
}

impl Ord for SemVer {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.major, self.minor, self.patch)
            .cmp(&(other.major, other.minor, other.patch))
            .then_with(|| match (self.pre.is_empty(), other.pre.is_empty()) {
                // SemVer 2.0.0 §11.3: a normal version has higher precedence than a pre-release version.
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                (false, false) => self.pre.cmp(&other.pre),
            })
    }
}

impl PartialOrd for SemVer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn parse_semver_num(part: &str, full: &str, label: &str) -> Result<u64, String> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("bad {label} in '{full}'"));
    }
    if part.len() > 1 && part.starts_with('0') {
        return Err(format!("leading zero not allowed in {label} of '{full}'"));
    }
    part.parse()
        .map_err(|_| format!("{label} overflow in '{full}'"))
}

fn parse_semver(s: &str) -> Result<SemVer, String> {
    let raw = s.trim().strip_prefix('v').unwrap_or(s.trim());
    if raw.is_empty() {
        return Err(format!("empty SemVer '{s}'"));
    }
    // Split build metadata `+...` first (validate non-empty identifiers, ignore for precedence).
    let without_build = if let Some((left, build)) = raw.split_once('+') {
        if build.is_empty() {
            return Err(format!("empty build metadata in '{s}'"));
        }
        for ident in build.split('.') {
            if ident.is_empty()
                || !ident
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            {
                return Err(format!("invalid build metadata identifier '{ident}' in '{s}'"));
            }
        }
        left
    } else {
        raw
    };

    // Split pre-release `-...` next.
    let (core, pre) = if let Some((left, pre_str)) = without_build.split_once('-') {
        if pre_str.is_empty() {
            return Err(format!("empty pre-release tag in '{s}'"));
        }
        let mut idents = Vec::new();
        for ident in pre_str.split('.') {
            if ident.is_empty()
                || !ident
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            {
                return Err(format!("invalid pre-release identifier '{ident}' in '{s}'"));
            }
            if ident.bytes().all(|b| b.is_ascii_digit()) {
                if ident.len() > 1 && ident.starts_with('0') {
                    return Err(format!(
                        "leading zero in numeric pre-release '{ident}' of '{s}'"
                    ));
                }
                let n: u64 = ident
                    .parse()
                    .map_err(|_| format!("pre-release numeric overflow in '{s}'"))?;
                idents.push(PreIdent::Num(n));
            } else {
                idents.push(PreIdent::AlphaNum(ident.to_string()));
            }
        }
        (left, idents)
    } else {
        (without_build, Vec::new())
    };

    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() != 3 {
        return Err(format!("invalid SemVer '{s}' (expected major.minor.patch)"));
    }
    Ok(SemVer {
        major: parse_semver_num(parts[0], s, "major")?,
        minor: parse_semver_num(parts[1], s, "minor")?,
        patch: parse_semver_num(parts[2], s, "patch")?,
        pre,
    })
}

fn semver_satisfies_clause(v: &SemVer, clause: &str) -> Result<bool, String> {
    let c = clause.trim();
    if c.is_empty() {
        return Err("empty comparator clause".into());
    }
    if c == "*" {
        return Ok(true);
    }
    if let Some(rest) = c.strip_prefix('^') {
        let base = parse_semver(rest)?;
        if v < &base {
            return Ok(false);
        }
        let upper_core: Option<(u64, u64, u64)> = if base.major > 0 {
            base.major.checked_add(1).map(|m| (m, 0, 0))
        } else if base.minor > 0 {
            base.minor.checked_add(1).map(|m| (0, m, 0))
        } else {
            base.patch.checked_add(1).map(|p| (0, 0, p))
        };
        return Ok(match upper_core {
            Some(u) => (v.major, v.minor, v.patch) < u,
            None => true, // overflow -> unbounded upper
        });
    }
    if let Some(rest) = c.strip_prefix('~') {
        let base = parse_semver(rest)?;
        if v < &base {
            return Ok(false);
        }
        let upper_core = base.minor.checked_add(1).map(|m| (base.major, m, 0));
        return Ok(match upper_core {
            Some(u) => (v.major, v.minor, v.patch) < u,
            None => true,
        });
    }
    if let Some(rest) = c.strip_prefix(">=") {
        return Ok(v >= &parse_semver(rest)?);
    }
    if let Some(rest) = c.strip_prefix("<=") {
        return Ok(v <= &parse_semver(rest)?);
    }
    if let Some(rest) = c.strip_prefix("!=") {
        return Ok(v != &parse_semver(rest)?);
    }
    if let Some(rest) = c.strip_prefix('>') {
        return Ok(v > &parse_semver(rest)?);
    }
    if let Some(rest) = c.strip_prefix('<') {
        return Ok(v < &parse_semver(rest)?);
    }
    if let Some(rest) = c.strip_prefix('=') {
        return Ok(v == &parse_semver(rest)?);
    }
    Ok(v == &parse_semver(c)?)
}

/// Evaluates `||` OR branches of `,`-delimited AND comparator clauses; fails closed (`Err`) on
/// any malformed or unsupported syntax.
fn semver_satisfies_expr(v: &SemVer, expr: &str) -> Result<bool, String> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err("empty SemVer constraint expression".into());
    }
    let mut matched_any_branch = false;
    for branch in trimmed.split("||") {
        let b = branch.trim();
        if b.is_empty() {
            return Err(format!("empty '||' branch in SemVer expression '{expr}'"));
        }
        let mut branch_ok = true;
        for clause in b.split(',') {
            if !semver_satisfies_clause(v, clause)? {
                branch_ok = false;
            }
        }
        if branch_ok {
            matched_any_branch = true;
        }
    }
    Ok(matched_any_branch)
}

#[derive(Debug, Clone, Deserialize)]
pub struct SemVerSatReq {
    /// Required constraints per package: `{"pkg": ["^0.2.3", "<0.3.0"]}`.
    pub constraints: BTreeMap<String, Vec<String>>,
    /// Vulnerable CVE version expressions per package that MUST NOT match: `{"pkg": [">=0.2.4, <0.2.7"]}`.
    #[serde(default)]
    pub cve_bans: BTreeMap<String, Vec<String>>,
    /// Candidate resolved lockfile: `{"pkg": "0.2.7"}`.
    pub lockfile: BTreeMap<String, String>,
}

/// Zero-gold SemVer 2.0.0 dependency & transitive CVE ban verifier (`BLOCK8-N36`).
pub fn verify_semver_lockfile(req: &SemVerSatReq) -> FormalVerifyResult {
    let t0 = Instant::now();
    if req.constraints.is_empty() && req.cve_bans.is_empty() {
        return FormalVerifyResult {
            verifier: "block8_n36_semver_sat".into(),
            status: FormalStatus::NotApplicable,
            passed: false,
            witness: Some("both constraints and cve_bans are empty".into()),
            polished_solution: None,
            polish_steps: 0,
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    // Parse & validate EVERY package version in the lockfile up front!
    let mut parsed_lock: BTreeMap<&str, SemVer> = BTreeMap::new();
    for (pkg, ver_str) in &req.lockfile {
        match parse_semver(ver_str) {
            Ok(v) => {
                parsed_lock.insert(pkg.as_str(), v);
            }
            Err(e) => {
                return FormalVerifyResult {
                    verifier: "block8_n36_semver_sat".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(format!("package '{pkg}': {e}")),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
        }
    }

    // 1. Check all declared version constraints
    for (pkg, reqs) in &req.constraints {
        let Some(v) = parsed_lock.get(pkg.as_str()) else {
            return FormalVerifyResult {
                verifier: "block8_n36_semver_sat".into(),
                status: FormalStatus::Violation,
                passed: false,
                witness: Some(format!("lockfile missing required package '{pkg}'")),
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        };
        let ver_str = &req.lockfile[pkg];
        for expr in reqs {
            match semver_satisfies_expr(v, expr) {
                Ok(true) => {}
                Ok(false) => {
                    return FormalVerifyResult {
                        verifier: "block8_n36_semver_sat".into(),
                        status: FormalStatus::Violation,
                        passed: false,
                        witness: Some(format!(
                            "package '{pkg}@{ver_str}' violates constraint '{expr}'"
                        )),
                        polished_solution: None,
                        polish_steps: 0,
                        wall_us: t0.elapsed().as_micros() as u64,
                    };
                }
                Err(e) => {
                    return FormalVerifyResult {
                        verifier: "block8_n36_semver_sat".into(),
                        status: FormalStatus::NotApplicable,
                        passed: false,
                        witness: Some(format!("unparseable constraint '{expr}' for '{pkg}': {e}")),
                        polished_solution: None,
                        polish_steps: 0,
                        wall_us: t0.elapsed().as_micros() as u64,
                    };
                }
            }
        }
    }

    // 2. Check CVE bans across ALL packages present in `req.lockfile` (including transitive deps!)
    //    Fail CLOSED (`NotApplicable, passed: false`) on any unparseable ban expression!
    for (pkg, bans) in &req.cve_bans {
        if let Some(v) = parsed_lock.get(pkg.as_str()) {
            let ver_str = &req.lockfile[pkg];
            for ban in bans {
                match semver_satisfies_expr(v, ban) {
                    Ok(true) => {
                        return FormalVerifyResult {
                            verifier: "block8_n36_semver_sat".into(),
                            status: FormalStatus::Violation,
                            passed: false,
                            witness: Some(format!(
                                "CVE violation: package '{pkg}@{ver_str}' falls inside banned range '{ban}'"
                            )),
                            polished_solution: None,
                            polish_steps: 0,
                            wall_us: t0.elapsed().as_micros() as u64,
                        };
                    }
                    Ok(false) => {}
                    Err(e) => {
                        return FormalVerifyResult {
                            verifier: "block8_n36_semver_sat".into(),
                            status: FormalStatus::NotApplicable,
                            passed: false,
                            witness: Some(format!(
                                "unparseable CVE ban expression '{ban}' for '{pkg}': {e}"
                            )),
                            polished_solution: None,
                            polish_steps: 0,
                            wall_us: t0.elapsed().as_micros() as u64,
                        };
                    }
                }
            }
        }
    }

    FormalVerifyResult {
        verifier: "block8_n36_semver_sat".into(),
        status: FormalStatus::Pass,
        passed: true,
        witness: None,
        polished_solution: None,
        polish_steps: 0,
        wall_us: t0.elapsed().as_micros() as u64,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TIER 2C · BLOCK8-N53 KLEPPMANN FENCING-CAS & DYNAMO VECTOR-CLOCK CHECKER
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct FencingOp {
    pub token: u64,
    pub expected_val: String,
    pub new_val: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FencingVClockReq {
    #[serde(default)]
    pub mode: String, // "fencing_cas" | "vclock"
    // Fencing-CAS fields
    #[serde(default)]
    pub initial_val: String,
    #[serde(default)]
    pub initial_max_token: u64,
    #[serde(default)]
    pub ops: Vec<FencingOp>,
    #[serde(default)]
    pub claimed_outcomes: Vec<bool>,
    #[serde(default)]
    pub claimed_final_val: Option<String>,
    #[serde(default)]
    pub claimed_final_max_token: Option<u64>,
    // Vector-Clock fields
    #[serde(default)]
    pub vc_a: BTreeMap<String, u64>,
    #[serde(default)]
    pub vc_b: BTreeMap<String, u64>,
    #[serde(default)]
    pub claimed_relation: Option<String>, // "BEFORE" | "AFTER" | "EQUAL" | "CONCURRENT"
    #[serde(default)]
    pub claimed_merge: Option<BTreeMap<String, u64>>,
}

/// Zero-gold Kleppmann Fencing-CAS & Dynamo Vector-Clock verifier (`BLOCK8-N53`).
pub fn verify_fencing_and_vclock(req: &FencingVClockReq) -> FormalVerifyResult {
    let t0 = Instant::now();
    match req.mode.trim().to_ascii_lowercase().as_str() {
        "vclock" => {
            if req.claimed_relation.is_none() && req.claimed_merge.is_none() {
                return FormalVerifyResult {
                    verifier: "block8_n53_fencing_vclock".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some(
                        "vclock mode requires claimed_relation and/or claimed_merge".into(),
                    ),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
            let mut keys: BTreeSet<&str> = BTreeSet::new();
            for k in req.vc_a.keys().chain(req.vc_b.keys()) {
                keys.insert(k.as_str());
            }
            let mut a_le_b = true;
            let mut b_le_a = true;
            let mut exact_merge: BTreeMap<String, u64> = BTreeMap::new();
            for k in keys {
                let av = *req.vc_a.get(k).unwrap_or(&0);
                let bv = *req.vc_b.get(k).unwrap_or(&0);
                if av > bv {
                    a_le_b = false;
                }
                if bv > av {
                    b_le_a = false;
                }
                let m = av.max(bv);
                if m > 0 {
                    exact_merge.insert(k.to_string(), m);
                }
            }
            let exact_rel = match (a_le_b, b_le_a) {
                (true, true) => "EQUAL",
                (true, false) => "BEFORE",
                (false, true) => "AFTER",
                (false, false) => "CONCURRENT",
            };
            if let Some(ref rel) = req.claimed_relation {
                if !rel.trim().eq_ignore_ascii_case(exact_rel) {
                    return FormalVerifyResult {
                        verifier: "block8_n53_fencing_vclock".into(),
                        status: FormalStatus::Violation,
                        passed: false,
                        witness: Some(format!(
                            "vector-clock partial-order violation: claimed '{}' does not satisfy coordinatewise dominance over vc_a vs vc_b",
                            rel.trim()
                        )),
                        polished_solution: None,
                        polish_steps: 0,
                        wall_us: t0.elapsed().as_micros() as u64,
                    };
                }
            }
            if let Some(ref merge) = req.claimed_merge {
                let norm_claimed: BTreeMap<String, u64> = merge
                    .iter()
                    .filter(|(_, &v)| v > 0)
                    .map(|(k, &v)| (k.clone(), v))
                    .collect();
                if norm_claimed != exact_merge {
                    return FormalVerifyResult {
                        verifier: "block8_n53_fencing_vclock".into(),
                        status: FormalStatus::Violation,
                        passed: false,
                        witness: Some(
                            "vector-clock merge violation: merged clock is not the pointwise max across all nodes"
                                .into(),
                        ),
                        polished_solution: None,
                        polish_steps: 0,
                        wall_us: t0.elapsed().as_micros() as u64,
                    };
                }
            }
            FormalVerifyResult {
                verifier: "block8_n53_fencing_vclock".into(),
                status: FormalStatus::Pass,
                passed: true,
                witness: None,
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            }
        }
        "fencing_cas" => {
            if req.ops.len() > MAX_ITEMS {
                return FormalVerifyResult {
                    verifier: "block8_n53_fencing_vclock".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some("fencing_cas ops list exceeds limit".into()),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
            if req.claimed_outcomes.is_empty()
                && req.claimed_final_val.is_none()
                && req.claimed_final_max_token.is_none()
            {
                return FormalVerifyResult {
                    verifier: "block8_n53_fencing_vclock".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some(
                        "fencing_cas mode requires claimed_outcomes, claimed_final_val, or claimed_final_max_token"
                            .into(),
                    ),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
            if !req.claimed_outcomes.is_empty() && req.claimed_outcomes.len() != req.ops.len() {
                return FormalVerifyResult {
                    verifier: "block8_n53_fencing_vclock".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(format!(
                        "claimed_outcomes length ({}) does not match ops length ({})",
                        req.claimed_outcomes.len(),
                        req.ops.len()
                    )),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }

            let mut cur_val = req.initial_val.clone();
            let mut max_tok = req.initial_max_token;
            for (idx, op) in req.ops.iter().enumerate() {
                let stale = op.token < max_tok;
                let ok = if stale {
                    false // Stale fencing token MUST be rejected!
                } else if cur_val != op.expected_val {
                    false // Failed CAS MUST be rejected WITHOUT mutating max_tok!
                } else {
                    max_tok = op.token;
                    cur_val = op.new_val.clone();
                    true
                };
                if let Some(&claimed_ok) = req.claimed_outcomes.get(idx) {
                    if claimed_ok != ok {
                        let reason = if stale {
                            "stale fencing token accepted/rejected inconsistently"
                        } else {
                            "CAS precondition mismatch (note: failed CAS must NOT advance max_tok)"
                        };
                        return FormalVerifyResult {
                            verifier: "block8_n53_fencing_vclock".into(),
                            status: FormalStatus::Violation,
                            passed: false,
                            witness: Some(format!(
                                "fencing-CAS op #{idx} failed invariant: {reason}"
                            )),
                            polished_solution: None,
                            polish_steps: 0,
                            wall_us: t0.elapsed().as_micros() as u64,
                        };
                    }
                }
            }
            if let Some(ref fv) = req.claimed_final_val {
                if fv != &cur_val {
                    return FormalVerifyResult {
                        verifier: "block8_n53_fencing_vclock".into(),
                        status: FormalStatus::Violation,
                        passed: false,
                        witness: Some(format!(
                            "fencing-CAS final value '{fv}' violates linearizable replay"
                        )),
                        polished_solution: None,
                        polish_steps: 0,
                        wall_us: t0.elapsed().as_micros() as u64,
                    };
                }
            }
            if let Some(ft) = req.claimed_final_max_token {
                if ft != max_tok {
                    return FormalVerifyResult {
                        verifier: "block8_n53_fencing_vclock".into(),
                        status: FormalStatus::Violation,
                        passed: false,
                        witness: Some(format!(
                            "fencing-CAS final max_token {ft} violates invariant (failed CAS must not advance max_tok)"
                        )),
                        polished_solution: None,
                        polish_steps: 0,
                        wall_us: t0.elapsed().as_micros() as u64,
                    };
                }
            }

            FormalVerifyResult {
                verifier: "block8_n53_fencing_vclock".into(),
                status: FormalStatus::Pass,
                passed: true,
                witness: None,
                polished_solution: None,
                polish_steps: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            }
        }
        other => FormalVerifyResult {
            verifier: "block8_n53_fencing_vclock".into(),
            status: FormalStatus::NotApplicable,
            passed: false,
            witness: Some(format!(
                "unknown fencing_vclock mode '{other}'; expected 'fencing_cas' or 'vclock'"
            )),
            polished_solution: None,
            polish_steps: 0,
            wall_us: t0.elapsed().as_micros() as u64,
        },
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TIER 3 · BLOCK8-N50 / N54 / N56 ZERO-FLOP POLISHER -> SELECTIVE WITNESS HOOK
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "problem", rename_all = "snake_case")]
pub enum ConstraintPolishReq {
    /// 3-SAT / k-SAT: signed 1-based literals (e.g. `[[1, -2, 3], [-1, 2]]`) + initial bool assignment.
    Sat {
        clauses: Vec<Vec<i32>>,
        assignment: Vec<bool>,
        #[serde(default = "default_sat_steps")]
        max_steps: usize,
    },
    /// Graph k-coloring: edges `[[u, v], ...]`, `k` colors, initial 0..k coloring per vertex.
    GraphColoring {
        num_vertices: usize,
        k: usize,
        edges: Vec<[usize; 2]>,
        colors: Vec<usize>,
        #[serde(default = "default_sat_steps")]
        max_steps: usize,
    },
    /// Bin packing: item weights, bin capacity, initial bin assignment per item.
    BinPack {
        weights: Vec<u64>,
        capacity: u64,
        bins: Vec<usize>,
        #[serde(default = "default_bin_steps")]
        max_steps: usize,
    },
}

fn default_sat_steps() -> usize {
    6
}
fn default_bin_steps() -> usize {
    5
}

fn sat_unsat_clauses(clauses: &[Vec<i32>], assign: &[bool]) -> Vec<usize> {
    let mut unsat = Vec::new();
    for (ci, cl) in clauses.iter().enumerate() {
        let sat = cl.iter().any(|&lit| {
            let idx = lit.unsigned_abs() as usize;
            let val = assign[idx - 1];
            if lit > 0 { val } else { !val }
        });
        if !sat {
            unsat.push(ci);
        }
    }
    unsat
}

/// Stage-1 Zero-FLOP (`1.000x` tok) bounded micro-polisher -> Stage-2 selective 1-line witness
/// (`BLOCK8-N50`/`N54`/`N56`). Evaluates 100% from prompt constraints with ZERO gold key!
pub fn polish_and_verify_constraints(req: &ConstraintPolishReq) -> FormalVerifyResult {
    let t0 = Instant::now();
    match req {
        ConstraintPolishReq::Sat {
            clauses,
            assignment,
            max_steps,
        } => {
            if clauses.is_empty()
                || assignment.is_empty()
                || clauses.len() > MAX_ITEMS
                || assignment.len() > MAX_ITEMS
            {
                return FormalVerifyResult {
                    verifier: "block8_tier3_sat_polish".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some("empty or oversized SAT instance".into()),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
            let mut total_lits = 0usize;
            for (ci, cl) in clauses.iter().enumerate() {
                total_lits += cl.len();
                if total_lits > MAX_SAT_LITERALS {
                    return FormalVerifyResult {
                        verifier: "block8_tier3_sat_polish".into(),
                        status: FormalStatus::NotApplicable,
                        passed: false,
                        witness: Some("SAT literal count exceeds limit".into()),
                        polished_solution: None,
                        polish_steps: 0,
                        wall_us: t0.elapsed().as_micros() as u64,
                    };
                }
                for &lit in cl {
                    let idx = lit.unsigned_abs() as usize;
                    if lit == 0 || idx > assignment.len() {
                        return FormalVerifyResult {
                            verifier: "block8_tier3_sat_polish".into(),
                            status: FormalStatus::NotApplicable,
                            passed: false,
                            witness: Some(format!(
                                "invalid SAT literal {lit} in clause #{ci} for {} variables",
                                assignment.len()
                            )),
                            polished_solution: None,
                            polish_steps: 0,
                            wall_us: t0.elapsed().as_micros() as u64,
                        };
                    }
                }
            }

            let mut cur = assignment.clone();
            let cap_steps = (*max_steps).min(12);
            let mut steps = 0usize;
            let mut unsat = sat_unsat_clauses(clauses, &cur);
            while !unsat.is_empty() && steps < cap_steps {
                let first_cl = &clauses[unsat[0]];
                let mut best_var: Option<usize> = None;
                let mut best_unsat = unsat.len();
                for &lit in first_cl {
                    let idx = lit.unsigned_abs() as usize;
                    cur[idx - 1] = !cur[idx - 1];
                    let cnt = sat_unsat_clauses(clauses, &cur).len();
                    cur[idx - 1] = !cur[idx - 1];
                    if cnt < best_unsat {
                        best_unsat = cnt;
                        best_var = Some(idx - 1);
                        if cnt == 0 {
                            break;
                        }
                    }
                }
                let Some(v) = best_var else {
                    break;
                };
                cur[v] = !cur[v];
                steps += 1;
                unsat = sat_unsat_clauses(clauses, &cur);
            }
            if unsat.is_empty() {
                FormalVerifyResult {
                    verifier: "block8_tier3_sat_polish".into(),
                    status: if steps == 0 {
                        FormalStatus::Pass
                    } else {
                        FormalStatus::PolishedPass
                    },
                    passed: true,
                    witness: None,
                    polished_solution: Some(json!({ "assignment": cur })),
                    polish_steps: steps,
                    wall_us: t0.elapsed().as_micros() as u64,
                }
            } else {
                FormalVerifyResult {
                    verifier: "block8_tier3_sat_polish".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(format!(
                        "{} unsatisfied SAT clause(s); first violated clause #{}: {:?}",
                        unsat.len(),
                        unsat[0],
                        clauses[unsat[0]]
                    )),
                    polished_solution: None,
                    polish_steps: steps,
                    wall_us: t0.elapsed().as_micros() as u64,
                }
            }
        }

        ConstraintPolishReq::GraphColoring {
            num_vertices,
            k,
            edges,
            colors,
            max_steps,
        } => {
            if *num_vertices == 0
                || *k == 0
                || colors.len() != *num_vertices
                || *num_vertices > MAX_ITEMS
                || edges.len() > MAX_GRAPH_EDGES
            {
                return FormalVerifyResult {
                    verifier: "block8_tier3_coloring_polish".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some("invalid graph coloring dimensions".into()),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
            for &[u, v] in edges {
                if u >= *num_vertices || v >= *num_vertices {
                    return FormalVerifyResult {
                        verifier: "block8_tier3_coloring_polish".into(),
                        status: FormalStatus::NotApplicable,
                        passed: false,
                        witness: Some(format!(
                            "graph edge ({u}, {v}) out of range for {num_vertices} vertices"
                        )),
                        polished_solution: None,
                        polish_steps: 0,
                        wall_us: t0.elapsed().as_micros() as u64,
                    };
                }
            }

            let mut cur = colors.clone();
            let violation_score = |c: &[usize]| -> (usize, Vec<[usize; 2]>, Option<usize>) {
                let first_oob = c.iter().position(|&col| col >= *k);
                let oob_cnt = c.iter().filter(|&&col| col >= *k).count();
                let edge_conf: Vec<[usize; 2]> = edges
                    .iter()
                    .copied()
                    .filter(|&[u, v]| u == v || c[u] == c[v])
                    .collect();
                (oob_cnt + edge_conf.len(), edge_conf, first_oob)
            };

            let cap_steps = (*max_steps).min(12);
            let mut steps = 0usize;
            let (mut total_v, mut conf, mut first_oob) = violation_score(&cur);
            while total_v > 0 && steps < cap_steps {
                // Build bounded candidate color set: 1 fresh unused color (if any in 0..k) + currently used valid colors.
                // Bounds work to O(num_vertices) even when k = 1_000_000_000!
                let used: BTreeSet<usize> = cur.iter().copied().filter(|&c| c < *k).collect();
                let mut candidates: Vec<usize> = Vec::with_capacity(used.len() + 1);
                let fresh_limit = (*k).min(num_vertices + 1);
                if let Some(fresh) = (0..fresh_limit).find(|c| !used.contains(c)) {
                    candidates.push(fresh);
                }
                candidates.extend(used.iter().copied());

                let target_nodes: Vec<usize> = if let Some(oob_v) = first_oob {
                    vec![oob_v]
                } else {
                    vec![conf[0][0], conf[0][1]]
                };

                let mut best: Option<(usize, usize)> = None;
                let mut best_score = total_v;
                'search: for node in target_nodes {
                    let orig_c = cur[node];
                    for &cand_c in &candidates {
                        if cand_c == orig_c {
                            continue;
                        }
                        cur[node] = cand_c;
                        let (sc, _, _) = violation_score(&cur);
                        if sc < best_score {
                            best_score = sc;
                            best = Some((node, cand_c));
                            if sc == 0 {
                                cur[node] = orig_c;
                                break 'search;
                            }
                        }
                    }
                    cur[node] = orig_c;
                }
                let Some((node, new_c)) = best else {
                    break;
                };
                cur[node] = new_c;
                steps += 1;
                let next = violation_score(&cur);
                total_v = next.0;
                conf = next.1;
                first_oob = next.2;
            }

            if total_v == 0 && cur.iter().all(|&c| c < *k) {
                FormalVerifyResult {
                    verifier: "block8_tier3_coloring_polish".into(),
                    status: if steps == 0 {
                        FormalStatus::Pass
                    } else {
                        FormalStatus::PolishedPass
                    },
                    passed: true,
                    witness: None,
                    polished_solution: Some(json!({ "colors": cur })),
                    polish_steps: steps,
                    wall_us: t0.elapsed().as_micros() as u64,
                }
            } else {
                let witness = if let Some(oob_v) = first_oob {
                    format!(
                        "vertex {oob_v} has out-of-range color {} (valid range: 0..{k})",
                        cur[oob_v]
                    )
                } else {
                    format!(
                        "{} conflicting edge(s); first conflict edge ({}, {}) both color {}",
                        conf.len(),
                        conf[0][0],
                        conf[0][1],
                        cur[conf[0][0]]
                    )
                };
                FormalVerifyResult {
                    verifier: "block8_tier3_coloring_polish".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(witness),
                    polished_solution: None,
                    polish_steps: steps,
                    wall_us: t0.elapsed().as_micros() as u64,
                }
            }
        }

        ConstraintPolishReq::BinPack {
            weights,
            capacity,
            bins,
            max_steps,
        } => {
            if weights.is_empty()
                || *capacity == 0
                || weights.len() != bins.len()
                || weights.len() > MAX_ITEMS
            {
                return FormalVerifyResult {
                    verifier: "block8_tier3_binpack_polish".into(),
                    status: FormalStatus::NotApplicable,
                    passed: false,
                    witness: Some("invalid bin packing dimensions or zero capacity".into()),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }
            if let Some((idx, &w)) = weights.iter().enumerate().find(|(_, &w)| w > *capacity) {
                return FormalVerifyResult {
                    verifier: "block8_tier3_binpack_polish".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(format!(
                        "item #{idx} weight {w} exceeds bin capacity {capacity}"
                    )),
                    polished_solution: None,
                    polish_steps: 0,
                    wall_us: t0.elapsed().as_micros() as u64,
                };
            }

            let cap_u128 = *capacity as u128;
            let mut cur = bins.clone();
            let bin_loads = |b: &[usize]| -> BTreeMap<usize, u128> {
                let mut m: BTreeMap<usize, u128> = BTreeMap::new();
                for (i, &bin_id) in b.iter().enumerate() {
                    *m.entry(bin_id).or_insert(0) += weights[i] as u128;
                }
                m
            };
            let overflow_total = |loads: &BTreeMap<usize, u128>| -> u128 {
                loads
                    .values()
                    .map(|&l| l.saturating_sub(cap_u128))
                    .fold(0u128, u128::saturating_add)
            };

            let cap_steps = (*max_steps).min(12);
            let mut steps = 0usize;
            let mut loads = bin_loads(&cur);
            while overflow_total(&loads) > 0 && steps < cap_steps {
                let Some((&over_bin, _)) = loads.iter().find(|(_, &l)| l > cap_u128) else {
                    break;
                };
                let existing_bins: Vec<usize> = loads.keys().copied().collect();
                let mut best_move: Option<(usize, usize)> = None;
                let mut best_over = overflow_total(&loads);
                'pack: for item_idx in 0..cur.len() {
                    if cur[item_idx] != over_bin {
                        continue;
                    }
                    for &target_bin in &existing_bins {
                        if target_bin == over_bin {
                            continue;
                        }
                        cur[item_idx] = target_bin;
                        let ov = overflow_total(&bin_loads(&cur));
                        if ov < best_over {
                            best_over = ov;
                            best_move = Some((item_idx, target_bin));
                            if ov == 0 {
                                cur[item_idx] = over_bin;
                                break 'pack;
                            }
                        }
                    }
                    cur[item_idx] = over_bin;
                }
                let Some((item_idx, target_bin)) = best_move else {
                    break;
                };
                cur[item_idx] = target_bin;
                steps += 1;
                loads = bin_loads(&cur);
            }

            if loads.values().all(|&l| l <= cap_u128) {
                let loads_json: BTreeMap<usize, String> =
                    loads.iter().map(|(&b, &l)| (b, l.to_string())).collect();
                FormalVerifyResult {
                    verifier: "block8_tier3_binpack_polish".into(),
                    status: if steps == 0 {
                        FormalStatus::Pass
                    } else {
                        FormalStatus::PolishedPass
                    },
                    passed: true,
                    witness: None,
                    polished_solution: Some(json!({ "bins": cur, "loads": loads_json })),
                    polish_steps: steps,
                    wall_us: t0.elapsed().as_micros() as u64,
                }
            } else {
                let (bad_bin, bad_load) = loads
                    .iter()
                    .find(|(_, &l)| l > cap_u128)
                    .map(|(&b, &l)| (b, l))
                    .unwrap_or((0, 0));
                FormalVerifyResult {
                    verifier: "block8_tier3_binpack_polish".into(),
                    status: FormalStatus::Violation,
                    passed: false,
                    witness: Some(format!(
                        "bin #{bad_bin} overloaded: load {bad_load} > capacity {capacity} (excess +{})",
                        bad_load.saturating_sub(cap_u128)
                    )),
                    polished_solution: None,
                    polish_steps: steps,
                    wall_us: t0.elapsed().as_micros() as u64,
                }
            }
        }
    }
}

/// Unified HTTP/MCP dispatcher for all Wave 5 zero-gold formal verifiers (`POST /dyno/verify/formal`).
pub fn dispatch_formal_verifier(
    verifier: &str,
    payload: &Value,
) -> Result<FormalVerifyResult, String> {
    match verifier.trim().to_ascii_lowercase().as_str() {
        "hm_unify" | "n26" => {
            let req: HmUnifyReq = serde_json::from_value(payload.clone())
                .map_err(|e| format!("invalid hm_unify payload: {e}"))?;
            Ok(verify_hm_unification(&req))
        }
        "cfg_ll1" | "n38" => {
            let req: CfgLl1Req = serde_json::from_value(payload.clone())
                .map_err(|e| format!("invalid cfg_ll1 payload: {e}"))?;
            Ok(verify_cfg_ll1(&req))
        }
        "sql_guard" | "n35" => {
            let prompt = payload.get("prompt").and_then(Value::as_str).unwrap_or("");
            let response = payload
                .get("response")
                .or_else(|| payload.get("sql"))
                .and_then(Value::as_str)
                .ok_or_else(|| "sql_guard requires payload.response or payload.sql".to_string())?;
            Ok(verify_hard_sql_static(prompt, response))
        }
        "vlsm_cidr" | "n58" => {
            let req: VlsmReq = serde_json::from_value(payload.clone())
                .map_err(|e| format!("invalid vlsm_cidr payload: {e}"))?;
            Ok(verify_vlsm_subnets(&req))
        }
        "semver_sat" | "n36" => {
            let req: SemVerSatReq = serde_json::from_value(payload.clone())
                .map_err(|e| format!("invalid semver_sat payload: {e}"))?;
            Ok(verify_semver_lockfile(&req))
        }
        "fencing_vclock" | "n53" => {
            let req: FencingVClockReq = serde_json::from_value(payload.clone())
                .map_err(|e| format!("invalid fencing_vclock payload: {e}"))?;
            Ok(verify_fencing_and_vclock(&req))
        }
        "constraint_polish" | "n50" | "n54" | "n56" => {
            let req: ConstraintPolishReq = serde_json::from_value(payload.clone())
                .map_err(|e| format!("invalid constraint_polish payload: {e}"))?;
            Ok(polish_and_verify_constraints(&req))
        }
        "prompt_constraints" | "r8" | "ifeval" => {
            let req: crate::pipeline::prompt_constraints::PromptConstraintReq =
                serde_json::from_value(payload.clone())
                    .map_err(|e| format!("invalid prompt_constraints payload: {e}"))?;
            let r = crate::pipeline::prompt_constraints::verify_prompt_constraints_req(&req);
            let status = match r.status {
                crate::pipeline::prompt_constraints::ConstraintStatus::Pass => FormalStatus::Pass,
                crate::pipeline::prompt_constraints::ConstraintStatus::PolishedPass => {
                    FormalStatus::PolishedPass
                }
                crate::pipeline::prompt_constraints::ConstraintStatus::Violation => {
                    FormalStatus::Violation
                }
                crate::pipeline::prompt_constraints::ConstraintStatus::NotApplicable => {
                    FormalStatus::NotApplicable
                }
            };
            Ok(FormalVerifyResult {
                verifier: r.verifier,
                status,
                passed: r.passed,
                witness: r.witness,
                polished_solution: r.polished_text.map(|t| json!({ "text": t })),
                polish_steps: r.polish_steps,
                wall_us: r.wall_us,
            })
        }
        other => Err(format!(
            "unknown formal verifier '{other}'; expected one of: hm_unify, cfg_ll1, sql_guard, vlsm_cidr, semver_sat, fencing_vclock, constraint_polish, prompt_constraints"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n26_hm_unification_verifies_unifier_and_catches_occurs_check_cycle() {
        let mut subst = BTreeMap::new();
        subst.insert("a".into(), "Int".into());
        subst.insert("b".into(), "Bool".into());
        let ok = verify_hm_unification(&HmUnifyReq {
            equations: vec!["List<a> = List<Int>".into(), "a -> b = Int -> Bool".into()],
            claimed_unsat: false,
            substitution: subst,
        });
        assert!(ok.passed, "witness={:?}", ok.witness);

        let cyc = verify_hm_unification(&HmUnifyReq {
            equations: vec!["a = List<a>".into()],
            claimed_unsat: true,
            substitution: BTreeMap::new(),
        });
        assert!(cyc.passed);

        let bad = verify_hm_unification(&HmUnifyReq {
            equations: vec!["a = List<a>".into()],
            claimed_unsat: false,
            substitution: BTreeMap::new(),
        });
        assert!(!bad.passed);
        assert!(bad.witness.unwrap().contains("occurs-check"));
    }

    #[test]
    fn n26_adversarial_exponential_dag_and_long_alias_chain_do_not_oom_or_false_unsat() {
        // P0-1 counterexample: x1 = Pair<x0, x0>, ..., x30 = Pair<x29, x29> (2^30 tree if expanded!)
        let mut eqs = Vec::new();
        let mut subst = BTreeMap::new();
        for i in 1..=30 {
            let rhs = format!("Pair<x{}, x{}>", i - 1, i - 1);
            eqs.push(format!("x{i} = {rhs}"));
            subst.insert(format!("x{i}"), rhs);
        }
        let dag_ok = verify_hm_unification(&HmUnifyReq {
            equations: eqs.clone(),
            claimed_unsat: false,
            substitution: subst,
        });
        assert!(dag_ok.passed, "DAG unifier must pass without OOM: {:?}", dag_ok.witness);

        let dag_false_unsat = verify_hm_unification(&HmUnifyReq {
            equations: eqs,
            claimed_unsat: true,
            substitution: BTreeMap::new(),
        });
        assert!(!dag_false_unsat.passed, "satisfiable DAG must NOT certify UNSAT");

        // P1-2 counterexample: 55-variable acyclic alias chain must NOT falsely trigger occurs-check or UNSAT!
        let mut chain_eqs = Vec::new();
        let mut chain_subst = BTreeMap::new();
        for i in 0..55 {
            chain_eqs.push(format!("x{i} = x{}", i + 1));
            chain_subst.insert(format!("x{i}"), format!("x{}", i + 1));
        }
        chain_eqs.push("x55 = Int".into());
        chain_subst.insert("x55".into(), "Int".into());

        let chain_unsat = verify_hm_unification(&HmUnifyReq {
            equations: chain_eqs.clone(),
            claimed_unsat: true,
            substitution: BTreeMap::new(),
        });
        assert!(!chain_unsat.passed, "55-var chain is satisfiable, not UNSAT!");

        let chain_ok = verify_hm_unification(&HmUnifyReq {
            equations: chain_eqs,
            claimed_unsat: false,
            substitution: chain_subst,
        });
        assert!(chain_ok.passed, "55-var alias chain must verify cleanly: {:?}", chain_ok.witness);
    }

    #[test]
    fn n38_cfg_ll1_detects_left_recursion_and_verifies_equivalent_ll1_rewrite() {
        let bad = verify_cfg_ll1(&CfgLl1Req {
            candidate_grammar: "E -> E + id | id".into(),
            original_grammar: None,
        });
        assert!(!bad.passed);

        let good = verify_cfg_ll1(&CfgLl1Req {
            candidate_grammar: "E -> id Ep\nEp -> + id Ep | eps".into(),
            original_grammar: Some("E -> E + id | id".into()),
        });
        assert!(good.passed, "witness={:?}", good.witness);

        // P1-4 counterexample: nonproductive nullable indirect left recursion MUST be rejected!
        let indirect_lr = verify_cfg_ll1(&CfgLl1Req {
            candidate_grammar: "S -> ok | A\nA -> B A\nB -> eps".into(),
            original_grammar: None,
        });
        assert!(!indirect_lr.passed, "nullable indirect left recursion must fail!");
        assert!(indirect_lr.witness.unwrap().contains("left recursion"));

        // P1-3 counterexample: S -> A A A A | z vs S -> A A A A (257 strings) MUST catch missing 'z'!
        let cap_diff = verify_cfg_ll1(&CfgLl1Req {
            original_grammar: Some("S -> A A A A | z\nA -> a | b | c | d".into()),
            candidate_grammar: "S -> A A A A\nA -> a | b | c | d".into(),
        });
        assert!(!cap_diff.passed, "missing string 'z' must NEVER pass!");
    }

    #[test]
    fn n35_sql_guard_catches_last_value_frame_nested_exprs_and_ignores_comments_strings() {
        let bad_lv = verify_hard_sql_static(
            "Find last price per group",
            "```sql\nSELECT LAST_VALUE(COALESCE(price, 0)) OVER (PARTITION BY grp ORDER BY ts) FROM sales;\n```",
        );
        assert!(!bad_lv.passed);
        assert!(bad_lv.witness.unwrap().contains("UNBOUNDED FOLLOWING"));

        let good_lv = verify_hard_sql_static(
            "Find last price per group",
            "```sql\nSELECT LAST_VALUE(COALESCE(price, 0)) OVER (PARTITION BY grp ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) FROM sales;\n```",
        );
        assert!(good_lv.passed);

        // Comments and string literals must NOT trigger false positives!
        let comment_and_str = verify_hard_sql_static(
            "Find last price per group",
            "```sql\n-- LAST_VALUE(price) OVER (ORDER BY ts)\nSELECT 'LAST_VALUE(price) OVER (ORDER BY ts)' AS note /* LAST_VALUE(x) OVER (ORDER BY y) */ FROM sales;\n```",
        );
        assert!(comment_and_str.passed, "witness={:?}", comment_and_str.witness);

        // Tight depth guard `depth<3` without spaces must pass!
        let good_cte = verify_hard_sql_static(
            "Find shortest path hops on a graph with cycles",
            "```sql\nWITH RECURSIVE p(n, depth) AS (SELECT 1, 0 UNION ALL SELECT e.dst, p.depth+1 FROM edges e JOIN p ON e.src = p.n WHERE p.depth<3) SELECT * FROM p;\n```",
        );
        assert!(good_cte.passed, "witness={:?}", good_cte.witness);

        let bad_cte = verify_hard_sql_static(
            "Find shortest path hops on a graph with cycles",
            "```sql\nWITH RECURSIVE p(n) AS (SELECT 1 UNION ALL SELECT e.dst FROM edges e JOIN p ON e.src = p.n) SELECT * FROM p;\n```",
        );
        assert!(!bad_cte.passed);
        assert!(bad_cte.witness.unwrap().contains("cycle"));
    }

    #[test]
    fn n58_vlsm_n36_semver_and_n53_fencing_vclock_verify_exact_and_adversarial_invariants() {
        // VLSM: 10.0.0.0/23 -> 200 hosts (/24) + 100 hosts (/25)
        let vlsm_ok = verify_vlsm_subnets(&VlsmReq {
            parent_cidr: "10.0.0.0/23".into(),
            required_hosts: vec![200, 100],
            allocated_cidrs: vec!["10.0.0.0/24".into(), "10.0.1.0/25".into()],
            enforce_minimal_prefix: true,
        });
        assert!(vlsm_ok.passed, "witness={:?}", vlsm_ok.witness);

        // P1-8: RFC 3021 /31 (2 hosts) & /32 (1 host) PASS; u32::MAX & 0 hosts FAIL!
        let vlsm_rfc3021 = verify_vlsm_subnets(&VlsmReq {
            parent_cidr: "10.0.0.0/30".into(),
            required_hosts: vec![2, 1],
            allocated_cidrs: vec!["10.0.0.0/31".into(), "10.0.0.2/32".into()],
            enforce_minimal_prefix: true,
        });
        assert!(vlsm_rfc3021.passed, "witness={:?}", vlsm_rfc3021.witness);

        let vlsm_impossible = verify_vlsm_subnets(&VlsmReq {
            parent_cidr: "0.0.0.0/0".into(),
            required_hosts: vec![u32::MAX],
            allocated_cidrs: vec!["0.0.0.0/0".into()],
            enforce_minimal_prefix: false,
        });
        assert!(!vlsm_impossible.passed, "u32::MAX hosts cannot fit in /0!");

        // P1-5, P1-6, P1-7: SemVer prerelease precedence, OR bans, transitive CVE, u64::MAX overflow!
        let mut constraints = BTreeMap::new();
        constraints.insert("foo".into(), vec!["^1.0.0".into()]);
        let mut lock_pre = BTreeMap::new();
        lock_pre.insert("foo".into(), "1.0.0-alpha".into());
        assert!(
            !verify_semver_lockfile(&SemVerSatReq {
                constraints: constraints.clone(),
                cve_bans: BTreeMap::new(),
                lockfile: lock_pre,
            })
            .passed,
            "1.0.0-alpha < 1.0.0 must NOT satisfy ^1.0.0!"
        );

        // Transitive CVE ban (package NOT in constraints, only in lockfile + cve_bans)
        let mut lock_trans = BTreeMap::new();
        lock_trans.insert("foo".into(), "1.2.0".into());
        lock_trans.insert("transitive_dep".into(), "1.1.0".into());
        let mut cve_trans = BTreeMap::new();
        cve_trans.insert("transitive_dep".into(), vec!["<1.2.0 || >=2.0.0".into()]);
        let trans_res = verify_semver_lockfile(&SemVerSatReq {
            constraints: constraints.clone(),
            cve_bans: cve_trans,
            lockfile: lock_trans.clone(),
        });
        assert!(!trans_res.passed, "transitive CVE with || OR must be caught!");

        // Unparseable CVE ban MUST fail closed (NOT pass!)
        let mut cve_bad = BTreeMap::new();
        cve_bad.insert("transitive_dep".into(), vec!["1.1.x".into()]);
        let bad_ban_res = verify_semver_lockfile(&SemVerSatReq {
            constraints,
            cve_bans: cve_bad,
            lockfile: lock_trans,
        });
        assert!(!bad_ban_res.passed);
        assert_eq!(bad_ban_res.status, FormalStatus::NotApplicable);

        // u64::MAX caret must NOT panic!
        let mut max_c = BTreeMap::new();
        max_c.insert("big".into(), vec![format!("^{}.0.0", u64::MAX)]);
        let mut max_l = BTreeMap::new();
        max_l.insert("big".into(), format!("{}.0.1", u64::MAX));
        assert!(verify_semver_lockfile(&SemVerSatReq {
            constraints: max_c,
            cve_bans: BTreeMap::new(),
            lockfile: max_l,
        })
        .passed);

        // P1-9: Invalid mode "vclok" & truncated claimed_outcomes MUST fail!
        let bad_mode = verify_fencing_and_vclock(&FencingVClockReq {
            mode: "vclok".into(),
            initial_val: String::new(),
            initial_max_token: 0,
            ops: Vec::new(),
            claimed_outcomes: Vec::new(),
            claimed_final_val: None,
            claimed_final_max_token: None,
            vc_a: BTreeMap::new(),
            vc_b: BTreeMap::new(),
            claimed_relation: Some("EQUAL".into()),
            claimed_merge: None,
        });
        assert!(!bad_mode.passed);
        assert_eq!(bad_mode.status, FormalStatus::NotApplicable);

        let short_outcomes = verify_fencing_and_vclock(&FencingVClockReq {
            mode: "fencing_cas".into(),
            initial_val: "A".into(),
            initial_max_token: 5,
            ops: vec![
                FencingOp { token: 10, expected_val: "WRONG".into(), new_val: "B".into() },
                FencingOp { token: 7, expected_val: "A".into(), new_val: "C".into() },
            ],
            claimed_outcomes: vec![false], // truncated!
            claimed_final_val: None,
            claimed_final_max_token: None,
            vc_a: BTreeMap::new(),
            vc_b: BTreeMap::new(),
            claimed_relation: None,
            claimed_merge: None,
        });
        assert!(!short_outcomes.passed);
    }

    #[test]
    fn tier3_zero_flop_polisher_and_adversarial_bounds() {
        // 3-SAT with 1 bit off -> polished in 1 CPU step
        let sat = polish_and_verify_constraints(&ConstraintPolishReq::Sat {
            clauses: vec![vec![1, 2], vec![-1, 2], vec![2, 3]],
            assignment: vec![true, false, false],
            max_steps: 4,
        });
        assert_eq!(sat.status, FormalStatus::PolishedPass);
        assert_eq!(sat.polish_steps, 1);

        // P1-10: Malformed SAT literal (0 or out of bounds) rejected!
        let bad_sat = polish_and_verify_constraints(&ConstraintPolishReq::Sat {
            clauses: vec![vec![1, 99]],
            assignment: vec![true],
            max_steps: 2,
        });
        assert!(!bad_sat.passed);
        assert_eq!(bad_sat.status, FormalStatus::NotApplicable);

        // P1-10 & P1-12: Isolated vertex out-of-range color rejected when max_steps=0, & huge k fast!
        let bad_iso_color = polish_and_verify_constraints(&ConstraintPolishReq::GraphColoring {
            num_vertices: 2,
            k: 3,
            edges: vec![],
            colors: vec![0, 99],
            max_steps: 0,
        });
        assert!(!bad_iso_color.passed);

        let huge_k = polish_and_verify_constraints(&ConstraintPolishReq::GraphColoring {
            num_vertices: 3,
            k: 1_000_000_000,
            edges: vec![[0, 1], [1, 2], [0, 2]],
            colors: vec![0, 0, 2],
            max_steps: 4,
        });
        assert_eq!(huge_k.status, FormalStatus::PolishedPass);
        assert_eq!(huge_k.polish_steps, 1);

        // P1-11: Bin packing u64::MAX + 1 must NOT wrap around and falsely pass!
        let bp_overflow = polish_and_verify_constraints(&ConstraintPolishReq::BinPack {
            weights: vec![u64::MAX, 1],
            capacity: u64::MAX,
            bins: vec![0, 0],
            max_steps: 0,
        });
        assert!(!bp_overflow.passed, "u64::MAX + 1 in one bin must NOT overflow-wrap!");
        assert_eq!(bp_overflow.status, FormalStatus::Violation);

        // Normal bin pack polish in 1 step
        let bp = polish_and_verify_constraints(&ConstraintPolishReq::BinPack {
            weights: vec![6, 6, 4],
            capacity: 10,
            bins: vec![0, 0, 1],
            max_steps: 4,
        });
        assert_eq!(bp.status, FormalStatus::PolishedPass);
        assert_eq!(bp.polish_steps, 1);
    }
}
