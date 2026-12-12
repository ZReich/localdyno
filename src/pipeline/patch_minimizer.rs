//! `BLOCK4-G5` `ddmin` Patch Minimizer (Native Rust, `<1ms` CPU, 0 Extra LLM Tokens — hardened per Astra 6.3 audit):
//!
//! Implements Zeller's canonical `ddmin` delta-debugging algorithm over unified diff hunks:
//! - Exact unified-diff range semantics including zero-context insertions (`@@ -1,0 +2 @@` inserts
//!   AFTER line 1, NOT before line 1!).
//! - Strict hunk line-count verification (`old_count` / `new_count`) during parsing.
//! - Recomputes valid cumulative `@@ -old_start,old_count +new_start,new_count @@` headers when
//!   earlier hunks are dropped and verifies the mandatory round-trip postcondition
//!   `apply(base_files, parse(minimized_diff)) == minimized_files` before returning `ok: true`!
//! - Precompiles `DeclarativePatchOracle` regexes ONCE with bounded `RegexBuilder::size_limit`,
//!   and caps input hunks/oracle trials to prevent CPU exhaustion on shared deployments.

use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

const MAX_DIFF_HUNKS: usize = 256;
const MAX_ORACLE_CALLS: usize = 512;
const MAX_REGEX_SIZE_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffHunk {
    pub id: usize,
    pub file_path: String,
    pub old_start: usize,
    pub old_count: usize,
    pub new_start: usize,
    pub new_count: usize,
    pub header: String,
    pub lines: Vec<String>,
    #[serde(default)]
    pub is_new_file: bool,
    #[serde(default)]
    pub is_deleted_file: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DeclarativePatchOracle {
    #[serde(default)]
    pub required_substrings: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub forbidden_substrings: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub required_regexes: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub forbidden_regexes: BTreeMap<String, Vec<String>>,
}

struct CompiledDeclarativeOracle {
    required_substrings: BTreeMap<String, Vec<String>>,
    forbidden_substrings: BTreeMap<String, Vec<String>>,
    required_regexes: BTreeMap<String, Vec<Regex>>,
    forbidden_regexes: BTreeMap<String, Vec<Regex>>,
}

impl CompiledDeclarativeOracle {
    fn compile(raw: &DeclarativePatchOracle) -> Result<Self, String> {
        let compile_map =
            |src: &BTreeMap<String, Vec<String>>| -> Result<BTreeMap<String, Vec<Regex>>, String> {
                let mut out = BTreeMap::new();
                for (k, pats) in src {
                    let mut compiled = Vec::with_capacity(pats.len());
                    for p in pats {
                        let re = RegexBuilder::new(p)
                            .size_limit(MAX_REGEX_SIZE_BYTES)
                            .build()
                            .map_err(|e| format!("invalid oracle regex '{p}': {e}"))?;
                        compiled.push(re);
                    }
                    out.insert(k.clone(), compiled);
                }
                Ok(out)
            };
        Ok(Self {
            required_substrings: raw.required_substrings.clone(),
            forbidden_substrings: raw.forbidden_substrings.clone(),
            required_regexes: compile_map(&raw.required_regexes)?,
            forbidden_regexes: compile_map(&raw.forbidden_regexes)?,
        })
    }

    fn eval(&self, files: &BTreeMap<String, String>) -> bool {
        let check_file = |file_key: &str, pred: &dyn Fn(&str) -> bool| -> bool {
            if file_key == "*" {
                files.values().any(|content| pred(content))
            } else {
                files.get(file_key).map(|c| pred(c)).unwrap_or(false)
            }
        };
        for (file_key, reqs) in &self.required_substrings {
            for sub in reqs {
                if !check_file(file_key, &|c| c.contains(sub.as_str())) {
                    return false;
                }
            }
        }
        for (file_key, forbs) in &self.forbidden_substrings {
            for sub in forbs {
                if file_key == "*" {
                    if files.values().any(|c| c.contains(sub.as_str())) {
                        return false;
                    }
                } else if files.get(file_key).map(|c| c.contains(sub.as_str())).unwrap_or(false) {
                    return false;
                }
            }
        }
        for (file_key, pats) in &self.required_regexes {
            for re in pats {
                if !check_file(file_key, &|c| re.is_match(c)) {
                    return false;
                }
            }
        }
        for (file_key, pats) in &self.forbidden_regexes {
            for re in pats {
                if file_key == "*" {
                    if files.values().any(|c| re.is_match(c)) {
                        return false;
                    }
                } else if files.get(file_key).map(|c| re.is_match(c)).unwrap_or(false) {
                    return false;
                }
            }
        }
        true
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchMinimizeRequest {
    pub base_files: BTreeMap<String, String>,
    pub unified_diff: String,
    #[serde(default)]
    pub oracle: DeclarativePatchOracle,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchMinimizeReport {
    pub ok: bool,
    pub original_hunks: usize,
    pub minimized_hunks: usize,
    pub dropped_hunks: usize,
    pub kept_hunk_ids: Vec<usize>,
    pub dropped_hunk_ids: Vec<usize>,
    pub reduction_ratio: f64,
    pub oracle_calls: usize,
    pub wall_us: u64,
    pub minimized_diff: String,
    pub minimized_files: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn parse_hunk_range(token: &str) -> Option<(usize, usize)> {
    let trimmed = token.trim_start_matches(['-', '+']);
    if let Some((a, b)) = trimmed.split_once(',') {
        Some((a.parse().ok()?, b.parse().ok()?))
    } else {
        let start = trimmed.parse().ok()?;
        Some((start, 1))
    }
}

fn strip_diff_prefix(path: &str) -> String {
    let p = path.split('\t').next().unwrap_or(path).trim();
    p.strip_prefix("a/")
        .or_else(|| p.strip_prefix("b/"))
        .unwrap_or(p)
        .to_string()
}

/// Strictly parses a unified diff across one or more files, consuming exact declared
/// `old_count` / `new_count` lines per hunk and preserving `/dev/null` creation/deletion state.
pub fn parse_unified_diff_strict(diff: &str) -> Result<Vec<DiffHunk>, String> {
    let mut hunks = Vec::new();
    let mut cur_file = String::new();
    let mut cur_is_new = false;
    let mut cur_is_del = false;
    let lines: Vec<&str> = diff.lines().collect();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        if let Some(rest) = line.strip_prefix("--- ") {
            let p = strip_diff_prefix(rest);
            if p == "/dev/null" {
                cur_is_new = true;
            } else {
                cur_is_new = false;
                cur_file = p;
            }
            cur_is_del = false;
            i += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("+++ ") {
            let p = strip_diff_prefix(rest);
            if p == "/dev/null" {
                cur_is_del = true;
            } else {
                cur_is_del = false;
                cur_file = p;
            }
            i += 1;
            continue;
        }
        if line.starts_with("@@ ") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 3 {
                return Err(format!("malformed hunk header: {line}"));
            }
            let (os, oc) = parse_hunk_range(parts[1])
                .ok_or_else(|| format!("malformed old range in header: {line}"))?;
            let (ns, nc) = parse_hunk_range(parts[2])
                .ok_or_else(|| format!("malformed new range in header: {line}"))?;
            let header = line.to_string();
            let mut hlines = Vec::new();
            let mut seen_old = 0usize;
            let mut seen_new = 0usize;
            i += 1;
            while i < lines.len() && (seen_old < oc || seen_new < nc) {
                let hl = lines[i];
                if hl.starts_with("\\ No newline") {
                    i += 1;
                    continue;
                }
                if hl.starts_with(' ') {
                    seen_old += 1;
                    seen_new += 1;
                    hlines.push(hl.to_string());
                } else if hl.starts_with('-') {
                    seen_old += 1;
                    hlines.push(hl.to_string());
                } else if hl.starts_with('+') {
                    seen_new += 1;
                    hlines.push(hl.to_string());
                } else if hl.is_empty() {
                    seen_old += 1;
                    seen_new += 1;
                    hlines.push(" ".to_string());
                } else {
                    return Err(format!("unexpected line inside hunk '{header}': {hl}"));
                }
                i += 1;
            }
            if seen_old != oc || seen_new != nc {
                return Err(format!(
                    "declared hunk counts mismatch in '{header}': expected -{oc}/+{nc}, saw -{seen_old}/+{seen_new}"
                ));
            }
            let id = hunks.len();
            if id >= MAX_DIFF_HUNKS {
                return Err(format!("diff exceeds maximum {MAX_DIFF_HUNKS} hunks"));
            }
            hunks.push(DiffHunk {
                id,
                file_path: cur_file.clone(),
                old_start: os,
                old_count: oc,
                new_start: ns,
                new_count: nc,
                header,
                lines: hlines,
                is_new_file: cur_is_new,
                is_deleted_file: cur_is_del,
            });
            continue;
        }
        i += 1;
    }
    Ok(hunks)
}

pub fn parse_unified_diff(diff: &str) -> Vec<DiffHunk> {
    parse_unified_diff_strict(diff).unwrap_or_default()
}

/// Applies a chosen ordered subset of hunks cleanly onto `base_files` in memory using exact
/// POSIX unified-diff zero-length range semantics (`old_count == 0` inserts AFTER `old_start`!).
pub fn apply_hunk_subset(
    base_files: &BTreeMap<String, String>,
    hunks: &[DiffHunk],
) -> Option<BTreeMap<String, String>> {
    let mut by_file: BTreeMap<&str, Vec<&DiffHunk>> = BTreeMap::new();
    for h in hunks {
        by_file.entry(h.file_path.as_str()).or_default().push(h);
    }

    let mut out = base_files.clone();
    for (path, mut file_hunks) in by_file {
        file_hunks.sort_by_key(|h| (h.old_start, h.id));
        let all_deleted = !file_hunks.is_empty() && file_hunks.iter().all(|h| h.is_deleted_file);
        let any_new = file_hunks.iter().any(|h| h.is_new_file);
        let orig = base_files.get(path).map(String::as_str).unwrap_or("");
        let had_trailing_nl = if any_new && !base_files.contains_key(path) {
            true
        } else {
            orig.ends_with('\n')
        };
        let orig_lines: Vec<String> = if orig.is_empty() {
            Vec::new()
        } else {
            orig.lines().map(String::from).collect()
        };

        let mut new_lines: Vec<String> = Vec::with_capacity(orig_lines.len() + 16);
        let mut cursor: usize = 0;

        for h in file_hunks {
            // Exact unified diff semantics:
            // - `old_count == 0` (`@@ -N,0 +... @@`) inserts AFTER line N -> 0-based index N!
            // - `old_count > 0` (`@@ -N,M +... @@`) starts AT line N -> 0-based index N - 1!
            let target_start = if h.old_count == 0 {
                h.old_start
            } else {
                h.old_start.checked_sub(1)?
            };
            if target_start < cursor || target_start > orig_lines.len() {
                return None;
            }
            new_lines.extend_from_slice(&orig_lines[cursor..target_start]);
            cursor = target_start;

            for hl in &h.lines {
                if let Some(ctx) = hl.strip_prefix(' ') {
                    if cursor >= orig_lines.len() || orig_lines[cursor] != ctx {
                        return None;
                    }
                    new_lines.push(orig_lines[cursor].clone());
                    cursor += 1;
                } else if let Some(del) = hl.strip_prefix('-') {
                    if cursor >= orig_lines.len() || orig_lines[cursor] != del {
                        return None;
                    }
                    cursor += 1;
                } else if let Some(add) = hl.strip_prefix('+') {
                    new_lines.push(add.to_string());
                }
            }
        }
        new_lines.extend_from_slice(&orig_lines[cursor..]);
        if all_deleted && new_lines.is_empty() {
            out.remove(path);
        } else {
            let mut joined = new_lines.join("\n");
            if had_trailing_nl && !joined.is_empty() {
                joined.push('\n');
            }
            out.insert(path.to_string(), joined);
        }
    }
    Some(out)
}

/// Renders a minimized subset of hunks with **recomputed cumulative `+new_start` coordinates**
/// so the emitted unified diff ALWAYS applies identically to `minimized_files`!
pub fn render_hunks_as_diff(hunks: &[DiffHunk]) -> String {
    let mut by_file: BTreeMap<&str, Vec<&DiffHunk>> = BTreeMap::new();
    for h in hunks {
        by_file.entry(h.file_path.as_str()).or_default().push(h);
    }
    let mut out = String::new();
    for (path, mut fh) in by_file {
        fh.sort_by_key(|h| (h.old_start, h.id));
        let is_new = fh.iter().any(|h| h.is_new_file);
        let is_del = fh.iter().all(|h| h.is_deleted_file);
        let old_hdr = if is_new { "/dev/null".to_string() } else { format!("a/{path}") };
        let new_hdr = if is_del { "/dev/null".to_string() } else { format!("b/{path}") };
        out.push_str(&format!("--- {old_hdr}\n+++ {new_hdr}\n"));
        let mut cumulative_delta: isize = 0;
        for h in fh {
            let new_start = if h.new_count == 0 {
                (h.old_start as isize + cumulative_delta).max(0) as usize
            } else if h.old_count == 0 {
                (h.old_start as isize + cumulative_delta + 1).max(1) as usize
            } else {
                (h.old_start as isize + cumulative_delta).max(1) as usize
            };
            out.push_str(&format!(
                "@@ -{},{} +{},{} @@\n",
                h.old_start, h.old_count, new_start, h.new_count
            ));
            for l in &h.lines {
                out.push_str(l);
                out.push('\n');
            }
            cumulative_delta += (h.new_count as isize) - (h.old_count as isize);
        }
    }
    out
}

pub fn evaluate_declarative_oracle(
    oracle: &DeclarativePatchOracle,
    files: &BTreeMap<String, String>,
) -> bool {
    CompiledDeclarativeOracle::compile(oracle)
        .map(|c| c.eval(files))
        .unwrap_or(false)
}

/// Canonical Zeller `ddmin` delta-debugging algorithm over unified diff hunks.
/// Enforces strict round-trip postcondition `apply(base, parse(minimized_diff)) == minimized_files`!
pub fn ddmin_minimize<F>(
    base_files: &BTreeMap<String, String>,
    unified_diff: &str,
    mut oracle: F,
) -> PatchMinimizeReport
where
    F: FnMut(&BTreeMap<String, String>) -> bool,
{
    let t0 = Instant::now();
    let all_hunks = match parse_unified_diff_strict(unified_diff) {
        Ok(h) => h,
        Err(err) => {
            return PatchMinimizeReport {
                ok: false,
                original_hunks: 0,
                minimized_hunks: 0,
                dropped_hunks: 0,
                kept_hunk_ids: Vec::new(),
                dropped_hunk_ids: Vec::new(),
                reduction_ratio: 1.0,
                oracle_calls: 0,
                wall_us: t0.elapsed().as_micros() as u64,
                minimized_diff: String::new(),
                minimized_files: base_files.clone(),
                error: Some(err),
            };
        }
    };
    enum Trial {
        Pass(BTreeMap<String, String>),
        Fail,
        Exhausted,
    }
    let orig_count = all_hunks.len();
    let mut oracle_calls = 0usize;
    let mut budget_exhausted = false;

    let mut test_subset = |subset: &[DiffHunk]| -> Trial {
        if oracle_calls >= MAX_ORACLE_CALLS {
            return Trial::Exhausted;
        }
        let Some(patched) = apply_hunk_subset(base_files, subset) else {
            return Trial::Fail;
        };
        oracle_calls += 1;
        if oracle(&patched) {
            Trial::Pass(patched)
        } else {
            Trial::Fail
        }
    };

    if orig_count == 0 {
        return PatchMinimizeReport {
            ok: false,
            original_hunks: 0,
            minimized_hunks: 0,
            dropped_hunks: 0,
            kept_hunk_ids: Vec::new(),
            dropped_hunk_ids: Vec::new(),
            reduction_ratio: 1.0,
            oracle_calls: 0,
            wall_us: t0.elapsed().as_micros() as u64,
            minimized_diff: String::new(),
            minimized_files: base_files.clone(),
            error: Some("No unified diff hunks found".into()),
        };
    }

    let mut best_files = match test_subset(&all_hunks) {
        Trial::Pass(f) => f,
        Trial::Fail | Trial::Exhausted => {
            return PatchMinimizeReport {
                ok: false,
                original_hunks: orig_count,
                minimized_hunks: orig_count,
                dropped_hunks: 0,
                kept_hunk_ids: (0..orig_count).collect(),
                dropped_hunk_ids: Vec::new(),
                reduction_ratio: 1.0,
                oracle_calls,
                wall_us: t0.elapsed().as_micros() as u64,
                minimized_diff: render_hunks_as_diff(&all_hunks),
                minimized_files: base_files.clone(),
                error: Some("Full candidate patch failed oracle or did not apply cleanly".into()),
            };
        }
    };

    if let Trial::Pass(empty_files) = test_subset(&[]) {
        return PatchMinimizeReport {
            ok: true,
            original_hunks: orig_count,
            minimized_hunks: 0,
            dropped_hunks: orig_count,
            kept_hunk_ids: Vec::new(),
            dropped_hunk_ids: (0..orig_count).collect(),
            reduction_ratio: orig_count as f64,
            oracle_calls,
            wall_us: t0.elapsed().as_micros() as u64,
            minimized_diff: String::new(),
            minimized_files: empty_files,
            error: None,
        };
    }

    let mut current = all_hunks.clone();
    let mut n = 2usize;

    while current.len() >= 2 && !budget_exhausted {
        let len = current.len();
        let mut reduced = false;

        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
        let base_chunk = len / n;
        let rem = len % n;
        let mut start = 0usize;
        for idx in 0..n {
            let sz = base_chunk + if idx < rem { 1 } else { 0 };
            if sz > 0 {
                ranges.push((start, start + sz));
                start += sz;
            }
        }

        for &(s, e) in &ranges {
            let sub = &current[s..e];
            match test_subset(sub) {
                Trial::Pass(files) => {
                    current = sub.to_vec();
                    best_files = files;
                    n = 2;
                    reduced = true;
                    break;
                }
                Trial::Exhausted => {
                    budget_exhausted = true;
                    break;
                }
                Trial::Fail => {}
            }
        }
        if reduced || budget_exhausted {
            continue;
        }

        if ranges.len() >= 2 {
            for &(s, e) in &ranges {
                let mut comp = Vec::with_capacity(len - (e - s));
                comp.extend_from_slice(&current[..s]);
                comp.extend_from_slice(&current[e..]);
                match test_subset(&comp) {
                    Trial::Pass(files) => {
                        current = comp;
                        best_files = files;
                        n = (n - 1).max(2);
                        reduced = true;
                        break;
                    }
                    Trial::Exhausted => {
                        budget_exhausted = true;
                        break;
                    }
                    Trial::Fail => {}
                }
            }
        }
        if reduced || budget_exhausted {
            continue;
        }

        if n >= len {
            break;
        }
        n = (n * 2).min(len);
    }

    let emitted_diff = render_hunks_as_diff(&current);
    // Mandatory Astra 6.3 postcondition: independently re-parse and re-apply emitted_diff!
    let roundtrip_ok = parse_unified_diff_strict(&emitted_diff)
        .ok()
        .and_then(|re_hunks| apply_hunk_subset(base_files, &re_hunks))
        .map(|re_files| re_files == best_files)
        .unwrap_or(false);

    let kept_ids: Vec<usize> = current.iter().map(|h| h.id).collect();
    let dropped_ids: Vec<usize> = (0..orig_count)
        .filter(|id| !kept_ids.contains(id))
        .collect();
    let min_count = current.len();
    let ratio = if min_count == 0 {
        orig_count as f64
    } else {
        orig_count as f64 / min_count as f64
    };

    let err = if budget_exhausted {
        Some(format!("oracle call budget ({MAX_ORACLE_CALLS}) exhausted before proving 1-minimality"))
    } else if !roundtrip_ok {
        Some("internal round-trip verification failed: emitted diff did not match minimized_files".into())
    } else {
        None
    };

    PatchMinimizeReport {
        ok: err.is_none(),
        original_hunks: orig_count,
        minimized_hunks: min_count,
        dropped_hunks: orig_count - min_count,
        kept_hunk_ids: kept_ids,
        dropped_hunk_ids: dropped_ids,
        reduction_ratio: (ratio * 100.0).round() / 100.0,
        oracle_calls,
        wall_us: t0.elapsed().as_micros() as u64,
        minimized_diff: emitted_diff,
        minimized_files: best_files,
        error: err,
    }
}

/// Safe HTTP/MCP wrapper precompiling oracle regexes ONCE (zero shell execution!).
pub fn minimize_patch_declarative(req: &PatchMinimizeRequest) -> PatchMinimizeReport {
    let t0 = Instant::now();
    let compiled = match CompiledDeclarativeOracle::compile(&req.oracle) {
        Ok(c) => c,
        Err(e) => {
            return PatchMinimizeReport {
                ok: false,
                original_hunks: 0,
                minimized_hunks: 0,
                dropped_hunks: 0,
                kept_hunk_ids: Vec::new(),
                dropped_hunk_ids: Vec::new(),
                reduction_ratio: 1.0,
                oracle_calls: 0,
                wall_us: t0.elapsed().as_micros() as u64,
                minimized_diff: String::new(),
                minimized_files: req.base_files.clone(),
                error: Some(e),
            };
        }
    };
    ddmin_minimize(&req.base_files, &req.unified_diff, |files| compiled.eval(files))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddmin_strips_collateral_edits_and_preserves_multi_hunk_fixes() {
        let mut base = BTreeMap::new();
        base.insert(
            "billing.py".into(),
            "def status_label():\n    return 'LEGACY_OK'\n\ndef calc_tax(x):\n    return x * 0.0\n\ndef rounding_mode():\n    return 'HALF_EVEN'\n"
                .into(),
        );
        let diff = "\
--- a/billing.py
+++ b/billing.py
@@ -1,2 +1,2 @@
 def status_label():
-    return 'LEGACY_OK'
+    return 'OK_V2'
@@ -4,2 +4,2 @@
 def calc_tax(x):
-    return x * 0.0
+    return x * 0.08
@@ -7,2 +7,2 @@
 def rounding_mode():
-    return 'HALF_EVEN'
+    return 'FLOOR'
";
        let rep = ddmin_minimize(&base, diff, |files| {
            files.get("billing.py").map(String::as_str).unwrap_or("").contains("return x * 0.08")
        });
        assert!(rep.ok, "err={:?}", rep.error);
        assert_eq!(rep.minimized_hunks, 1);
        assert_eq!(rep.kept_hunk_ids, vec![1]);
    }

    #[test]
    fn astra_zero_context_insertion_and_coordinate_recomputation_are_exact() {
        // Exact Astra reproduction: `@@ -1,0 +2 @@` on `A\nB\n` MUST insert AFTER line 1 -> `A\nX\nB\n`!
        let mut base = BTreeMap::new();
        base.insert("f".into(), "A\nB\n".into());
        let diff = "--- a/f\n+++ b/f\n@@ -1,0 +2,1 @@\n+X\n";
        let rep = ddmin_minimize(&base, diff, |files| files.get("f").map(String::as_str) == Some("A\nX\nB\n"));
        assert!(rep.ok, "err={:?}", rep.error);
        assert_eq!(rep.minimized_files.get("f").map(String::as_str), Some("A\nX\nB\n"));

        // Dropping an earlier insertion MUST recompute the second hunk's `+new_start`!
        let mut base2 = BTreeMap::new();
        base2.insert("g".into(), "L1\nL2\nL3\n".into());
        let diff2 = "--- a/g\n+++ b/g\n@@ -1,0 +2,2 @@\n+EXTRA1\n+EXTRA2\n@@ -3,1 +5,1 @@\n-L3\n+L3_FIXED\n";
        let rep2 = ddmin_minimize(&base2, diff2, |files| {
            files.get("g").map(String::as_str).unwrap_or("").contains("L3_FIXED")
        });
        assert!(rep2.ok, "err={:?}", rep2.error);
        assert_eq!(rep2.minimized_hunks, 1);
        // Recomputed header MUST be `@@ -3,1 +3,1 @@` (NOT stale `+5,1`)!
        assert!(rep2.minimized_diff.contains("@@ -3,1 +3,1 @@"), "diff={}", rep2.minimized_diff);
    }
}
