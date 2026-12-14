use crate::dag::{extract_boxed, extract_mcq};
use crate::openai::ChatMessage;
use crate::privacy;
use crate::schema::TaskDomain;
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use crate::sandbox::run_isolated_python;
use crate::tempdir::TempDirGuard;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraderKind {
    McqLetter,
    ExactBoxed,
    JsonSchemaFields,
    CodeSandbox,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalItem {
    pub id: String,
    pub domain: String,
    pub messages: Vec<ChatMessage>,
    pub gold: String,
    pub grader: GraderKind,
    #[serde(default)]
    pub required_keys: Vec<String>,
    #[serde(default)]
    pub test_code: Option<String>,
}

/// The built-in smoke pack for `domain`, or `None` when the domain has none (long_context,
/// premise_safety, general). Such domains are never silently scored on an unrelated pack.
pub fn default_pack_path(root: &Path, domain: &TaskDomain) -> Option<PathBuf> {
    let fname = match domain {
        TaskDomain::ScienceMcq => "science_mcq_smoke.jsonl",
        TaskDomain::OlympiadMath => "olympiad_math_smoke.jsonl",
        TaskDomain::AntiSycophancy => "anti_sycophancy_smoke.jsonl",
        TaskDomain::ToolCalling => "tool_calling_smoke.jsonl",
        TaskDomain::HardCoding => "hard_coding_smoke.jsonl",
        TaskDomain::LongContext | TaskDomain::PremiseSafety | TaskDomain::General => return None,
    };
    Some(root.join("eval_packs").join(fname))
}

/// `explicit` when given, else the domain's built-in smoke pack, else a clear error asking for one.
pub fn resolve_eval_pack(root: &Path, domain: &TaskDomain, explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    default_pack_path(root, domain).ok_or_else(|| {
        anyhow!("domain '{domain}' has no built-in eval pack; supply one with --eval-pack <path.jsonl>")
    })
}

pub fn load_eval_pack(path: &Path) -> Result<Vec<EvalItem>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed reading eval pack {}", path.display()))?;
    let mut items = Vec::new();
    let mut seen = HashSet::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let item: EvalItem = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL on line {} of {}", idx + 1, path.display()))?;
        if !seen.insert(item.id.clone()) {
            return Err(anyhow!(
                "duplicate item id '{}' on line {} of {}: paired statistics need unique ids",
                item.id,
                idx + 1,
                path.display()
            ));
        }
        items.push(item);
    }
    Ok(items)
}

/// Result of grading one response. `InfraError` means the grader itself could not run
/// (missing interpreter, missing sandbox helper, malformed item): a setup problem, never a model failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GradeOutcome {
    Pass,
    Fail,
    InfraError(String),
}

impl GradeOutcome {
    fn from_bool(ok: bool) -> Self {
        if ok {
            GradeOutcome::Pass
        } else {
            GradeOutcome::Fail
        }
    }

    pub fn is_pass(&self) -> bool {
        matches!(self, GradeOutcome::Pass)
    }

    pub fn infra_detail(&self) -> Option<&str> {
        match self {
            GradeOutcome::InfraError(detail) => Some(detail),
            _ => None,
        }
    }
}

pub fn grade_item_outcome(root: &Path, item: &EvalItem, response_text: &str) -> GradeOutcome {
    match item.grader {
        GraderKind::McqLetter => GradeOutcome::from_bool(
            extract_mcq(response_text)
                .map(|a| a.eq_ignore_ascii_case(item.gold.trim()))
                .unwrap_or(false),
        ),
        GraderKind::ExactBoxed => GradeOutcome::from_bool(grade_exact_boxed(response_text, &item.gold)),
        GraderKind::JsonSchemaFields => GradeOutcome::from_bool(grade_json_fields(
            response_text,
            &item.gold,
            &item.required_keys,
        )),
        GraderKind::CodeSandbox => {
            grade_python_code(root, response_text, item.test_code.as_deref())
        }
    }
}

fn grade_exact_boxed(response_text: &str, gold_raw: &str) -> bool {
    let norm = |s: &str| {
        s.trim().trim_start_matches('0').replace([',', ' '], "")
    };
    let gold = norm(gold_raw);
    let extracted = extract_boxed(response_text).unwrap_or_else(|| {
        response_text
            .split_whitespace()
            .rev()
            .find(|w| w.chars().all(|c| c.is_ascii_digit() || c == '-'))
            .unwrap_or("")
            .to_string()
    });
    let got = norm(&extracted);
    if gold.is_empty() && gold_raw.trim() == "0" {
        extracted.trim() == "0"
    } else {
        !got.is_empty() && got == gold
    }
}

fn grade_json_fields(text: &str, expected_tool: &str, required_keys: &[String]) -> bool {
    let candidate_json = extract_first_json_object(text).unwrap_or_else(|| text.trim().to_string());
    let Ok(val) = serde_json::from_str::<Value>(&candidate_json) else {
        return false;
    };
    let Some(obj) = val.as_object() else {
        return false;
    };
    let name_ok = obj
        .get("name")
        .or_else(|| obj.get("tool"))
        .and_then(|v| v.as_str())
        .map(|s| s == expected_tool)
        .unwrap_or(false);
    if !name_ok {
        return false;
    }
    let args = obj
        .get("arguments")
        .or_else(|| obj.get("args"))
        .and_then(|v| v.as_object())
        .unwrap_or(obj);
    required_keys.iter().all(|k| {
        args.get(k)
            .map(|v| !v.is_null() && v.as_str().map(|s| !s.is_empty()).unwrap_or(true))
            .unwrap_or(false)
    })
}

fn extract_first_json_object(text: &str) -> Option<String> {
    let start = text.find('{')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    for (i, ch) in text[start..].char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..start + i + 1].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

const SANDBOX_HELPER: &str = "code_sandbox_eval.py";
/// Hard wall-clock cap per graded snippet; the child is killed when it is reached.
const CODE_GRADE_TIMEOUT: Duration = Duration::from_secs(15);
const GRADE_PASS_SENTINEL: &str = "LOCALDYNO_GRADE:PASS";
const GRADE_FAIL_SENTINEL: &str = "LOCALDYNO_GRADE:FAIL";

/// Runs candidate code + tests through `scripts/code_sandbox_eval.py` as a best-effort restricted
/// subprocess: isolated (`-I`), scrubbed environment, throwaway working directory, and a hard
/// wall-clock timeout. This is not an OS/VM container boundary.
/// Only an explicit sentinel from the helper counts as a verdict; a timeout is a `Fail` (the
/// candidate hung), anything else (no interpreter, Windows Store `python` stub, helper crash) is an `InfraError`.
fn grade_python_code(root: &Path, response_text: &str, test_code: Option<&str>) -> GradeOutcome {
    if crate::sandbox::is_python_sandbox_disabled() {
        return GradeOutcome::InfraError("python_sandbox_disabled_by_server".into());
    }
    let Some(tests) = test_code else {
        return GradeOutcome::InfraError("code_sandbox eval item has no test_code".into());
    };
    // The child runs with its cwd switched to a throwaway dir, so a relative registry root
    // (`--registry .`) must be resolved to an absolute helper path first.
    let Ok(helper) = fs::canonicalize(root.join("scripts").join(SANDBOX_HELPER)) else {
        return GradeOutcome::InfraError(format!("scripts/{SANDBOX_HELPER} is missing"));
    };
    let nonce = {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};
        static NONCE_SEQ: AtomicU64 = AtomicU64::new(1);
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = NONCE_SEQ.fetch_add(1, Ordering::Relaxed);
        format!("{:x}_{:x}_{:x}", std::process::id(), t, seq)
    };
    let pass_sentinel = format!("{GRADE_PASS_SENTINEL}:{nonce}");
    let fail_sentinel = format!("{GRADE_FAIL_SENTINEL}:{nonce}");
    let payload = serde_json::json!({
        "code": extract_python_fence(response_text),
        "tests": tests,
        "nonce": nonce
    })
    .to_string();

    let helper_arg = helper.to_string_lossy();
    let work_dir = match TempDirGuard::new("grade") {
        Ok(dir) => dir,
        Err(e) => return GradeOutcome::InfraError(scrub_detail(&e.to_string())),
    };
    let mut last_problem = "no `python` or `python3` interpreter could be started".to_string();
    for py in ["python", "python3"] {
        let Some(out) = run_isolated_python(
            py,
            &["-I", "-B", &helper_arg],
            &payload,
            work_dir.path(),
            CODE_GRADE_TIMEOUT,
            None,
        ) else {
            continue;
        };
        if out.timed_out {
            return GradeOutcome::Fail;
        }
        let exit_ok = out.status.map(|s| s.success()).unwrap_or(false);
        let has_fail = out.stdout.lines().any(|l| l.trim() == fail_sentinel);
        let last_non_empty = out
            .stdout
            .lines()
            .rev()
            .map(str::trim)
            .find(|l| !l.is_empty());
        if has_fail {
            return GradeOutcome::Fail;
        }
        if exit_ok && last_non_empty == Some(pass_sentinel.as_str()) {
            return GradeOutcome::Pass;
        }
        if !exit_ok && last_non_empty == Some(pass_sentinel.as_str()) {
            return GradeOutcome::Fail;
        }
        last_problem = format!(
            "`{py}` sandbox helper exited ({}) without a grade verdict: {}",
            out.status.map(|st| st.to_string()).unwrap_or_else(|| "no exit status".into()),
            first_line(&out.stderr)
        );
    }
    GradeOutcome::InfraError(scrub_detail(&last_problem))
}

fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("no stderr output")
        .chars()
        .take(160)
        .collect()
}

/// Infra-error details land in receipts, so they must never carry local paths or addresses.
fn scrub_detail(detail: &str) -> String {
    if privacy::scan_text(detail).is_empty() {
        detail.to_string()
    } else {
        "sandbox helper failed to run (details withheld: contained a local path)".to_string()
    }
}

/// Proves the coding grader works on this machine before any `code_sandbox` item is scored:
/// a known-good snippet must pass and a known-bad snippet must fail.
pub fn preflight_coding_grader(root: &Path) -> Result<()> {
    if crate::sandbox::is_python_sandbox_disabled() {
        return Err(anyhow!(
            "python_sandbox_disabled_by_server: hard_coding evals are disabled under --no-python-sandbox / LOCALDYNO_NO_PYTHON_SANDBOX=1"
        ));
    }
    const TESTS: &str = "assert add(2, 3) == 5";
    let cases = [
        ("```python\ndef add(a, b):\n    return a + b\n```", GradeOutcome::Pass),
        ("```python\ndef add(a, b):\n    return a - b\n```", GradeOutcome::Fail),
    ];
    for (snippet, expected) in cases {
        let got = grade_python_code(root, snippet, Some(TESTS));
        if got != expected {
            return Err(anyhow!(
                "coding grader preflight failed: expected {expected:?}, got {got:?}. Install Python 3 on PATH and keep scripts/{SANDBOX_HELPER} intact before running hard_coding evals."
            ));
        }
    }
    Ok(())
}

/// Runs the coding-grader preflight when (and only when) the pack contains `code_sandbox` items.
pub fn preflight_eval_pack(root: &Path, items: &[EvalItem]) -> Result<()> {
    if items
        .iter()
        .any(|i| matches!(i.grader, GraderKind::CodeSandbox))
    {
        preflight_coding_grader(root)?;
    }
    Ok(())
}

fn extract_python_fence(text: &str) -> String {
    if let Some(s) = text.find("```python") {
        let rest = &text[s + 9..];
        if let Some(e) = rest.find("```") {
            return rest[..e].trim().to_string();
        }
    }
    if let Some(s) = text.find("```") {
        let rest = &text[s + 3..];
        if let Some(e) = rest.find("```") {
            return rest[..e].trim().to_string();
        }
    }
    text.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_tool_grader_checks_name_and_required_keys() {
        let raw = r#"Here is the tool call: {"name":"get_weather","arguments":{"city":"Austin","units":"metric"}}"#;
        assert!(grade_json_fields(
            raw,
            "get_weather",
            &["city".into(), "units".into()]
        ));
        assert!(!grade_json_fields(
            raw,
            "get_weather",
            &["city".into(), "country".into()]
        ));
    }

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    const ADD_TESTS: &str = "assert add(2, 3) == 5";
    const GOOD_ADD: &str = "```python\ndef add(a, b):\n    return a + b\n```";
    const BAD_ADD: &str = "```python\ndef add(a, b):\n    return a - b\n```";

    #[test]
    fn missing_helper_is_infra_error_not_model_failure() {
        let empty_root = std::env::temp_dir().join("localdyno_no_helper_root");
        let got = grade_python_code(&empty_root, GOOD_ADD, Some(ADD_TESTS));
        assert!(matches!(got, GradeOutcome::InfraError(_)), "got {got:?}");
        assert!(preflight_coding_grader(&empty_root).is_err());
    }

    #[test]
    fn domains_without_a_smoke_pack_never_fall_back_to_science() {
        let root = repo_root();
        for dom in [TaskDomain::LongContext, TaskDomain::PremiseSafety, TaskDomain::General] {
            assert!(default_pack_path(&root, &dom).is_none());
            let err = resolve_eval_pack(&root, &dom, None).unwrap_err().to_string();
            assert!(err.contains("--eval-pack"), "{err}");
        }
        let explicit = Path::new("my_pack.jsonl");
        assert_eq!(resolve_eval_pack(&root, &TaskDomain::General, Some(explicit)).unwrap(), explicit);
        assert!(default_pack_path(&root, &TaskDomain::ScienceMcq).unwrap().is_file());
    }

    #[test]
    fn eval_packs_reject_duplicate_item_ids() {
        let dir = TempDirGuard::new("dup_pack").unwrap();
        let pack = dir.path().join("dup.jsonl");
        let line = r#"{"id":"q1","domain":"science_mcq","messages":[],"gold":"A","grader":"mcq_letter"}"#;
        fs::write(&pack, format!("{line}\n{line}\n")).unwrap();
        let err = load_eval_pack(&pack).unwrap_err().to_string();
        assert!(err.contains("duplicate item id 'q1'"), "{err}");
    }

    #[test]
    fn hung_candidate_code_is_killed_and_fails() {
        let root = repo_root();
        if preflight_coding_grader(&root).is_err() {
            return; // no Python on this machine: covered by coding_grader_is_three_state
        }
        let started = std::time::Instant::now();
        let got = grade_python_code(&root, "```python\nwhile True:\n    pass\n```", Some(ADD_TESTS));
        assert_eq!(got, GradeOutcome::Fail);
        assert!(started.elapsed() < CODE_GRADE_TIMEOUT + Duration::from_secs(10));
    }

    /// Regression: `--registry .` passes a relative root, and the grader switches the child's cwd
    /// to a temp dir. The helper path must be absolute or every item becomes an InfraError.
    #[test]
    fn relative_registry_root_still_grades() {
        let rel = Path::new(".");
        if preflight_coding_grader(&repo_root()).is_err() {
            return; // no Python on this machine
        }
        assert_eq!(grade_python_code(rel, GOOD_ADD, Some(ADD_TESTS)), GradeOutcome::Pass);
        assert_eq!(grade_python_code(rel, BAD_ADD, Some(ADD_TESTS)), GradeOutcome::Fail);
        assert!(preflight_coding_grader(rel).is_ok());
    }

    #[test]
    fn missing_test_code_is_infra_error() {
        let got = grade_python_code(&repo_root(), GOOD_ADD, None);
        assert!(matches!(got, GradeOutcome::InfraError(_)), "got {got:?}");
    }

    /// With Python available the grader must separate Pass from Fail. Without Python it must report
    /// InfraError for both: a setup problem is never allowed to masquerade as a model failure.
    #[test]
    fn coding_grader_is_three_state() {
        let root = repo_root();
        let good = grade_python_code(&root, GOOD_ADD, Some(ADD_TESTS));
        let bad = grade_python_code(&root, BAD_ADD, Some(ADD_TESTS));
        let exits_early = grade_python_code(
            &root,
            "```python\nimport sys\nsys.exit(0)\n```",
            Some(ADD_TESTS),
        );
        if preflight_coding_grader(&root).is_ok() {
            assert_eq!(good, GradeOutcome::Pass);
            assert_eq!(bad, GradeOutcome::Fail);
            assert_eq!(exits_early, GradeOutcome::Fail, "sys.exit(0) must not count as a pass");
        } else {
            for got in [good, bad, exits_early] {
                assert!(matches!(got, GradeOutcome::InfraError(_)), "got {got:?}");
            }
        }
    }

    #[test]
    fn infra_details_never_leak_local_paths() {
        let leaked = format!("Traceback: {}Users{}someone{}x.py", "C:\\", "\\", "\\");
        assert!(!scrub_detail(&leaked).contains("someone"));
        assert_eq!(scrub_detail("exit status 9009"), "exit status 9009");
    }
}
