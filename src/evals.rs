use crate::dag::{extract_boxed, extract_mcq};
use crate::openai::ChatMessage;
use crate::privacy;
use crate::schema::TaskDomain;
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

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

pub fn default_pack_path(root: &Path, domain: &TaskDomain) -> PathBuf {
    let fname = match domain {
        TaskDomain::ScienceMcq => "science_mcq_smoke.jsonl",
        TaskDomain::OlympiadMath => "olympiad_math_smoke.jsonl",
        TaskDomain::AntiSycophancy => "anti_sycophancy_smoke.jsonl",
        TaskDomain::ToolCalling => "tool_calling_smoke.jsonl",
        TaskDomain::HardCoding => "hard_coding_smoke.jsonl",
        _ => "science_mcq_smoke.jsonl",
    };
    root.join("eval_packs").join(fname)
}

pub fn load_eval_pack(path: &Path) -> Result<Vec<EvalItem>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed reading eval pack {}", path.display()))?;
    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let item: EvalItem = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL on line {} of {}", idx + 1, path.display()))?;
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
const GRADE_PASS_SENTINEL: &str = "LOCALDYNO_GRADE:PASS";
const GRADE_FAIL_SENTINEL: &str = "LOCALDYNO_GRADE:FAIL";

/// Runs candidate code + tests through `scripts/code_sandbox_eval.py`.
/// Only an explicit sentinel from the helper counts as a verdict; anything else
/// (no interpreter, Windows Store `python` stub, helper crash) is an `InfraError`.
fn grade_python_code(root: &Path, response_text: &str, test_code: Option<&str>) -> GradeOutcome {
    let Some(tests) = test_code else {
        return GradeOutcome::InfraError("code_sandbox eval item has no test_code".into());
    };
    let helper = root.join("scripts").join(SANDBOX_HELPER);
    if !helper.exists() {
        return GradeOutcome::InfraError(format!("scripts/{SANDBOX_HELPER} is missing"));
    }
    let payload = serde_json::json!({
        "code": extract_python_fence(response_text),
        "tests": tests
    })
    .to_string();

    let mut last_problem = "no `python` or `python3` interpreter could be started".to_string();
    for py in ["python", "python3"] {
        let Ok(mut child) = Command::new(py)
            .arg(&helper)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(payload.as_bytes());
        }
        let Ok(out) = child.wait_with_output() else {
            last_problem = format!("`{py}` sandbox helper did not finish");
            continue;
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        let verdict = stdout.lines().rev().map(str::trim).find_map(|l| match l {
            GRADE_PASS_SENTINEL => Some(GradeOutcome::Pass),
            GRADE_FAIL_SENTINEL => Some(GradeOutcome::Fail),
            _ => None,
        });
        if let Some(v) = verdict {
            return v;
        }
        last_problem = format!(
            "`{py}` sandbox helper exited ({}) without a grade verdict: {}",
            out.status,
            first_line(&String::from_utf8_lossy(&out.stderr))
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
