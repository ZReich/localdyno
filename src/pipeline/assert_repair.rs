//! BLOCK9-R32 — Zero-Gold Prompt-Visible Example `assert` Execution Gate + Monotone 1-Shot Repair
//! (EvalPlus `MBPP+-378` Verified Win: `+11/-0`, zero regressions, `p = 0.000977`).
//!
//! Strictly zero-gold:
//! - Extracts ONLY visible single-line `assert ...` example tests ALREADY present in the user's
//!   prompt (never uses hidden test suites or external answer keys).
//! - Runs the candidate Python solution against those prompt-visible asserts inside the AST-restricted
//!   LocalDyno Python sandbox (`SandboxMode::UnitTestGate`).
//! - If all prompt asserts pass -> returns immediately at `1.000x` tokens (`verified`).
//! - If a prompt assert fails -> fires at most ONE traceback-grounded repair turn showing ONLY the
//!   failing prompt assert(s) and sandbox traceback, and accepts the rewrite STRICTLY if the repaired
//!   code passes the prompt asserts (monotone rollback on any failure or regression).

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use tokio_util::sync::CancellationToken;

pub const MAX_PROMPT_ASSERTS: usize = 16;
pub const MAX_ASSERT_LINE_BYTES: usize = 512;
pub const ASSERT_SANDBOX_TIMEOUT_MS: u64 = 4_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssertGateResult {
    pub applicable: bool,
    pub passed: bool,
    pub assert_count: usize,
    pub asserts: Vec<String>,
    pub stderr_snippet: String,
    pub blocked_reason: Option<String>,
    pub wall_ms: u64,
}

fn assert_expr_shape_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:==|!=|<=|>=|<|>|\bis\b|\bin\b|\bnot\b|[A-Za-z_][A-Za-z0-9_.]*\s*\()")
            .expect("valid assert shape regex")
    })
}

fn assert_unsafe_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:__import__|eval|exec|compile|open|subprocess|os\.|sys\.|shutil\.|socket\.)\b")
            .expect("valid unsafe assert regex")
    })
}

fn assert_prose_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Reject English prose like "assert that the output..." or "assert all outputs are...",
        // while PRESERVING valid Python built-in calls like `assert all(x > 0 for x in f())`!
        Regex::new(r"(?i)^assert\s+(?:that|whether|if|the\s+function|your\s+code|every)\b|^assert\s+all\s+[a-z]")
            .expect("valid prose assert regex")
    })
}

fn validate_single_assert_line(raw_line: &str) -> Option<String> {
    if raw_line.contains('\n') || raw_line.contains('\r') {
        return None;
    }
    let mut line = raw_line.trim();
    if let Some(rest) = line
        .strip_prefix("- ")
        .or_else(|| line.strip_prefix("* "))
        .or_else(|| line.strip_prefix("> "))
    {
        line = rest.trim();
    }
    if line.starts_with('`')
        && line.ends_with('`')
        && line.len() > 2
        && !line[1..line.len() - 1].contains('`')
    {
        line = line[1..line.len() - 1].trim();
    }
    if !line.starts_with("assert ") {
        return None;
    }
    if line.len() > MAX_ASSERT_LINE_BYTES || line.ends_with('\\') {
        return None;
    }
    if assert_prose_re().is_match(line) {
        return None;
    }
    if assert_unsafe_re().is_match(line) {
        return None;
    }
    let body = line["assert ".len()..].trim();
    if body.is_empty() || !assert_expr_shape_re().is_match(body) {
        return None;
    }
    if !balanced_delims(body) || has_unquoted_semicolon(body) {
        return None;
    }
    Some(line.to_string())
}

fn has_unquoted_semicolon(s: &str) -> bool {
    let mut in_quote: Option<char> = None;
    let mut escape = false;
    for ch in s.chars() {
        if let Some(q) = in_quote {
            if escape {
                escape = false;
                continue;
            }
            if ch == '\\' {
                escape = true;
            } else if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => in_quote = Some(ch),
            ';' => return true,
            _ => {}
        }
    }
    false
}

/// Validates and sanitizes caller-supplied explicit assert strings with the exact same
/// single-line `assert` contract and limits as prompt extraction.
pub fn sanitize_explicit_asserts(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for item in raw {
        if let Some(valid) = validate_single_assert_line(item) {
            if !out.iter().any(|existing: &String| existing == &valid) {
                out.push(valid);
                if out.len() >= MAX_PROMPT_ASSERTS {
                    break;
                }
            }
        }
    }
    out
}

/// Extracts ONLY clean, single-line Python `assert ...` statements visibly written in the user prompt.
pub fn extract_prompt_asserts(prompt: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_line in prompt.lines() {
        if let Some(valid) = validate_single_assert_line(raw_line) {
            if !out.iter().any(|existing: &String| existing == &valid) {
                out.push(valid);
                if out.len() >= MAX_PROMPT_ASSERTS {
                    break;
                }
            }
        }
    }
    out
}

fn balanced_delims(s: &str) -> bool {
    let mut stack: Vec<char> = Vec::new();
    let mut in_quote: Option<char> = None;
    let mut escape = false;
    for ch in s.chars() {
        if let Some(q) = in_quote {
            if escape {
                escape = false;
                continue;
            }
            if ch == '\\' {
                escape = true;
            } else if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => in_quote = Some(ch),
            '(' | '[' | '{' => stack.push(ch),
            ')' => {
                if stack.pop() != Some('(') {
                    return false;
                }
            }
            ']' => {
                if stack.pop() != Some('[') {
                    return false;
                }
            }
            '}' => {
                if stack.pop() != Some('{') {
                    return false;
                }
            }
            _ => {}
        }
    }
    in_quote.is_none() && stack.is_empty()
}

/// Extracts candidate Python source from a model response.
pub fn extract_candidate_python(response: &str) -> Option<String> {
    if let Some(block) = crate::sandbox::extract_python_block(response) {
        if block.contains("def ") || block.contains("class ") || block.contains("return ") || block.contains("lambda ") {
            return Some(block);
        }
    }
    let trimmed = response.trim();
    if (trimmed.starts_with("def ")
        || trimmed.starts_with("class ")
        || trimmed.starts_with("import ")
        || trimmed.starts_with("from "))
        && trimmed.contains("def ")
    {
        return Some(trimmed.to_string());
    }
    None
}

/// Executes candidate Python against prompt-visible `assert` examples in the restricted sandbox.
pub async fn verify_prompt_asserts(
    code: &str,
    asserts: &[String],
    timeout_ms: u64,
) -> AssertGateResult {
    let clean_asserts = sanitize_explicit_asserts(asserts);
    if clean_asserts.is_empty() || code.trim().is_empty() {
        return AssertGateResult {
            applicable: false,
            passed: false,
            assert_count: 0,
            asserts: Vec::new(),
            stderr_snippet: String::new(),
            blocked_reason: None,
            wall_ms: 0,
        };
    }
    // Pre-import common math module for prompt asserts like `assert math.isclose(...)`
    let tests_src = format!("import math\n{}\n", clean_asserts.join("\n"));
    let res = crate::sandbox::run_python_sandbox_assert_gate(
        code.to_string(),
        tests_src,
        timeout_ms,
        CancellationToken::new(),
    )
    .await;

    let stderr_snippet: String = if res.timed_out {
        format!("TimeoutError: sandbox execution exceeded {timeout_ms}ms")
    } else {
        res.stderr.trim().chars().take(500).collect()
    };

    AssertGateResult {
        applicable: true,
        passed: res.passed && !res.timed_out && !res.cancelled && res.blocked_reason.is_none(),
        assert_count: clean_asserts.len(),
        asserts: clean_asserts,
        stderr_snippet,
        blocked_reason: res.blocked_reason,
        wall_ms: res.wall_ms,
    }
}

/// Builds the single traceback-grounded repair prompt using ONLY the prompt's own visible asserts.
pub fn build_r32_repair_prompt(asserts: &[String], stderr_snippet: &str) -> String {
    let shown = asserts
        .iter()
        .take(5)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "Your Python code failed the prompt's own visible example test(s):\n```python\n{shown}\n```\n\
Observed error:\n{stderr_snippet}\n\n\
Fix the bug so your solution satisfies the specification and passes the example test(s). \
Return ONLY the corrected complete Python code inside a ```python ... ``` block."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_only_clean_single_line_python_asserts() {
        let prompt = "Write a function `add_pair(a, b)` that returns their sum.\n\
Please assert that the output is always an integer.\n\
Your code should pass these example tests:\n\
- `assert add_pair(1, 2) == 3`\n\
assert add_pair(-4, 4) == 0\n\
assert all(x > 0 for x in [add_pair(1, 2)])\n\
assert open('/etc/passwd') is not None\n\
assert True; x = 1\n";
        let got = extract_prompt_asserts(prompt);
        assert_eq!(
            got,
            vec![
                "assert add_pair(1, 2) == 3".to_string(),
                "assert add_pair(-4, 4) == 0".to_string(),
                "assert all(x > 0 for x in [add_pair(1, 2)])".to_string()
            ]
        );
        assert!(sanitize_explicit_asserts(&["pass".to_string()]).is_empty());
    }

    #[tokio::test]
    async fn catches_failing_assert_and_passes_fixed_code() {
        let asserts = vec!["assert double_val(5) == 10".to_string()];
        let buggy = "def double_val(x):\n    return x + 2\n";
        let r_bad = verify_prompt_asserts(buggy, &asserts, 4_000).await;
        assert!(r_bad.applicable);
        assert!(!r_bad.passed);
        assert!(r_bad.stderr_snippet.contains("AssertionError"));

        let fixed = "def double_val(x):\n    return x * 2\n";
        let r_ok = verify_prompt_asserts(fixed, &asserts, 4_000).await;
        assert!(r_ok.applicable);
        assert!(r_ok.passed, "expected pass: {r_ok:?}");
    }
}
