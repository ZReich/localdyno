use crate::dag::{extract_boxed, extract_mcq};
use crate::openai::ChatMessage;
use crate::schema::TaskDomain;
use anyhow::{Context, Result};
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

pub fn grade_item(root: &Path, item: &EvalItem, response_text: &str) -> bool {
    match item.grader {
        GraderKind::McqLetter => extract_mcq(response_text)
            .map(|a| a.eq_ignore_ascii_case(item.gold.trim()))
            .unwrap_or(false),
        GraderKind::ExactBoxed => {
            let norm = |s: &str| {
                s.trim()
                    .trim_start_matches('0')
                    .replace(',', "")
                    .replace(' ', "")
            };
            let gold = norm(&item.gold);
            let extracted = extract_boxed(response_text).unwrap_or_else(|| {
                response_text
                    .split_whitespace()
                    .rev()
                    .find(|w| w.chars().all(|c| c.is_ascii_digit() || c == '-'))
                    .unwrap_or("")
                    .to_string()
            });
            let got = norm(&extracted);
            if gold.is_empty() && item.gold.trim() == "0" {
                extracted.trim() == "0"
            } else {
                !got.is_empty() && got == gold
            }
        }
        GraderKind::JsonSchemaFields => grade_json_fields(response_text, &item.gold, &item.required_keys),
        GraderKind::CodeSandbox => grade_python_code(root, response_text, item.test_code.as_deref()),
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

fn grade_python_code(root: &Path, response_text: &str, test_code: Option<&str>) -> bool {
    let Some(tests) = test_code else {
        return false;
    };
    let helper = root.join("scripts").join("code_sandbox_eval.py");
    if !helper.exists() {
        return false;
    }
    let code = extract_python_fence(response_text);
    let payload = serde_json::json!({
        "code": code,
        "tests": tests
    })
    .to_string();

    for py in ["python", "python3"] {
        if let Ok(mut child) = Command::new(py)
            .arg(&helper)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(payload.as_bytes());
            }
            if let Ok(out) = child.wait_with_output() {
                return out.status.success();
            }
        }
    }
    false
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
}
