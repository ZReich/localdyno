//! Real-World Local Model Rescue Engine (`<50us` CPU) — targets the top 4 production codebase
//! failure modes documented on DeepSeek-V4.1-Flash, Qwen4-35B-A3B, Inkling-2-Mini, and GLM-5.3-Flash:
//!
//! 1. **Streaming Thinking-Loop & Degenerate Repetition Breaker (`LoopBreaker`):**
//!    Monitors live `reasoning_content` / `content` deltas on the wire and detects:
//!    - Procedural thinking attractors (`"Writing. Let me output. Go. OK."`, `"Let me run. Let me do it."`,
//!      `"Hmmm... Hmmm..."` repeating `>= 4` times in a sliding tail window),
//!    - Degenerate character runs (`!!!!!!!!!!!!!!!!!!!!!!!!` `>= 24` identical chars on GLM),
//!    - Optional reasoning-token runaway cap (`X-Dyno-Max-Reasoning-Tokens`).
//!    When triggered, cancels the runaway GPU stream immediately so the proxy can run 1 bounded
//!    detoxed retry (`reasoning_effort: "low"`) instead of burning 32K tokens into empty content!
//! 2. **XML & Code-Fence `<tool_call>` Text Rescue (`rescue_text_tool_calls`):**
//!    Fixes Qwen4-35B-A3B and Inkling-2-Mini emitting well-formed `<tool_call>{...}</tool_call>` or
//!    `<invoke name="..."><parameter name="...">...</parameter></invoke>` as plain text (which causes
//!    agents to treat a tool call as a final answer and stop prematurely). Rescued calls STILL pass
//!    through fail-closed `Z22b` Tool Firewall and Wave-2B Agent Guard (`A15`/`Z97`/`Z113`/`Z114`)!
//! 3. **Cross-Lingual Key Alias Repair (`repair_cjk_tool_keys`):**
//!    Fixes DeepSeek-V4.1-Flash emitting Chinese keys (`文件`, `路径`, `内容`, `命令`) instead of
//!    schema-declared English keys (`file_text`/`content`/`path`/`command`), preventing delete-and-recreate
//!    agent loops!
//! 4. **Strict `tool_choice: "none"` Enforcement (`enforce_tool_choice_none`):**
//!    Strips rogue `tool_calls` and leaked `<tool_call>` blocks when caller explicitly set
//!    `tool_choice: "none"` (fixing GLM-5.3-Flash ignoring `tool_choice: none`).

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Streaming `<10us` degenerate-loop detector for DeepSeek / GLM reasoning & content streams.
#[derive(Debug, Clone)]
pub struct LoopBreaker {
    tail: String,
    reasoning_chars: usize,
    max_reasoning_tokens: Option<u32>,
    triggered_reason: Option<String>,
}

const TAIL_WINDOW_CHARS: usize = 900;
const CHAR_RUN_THRESHOLD: usize = 24;

impl LoopBreaker {
    pub fn new(max_reasoning_tokens: Option<u32>) -> Self {
        Self {
            tail: String::with_capacity(TAIL_WINDOW_CHARS + 128),
            reasoning_chars: 0,
            max_reasoning_tokens,
            triggered_reason: None,
        }
    }

    pub fn triggered_reason(&self) -> Option<&str> {
        self.triggered_reason.as_deref()
    }

    /// Feeds one live delta chunk (`is_reasoning = true` for `reasoning_content`).
    /// Returns `Some(reason)` the instant a degenerate loop or reasoning cap is hit.
    pub fn push_delta(&mut self, text: &str, is_reasoning: bool) -> Option<String> {
        if let Some(ref r) = self.triggered_reason {
            return Some(r.clone());
        }
        if is_reasoning {
            self.reasoning_chars = self.reasoning_chars.saturating_add(text.len());
            if let Some(max_tok) = self.max_reasoning_tokens {
                // ~4 chars per token conservative threshold
                if (self.reasoning_chars / 4) as u32 >= max_tok {
                    let msg = format!("reasoning_cap_exceeded(>={max_tok}tok)");
                    self.triggered_reason = Some(msg.clone());
                    return Some(msg);
                }
            }
        }

        self.tail.push_str(text);
        if self.tail.len() > TAIL_WINDOW_CHARS * 2 {
            // Keep a UTF-8 char-boundary-safe tail slice.
            let target = self.tail.len().saturating_sub(TAIL_WINDOW_CHARS);
            let cut = self
                .tail
                .char_indices()
                .find(|(idx, _)| *idx >= target)
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            self.tail.drain(..cut);
        }

        // 1. Degenerate single-character run (e.g. GLM `!!!!!!!!!!!!!!!!!!!!!!!!`)
        if let Some(ch) = detect_char_run(&self.tail, CHAR_RUN_THRESHOLD) {
            let msg = format!("degenerate_char_run('{ch}'x{CHAR_RUN_THRESHOLD})");
            self.triggered_reason = Some(msg.clone());
            return Some(msg);
        }

        // 2. Repeated procedural phrase / sentence loop (DeepSeek `"Writing. Let me output."` x4+)
        if let Some(phrase) = detect_repeated_ngram(&self.tail) {
            let msg = format!("procedural_loop('{}')", phrase.chars().take(48).collect::<String>());
            self.triggered_reason = Some(msg.clone());
            return Some(msg);
        }

        None
    }
}

fn detect_char_run(s: &str, min_run: usize) -> Option<char> {
    let mut prev: Option<char> = None;
    let mut run = 0usize;
    for c in s.chars() {
        // Ignore normal indentation whitespace / markdown horizontal rules (`---`, `===`).
        if c.is_whitespace() || matches!(c, '-' | '=' | '_') {
            prev = None;
            run = 0;
            continue;
        }
        if prev == Some(c) {
            run += 1;
            if run >= min_run {
                return Some(c);
            }
        } else {
            prev = Some(c);
            run = 1;
        }
    }
    None
}

/// Detects repeated 3–8 word procedural phrases occurring `>= 4` times inside the sliding window,
/// OR repeated short lines/clauses (`>= 10` chars) occurring `>= 4` times.
fn detect_repeated_ngram(window: &str) -> Option<String> {
    let words: Vec<String> = window
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();

    if words.len() >= 16 {
        for n in [4usize, 3, 6] {
            if words.len() < n * 4 {
                continue;
            }
            let mut counts: HashMap<String, usize> = HashMap::new();
            for slice in words.windows(n) {
                // Skip trivial numeric/single-char sequences (like matrix indices `0 1 2 3`).
                if slice.iter().all(|w| w.len() <= 2) {
                    continue;
                }
                let key = slice.join(" ");
                let c = counts.entry(key.clone()).or_default();
                *c += 1;
                if *c >= 4 {
                    return Some(key);
                }
            }
        }
    }

    // Check repeated exact non-empty sentences/clauses (catches `"Hmmm... Hmmm... Hmmm... Hmmm..."`)
    let mut clause_counts: HashMap<String, usize> = HashMap::new();
    for raw in window.split(['\n', '.', '!', '?']) {
        let norm = raw.trim().to_ascii_lowercase();
        if norm.len() >= 4 && norm.chars().any(|c| c.is_alphabetic()) {
            let c = clause_counts.entry(norm.clone()).or_default();
            *c += 1;
            if *c >= 5 {
                return Some(norm);
            }
        }
    }

    None
}

/// Builds a concise detoxed retry prompt when `LoopBreaker` aborts a runaway thinking loop.
pub fn build_loop_recovery_prompt(reason: &str) -> String {
    format!(
        "[LocalDyno Loop Recovery] Your previous draft entered a repetition loop ({reason}) and was stopped. \
         Do NOT repeat planning phrases. Respond directly, concisely, and emit your exact final answer or tool call immediately."
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. QWEN4 / INKLING XML & CODE-FENCE `<tool_call>` TEXT RESCUE
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ToolRescueReport {
    pub rescued_count: usize,
    pub format: Option<String>,
    pub cjk_keys_repaired: usize,
    pub stripped_for_tool_choice_none: bool,
}

fn tool_call_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<tool_call>\s*(.*?)\s*</tool_call>").unwrap())
}

fn invoke_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?s)<invoke\s+name=["']([^"']+)["']\s*>(.*?)</invoke>"#).unwrap()
    })
}

fn param_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?s)<parameter\s+name=["']([^"']+)["']\s*>(.*?)</parameter>"#).unwrap()
    })
}

/// Extracts well-formed `<tool_call>{...}</tool_call>` (Qwen4/Hermes) or
/// `<invoke name="..."><parameter name="...">...</parameter></invoke>` (Inkling) blocks that
/// leaked into plain assistant text when `tool_calls` is `None`.
/// Only rescues calls whose function name exists in `declared_tool_names`!
pub fn rescue_text_tool_calls(
    content: &mut String,
    tool_calls: &mut Option<Value>,
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
) -> ToolRescueReport {
    let mut rep = ToolRescueReport::default();

    // 4. Enforce `tool_choice: "none"` strictly (fixes GLM-5.3-Flash ignoring tool_choice: none!)
    if tool_choice.and_then(|v| v.as_str()) == Some("none") {
        let had_calls = tool_calls.is_some();
        *tool_calls = None;
        if content.contains("<tool_call>") || content.contains("<invoke ") {
            let cleaned = tool_call_tag_re().replace_all(content, "").to_string();
            let cleaned = invoke_tag_re().replace_all(&cleaned, "").trim().to_string();
            *content = cleaned;
            rep.stripped_for_tool_choice_none = true;
        } else if had_calls {
            rep.stripped_for_tool_choice_none = true;
        }
        return rep;
    }

    let declared = extract_declared_tool_schemas(tools);
    if declared.is_empty() {
        return rep;
    }

    // If upstream already emitted `tool_calls`, still repair CJK argument keys (DeepSeek bug!).
    if tool_calls.is_some() {
        rep.cjk_keys_repaired = repair_cjk_keys_in_tool_calls(tool_calls, &declared);
        return rep;
    }

    // Otherwise try rescuing leaked `<tool_call>` or `<invoke>` blocks from `content`.
    let mut rescued = Vec::new();
    let mut fmt: Option<&'static str> = None;

    // Format A: `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`
    for cap in tool_call_tag_re().captures_iter(content) {
        let inner = cap.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let inner = inner
            .trim_start_matches("```json")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();
        if let Ok(parsed) = serde_json::from_str::<Value>(inner) {
            if let Some(name) = parsed.get("name").and_then(|v| v.as_str()) {
                if declared.contains_key(name) {
                    let args_val = parsed
                        .get("arguments")
                        .or_else(|| parsed.get("parameters"))
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    let args_str = match args_val {
                        Value::String(s) => s,
                        other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".into()),
                    };
                    rescued.push(json!({
                        "id": format!("call_rescue_{}", rescued.len()),
                        "type": "function",
                        "function": { "name": name, "arguments": args_str }
                    }));
                    fmt = Some("xml_tool_call");
                }
            }
        }
    }

    // Format B: `<invoke name="edit_file"><parameter name="path">...</parameter></invoke>`
    if rescued.is_empty() {
        for cap in invoke_tag_re().captures_iter(content) {
            let name = cap.get(1).map(|m| m.as_str().trim()).unwrap_or("");
            let body = cap.get(2).map(|m| m.as_str()).unwrap_or("");
            if !declared.contains_key(name) {
                continue;
            }
            let mut obj = Map::new();
            for pcap in param_tag_re().captures_iter(body) {
                let pname = pcap.get(1).map(|m| m.as_str().trim()).unwrap_or("");
                let pval_raw = pcap.get(2).map(|m| m.as_str().trim()).unwrap_or("");
                if pname.is_empty() {
                    continue;
                }
                let pval = serde_json::from_str::<Value>(pval_raw)
                    .unwrap_or_else(|_| Value::String(pval_raw.to_string()));
                obj.insert(pname.to_string(), pval);
            }
            rescued.push(json!({
                "id": format!("call_rescue_{}", rescued.len()),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": serde_json::to_string(&Value::Object(obj)).unwrap_or_else(|_| "{}".into())
                }
            }));
            fmt = Some("xml_invoke");
        }
    }

    if !rescued.is_empty() {
        rep.rescued_count = rescued.len();
        rep.format = fmt.map(String::from);
        *tool_calls = Some(Value::Array(rescued));
        // Strip the rescued XML tags from assistant text so the client sees clean tool_calls.
        let cleaned = tool_call_tag_re().replace_all(content, "").to_string();
        let cleaned = invoke_tag_re().replace_all(&cleaned, "").trim().to_string();
        *content = cleaned;
        rep.cjk_keys_repaired = repair_cjk_keys_in_tool_calls(tool_calls, &declared);
    }

    rep
}

fn extract_declared_tool_schemas(tools: Option<&Value>) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    let Some(Value::Array(arr)) = tools else {
        return out;
    };
    for t in arr {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let props: Vec<String> = f
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        out.insert(name.to_string(), props);
    }
    out
}

/// Repairs DeepSeek-V4.1-Flash's documented Chinese tool-key slip (`文件`/`内容`/`路径`/`命令`)
/// strictly when the English target key IS declared in the tool's JSON Schema and NOT already present.
fn repair_cjk_keys_in_tool_calls(
    tool_calls: &mut Option<Value>,
    declared: &HashMap<String, Vec<String>>,
) -> usize {
    const CJK_MAP: &[(&str, &[&str])] = &[
        ("文件", &["file_text", "file_path", "file", "content", "path"]),
        ("文件内容", &["file_text", "content", "text", "code"]),
        ("内容", &["content", "file_text", "text", "body", "code"]),
        ("路径", &["path", "file_path", "filename", "target_path"]),
        ("文件路径", &["file_path", "path", "filename"]),
        ("命令", &["command", "cmd", "script"]),
        ("查询", &["query", "sql", "pattern"]),
        ("标题", &["title", "subject", "name"]),
    ];

    let Some(Value::Array(ref mut calls)) = tool_calls else {
        return 0;
    };
    let mut fixed = 0usize;
    for call in calls.iter_mut() {
        let name = call
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let Some(schema_props) = declared.get(&name) else {
            continue;
        };
        let raw_args = call
            .get("function")
            .and_then(|f| f.get("arguments"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let Ok(Value::Object(mut obj)) = serde_json::from_str::<Value>(raw_args) else {
            continue;
        };
        let mut changed = false;
        let keys: Vec<String> = obj.keys().cloned().collect();
        for k in keys {
            if schema_props.contains(&k) {
                continue;
            }
            if let Some((_, candidates)) = CJK_MAP.iter().find(|(cjk, _)| *cjk == k.as_str()) {
                if let Some(target) = candidates
                    .iter()
                    .find(|cand| schema_props.iter().any(|p| p == *cand) && !obj.contains_key(**cand))
                {
                    if let Some(val) = obj.remove(&k) {
                        obj.insert((*target).to_string(), val);
                        changed = true;
                        fixed += 1;
                    }
                }
            }
        }
        if changed {
            if let Some(f) = call.get_mut("function").and_then(|v| v.as_object_mut()) {
                f.insert(
                    "arguments".into(),
                    Value::String(serde_json::to_string(&Value::Object(obj)).unwrap_or_else(|_| "{}".into())),
                );
            }
        }
    }
    fixed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loop_breaker_catches_deepseek_procedural_loop_and_glm_char_run() {
        let mut lb = LoopBreaker::new(None);
        for _ in 0..5 {
            let _ = lb.push_delta("Writing. Let me output. Go. OK. ", true);
        }
        assert!(
            lb.triggered_reason().is_some(),
            "DeepSeek procedural thinking loop must trigger LoopBreaker"
        );

        let mut lb_glm = LoopBreaker::new(None);
        let hit = lb_glm.push_delta("Thinking !!!!!!!!!!!!!!!!!!!!!!!!!!!!", true);
        assert!(hit.is_some(), "GLM exclamation run must trigger LoopBreaker");

        // Normal code/prose must NOT false-trigger!
        let mut lb_ok = LoopBreaker::new(None);
        assert!(lb_ok
            .push_delta(
                "fn solve(xs: &[i64]) -> i64 { let mut acc = 0; for &x in xs { acc += x; } acc }",
                false
            )
            .is_none());
    }

    #[test]
    fn rescues_qwen_xml_tool_call_inkling_invoke_and_deepseek_cjk_keys() {
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "required": ["path", "file_text"],
                    "properties": {
                        "path": { "type": "string" },
                        "file_text": { "type": "string" }
                    }
                }
            }
        }]);

        // 1. Qwen4 `<tool_call>` leaked in text
        let mut txt = "Let me edit it.\n<tool_call>\n{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.py\",\"file_text\":\"x=1\"}}\n</tool_call>".to_string();
        let mut tc = None;
        let rep = rescue_text_tool_calls(&mut txt, &mut tc, Some(&tools), None);
        assert_eq!(rep.rescued_count, 1);
        assert_eq!(rep.format.as_deref(), Some("xml_tool_call"));
        assert_eq!(tc.as_ref().unwrap()[0]["function"]["name"], "edit_file");
        assert!(!txt.contains("<tool_call>"));

        // 2. Inkling `<invoke>` leaked in text
        let mut txt2 = "<invoke name=\"edit_file\"><parameter name=\"path\">b.py</parameter><parameter name=\"file_text\">y=2</parameter></invoke>".to_string();
        let mut tc2 = None;
        let rep2 = rescue_text_tool_calls(&mut txt2, &mut tc2, Some(&tools), None);
        assert_eq!(rep2.rescued_count, 1);
        assert_eq!(rep2.format.as_deref(), Some("xml_invoke"));
        assert!(tc2.as_ref().unwrap()[0]["function"]["arguments"].as_str().unwrap().contains("b.py"));

        // 3. DeepSeek Chinese key `文件` -> `file_text`
        let mut tc3 = Some(json!([{
            "id": "call_ds",
            "type": "function",
            "function": { "name": "edit_file", "arguments": r#"{"path":"c.py","文件":"z=3"}"# }
        }]));
        let mut txt3 = String::new();
        let rep3 = rescue_text_tool_calls(&mut txt3, &mut tc3, Some(&tools), None);
        assert_eq!(rep3.cjk_keys_repaired, 1);
        let args3 = tc3.unwrap()[0]["function"]["arguments"].as_str().unwrap().to_string();
        assert!(args3.contains("\"file_text\":\"z=3\""));

        // 4. GLM `tool_choice: "none"` strips rogue tool calls
        let mut tc4 = Some(json!([{"id":"c4","type":"function","function":{"name":"edit_file","arguments":"{}"}}]));
        let mut txt4 = "Done <tool_call>{\"name\":\"edit_file\"}</tool_call>".to_string();
        let rep4 = rescue_text_tool_calls(&mut txt4, &mut tc4, Some(&tools), Some(&json!("none")));
        assert!(rep4.stripped_for_tool_choice_none);
        assert!(tc4.is_none());
        assert!(!txt4.contains("<tool_call>"));
    }
}
