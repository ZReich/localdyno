//! BLOCK10-T1 (`v0.5.0`) — Stateful `tool_call_id`-Keyed Interleaved-Thinking
//! (`reasoning_content`) Proxy Cache + DeepSeek Hybrid Escalation 400-Guard.
//!
//! Empirical Proof (Real Official `SWE-bench_Lite` / `SWE-bench_Verified` multi-turn repos,
//! zero gold leakage, real `runtests.py` / `pytest`):
//! - Many OpenAI-compatible coding-agent clients only retain `{role: "assistant", content, tool_calls}`
//!   and silently drop `reasoning_content` on Turn `t+1`.
//! - On `Inkling-2-Mini` (`server1`), restoring dropped `reasoning_content` via `tool_call_id`
//!   lifted real multi-turn solve rate from `1/16 (6.2%) -> 9/16 (56.2%)` (`+8/-0`, `p = 0.00781`),
//!   cut wall time to `0.801x` (`20%` faster), and improved Turn 2+ KV cache hit rate (`+8.3 pp` to
//!   `87.9%–89.8%`) with `< 0.05 ms` RAM lookup and zero extra LLM calls.
//! - On `Qwen3` / `Qwen4`, the official chat template intentionally strips historical `<think>`
//!   blocks across turns (re-injecting them slowed `Qwen4-35B` to `2.10x`), so auto-reinjection is
//!   **strictly model-class gated**:
//!   - **AUTO-ON:** `inkling*`, `deepseek*`, `glm-5*`/`glm5*`/`glm-4.5*`/`glm-z1*`,
//!     `gemma-4*`/`gemma4*`, `mimo*`, `kimi*`, `minimax*`, and `deepseek.com` upstreams.
//!   - **AUTO-OFF:** `qwen*` and unlisted models (always overrideable via `X-Dyno-Thinking-Cache: 0|1`).
//! - On cross-provider local -> DeepSeek thinking-mode escalation, synthesizes `"reasoning_content": ""`
//!   for older uncached assistant tool turns (including explicit JSON `null`) so DeepSeek never
//!   rejects the handoff with `HTTP 400`.

use crate::openai::ChatMessage;
use crate::pipeline::empty_tool_rescue::is_write_tool_name;
use regex::Regex;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const MAX_CACHE_ENTRIES: usize = 4_096;
const MAX_ORDER_QUEUE: usize = MAX_CACHE_ENTRIES * 2;
const ENTRY_TTL: Duration = Duration::from_secs(30 * 60);
const MAX_REASONING_BYTES: usize = 65_536;
const MAX_ID_BYTES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingCachePolicy {
    Enabled,
    Disabled(&'static str),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingRestoreReport {
    pub policy: ThinkingCachePolicy,
    pub restored: usize,
    pub synthesized: usize,
    pub wall_us: u64,
}

impl ThinkingRestoreReport {
    /// Compact `X-LocalDyno-Thinking-Cache` header value when noteworthy.
    pub fn header_value(&self) -> Option<String> {
        match self.policy {
            ThinkingCachePolicy::Enabled => match (self.restored, self.synthesized) {
                (0, 0) => None,
                (r, 0) => Some(format!("restored={r}")),
                (0, s) => Some(format!("synthesized={s}")),
                (r, s) => Some(format!("restored={r};synthesized={s}")),
            },
            ThinkingCachePolicy::Disabled(reason) => Some(format!("skipped_{reason}")),
        }
    }
}

/// Evaluates model-class & header gating for `BLOCK10-T1` interleaved-thinking reinjection.
pub fn evaluate_thinking_cache_policy(
    explicit_override: Option<bool>,
    model_id: &str,
    upstream_url: &str,
) -> ThinkingCachePolicy {
    if let Some(force) = explicit_override {
        return if force {
            ThinkingCachePolicy::Enabled
        } else {
            ThinkingCachePolicy::Disabled("explicit_off")
        };
    }

    let m = model_id.to_ascii_lowercase();
    let _ = upstream_url;

    // Qwen3/Qwen4 official templates drop historical `<think>` blocks; reinjecting slows Qwen4 2.1x.
    if m.contains("qwen") {
        return ThinkingCachePolicy::Disabled("model_class_qwen");
    }

    // Across 3 live SWE-bench runs (W434, W434b, W447c), non-reasoner `deepseek-flash` /
    // `deepseek-chat` handled dropped reasoning natively and dipped when reasoning was forced back
    // in (10/26 -> 6/26), whereas `deepseek-reasoner` / `deepseek-r1` strictly requires it (or HTTP 400).
    let is_deepseek_reasoner =
        m.contains("deepseek-reasoner") || m.contains("deepseek-r1") || m.contains("deepseek_r1");
    if m.contains("deepseek") && !is_deepseek_reasoner {
        return ThinkingCachePolicy::Disabled("model_class_deepseek_non_reasoner");
    }

    let interleaved_family = m.contains("inkling")
        || is_deepseek_reasoner
        || m.contains("glm-5")
        || m.contains("glm5")
        || m.contains("glm-4.5")
        || m.contains("glm-z1")
        || m.contains("gemma-4")
        || m.contains("gemma4")
        || m.contains("mimo")
        || m.contains("kimi")
        || m.contains("minimax")
        || m.contains("nemotron")
        || is_mistral_reasoning_model(model_id)
        || is_muse_glimmer_model(model_id);

    if interleaved_family {
        ThinkingCachePolicy::Enabled
    } else {
        ThinkingCachePolicy::Disabled("model_class_unlisted")
    }
}

pub fn is_deepseek_thinking_target(model_id: &str, _upstream_url: &str) -> bool {
    let m = model_id.to_ascii_lowercase();
    m.contains("deepseek-reasoner") || m.contains("deepseek-r1") || m.contains("deepseek_r1")
}

pub fn is_openrouter_target(upstream_url: &str) -> bool {
    upstream_url.to_ascii_lowercase().contains("openrouter.ai")
}

/// Normalized model basename (stripping org prefix such as `mistralai/` or `meta-models/`).
fn normalized_model_basename(model_id: &str) -> String {
    model_id
        .trim()
        .to_ascii_lowercase()
        .rsplit('/')
        .next()
        .unwrap_or("")
        .trim()
        .to_string()
}

/// Returns `true` for Mistral reasoning models (`mistral*` / `nemochonk*` basenames, NEVER
/// matching unrelated org-prefixed models like `mistralai/Devstral-Small`) whose vLLM reasoning
/// parser strictly accepts `reasoning_effort` in `["low", "high", "max"]`.
pub fn is_mistral_reasoning_model(model_id: &str) -> bool {
    let base = normalized_model_basename(model_id);
    if base.starts_with("mistral") || base.starts_with("nemochonk") {
        return true;
    }
    base.split(['-', '_', '.', ':', ' '])
        .any(|tok| matches!(tok, "mistral" | "nemochonk"))
}

/// Returns `true` for Muse / Glimmer models (`muse*` / `glimmer*` basenames, avoiding false
/// substring hits on words like `amused-7b` or `museum-chat`).
pub fn is_muse_glimmer_model(model_id: &str) -> bool {
    let base = normalized_model_basename(model_id);
    if base.starts_with("glimmer")
        || (base.starts_with("muse")
            && !base.starts_with("museum")
            && base
                .as_bytes()
                .get(4)
                .is_none_or(|b| !b.is_ascii_alphabetic()))
    {
        return true;
    }
    base.split(['-', '_', '.', ':', ' '])
        .any(|tok| matches!(tok, "muse" | "glimmer"))
}

/// Clamps unsupported `reasoning_effort` values for `mistral*`/`nemochonk*` models:
/// - `"medium"` -> `"high"`
/// - `"xhigh"` -> `"max"`
/// - `"minimal"` | `"none"` | `"off"` -> `"low"`
/// Returns `None` when the model does not require clamping or the value is already valid (`low|high|max`).
pub fn clamp_reasoning_effort_for_model(model_id: &str, effort: &str) -> Option<&'static str> {
    if !is_mistral_reasoning_model(model_id) {
        return None;
    }
    match effort.trim().to_ascii_lowercase().as_str() {
        "medium" => Some("high"),
        "xhigh" => Some("max"),
        "minimal" | "none" | "off" => Some("low"),
        _ => None,
    }
}

/// Caller override parsed from `X-Dyno-Effort-Throttle`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortThrottleOverride {
    Off,
    Level(&'static str),
    ForceLevel(&'static str),
    /// Forces a level while strictly suppressing failed-test auto-escalation for this request.
    ForceLevelStrict(&'static str),
}

/// Resulting action from `BLOCK10-T16` effort-throttle resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortThrottleAction {
    /// Filled omitted `reasoning_effort` (non-overwriting).
    Injected(&'static str),
    /// Explicitly forced via `--force-effort <lvl>` or `X-Dyno-Effort-Throttle: force-<lvl>`
    /// (overwrites harness defaults such as `omp`'s built-in `"high"`).
    Forced(&'static str),
    /// Escalated to `"high"` because a verification test/build command failed AFTER a prior edit.
    EscalatedHigh,
}

pub fn parse_force_effort_level(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        _ => None,
    }
}

pub fn parse_effort_throttle_header(raw: &str) -> Option<EffortThrottleOverride> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" => Some(EffortThrottleOverride::Off),
        "1" | "true" | "on" | "low" => Some(EffortThrottleOverride::Level("low")),
        "medium" => Some(EffortThrottleOverride::Level("medium")),
        "high" => Some(EffortThrottleOverride::Level("high")),
        "force-low" => Some(EffortThrottleOverride::ForceLevel("low")),
        "force-medium" => Some(EffortThrottleOverride::ForceLevel("medium")),
        "force-high" => Some(EffortThrottleOverride::ForceLevel("high")),
        "force-low-strict" => Some(EffortThrottleOverride::ForceLevelStrict("low")),
        "force-medium-strict" => Some(EffortThrottleOverride::ForceLevelStrict("medium")),
        "force-high-strict" => Some(EffortThrottleOverride::ForceLevelStrict("high")),
        _ => None,
    }
}

fn is_non_exec_file_tool(name: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    is_write_tool_name(&n)
        || matches!(
            n.as_str(),
            "read_file"
                | "read"
                | "view_file"
                | "open_file"
                | "cat"
                | "grep"
                | "grep_search"
                | "search_code"
                | "find_files"
                | "find_by_name"
                | "glob"
                | "list_files"
                | "list_dir"
                | "ls"
                | "rg"
                | "ripgrep"
        )
}

fn tool_call_is_mutating_edit(tc: &Value) -> bool {
    let Some(func) = tc.get("function") else {
        return false;
    };
    let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
    if !is_write_tool_name(name) {
        return false;
    }
    let lower = name.trim().to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "str_replace_editor" | "str_replace_based_edit_tool"
    ) {
        if let Some(args_val) = func.get("arguments") {
            let cmd = match args_val {
                Value::Object(m) => m.get("command").and_then(|v| v.as_str()).map(str::to_string),
                Value::String(s) => serde_json::from_str::<Value>(s)
                    .ok()
                    .and_then(|v| v.get("command").and_then(|c| c.as_str()).map(str::to_string)),
                _ => None,
            };
            if cmd
                .as_deref()
                .is_some_and(|c| c.trim().eq_ignore_ascii_case("view"))
            {
                return false;
            }
        }
    }
    true
}

fn is_readonly_shell_command(args_val: Option<&Value>) -> bool {
    let Some(args_val) = args_val else {
        return false;
    };
    let obj = match args_val {
        Value::Object(m) => m.clone(),
        Value::String(s) => match serde_json::from_str::<Value>(s).ok().and_then(|v| v.as_object().cloned()) {
            Some(m) => m,
            None => return false,
        },
        _ => return false,
    };
    let cmd_raw = ["command", "cmd", "script"]
        .iter()
        .find_map(|k| obj.get(*k).and_then(|v| v.as_str()))
        .unwrap_or("")
        .trim();
    if cmd_raw.is_empty() {
        return false;
    }
    // v0.6.9 (BLOCK14-E1): Conservative ShellEffect classifier handles `cd <dir> && ...`
    // inspection chains (e.g. `cd "full-kit" && grep -n "error TS" tsc.log`) so reading saved
    // logs never falsely triggers `escalated=high(reason=failed_test)`.
    matches!(
        crate::pipeline::shell_effect::classify_shell_effect(cmd_raw),
        crate::pipeline::shell_effect::ShellEffect::ReadOnly
    )
}

fn is_verification_shell_command(args_val: Option<&Value>) -> bool {
    let Some(args_val) = args_val else {
        return false;
    };
    let obj = match args_val {
        Value::Object(m) => m.clone(),
        Value::String(s) => match serde_json::from_str::<Value>(s).ok().and_then(|v| v.as_object().cloned()) {
            Some(m) => m,
            None => return false,
        },
        _ => return false,
    };
    let cmd_raw = ["command", "cmd", "script"]
        .iter()
        .find_map(|k| obj.get(*k).and_then(|v| v.as_str()))
        .unwrap_or("")
        .trim();
    if cmd_raw.is_empty() {
        return false;
    }
    matches!(
        crate::pipeline::shell_effect::classify_shell_effect(cmd_raw),
        crate::pipeline::shell_effect::ShellEffect::Verification
    )
}

fn tool_output_confirms_test_pass(text: &str, is_verification_cmd: bool) -> bool {
    if tool_output_shows_test_failure(text) {
        return false;
    }
    static RE_NONZERO_EXIT: OnceLock<Regex> = OnceLock::new();
    let re_nonzero = RE_NONZERO_EXIT.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:exit\s+code|exited\s+with\s+(?:code|status)|return\s*code)\s*[:=]?\s*[1-9]\d*\b",
        )
        .unwrap()
    });
    if re_nonzero.is_match(text) {
        return false;
    }
    let lower = text.to_ascii_lowercase();
    if lower.contains("cannot execute")
        || lower.contains("command not found")
        || lower.contains("eio:")
    {
        return false;
    }
    if is_verification_cmd {
        return true;
    }
    static RE_PASS_SUMMARY: OnceLock<Regex> = OnceLock::new();
    let re_pass = RE_PASS_SUMMARY.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\btest result:\s*ok\b|\b\d+\s+passed\b|\bfound\s+0\s+errors\b|\ball\s+tests?\s+passed\b|\b0\s+failed\b)",
        )
        .unwrap()
    });
    re_pass.is_match(text)
}

fn tool_batch_confirms_test_pass(
    messages: &[ChatMessage],
    batch_start: usize,
    trailing_start: usize,
    trailing_end: usize,
) -> bool {
    let mut call_id_to_meta: HashMap<&str, (&str, Option<&Value>)> = HashMap::new();
    for msg in &messages[batch_start..trailing_start] {
        if let Some(arr) = msg.tool_calls.as_ref().and_then(|v| v.as_array()) {
            for tc in arr {
                if let (Some(id), Some(name)) = (
                    tc.get("id").and_then(|v| v.as_str()),
                    tc.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str()),
                ) {
                    let args = tc.get("function").and_then(|f| f.get("arguments"));
                    call_id_to_meta.insert(id, (name, args));
                }
            }
        }
    }
    for msg in &messages[trailing_start..trailing_end] {
        let meta = msg
            .tool_call_id
            .as_deref()
            .and_then(|id| call_id_to_meta.get(id).copied());
        let resolved_name = msg.name.as_deref().or_else(|| meta.map(|(n, _)| n));
        let Some(tool_name) = resolved_name else {
            continue;
        };
        if is_non_exec_file_tool(tool_name) {
            continue;
        }
        let args = meta.and_then(|(_, a)| a);
        if is_readonly_shell_command(args) {
            continue;
        }
        let is_verif = is_verification_shell_command(args)
            || matches!(
                tool_name.trim().to_ascii_lowercase().as_str(),
                "run_tests" | "test" | "pytest" | "vitest" | "typecheck" | "tsc"
            );
        if tool_output_confirms_test_pass(&msg.content_as_str(), is_verif) {
            return true;
        }
    }
    false
}

/// Above ~40k estimated tokens (`160,000` message chars), flipping `reasoning_effort` from
/// `"low"` to `"high"` on models that bake effort into their system header (e.g. DeepSeek-V4.1)
/// invalidates the full KV prefix cache. Require 2 consecutive post-edit test/build failures
/// above this threshold so a 1-turn typo never vaporizes a 50k-92k KV cache.
pub const LONG_CONTEXT_KV_PROTECT_CHARS: usize = 160_000;

/// Detects clear real test, compiler, or runtime failure signals in a tool execution output.
/// - NEVER triggers on bare non-zero exit codes (`exit code 1..255`) without a real signature.
/// - Explicitly ignores shell/env/launcher glitches (`exit code 126`/`127`, `cannot execute`,
///   `command not found`, `EIO:`) and explicit `exit code 0` outputs.
pub fn tool_output_shows_test_failure(text: &str) -> bool {
    if text.trim().is_empty() {
        return false;
    }
    static RE_EXPLICIT_EXIT_ZERO: OnceLock<Regex> = OnceLock::new();
    let re_exit0 = RE_EXPLICIT_EXIT_ZERO.get_or_init(|| {
        Regex::new(r"(?i)\b(?:exit\s+code|exited\s+with\s+(?:code|status)|return\s*code)\s*[:=]?\s*0\b")
            .unwrap()
    });
    static RE_EXPLICIT_NONZERO_EXIT: OnceLock<Regex> = OnceLock::new();
    let re_nonzero = RE_EXPLICIT_NONZERO_EXIT.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:exit\s+code|exited\s+with\s+(?:code|status)|return\s*code)\s*[:=]?\s*[1-9]\d*\b",
        )
        .unwrap()
    });
    // Explicit successful exit status -> never treat as failure (e.g. `cat tests/test_x.py` printing AssertionError).
    if re_exit0.is_match(text) && !re_nonzero.is_match(text) {
        return false;
    }

    // Ignore trivial shell/env/launcher/polling errors (e.g. pnpm.cmd/node.cmd exit 126,
    // missing CLI exit 127, or `cat agent://` EIO).
    static RE_SHELL_ENV_EXIT: OnceLock<Regex> = OnceLock::new();
    let re_shell_env = RE_SHELL_ENV_EXIT.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:exit\s+code|exited\s+with\s+(?:code|status)|return\s*code)\s*[:=]?\s*(?:126|127)\b",
        )
        .unwrap()
    });
    let lower = text.to_ascii_lowercase();
    if re_shell_env.is_match(text)
        || lower.contains("cannot execute")
        || lower.contains("command not found")
        || lower.contains("eio:")
    {
        return false;
    }

    // Real test, compiler, bundler, or runtime failure signatures:
    let is_lifecycle_launcher_missing =
        lower.contains("enoent") || lower.contains("no such file or directory");
    if lower.contains("traceback (most recent call last)")
        || lower.contains("assertionerror")
        || lower.contains("errors!")
        || lower.contains("panic:")
        || lower.contains("panicked at ")
        || lower.contains("transform failed with")
        || (lower.contains("elifecycle") && !is_lifecycle_launcher_missing)
        || lower.contains("syntaxerror:")
        || lower.contains("typeerror:")
        || lower.contains("referenceerror:")
    {
        return true;
    }
    static RE_FAILURE_PATTERNS: OnceLock<Regex> = OnceLock::new();
    let re = RE_FAILURE_PATTERNS.get_or_init(|| {
        Regex::new(
            r"(?m)(?:^FAILED(?:\s|$|\()|^FAIL:|^\s*---\s+FAIL:|^FAIL\t|\berror\[[Ee]\d+\]|\berror\s+TS\d+\b|\bTS\d{4,5}:|\b(?i:tests)\s+[1-9]\d*\s+(?i:failed)\b|\b[1-9]\d*\s+(?i:failed)\b)",
        )
        .unwrap()
    });
    re.is_match(text)
}

fn is_long_context_messages(messages: &[ChatMessage]) -> bool {
    let mut total = 0usize;
    for m in messages {
        let content_chars = match &m.content {
            Value::String(s) => s.chars().count(),
            Value::Null => 0,
            _ => m.content_as_str().chars().count(),
        };
        total = total.saturating_add(content_chars);
        if total > LONG_CONTEXT_KV_PROTECT_CHARS {
            return true;
        }
        if let Some(ref tc) = m.tool_calls {
            total = total.saturating_add(tc.to_string().chars().count());
            if total > LONG_CONTEXT_KV_PROTECT_CHARS {
                return true;
            }
        }
        if let Some(rs) = m
            .extra
            .get("reasoning_content")
            .or_else(|| m.extra.get("reasoning"))
            .and_then(|v| v.as_str())
        {
            total = total.saturating_add(rs.chars().count());
            if total > LONG_CONTEXT_KV_PROTECT_CHARS {
                return true;
            }
        }
    }
    false
}

fn first_mutating_edit_index(messages: &[ChatMessage]) -> Option<usize> {
    for (idx, msg) in messages.iter().enumerate() {
        if msg.role == "assistant" {
            if let Some(arr) = msg.tool_calls.as_ref().and_then(|v| v.as_array()) {
                if arr.iter().any(tool_call_is_mutating_edit) {
                    return Some(idx);
                }
            }
        } else if msg.role == "tool" {
            if msg.name.as_deref().is_some_and(|n| {
                let l = n.trim().to_ascii_lowercase();
                is_write_tool_name(&l)
                    && !matches!(
                        l.as_str(),
                        "str_replace_editor" | "str_replace_based_edit_tool"
                    )
            }) {
                return Some(idx);
            }
        }
    }
    None
}

/// Evaluates one `(assistant batch -> tool results)` exchange:
/// - `Some(true)`: ran an execution/test tool AND it showed a real test/compiler/runtime failure.
/// - `Some(false)`: ran an execution/test tool AND it succeeded (or had no real failure signature).
/// - `None`: only ran non-exec file/read/search/edit tools (or unmapped tool calls).
fn tool_batch_exec_failure_state(
    messages: &[ChatMessage],
    batch_start: usize,
    trailing_start: usize,
    trailing_end: usize,
) -> Option<bool> {
    let mut call_id_to_meta: HashMap<&str, (&str, Option<&Value>)> = HashMap::new();
    for msg in &messages[batch_start..trailing_start] {
        if let Some(arr) = msg.tool_calls.as_ref().and_then(|v| v.as_array()) {
            for tc in arr {
                if let (Some(id), Some(name)) = (
                    tc.get("id").and_then(|v| v.as_str()),
                    tc.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str()),
                ) {
                    let args = tc.get("function").and_then(|f| f.get("arguments"));
                    call_id_to_meta.insert(id, (name, args));
                }
            }
        }
    }

    let mut saw_exec_tool = false;
    for msg in &messages[trailing_start..trailing_end] {
        let meta = msg
            .tool_call_id
            .as_deref()
            .and_then(|id| call_id_to_meta.get(id).copied());
        let resolved_name = msg.name.as_deref().or_else(|| meta.map(|(n, _)| n));
        let Some(tool_name) = resolved_name else {
            continue;
        };
        if is_non_exec_file_tool(tool_name) {
            continue;
        }
        if is_readonly_shell_command(meta.and_then(|(_, a)| a)) {
            continue;
        }
        saw_exec_tool = true;
        if tool_output_shows_test_failure(&msg.content_as_str()) {
            return Some(true);
        }
    }
    if saw_exec_tool {
        Some(false)
    } else {
        None
    }
}

/// Returns `true` when ALL conditions hold (100% zero-gold, 100% KV-safe):
/// 1. The conversation ALREADY has at least one completed prior file-mutating edit tool call
///    strictly BEFORE the current assistant tool-call batch (reproduction failures before any
///    edit, `str_replace_editor(command="view")`, and same-batch parallel `edit`+`bash` stay `"low"`).
/// 2. At least one trailing `role == "tool"` output (from a non-read/search/write execution tool)
///    contains a real test/compiler/runtime failure signature (bare non-zero exit codes, `126`/`127`,
///    `EIO:`, `Exit code: 0`, and read-only shell commands never false-escalate).
/// 3. Long-context KV protection (`v0.6.7`): when total `messages` length exceeds `160,000` chars
///    (~40k tokens), requires **2 consecutive** post-edit failing execution tool turns before
///    escalating `low -> high` (preserving immediate 1-failure escalation at `<= 160,000` chars).
/// Automatically drops back to `false` as soon as tests pass or the agent resumes file reads.
pub fn has_failed_test_after_edit(messages: &[ChatMessage]) -> bool {
    let mut trailing_start = messages.len();
    while trailing_start > 0 && messages[trailing_start - 1].role == "tool" {
        trailing_start -= 1;
    }
    if trailing_start == messages.len() {
        return false;
    }

    let mut batch_start = trailing_start;
    while batch_start > 0 && messages[batch_start - 1].role == "assistant" {
        batch_start -= 1;
    }

    // Condition 1: at least one completed mutating edit strictly before the current assistant batch.
    let Some(first_edit_idx) = first_mutating_edit_index(&messages[..batch_start]) else {
        return false;
    };

    // Condition 2: current trailing execution tool output shows a real test/compiler/runtime failure.
    if tool_batch_exec_failure_state(messages, batch_start, trailing_start, messages.len())
        != Some(true)
    {
        return false;
    }

    // Condition 3: short/medium context (<= 160k chars ~40k tok) escalates immediately on 1 failure;
    // long context (> 160k chars) requires 2 consecutive post-edit execution failures to protect KV cache.
    if !is_long_context_messages(messages) {
        return true;
    }

    // Scan backwards strictly before `batch_start` for the immediately preceding post-edit execution batch.
    let mut cursor = batch_start;
    while cursor > 0 {
        while cursor > 0 && messages[cursor - 1].role != "tool" {
            cursor -= 1;
        }
        if cursor == 0 {
            break;
        }
        let prev_t_end = cursor;
        while cursor > 0 && messages[cursor - 1].role == "tool" {
            cursor -= 1;
        }
        let prev_t_start = cursor;
        while cursor > 0 && messages[cursor - 1].role == "assistant" {
            cursor -= 1;
        }
        let prev_b_start = cursor;

        // Pre-edit reproduction runs do NOT count as a post-edit failure.
        if prev_b_start <= first_edit_idx {
            return false;
        }
        match tool_batch_exec_failure_state(messages, prev_b_start, prev_t_start, prev_t_end) {
            Some(true) => return true,
            Some(false) => return false,
            None => continue,
        }
    }
    false
}

/// Reason why `BLOCK10-T16` auto-escalated a coding-agent turn to `reasoning_effort="high"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscalationReason {
    /// Post-edit test/compiler failure (`sticky_turn == 1` on the immediate failure turn,
    /// `sticky_turn == 2` on the bounded 2nd sticky turn so diagnosing on Turn N+1 and writing
    /// the fix on Turn N+2 both stay at `"high"`, resetting early on a passing test).
    FailedTest { sticky_turn: u8 },
    /// 2 consecutive `edit` tool turns returned errors (OMP DSL syntax or anchor mismatch).
    RepeatedEditFailure,
}

impl EscalationReason {
    pub fn header_value(self) -> &'static str {
        match self {
            EscalationReason::FailedTest { sticky_turn: 1 } => "escalated=high(reason=failed_test)",
            EscalationReason::FailedTest { .. } => "escalated=high(reason=failed_test_sticky_2)",
            EscalationReason::RepeatedEditFailure => {
                "escalated=high(reason=repeated_edit_failure)"
            }
        }
    }

    pub fn sticky_turns(self) -> u8 {
        match self {
            EscalationReason::FailedTest { sticky_turn } => sticky_turn,
            EscalationReason::RepeatedEditFailure => 0,
        }
    }
}

fn is_edit_tool_name(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "edit" | "edit_file" | "apply_patch" | "str_replace_editor" | "multiedit" | "patch_file"
    )
}

/// Detects clear `edit` tool failure messages (structured JSON `isError`/`is_error`, OMP `@@:`
/// DSL rejections, anchor mismatches) while never false-matching clean edit confirmations or diffs.
pub fn tool_output_shows_edit_error(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    // 1. Parse structured JSON envelopes first (handles arbitrary whitespace like `{"isError": true}`).
    if trimmed.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            if v.get("isError").and_then(Value::as_bool) == Some(true)
                || v.get("is_error").and_then(Value::as_bool) == Some(true)
            {
                return true;
            }
            if v.get("isError").and_then(Value::as_bool) == Some(false)
                || v.get("is_error").and_then(Value::as_bool) == Some(false)
            {
                return false;
            }
        }
    }
    let lower = trimmed.to_ascii_lowercase();
    // 2. Explicit line-1 error prefixes always indicate an error.
    if lower.starts_with("error:") || lower.starts_with("edit error:") {
        return true;
    }
    // 3. Exclude unified diffs and clean success confirmations BEFORE loose textual matching so
    //    edited source lines quoting error strings (e.g. `@@ -1,3 +1,3 @@\n+ "Missing file target..."`)
    //    can never false-trigger!
    if trimmed.starts_with("@@ -")
        || trimmed.contains("\n@@ -")
        || lower.starts_with("successfully ")
        || lower.starts_with("updated ")
        || lower.starts_with("applied ")
        || lower.starts_with("edited ")
    {
        return false;
    }
    if lower.contains("missing file target: start the payload with @@:open")
        || lower.contains("unexpected row \"@@:")
        || lower.contains("use @@:find and literal old text")
        || lower.contains("no match found")
        || lower.contains("could not find")
        || lower.contains("old_string not found")
        || lower.contains("anchor mismatch")
        || lower.contains("failed to apply")
        || lower.contains("cannot apply patch")
    {
        return true;
    }
    // OMP edit failure envelope (`<path>, operation N: ...`).
    lower.contains(", operation ")
        && (lower.contains("unexpected")
            || lower.contains("use @@:find")
            || lower.contains("not found")
            || lower.contains("mismatch")
            || lower.contains("failed"))
}

/// Evaluates whether a single `(assistant turn -> tool batch)` slice is an all-failed `edit` turn:
/// - `Some(true)`: at least one `edit` tool ran AND **every** `edit` tool in this batch failed
///   (partial-progress batches like `[edit(failed), edit(success)]` return `Some(false)`!).
/// - `Some(false)`: at least one `edit` tool ran and succeeded cleanly (breaks any failure streak).
/// - `None`: no `edit` tool ran in this batch.
fn tool_batch_edit_error_state(
    messages: &[ChatMessage],
    batch_start: usize,
    tool_start: usize,
    tool_end: usize,
) -> Option<bool> {
    let mut call_id_to_name: HashMap<&str, &str> = HashMap::new();
    for msg in &messages[batch_start..tool_start] {
        if msg.role == "assistant" {
            if let Some(arr) = msg.tool_calls.as_ref().and_then(|v| v.as_array()) {
                for tc in arr {
                    let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    let name = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if !id.is_empty() && !name.is_empty() {
                        call_id_to_name.insert(id, name);
                    }
                }
            }
        }
    }
    let mut saw_edit_error = false;
    let mut saw_edit_success = false;
    for msg in &messages[tool_start..tool_end] {
        if msg.role != "tool" {
            continue;
        }
        let resolved = msg
            .name
            .as_deref()
            .or_else(|| msg.tool_call_id.as_deref().and_then(|id| call_id_to_name.get(id).copied()));
        let Some(tool_name) = resolved else {
            continue;
        };
        if !is_edit_tool_name(tool_name) {
            continue;
        }
        if tool_output_shows_edit_error(&msg.content_as_str()) {
            saw_edit_error = true;
        } else {
            saw_edit_success = true;
        }
    }
    if saw_edit_success {
        Some(false)
    } else if saw_edit_error {
        Some(true)
    } else {
        None
    }
}

/// Returns `true` when the **2 immediately consecutive** single-assistant→tool turns both
/// returned failing `edit` tool results (no intervening user message, read-only turn, collapsed
/// assistant messages, or successful edit).
pub fn has_consecutive_edit_failures(messages: &[ChatMessage]) -> bool {
    let mut t1_start = messages.len();
    while t1_start > 0 && messages[t1_start - 1].role == "tool" {
        t1_start -= 1;
    }
    if t1_start == messages.len() || t1_start == 0 || messages[t1_start - 1].role != "assistant" {
        return false;
    }
    let b1_start = t1_start - 1;
    // Require strictly 1 assistant turn per batch (never collapse adjacent assistant messages).
    if b1_start > 0 && messages[b1_start - 1].role == "assistant" {
        return false;
    }
    if tool_batch_edit_error_state(messages, b1_start, t1_start, messages.len()) != Some(true) {
        return false;
    }

    // Immediately preceding batch MUST be a `tool` batch (no intervening user message!).
    if b1_start == 0 || messages[b1_start - 1].role != "tool" {
        return false;
    }
    let t2_end = b1_start;
    let mut t2_start = t2_end;
    while t2_start > 0 && messages[t2_start - 1].role == "tool" {
        t2_start -= 1;
    }
    if t2_start == 0 || messages[t2_start - 1].role != "assistant" {
        return false;
    }
    let b2_start = t2_start - 1;
    if b2_start > 0 && messages[b2_start - 1].role == "assistant" {
        return false;
    }
    tool_batch_edit_error_state(messages, b2_start, t2_start, t2_end) == Some(true)
}

/// v0.6.11: Stateless, bounded effort-escalation detector combining:
/// 1. Direct post-edit test/typecheck failure (`FailedTest { sticky_turn: 1 }`),
/// 2. Bounded 2nd sticky turn after a failed test (`FailedTest { sticky_turn: 2 }`) — keeps
///    `high` effort across Turn N+1 (diagnose/read) AND Turn N+2 (write fix), resetting early to
///    `"low"` ONLY if Turn N+1 confirmed a passing test/verification run (unrelated shell commands
///    like `mkdir` do NOT prematurely reset sticky Turn 2!) and hard-capping strictly at 2 turns,
/// 3. Consecutive `edit` failure escalation (`RepeatedEditFailure` after 2 failing `edit` turns in a row).
pub fn detect_effort_escalation_reason(messages: &[ChatMessage]) -> Option<EscalationReason> {
    if has_failed_test_after_edit(messages) {
        return Some(EscalationReason::FailedTest { sticky_turn: 1 });
    }

    // Check bounded 2nd sticky turn: trailing turn is a tool batch with NO intervening user turn,
    // did NOT confirm a passing test/verification run, and the immediately preceding prefix
    // `&messages[..batch_start]` satisfied `has_failed_test_after_edit`.
    let mut trailing_start = messages.len();
    while trailing_start > 0 && messages[trailing_start - 1].role == "tool" {
        trailing_start -= 1;
    }
    if trailing_start < messages.len() {
        let mut batch_start = trailing_start;
        while batch_start > 0 && messages[batch_start - 1].role == "assistant" {
            batch_start -= 1;
        }
        if batch_start < trailing_start && batch_start > 0 && messages[batch_start - 1].role == "tool" {
            let confirmed_pass =
                tool_batch_confirms_test_pass(messages, batch_start, trailing_start, messages.len());
            if !confirmed_pass && has_failed_test_after_edit(&messages[..batch_start]) {
                return Some(EscalationReason::FailedTest { sticky_turn: 2 });
            }
        }
    }

    if has_consecutive_edit_failures(messages) {
        return Some(EscalationReason::RepeatedEditFailure);
    }

    None
}

/// BLOCK10-T16 (`v0.6.1`, extended in `v0.6.3`, `v0.6.5`, & `v0.6.6`) — Proxy Reasoning-Effort
/// Throttle + Failed-Test Auto-Escalation for Multi-Turn Coding Agents (`0` extra LLM calls,
/// 100% KV-safe).
#[allow(clippy::too_many_arguments)]
pub fn resolve_reasoning_effort_action(
    header_override: Option<EffortThrottleOverride>,
    cli_force_effort: Option<&str>,
    escalate_on_fail: bool,
    failed_test_after_edit: bool,
    has_non_empty_tools: bool,
    caller_reasoning_effort: Option<&str>,
    thinking_explicitly_disabled: bool,
    thinking_explicitly_controlled: bool,
    model_id: &str,
    upstream_url: &str,
) -> Option<EffortThrottleAction> {
    let effective = header_override.or_else(|| {
        cli_force_effort
            .and_then(parse_force_effort_level)
            .map(EffortThrottleOverride::ForceLevel)
    });
    if !has_non_empty_tools {
        return None;
    }
    let caller_effort_trimmed = caller_reasoning_effort
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let caller_disabled_effort =
        caller_effort_trimmed.is_some_and(|s| s.eq_ignore_ascii_case("none"));
    if matches!(effective, Some(EffortThrottleOverride::Off)) {
        return None;
    }
    if thinking_explicitly_disabled || caller_disabled_effort {
        return None;
    }

    let strict_mode = matches!(effective, Some(EffortThrottleOverride::ForceLevelStrict(_)));
    let clamp_lvl = |lvl: &'static str| -> &'static str {
        clamp_reasoning_effort_for_model(model_id, lvl).unwrap_or(lvl)
    };
    let base_action = match effective {
        Some(EffortThrottleOverride::Off) => None,
        Some(EffortThrottleOverride::ForceLevel(lvl))
        | Some(EffortThrottleOverride::ForceLevelStrict(lvl)) => {
            Some(EffortThrottleAction::Forced(clamp_lvl(lvl)))
        }
        Some(EffortThrottleOverride::Level(lvl)) => {
            if caller_effort_trimmed.is_some() || thinking_explicitly_controlled {
                None
            } else {
                Some(EffortThrottleAction::Injected(clamp_lvl(lvl)))
            }
        }
        None => {
            if caller_effort_trimmed.is_some() || thinking_explicitly_controlled {
                None
            } else {
                let m = model_id.to_ascii_lowercase();
                let base = m.rsplit('/').next().unwrap_or(m.as_str()).trim();
                let u = upstream_url.to_ascii_lowercase();
                let is_hosted_cloud = u.contains("openrouter.ai")
                    || u.contains("deepseek.com")
                    || u.contains("z.ai");
                let is_glm_target = base.starts_with("glm-5")
                    || base.starts_with("glm5")
                    || base.starts_with("glm-4.5")
                    || base.starts_with("glm4.5")
                    || base.starts_with("glm-4-5");
                let is_local_low_default = !is_hosted_cloud
                    && (base.starts_with("qwen")
                        || base.starts_with("inkling")
                        || is_mistral_reasoning_model(model_id)
                        || is_muse_glimmer_model(model_id));
                if is_glm_target || is_local_low_default {
                    Some(EffortThrottleAction::Injected("low"))
                } else {
                    None
                }
            }
        }
    };

    // v0.6.6 Failed-Test Auto-Escalation: when an edit was already applied AND the latest
    // verification test/build output failed, escalate this turn to `"high"` instead of holding
    // `"low"`/`"medium"` (skipped under `force-*-strict` or `X-Dyno-Effort-Throttle: 0`).
    if escalate_on_fail && !strict_mode && failed_test_after_edit {
        match base_action {
            Some(EffortThrottleAction::Forced("low" | "medium"))
            | Some(EffortThrottleAction::Injected("low" | "medium")) => {
                return Some(EffortThrottleAction::EscalatedHigh);
            }
            None if caller_effort_trimmed.is_none() && !thinking_explicitly_controlled => {
                return Some(EffortThrottleAction::EscalatedHigh);
            }
            _ => {}
        }
    }

    base_action
}

/// Back-compatible helper returning the injected/forced level without CLI force-effort or escalation.
pub fn resolve_default_reasoning_effort(
    explicit_override: Option<EffortThrottleOverride>,
    has_non_empty_tools: bool,
    caller_reasoning_effort: Option<&str>,
    thinking_explicitly_controlled: bool,
    model_id: &str,
    upstream_url: &str,
) -> Option<&'static str> {
    resolve_reasoning_effort_action(
        explicit_override,
        None,
        false,
        false,
        has_non_empty_tools,
        caller_reasoning_effort,
        thinking_explicitly_controlled,
        thinking_explicitly_controlled,
        model_id,
        upstream_url,
    )
    .map(|a| match a {
        EffortThrottleAction::Injected(l) | EffortThrottleAction::Forced(l) => l,
        EffortThrottleAction::EscalatedHigh => "high",
    })
}

struct CacheEntry {
    reasoning: String,
    inserted_at: Instant,
    generation: u64,
}

#[derive(Default)]
struct ThinkingCacheInner {
    entries: HashMap<String, CacheEntry>,
    order: VecDeque<(String, u64)>,
    next_gen: u64,
}

/// Thread-safe, strictly in-memory bounded LRU + TTL cache mapping
/// `(session_scope, tool_call_id, canonical_fn_args_hash) -> reasoning_content`.
#[derive(Default)]
pub struct ThinkingCache {
    inner: Mutex<ThinkingCacheInner>,
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

/// Recursively sorts JSON object keys so semantically identical tool arguments hash identically
/// even when an OpenAI-compatible client re-serializes argument keys in a different order.
fn canonicalize_json(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .iter()
                .map(|(k, v)| (k.clone(), canonicalize_json(v)))
                .collect();
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

fn canonical_arguments_string(raw: Option<&Value>) -> String {
    match raw {
        None => String::new(),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(parsed) => canonicalize_json(&parsed).to_string(),
            Err(_) => s.trim().to_string(),
        },
        Some(other) => canonicalize_json(other).to_string(),
    }
}

/// Builds collision-proof, session-namespaced cache keys from an OpenAI `tool_calls` array.
/// Every key binds `session_scope`, `tool_call_id` (<= 256B), and a SHA-256 digest of
/// `(function.name, canonical_json(function.arguments))` — zero bare-ID fallback so short or
/// low-entropy IDs can never collide across unrelated turns or sessions.
fn extract_tool_call_keys(session_scope: Option<&str>, tool_calls: &Value) -> Vec<String> {
    let Some(arr) = tool_calls.as_array() else {
        return Vec::new();
    };
    let scope = session_scope.map(str::trim).unwrap_or("");
    let mut keys = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(id) = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= MAX_ID_BYTES)
        else {
            continue;
        };
        let fn_name = item
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let fn_args = canonical_arguments_string(
            item.get("function").and_then(|f| f.get("arguments")),
        );
        let mut hasher = Sha256::new();
        hasher.update(scope.as_bytes());
        hasher.update(b"\x00");
        hasher.update(id.as_bytes());
        hasher.update(b"\x00");
        hasher.update(fn_name.as_bytes());
        hasher.update(b"\x00");
        hasher.update(fn_args.as_bytes());
        let digest = hex::encode(hasher.finalize());
        keys.push(digest);
    }
    keys
}

impl ThinkingCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn compact_order_locked(inner: &mut ThinkingCacheInner, now: Instant) {
        if inner.order.len() <= MAX_ORDER_QUEUE {
            return;
        }
        let entries = &inner.entries;
        inner.order.retain(|(k, g)| {
            entries.get(k).is_some_and(|e| {
                e.generation == *g && now.saturating_duration_since(e.inserted_at) <= ENTRY_TTL
            })
        });
    }

    fn prune_locked(inner: &mut ThinkingCacheInner, now: Instant) {
        Self::compact_order_locked(inner, now);
        while let Some((front_key, front_gen)) = inner.order.front() {
            let stale_or_expired = match inner.entries.get(front_key) {
                None => true,
                Some(e) => {
                    e.generation != *front_gen
                        || now.saturating_duration_since(e.inserted_at) > ENTRY_TTL
                }
            };
            if stale_or_expired || inner.entries.len() > MAX_CACHE_ENTRIES {
                let (k, g) = inner.order.pop_front().unwrap();
                if let Some(e) = inner.entries.get(&k) {
                    if e.generation == g {
                        inner.entries.remove(&k);
                    }
                }
            } else {
                break;
            }
        }
    }

    fn insert_key(inner: &mut ThinkingCacheInner, key: String, reasoning: &str, now: Instant) {
        inner.next_gen = inner.next_gen.wrapping_add(1);
        let gen = inner.next_gen;
        inner.entries.insert(
            key.clone(),
            CacheEntry {
                reasoning: reasoning.to_string(),
                inserted_at: now,
                generation: gen,
            },
        );
        inner.order.push_back((key, gen));
        Self::prune_locked(inner, now);
    }

    /// Records `reasoning_content` for every `tool_call_id` in an assistant turn.
    pub fn record(
        &self,
        session_scope: Option<&str>,
        reasoning: &str,
        tool_calls: Option<&Value>,
    ) -> usize {
        if reasoning.trim().is_empty() {
            return 0;
        }
        let Some(tc) = tool_calls else {
            return 0;
        };
        let keys = extract_tool_call_keys(session_scope, tc);
        if keys.is_empty() {
            return 0;
        }
        let bounded = truncate_utf8_bytes(reasoning, MAX_REASONING_BYTES);
        let now = Instant::now();
        let Ok(mut inner) = self.inner.lock() else {
            return 0;
        };
        let mut recorded = 0usize;
        for key in keys {
            Self::insert_key(&mut inner, key, &bounded, now);
            recorded += 1;
        }
        recorded
    }

    fn lookup_locked(
        inner: &ThinkingCacheInner,
        session_scope: Option<&str>,
        tool_calls: &Value,
        now: Instant,
    ) -> Option<String> {
        let keys = extract_tool_call_keys(session_scope, tool_calls);
        for key in &keys {
            if let Some(e) = inner.entries.get(key) {
                if now.saturating_duration_since(e.inserted_at) <= ENTRY_TTL {
                    return Some(e.reasoning.clone());
                }
            }
        }
        None
    }

    /// Restores dropped `reasoning_content` on incoming assistant `tool_calls` turns (when policy
    /// allows) and synthesizes `""` for uncached assistant tool turns targeting DeepSeek thinking
    /// endpoints (including missing or explicit JSON `null`) so hybrid local -> DeepSeek escalation
    /// never fails with `HTTP 400`.
    pub fn restore_messages(
        &self,
        session_scope: Option<&str>,
        messages: &mut [ChatMessage],
        explicit_override: Option<bool>,
        model_id: &str,
        upstream_url: &str,
    ) -> ThinkingRestoreReport {
        let t0 = Instant::now();
        let policy = evaluate_thinking_cache_policy(explicit_override, model_id, upstream_url);
        if !matches!(policy, ThinkingCachePolicy::Enabled) {
            return ThinkingRestoreReport {
                policy,
                restored: 0,
                synthesized: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }

        let need_deepseek_fallback = is_deepseek_thinking_target(model_id, upstream_url);
        let openrouter = is_openrouter_target(upstream_url);
        let (rc_field, alt_field) = if openrouter {
            ("reasoning", "reasoning_content")
        } else {
            ("reasoning_content", "reasoning")
        };
        let now = Instant::now();
        let Ok(inner) = self.inner.lock() else {
            return ThinkingRestoreReport {
                policy,
                restored: 0,
                synthesized: 0,
                wall_us: t0.elapsed().as_micros() as u64,
            };
        };

        let mut restored = 0usize;
        let mut synthesized = 0usize;

        for msg in messages.iter_mut() {
            if msg.role != "assistant" {
                continue;
            }
            let Some(ref tc) = msg.tool_calls else {
                continue;
            };
            if tc.as_array().map(|a| a.is_empty()).unwrap_or(true) {
                continue;
            }
            let has_target_rc = msg
                .extra
                .get(rc_field)
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.trim().is_empty());
            if has_target_rc {
                continue;
            }
            // Cross-provider field translation: if client carried the alternate reasoning field
            // (e.g. OpenRouter `reasoning` -> DeepSeek `reasoning_content` or vice versa), copy it!
            if let Some(alt_rc) = msg
                .extra
                .get(alt_field)
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(String::from)
            {
                msg.extra
                    .insert(rc_field.to_string(), Value::String(alt_rc));
                restored += 1;
                continue;
            }
            if let Some(rc) = Self::lookup_locked(&inner, session_scope, tc, now) {
                msg.extra.insert(rc_field.to_string(), Value::String(rc));
                restored += 1;
            } else if need_deepseek_fallback
                && !matches!(msg.extra.get(rc_field), Some(Value::String(_)))
            {
                // Covers both omitted `reasoning_content` AND explicit JSON `"reasoning_content": null`.
                msg.extra
                    .insert(rc_field.to_string(), Value::String(String::new()));
                synthesized += 1;
            }
        }

        ThinkingRestoreReport {
            policy,
            restored,
            synthesized,
            wall_us: t0.elapsed().as_micros() as u64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn assistant_with_tc(id: &str, name: &str, args: &str, rc: Option<Value>) -> ChatMessage {
        let mut msg = ChatMessage::text("assistant", "");
        msg.tool_calls = Some(json!([{
            "id": id,
            "type": "function",
            "function": { "name": name, "arguments": args }
        }]));
        if let Some(r) = rc {
            msg.extra.insert("reasoning_content".into(), r);
        }
        msg
    }

    #[test]
    fn model_class_gating_auto_enables_interleaved_and_disables_qwen() {
        assert_eq!(
            evaluate_thinking_cache_policy(None, "Inkling-2-Mini", "http://127.0.0.1:8892/v1"),
            ThinkingCachePolicy::Enabled
        );
        assert_eq!(
            evaluate_thinking_cache_policy(None, "deepseek-reasoner", "https://api.deepseek.com/v1"),
            ThinkingCachePolicy::Enabled
        );
        assert_eq!(
            evaluate_thinking_cache_policy(None, "deepseek-flash", "https://api.deepseek.com/v1"),
            ThinkingCachePolicy::Disabled("model_class_deepseek_non_reasoner")
        );
        assert_eq!(
            evaluate_thinking_cache_policy(None, "deepseek-chat", "https://api.deepseek.com/v1"),
            ThinkingCachePolicy::Disabled("model_class_deepseek_non_reasoner")
        );
        assert_eq!(
            evaluate_thinking_cache_policy(Some(true), "deepseek-flash", "https://api.deepseek.com/v1"),
            ThinkingCachePolicy::Enabled
        );
        assert_eq!(
            evaluate_thinking_cache_policy(None, "glm-5.3-flash", "https://api.z.ai/api/coding/paas/v4"),
            ThinkingCachePolicy::Enabled
        );
        assert_eq!(
            evaluate_thinking_cache_policy(None, "nvidia/nemotron-3-super-120b-a12b", "https://openrouter.ai/api/v1"),
            ThinkingCachePolicy::Enabled
        );
        assert_eq!(
            evaluate_thinking_cache_policy(None, "Qwen4-35B-A3B-FP8", "http://127.0.0.1:8891/v1"),
            ThinkingCachePolicy::Disabled("model_class_qwen")
        );
        assert_eq!(
            evaluate_thinking_cache_policy(Some(true), "Qwen4-35B-A3B-FP8", "http://127.0.0.1:8891/v1"),
            ThinkingCachePolicy::Enabled
        );
        assert_eq!(
            evaluate_thinking_cache_policy(Some(false), "Inkling-2-Mini", "http://127.0.0.1:8892/v1"),
            ThinkingCachePolicy::Disabled("explicit_off")
        );
    }

    #[test]
    fn restores_dropped_reasoning_canonicalizes_args_and_isolates_sessions() {
        let cache = ThinkingCache::new();
        let tc1 = json!([{
            "id": "call_0",
            "type": "function",
            "function": { "name": "edit_file", "arguments": "{\"a\":1,\"b\":2}" }
        }]);
        assert_eq!(cache.record(Some("sess-a"), "Patching b before a.", Some(&tc1)), 1);

        // Same session + re-ordered JSON argument keys -> restored via canonical JSON digest!
        let mut msgs_reordered = vec![assistant_with_tc("call_0", "edit_file", "{\"b\": 2, \"a\": 1}", None)];
        let r1 = cache.restore_messages(Some("sess-a"), &mut msgs_reordered, None, "Inkling-2-Mini", "http://127.0.0.1:8892/v1");
        assert_eq!(r1.restored, 1);
        assert_eq!(
            msgs_reordered[0].extra.get("reasoning_content").and_then(|v| v.as_str()),
            Some("Patching b before a.")
        );

        // Different session with identical ID + args -> isolated (MUST NOT disclose)!
        let mut msgs_other_sess = vec![assistant_with_tc("call_0", "edit_file", "{\"a\":1,\"b\":2}", None)];
        let r_iso = cache.restore_messages(Some("sess-b"), &mut msgs_other_sess, None, "Inkling-2-Mini", "http://127.0.0.1:8892/v1");
        assert_eq!(r_iso.restored, 0);
        assert!(msgs_other_sess[0].extra.get("reasoning_content").is_none());

        // Same session + different args on short ID `"call_0"` -> MUST NOT collide!
        let mut msgs_diff = vec![assistant_with_tc("call_0", "edit_file", "{\"a\":99}", None)];
        let r2 = cache.restore_messages(Some("sess-a"), &mut msgs_diff, None, "Inkling-2-Mini", "http://127.0.0.1:8892/v1");
        assert_eq!(r2.restored, 0);
    }

    #[test]
    fn synthesizes_empty_reasoning_for_deepseek_missing_and_null_and_preserves_client_rc() {
        let cache = ThinkingCache::new();
        let mut msgs = vec![
            assistant_with_tc("call_local_1", "search_code", "{\"q\":\"foo\"}", None),
            assistant_with_tc("call_local_2", "read_file", "{\"p\":\"y.py\"}", Some(Value::Null)),
            assistant_with_tc("call_local_3", "read_file", "{\"p\":\"x.py\"}", Some(Value::String("client-kept".into()))),
        ];
        let rep = cache.restore_messages(None, &mut msgs, None, "deepseek-reasoner", "https://api.deepseek.com/v1");
        assert_eq!(rep.restored, 0);
        assert_eq!(rep.synthesized, 2);
        assert_eq!(msgs[0].extra.get("reasoning_content").and_then(|v| v.as_str()), Some(""));
        assert_eq!(msgs[1].extra.get("reasoning_content").and_then(|v| v.as_str()), Some(""));
        assert_eq!(msgs[2].extra.get("reasoning_content").and_then(|v| v.as_str()), Some("client-kept"));
        assert_eq!(rep.header_value().as_deref(), Some("synthesized=2"));

        // OpenRouter upstreams restore under `"reasoning"` (not `"reasoning_content"`).
        let tc_or = json!([{
            "id": "call_or_1",
            "type": "function",
            "function": { "name": "read_file", "arguments": "{\"path\":\"app.py\"}" }
        }]);
        cache.record(None, "Checking app.py on OpenRouter.", Some(&tc_or));
        let mut or_msgs = vec![assistant_with_tc("call_or_1", "read_file", "{\"path\":\"app.py\"}", None)];
        let rep_or = cache.restore_messages(None, &mut or_msgs, None, "minimax/minimax-m3.1-flash", "https://openrouter.ai/api/v1");
        assert_eq!(rep_or.restored, 1);
        assert_eq!(
            or_msgs[0].extra.get("reasoning").and_then(|v| v.as_str()),
            Some("Checking app.py on OpenRouter.")
        );
    }

    #[test]
    fn block10_t16_effort_throttle_gates_local_tool_turns_and_respects_caller_overrides() {
        // (a) Auto-injects "low" on local Inkling & Qwen4, plus GLM-5* / GLM-4.5* (local & hosted).
        assert_eq!(
            resolve_default_reasoning_effort(None, true, None, false, "Inkling-2-Mini", "http://127.0.0.1:8892/v1"),
            Some("low")
        );
        assert_eq!(
            resolve_default_reasoning_effort(None, true, None, false, "Qwen4-35B-A3B-FP8", "http://127.0.0.1:8891/v1"),
            Some("low")
        );
        for (model, url) in [
            ("glm-5.3-flash", "https://api.z.ai/api/coding/paas/v4"),
            ("glm-5.4", "https://api.z.ai/api/coding/paas/v4"),
            ("glm-4.5-air", "http://127.0.0.1:8890/v1"),
            ("z-ai/glm-5.3-flash", "https://openrouter.ai/api/v1"),
        ] {
            assert_eq!(
                resolve_default_reasoning_effort(None, true, None, false, model, url),
                Some("low"),
                "expected BLOCK10-T16 auto-ON for {model} on {url}"
            );
        }
        // (b) NEVER overwrites explicit caller reasoning_effort or explicit thinking/reasoning control.
        assert_eq!(
            resolve_default_reasoning_effort(None, true, Some("high"), false, "Inkling-2-Mini", "http://127.0.0.1:8892/v1"),
            None
        );
        assert_eq!(
            resolve_default_reasoning_effort(None, true, Some("medium"), false, "glm-5.3-flash", "https://api.z.ai/api/coding/paas/v4"),
            None
        );
        assert_eq!(
            resolve_default_reasoning_effort(None, true, None, true, "Qwen4-35B-A3B-FP8", "http://127.0.0.1:8891/v1"),
            None
        );
        assert_eq!(
            resolve_default_reasoning_effort(None, true, None, true, "glm-5.3-flash", "https://api.z.ai/api/coding/paas/v4"),
            None
        );
        // (c) Skips when tools[] is empty/absent (single-turn math/science stays untouched).
        assert_eq!(
            resolve_default_reasoning_effort(None, false, None, false, "Inkling-2-Mini", "http://127.0.0.1:8892/v1"),
            None
        );
        assert_eq!(
            resolve_default_reasoning_effort(None, false, None, false, "glm-5.3-flash", "https://api.z.ai/api/coding/paas/v4"),
            None
        );
        // (d) Skips MiMo (W461 kill), DeepSeek, non-GLM hosted cloud endpoints, and non-matching basenames.
        for (model, url) in [
            ("xiaomi/mimo-v2.6-flash", "https://openrouter.ai/api/v1"),
            ("mimo-v2.6-flash", "http://127.0.0.1:8890/v1"),
            ("deepseek-chat", "https://api.deepseek.com/v1"),
            ("deepseek-flash", "https://api.deepseek.com/v1"),
            ("deepseek-r1-distill-qwen-32b", "http://127.0.0.1:8890/v1"),
            ("qwen/qwen4-35b", "https://openrouter.ai/api/v1"),
            ("custom/not-glm-5-foo", "https://api.z.ai/api/coding/paas/v4"),
        ] {
            assert_eq!(
                resolve_default_reasoning_effort(None, true, None, false, model, url),
                None,
                "expected BLOCK10-T16 auto-OFF for {model} on {url}"
            );
        }
        assert_eq!(
            resolve_default_reasoning_effort(
                parse_effort_throttle_header("1"),
                true,
                None,
                false,
                "qwen/qwen4-35b",
                "https://openrouter.ai/api/v1"
            ),
            Some("low")
        );
        // (e) X-Dyno-Effort-Throttle: 0 disables even on local Inkling/Qwen4 and GLM-5.
        assert_eq!(
            resolve_default_reasoning_effort(
                parse_effort_throttle_header("0"),
                true,
                None,
                false,
                "Inkling-2-Mini",
                "http://127.0.0.1:8892/v1"
            ),
            None
        );
        assert_eq!(
            resolve_default_reasoning_effort(
                parse_effort_throttle_header("0"),
                true,
                None,
                false,
                "glm-5.3-flash",
                "https://api.z.ai/api/coding/paas/v4"
            ),
            None
        );
    }

    #[test]
    fn block10_t16_force_effort_overrides_harness_high_and_respects_precedence_and_guards() {
        // 1. Default (no CLI force-effort, no force header) preserves omp's `"high"`.
        assert_eq!(
            resolve_reasoning_effort_action(
                None,
                None,
                false,
                false,
                true,
                Some("high"),
                false,
                false,
                "Inkling-2-Mini",
                "http://127.0.0.1:8892/v1"
            ),
            None
        );

        // 2. CLI `--force-effort low` overwrites `"high"` on tools[] turns across ANY model.
        for (model, url) in [
            ("Inkling-2-Mini", "http://127.0.0.1:8892/v1"),
            ("glm-5.3-flash", "https://api.z.ai/api/coding/paas/v4"),
            ("deepseek-flash", "https://api.deepseek.com/v1"),
        ] {
            assert_eq!(
                resolve_reasoning_effort_action(
                    None,
                    Some("low"),
                    true,
                    false,
                    true,
                    Some("high"),
                    false,
                    false,
                    model,
                    url
                ),
                Some(EffortThrottleAction::Forced("low"))
            );
        }

        // 3. Header `force-low` / `force-medium` overrides `"high"` even when CLI flag is unset,
        //    AND takes precedence over CLI `--force-effort low`.
        assert_eq!(
            resolve_reasoning_effort_action(
                parse_effort_throttle_header("force-low"),
                None,
                false,
                false,
                true,
                Some("high"),
                false,
                false,
                "deepseek-flash",
                "https://api.deepseek.com/v1"
            ),
            Some(EffortThrottleAction::Forced("low"))
        );
        assert_eq!(
            resolve_reasoning_effort_action(
                parse_effort_throttle_header("force-medium"),
                Some("low"),
                true,
                false,
                true,
                Some("high"),
                false,
                false,
                "glm-5.3-flash",
                "https://api.z.ai/api/coding/paas/v4"
            ),
            Some(EffortThrottleAction::Forced("medium"))
        );

        // 4. `X-Dyno-Effort-Throttle: 0` disables even when CLI `--force-effort low` + failed test!
        assert_eq!(
            resolve_reasoning_effort_action(
                parse_effort_throttle_header("0"),
                Some("low"),
                true,
                true,
                true,
                Some("high"),
                false,
                false,
                "Inkling-2-Mini",
                "http://127.0.0.1:8892/v1"
            ),
            None
        );

        // 5. Non-tool turns and explicitly disabled thinking (`"none"` or `thinking_disabled`) stay untouched.
        assert_eq!(
            resolve_reasoning_effort_action(
                None,
                Some("low"),
                true,
                true,
                false,
                Some("high"),
                false,
                false,
                "Inkling-2-Mini",
                "http://127.0.0.1:8892/v1"
            ),
            None
        );
        assert_eq!(
            resolve_reasoning_effort_action(
                None,
                Some("low"),
                true,
                true,
                true,
                Some("none"),
                false,
                false,
                "Inkling-2-Mini",
                "http://127.0.0.1:8892/v1"
            ),
            None
        );
        assert_eq!(
            resolve_reasoning_effort_action(
                parse_effort_throttle_header("force-low"),
                None,
                true,
                true,
                true,
                None,
                true,
                true,
                "glm-5.3-flash",
                "https://api.z.ai/api/coding/paas/v4"
            ),
            None
        );
    }

    #[test]
    fn block10_t16_escalate_on_fail_triggers_only_after_post_edit_test_failure() {
        let mk_asst = |id: &str, name: &str| {
            let mut m = ChatMessage::text("assistant", "");
            m.tool_calls = Some(json!([{
                "id": id,
                "type": "function",
                "function": { "name": name, "arguments": "{}" }
            }]));
            m
        };
        let mk_tool = |id: &str, name: Option<&str>, content: &str| {
            let mut m = ChatMessage::text("tool", content);
            m.tool_call_id = Some(id.into());
            m.name = name.map(String::from);
            m
        };

        // (a) Read-only turn -> false
        let read_only = vec![
            ChatMessage::text("user", "Fix cfn-lint-4116"),
            mk_asst("c1", "read_file"),
            mk_tool("c1", Some("read_file"), "def test_x(): raise AssertionError('boom')"),
        ];
        assert!(!has_failed_test_after_edit(&read_only));

        // (b) Failed test BEFORE any edit (reproduction step!) -> false (stays fast "low")
        let pre_edit_fail = vec![
            ChatMessage::text("user", "Fix cfn-lint-4116"),
            mk_asst("c1", "bash"),
            mk_tool("c1", Some("bash"), "FAILED tests/test_4116.py::test_ref\nAssertionError\nExit code: 1"),
        ];
        assert!(!has_failed_test_after_edit(&pre_edit_fail));

        // (c) Failed test AFTER an edit -> true (escalates to "high"!)
        let mut post_edit_fail = vec![
            ChatMessage::text("user", "Fix cfn-lint-4116"),
            mk_asst("c1", "edit_file"),
            mk_tool("c1", None, "edited ok"),
            mk_asst("c2", "bash"),
            mk_tool("c2", None, "Traceback (most recent call last):\nAssertionError: mismatch\nExit code: 1"),
        ];
        assert!(has_failed_test_after_edit(&post_edit_fail));
        assert_eq!(
            resolve_reasoning_effort_action(
                None,
                Some("low"),
                true,
                true,
                true,
                Some("high"),
                false,
                false,
                "deepseek-flash",
                "https://openrouter.ai/api/v1"
            ),
            Some(EffortThrottleAction::EscalatedHigh)
        );
        // `force-low-strict` suppresses escalation even after post-edit test failure!
        assert_eq!(
            resolve_reasoning_effort_action(
                parse_effort_throttle_header("force-low-strict"),
                Some("low"),
                true,
                true,
                true,
                Some("high"),
                false,
                false,
                "deepseek-flash",
                "https://openrouter.ai/api/v1"
            ),
            Some(EffortThrottleAction::Forced("low"))
        );

        // (d) Passing test AFTER edit drops right back to `false` -> fast `"low"`!
        post_edit_fail.push(mk_asst("c3", "bash"));
        post_edit_fail.push(mk_tool("c3", None, "=== 15 passed, 0 failed in 0.42s ===\nExit code: 0"));
        assert!(!has_failed_test_after_edit(&post_edit_fail));

        // (e) Reading a test file containing `"AssertionError"` AFTER an edit does NOT false-trigger!
        post_edit_fail.push(mk_asst("c4", "read_file"));
        post_edit_fail.push(mk_tool("c4", None, "Traceback (most recent call last):\nAssertionError"));
        assert!(!has_failed_test_after_edit(&post_edit_fail));

        // (f) `bash("cat tests/test.py")` with `Exit code: 0` or `"0 FAILED in 0.4s"` does NOT escalate!
        assert!(!tool_output_shows_test_failure("0 FAILED in 0.4s"));
        assert!(!tool_output_shows_test_failure(
            "def test_x(): raise AssertionError('boom')\nExit code: 0"
        ));
        let mut cat_asst = ChatMessage::text("assistant", "");
        cat_asst.tool_calls = Some(json!([{
            "id": "c5",
            "type": "function",
            "function": { "name": "bash", "arguments": "{\"command\":\"cat tests/test_x.py\"}" }
        }]));
        let mut after_edit_cat = post_edit_fail.clone();
        after_edit_cat.push(cat_asst);
        after_edit_cat.push(mk_tool("c5", None, "raise AssertionError('boom')"));
        assert!(!has_failed_test_after_edit(&after_edit_cat));

        // (g) `str_replace_editor(command="view")` is NOT a mutating edit; subsequent reproduction failure stays low!
        let mut view_asst = ChatMessage::text("assistant", "");
        view_asst.tool_calls = Some(json!([{
            "id": "v1",
            "type": "function",
            "function": { "name": "str_replace_editor", "arguments": "{\"command\":\"view\",\"path\":\"a.py\"}" }
        }]));
        let view_only_fail = vec![
            ChatMessage::text("user", "Fix bug"),
            view_asst,
            mk_tool("v1", Some("str_replace_editor"), "file contents"),
            mk_asst("v2", "bash"),
            mk_tool("v2", None, "FAILED tests/test_a.py\nExit code: 1"),
        ];
        assert!(!has_failed_test_after_edit(&view_only_fail));

        // (h) Same-batch parallel `edit_file` + `bash` (no completed prior edit) stays low!
        let mut par_asst = ChatMessage::text("assistant", "");
        par_asst.tool_calls = Some(json!([
            { "id": "p1", "type": "function", "function": { "name": "edit_file", "arguments": "{}" } },
            { "id": "p2", "type": "function", "function": { "name": "bash", "arguments": "{\"command\":\"pytest\"}" } }
        ]));
        let same_batch = vec![
            ChatMessage::text("user", "Fix bug"),
            par_asst,
            mk_tool("p1", None, "edited ok"),
            mk_tool("p2", None, "FAILED tests/test_a.py\nExit code: 1"),
        ];
        assert!(!has_failed_test_after_edit(&same_batch));

        // (i) Responses-style multi-assistant parallel batch resolves earlier `read_file` ID cleanly!
        let mut resp_batch = vec![
            ChatMessage::text("user", "Fix bug"),
            mk_asst("e1", "edit_file"),
            mk_tool("e1", None, "edited ok"),
            mk_asst("r1", "read_file"),
            mk_asst("b1", "bash"),
            mk_tool("r1", None, "raise AssertionError('from test source')"),
            mk_tool("b1", None, "=== 5 passed ===\nExit code: 0"),
        ];
        assert!(!has_failed_test_after_edit(&resp_batch));
        resp_batch[6] = mk_tool("b1", None, "FAILED tests/test_a.py\nExit code: 1");
        assert!(has_failed_test_after_edit(&resp_batch));
    }

    #[test]
    fn v067_strict_test_signatures_ignore_shell_glitches_and_protect_long_context_kv() {
        // 1. Bare non-zero exit codes & shell/env glitches MUST NOT escalate!
        for noise in [
            "[exit code 1]",
            "Command exited with code 1",
            "pnpm.cmd: cannot execute binary file\nExit code: 126",
            "bash: vitest: command not found\nExit code: 127",
            "cat: agent://mem/123: EIO: i/o error\nExit code: 1",
            "ls: cannot access 'missing.ts': No such file or directory\nExit code: 2",
            "ELIFECYCLE spawn foo ENOENT: No such file or directory",
            "grep found no matches\nExit code: 1",
            "Tests  0 failed (12 passed)",
        ] {
            assert!(
                !tool_output_shows_test_failure(noise),
                "shell/env glitch or bare exit code must NOT escalate: {noise}"
            );
        }

        // 2. Real TypeScript / Node / Vitest / esbuild / Rust compiler & test failures MUST escalate!
        for real_fail in [
            "X [ERROR] Transform failed with 3 errors:\nsrc/app.ts:12:4",
            "src/index.ts(42,5): error TS2345: Argument of type 'string' is not assignable.",
            "TS2322: Type 'number' is not assignable to type 'string'.",
            "Tests  2 failed | 14 passed (16)",
            "ELIFECYCLE Command failed with exit code 1.",
            "SyntaxError: Unexpected token '}'",
            "TypeError: Cannot read properties of undefined (reading 'id')",
            "ReferenceError: foo is not defined",
            "error[E0308]: mismatched types",
            "thread 'main' panicked at src/lib.rs:10:5",
        ] {
            assert!(
                tool_output_shows_test_failure(real_fail),
                "real test/compiler/runtime failure must match: {real_fail}"
            );
        }

        let mk_asst = |id: &str, name: &str| {
            let mut m = ChatMessage::text("assistant", "");
            m.tool_calls = Some(json!([{
                "id": id,
                "type": "function",
                "function": { "name": name, "arguments": "{\"command\":\"pnpm test\"}" }
            }]));
            m
        };
        let mk_tool = |id: &str, content: &str| {
            let mut m = ChatMessage::text("tool", content);
            m.tool_call_id = Some(id.into());
            m
        };

        // 3. Short context (<= 160k chars): immediate 1-failure escalation on `Transform failed with 3 errors`!
        let short_ts_fail = vec![
            ChatMessage::text("user", "Fix build error"),
            mk_asst("e1", "edit_file"),
            mk_tool("e1", "edited ok"),
            mk_asst("b1", "bash"),
            mk_tool("b1", "Transform failed with 3 errors:\nsrc/app.ts:12:4"),
        ];
        assert!(has_failed_test_after_edit(&short_ts_fail));

        // 4. Long context (> 160k chars ~40k tokens): 1 failure stays low (protects 90k KV cache!),
        //    2 consecutive post-edit failures escalate to high, and a passing run resets the streak!
        let big_context = "x".repeat(LONG_CONTEXT_KV_PROTECT_CHARS + 2_000);
        let mut long_msgs = vec![
            ChatMessage::text("user", big_context),
            mk_asst("e1", "edit_file"),
            mk_tool("e1", "edited ok"),
            mk_asst("b1", "bash"),
            mk_tool("b1", "Transform failed with 3 errors:\nsrc/app.ts:12:4"),
        ];
        assert!(
            !has_failed_test_after_edit(&long_msgs),
            "single failure at >160k chars must stay low to protect KV cache"
        );

        // Quick 2nd edit + 2nd consecutive real failure -> NOW escalates!
        long_msgs.push(mk_asst("e2", "edit_file"));
        long_msgs.push(mk_tool("e2", "edited ok"));
        long_msgs.push(mk_asst("b2", "bash"));
        long_msgs.push(mk_tool("b2", "error TS2345: Argument of type 'string' is not assignable."));
        assert!(
            has_failed_test_after_edit(&long_msgs),
            "2 consecutive post-edit test/compiler failures at >160k chars must escalate"
        );

        // A passing verification run resets the streak so a later single failure stays low!
        long_msgs.push(mk_asst("b3", "bash"));
        long_msgs.push(mk_tool("b3", "Tests  16 passed (16)\nExit code: 0"));
        assert!(!has_failed_test_after_edit(&long_msgs));
        long_msgs.push(mk_asst("e3", "edit_file"));
        long_msgs.push(mk_tool("e3", "edited ok"));
        long_msgs.push(mk_asst("b4", "bash"));
        long_msgs.push(mk_tool("b4", "TypeError: Cannot read properties of undefined"));
        assert!(
            !has_failed_test_after_edit(&long_msgs),
            "streak reset after passing test means 1 new failure at >160k stays low"
        );
    }

    #[test]
    fn v0611_sticky_two_turn_failed_test_and_consecutive_edit_escalation() {
        let mk_asst = |id: &str, name: &str| {
            let mut m = ChatMessage::text("assistant", "");
            m.tool_calls = Some(json!([{
                "id": id,
                "type": "function",
                "function": { "name": name, "arguments": "{}" }
            }]));
            m
        };
        let mk_tool = |id: &str, txt: &str| {
            let mut m = ChatMessage::text("tool", txt);
            m.tool_call_id = Some(id.into());
            m
        };

        // Turn N: edit -> failed vitest -> Turn N+1 = sticky_turn 1
        let mut msgs = vec![
            ChatMessage::text("user", "Fix query.take"),
            mk_asst("e1", "edit"),
            mk_tool("e1", "Edited ok"),
            mk_asst("b1", "bash"),
            mk_tool("b1", "FAIL src/a.test.ts\nAssertionError: expected 10 to be 5\nTests 1 failed (1)"),
        ];
        assert_eq!(
            detect_effort_escalation_reason(&msgs),
            Some(EscalationReason::FailedTest { sticky_turn: 1 })
        );

        // Turn N+1 reads implementation file -> Turn N+2 = sticky_turn 2 (bounded!)
        msgs.push(mk_asst("r1", "read"));
        msgs.push(mk_tool("r1", "export function query() { return { take: 10 }; }"));
        assert_eq!(
            detect_effort_escalation_reason(&msgs),
            Some(EscalationReason::FailedTest { sticky_turn: 2 })
        );

        // Turn N+2 edits file -> Turn N+3 MUST drop back to None (hard 2-turn cap!)
        msgs.push(mk_asst("e2", "edit"));
        msgs.push(mk_tool("e2", "Edited ok"));
        assert_eq!(detect_effort_escalation_reason(&msgs), None);

        // Early reset: if Turn N+1 runs a PASSING test, Turn N+2 resets immediately to None!
        let early_pass = vec![
            ChatMessage::text("user", "Fix query.take"),
            mk_asst("e1", "edit"),
            mk_tool("e1", "Edited ok"),
            mk_asst("b1", "bash"),
            mk_tool("b1", "FAIL src/a.test.ts\nAssertionError: expected 10 to be 5\nTests 1 failed (1)"),
            mk_asst("b2", "bash"),
            mk_tool("b2", "Tests 5 passed (5)\nExit code: 0"),
        ];
        assert_eq!(detect_effort_escalation_reason(&early_pass), None);

        // Consecutive edit errors: 1 failing edit stays None; 2 consecutive failing edits escalate!
        let mut edit_errs = vec![
            ChatMessage::text("user", "Edit file"),
            mk_asst("e1", "edit"),
            mk_tool("e1", "Missing file target: start the payload with @@:open relative/path.ts."),
        ];
        assert_eq!(detect_effort_escalation_reason(&edit_errs), None);
        edit_errs.push(mk_asst("e2", "edit"));
        edit_errs.push(mk_tool(
            "e2",
            "full-kit/src/a.ts, operation 2: Unexpected row \"@@:before\". Use @@:find and literal old text.",
        ));
        assert_eq!(
            detect_effort_escalation_reason(&edit_errs),
            Some(EscalationReason::RepeatedEditFailure)
        );

        // Astra P2 #5: spaced JSON `{"isError": true}` matches; unified diffs starting with `@@ -`
        // or quoting OMP error strings do NOT false-trigger!
        assert!(tool_output_shows_edit_error(r#"{ "isError": true, "content": "bad anchor" }"#));
        assert!(!tool_output_shows_edit_error(
            "@@ -1,2 +1,2 @@\n- const msg = '';\n+ const msg = 'Missing file target: start the payload with @@:open';"
        ));
        assert!(!tool_output_shows_edit_error(
            "Updated src/a.ts:\n+ throw new Error('Missing file target: start the payload with @@:open');"
        ));

        // Astra P2 #6: Unrelated shell command (`mkdir -p tmp`) after failed test must NOT reset sticky Turn 2!
        let mk_bash_cmd = |id: &str, cmd: &str| {
            let mut m = ChatMessage::text("assistant", "");
            m.tool_calls = Some(json!([{
                "id": id,
                "type": "function",
                "function": { "name": "bash", "arguments": json!({"command": cmd}).to_string() }
            }]));
            m
        };
        let unrelated_after_fail = vec![
            ChatMessage::text("user", "Fix query.take"),
            mk_asst("e1", "edit"),
            mk_tool("e1", "Updated ok"),
            mk_bash_cmd("b1", "pnpm vitest run"),
            mk_tool("b1", "FAIL src/a.test.ts\nTests 1 failed (1)"),
            mk_bash_cmd("b2", "mkdir -p tmp/debug"),
            mk_tool("b2", "Exit code: 0"),
        ];
        assert_eq!(
            detect_effort_escalation_reason(&unrelated_after_fail),
            Some(EscalationReason::FailedTest { sticky_turn: 2 }),
            "unrelated shell command must not prematurely clear sticky Turn 2"
        );

        // Astra P2 #7: Mixed-success batch `[edit(failed), edit(success)]` breaks failure streak!
        let mut mixed_asst = ChatMessage::text("assistant", "");
        mixed_asst.tool_calls = Some(json!([
            {"id": "m1", "type": "function", "function": {"name": "edit", "arguments": "{}"}},
            {"id": "m2", "type": "function", "function": {"name": "edit", "arguments": "{}"}}
        ]));
        let mixed_batch = vec![
            ChatMessage::text("user", "Edit files"),
            mk_asst("e1", "edit"),
            mk_tool("e1", "Missing file target: start the payload with @@:open"),
            mixed_asst,
            mk_tool("m1", "Missing file target: start the payload with @@:open"),
            mk_tool("m2", "Updated src/b.ts"),
        ];
        assert_eq!(detect_effort_escalation_reason(&mixed_batch), None);
    }

    #[test]
    fn v0612_mistral_effort_clamp_and_mistral_muse_allowlists() {
        // Mistral-5-Nano (`mistral*` / `nemochonk*`) effort clamping prevents vLLM HTTP 400.
        for model in [
            "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "Mistral-5-Nano",
            "nemochonk-nano",
        ] {
            assert!(is_mistral_reasoning_model(model));
            assert_eq!(clamp_reasoning_effort_for_model(model, "medium"), Some("high"));
            assert_eq!(clamp_reasoning_effort_for_model(model, "xhigh"), Some("max"));
            assert_eq!(clamp_reasoning_effort_for_model(model, "minimal"), Some("low"));
            assert_eq!(clamp_reasoning_effort_for_model(model, "none"), Some("low"));
            assert_eq!(clamp_reasoning_effort_for_model(model, "off"), Some("low"));
            assert_eq!(clamp_reasoning_effort_for_model(model, "low"), None);
            assert_eq!(clamp_reasoning_effort_for_model(model, "high"), None);
            assert_eq!(clamp_reasoning_effort_for_model(model, "max"), None);
        }
        // Non-Mistral & false-positive substring models must NOT match Mistral/Muse allowlists!
        assert!(!is_mistral_reasoning_model("mistralai/Devstral-Small-2505"));
        assert!(!is_muse_glimmer_model("amused-7b"));
        assert!(!is_muse_glimmer_model("museum-chat-v1"));
        assert_eq!(clamp_reasoning_effort_for_model("mistralai/Devstral-Small-2505", "medium"), None);
        assert_eq!(clamp_reasoning_effort_for_model("glimmer_1_5", "medium"), None);
        assert_eq!(clamp_reasoning_effort_for_model("glm-5.3-flash", "medium"), None);
        assert_eq!(
            evaluate_thinking_cache_policy(None, "amused-7b", "http://127.0.0.1:8895/v1"),
            ThinkingCachePolicy::Disabled("model_class_unlisted")
        );
        assert_eq!(
            evaluate_thinking_cache_policy(None, "museum-chat-v1", "http://127.0.0.1:8895/v1"),
            ThinkingCachePolicy::Disabled("model_class_unlisted")
        );

        // T1 Thinking Cache AUTO-ON for Mistral-5-Nano & Muse-Glimmer-1.5.
        for model in [
            "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "Mistral-5-Nano",
            "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            "glimmer_1_5",
        ] {
            assert_eq!(
                evaluate_thinking_cache_policy(None, model, "http://127.0.0.1:8895/v1"),
                ThinkingCachePolicy::Enabled,
                "T1 must be AUTO-ON for {model}"
            );
            // T16 omitting-only default "low" on local tools[] turns:
            assert_eq!(
                resolve_reasoning_effort_action(
                    None,
                    None,
                    false,
                    false,
                    true,
                    None,
                    false,
                    false,
                    model,
                    "http://127.0.0.1:8895/v1",
                ),
                Some(EffortThrottleAction::Injected("low")),
                "T16 must auto-fill omitted effort to low on local {model}"
            );
            // T16 MUST NOT overwrite explicit caller effort when `--force-effort` is unset!
            assert_eq!(
                resolve_reasoning_effort_action(
                    None,
                    None,
                    false,
                    false,
                    true,
                    Some("high"),
                    false,
                    false,
                    model,
                    "http://127.0.0.1:8895/v1",
                ),
                None,
                "T16 must preserve explicit caller high effort on {model}"
            );
        }

        // `--force-effort medium` on Mistral-5-Nano clamps cleanly to Forced("high"), never "medium".
        assert_eq!(
            resolve_reasoning_effort_action(
                None,
                Some("medium"),
                true,
                false,
                true,
                None,
                false,
                false,
                "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "http://127.0.0.1:8895/v1",
            ),
            Some(EffortThrottleAction::Forced("high"))
        );
        // `--escalate-on-fail` escalates `low -> high` on Mistral-5-Nano!
        assert_eq!(
            resolve_reasoning_effort_action(
                None,
                Some("low"),
                true,
                true,
                true,
                None,
                false,
                false,
                "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                "http://127.0.0.1:8895/v1",
            ),
            Some(EffortThrottleAction::EscalatedHigh)
        );
    }
}
