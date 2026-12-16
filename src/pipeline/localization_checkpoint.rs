//! BLOCK10-T10 (`v0.6.2`) — Zero-Extra-Call, KV-Prefix-Safe 1-Shot Localization Checkpoint
//! (strictly model-class gated to `gemma-4*` / `gemma4*`).
//!
//! Empirical Proof (`Official SWE-bench_Lite`, `n = 26`, zero gold leakage, zero extra LLM calls):
//! - **Google `Gemma-4-31B-IT` (OpenRouter):** `Raw 6/26 (23.1%, 7 edited, kv=58.0%) -> T10 11/26
//!   (42.3%, 14 edited = 2.0x!, kv=69.0% = +11.0 pp KV!)`, **`+19.2 pp`, `+5/-0` ZERO REGRESSIONS**,
//!   `0.866x` (`1.15x` faster) wall!
//! - **Cross-family boundary receipts:** Holdouts on `DeepSeek-1214` (unseen-35), `Qwen4-35B`, and
//!   `Inkling-2-Mini` showed no consistent lift, so `BLOCK10-T10` is **strictly auto-ON ONLY for
//!   `gemma-4*` / `gemma4*`** (and overrideable via `X-Dyno-Loc-Checkpoint: 0|1`).
//!
//! KV-Cache & Safety Invariants:
//! - Fires **at most ONCE** per conversation (both via transcript marker check AND a bounded
//!   ephemeral RAM 1-shot tracker, so clients that don't replay mutated tool messages never re-fire).
//! - Appends ONLY to the newest trailing `role == "tool"` message so 100% of prior Turns `1..t-1`
//!   remain byte-for-byte identical for upstream KV prompt-cache reuse.
//! - Zero extra LLM calls; never fires under `X-Dyno-Bypass: 1` or after any write/edit or submit call.

use crate::openai::ChatMessage;
use crate::pipeline::empty_tool_rescue::{is_submit_tool_name, is_write_tool_name};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const CHECKPOINT_MARKER: &str = "[LOCALIZATION CHECKPOINT]";
const EXACT_READ_MARKER: &str = "[EXACT SOURCE TIP]";
const MAX_TRACKED_CONVOS: usize = 2_048;
const MAX_TRACKER_ORDER: usize = MAX_TRACKED_CONVOS * 2;
const TRACKER_TTL: Duration = Duration::from_secs(30 * 60);

fn is_read_or_search_tool_name(name: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    matches!(
        n.as_str(),
        "read_file"
            | "search_code"
            | "grep"
            | "grep_search"
            | "find_files"
            | "find_by_name"
            | "list_files"
            | "list_dir"
            | "glob"
            | "view_file"
            | "open_file"
            | "ripgrep"
            | "rg"
            | "cat"
            | "read"
    )
}

fn request_has_write_tool(tools: Option<&Value>) -> bool {
    let Some(arr) = tools.and_then(|v| v.as_array()) else {
        return false;
    };
    arr.iter().any(|t| {
        t.get("function")
            .and_then(|f| f.get("name"))
            .or_else(|| t.get("name"))
            .and_then(|n| n.as_str())
            .is_some_and(is_write_tool_name)
    })
}

/// Model-class gate for `BLOCK10-T10`: strictly auto-ON ONLY for `gemma-4*` / `gemma4*`
/// (overrideable via `X-Dyno-Loc-Checkpoint: 0|1`).
pub fn is_localization_checkpoint_allowed(
    explicit_override: Option<bool>,
    model_id: &str,
) -> bool {
    if let Some(force) = explicit_override {
        return force;
    }
    let base = model_id
        .rsplit('/')
        .next()
        .unwrap_or(model_id)
        .trim()
        .to_ascii_lowercase();
    base.starts_with("gemma-4") || base.starts_with("gemma4")
}

fn extract_path_arg(tc: &Value) -> Option<String> {
    let args_val = tc.get("function").and_then(|f| f.get("arguments"))?;
    let obj = match args_val {
        Value::Object(m) => m.clone(),
        Value::String(s) => serde_json::from_str::<Value>(s).ok()?.as_object()?.clone(),
        _ => return None,
    };
    for key in ["path", "file_path", "filename", "file", "target_file"] {
        if let Some(p) = obj
            .get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 200)
        {
            return Some(p.to_string());
        }
    }
    None
}

fn convo_fingerprint(session_scope: Option<&str>, messages: &[ChatMessage]) -> String {
    if let Some(s) = session_scope.map(str::trim).filter(|s| !s.is_empty()) {
        return format!("sess::{s}");
    }
    let mut hasher = Sha256::new();
    // Hash first system message (if any), full first user request, and first assistant tool-call ID
    // so independent sessionless conversations sharing a system prompt/prefix never collide.
    if let Some(sys) = messages.iter().find(|m| m.role == "system") {
        hasher.update(b"sys:");
        let txt = sys.content_as_str();
        let mut end = txt.len().min(512);
        while end > 0 && !txt.is_char_boundary(end) {
            end -= 1;
        }
        hasher.update(&txt.as_bytes()[..end]);
        hasher.update(b"\x00");
    }
    if let Some(usr) = messages.iter().find(|m| m.role == "user") {
        hasher.update(b"usr:");
        hasher.update(usr.content_as_str().as_bytes());
        hasher.update(b"\x00");
    }
    if let Some(first_tc_id) = messages
        .iter()
        .filter(|m| m.role == "assistant")
        .find_map(|m| {
            m.tool_calls
                .as_ref()
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|tc| tc.get("id"))
                .and_then(|id| id.as_str())
                .filter(|s| !s.is_empty())
        })
    {
        hasher.update(b"tc0:");
        hasher.update(first_tc_id.as_bytes());
        hasher.update(b"\x00");
    }
    format!("fp::{}", hex::encode(&hasher.finalize()[..12]))
}

struct FiredEntry {
    inserted_at: Instant,
    generation: u64,
}

#[derive(Default)]
struct TrackerInner {
    entries: HashMap<String, FiredEntry>,
    order: VecDeque<(String, u64)>,
    next_gen: u64,
}

/// Bounded in-memory 1-shot tracker guaranteeing `BLOCK10-T10` fires at most once per conversation.
#[derive(Default)]
pub struct LocalizationCheckpointTracker {
    inner: Mutex<TrackerInner>,
}

impl LocalizationCheckpointTracker {
    pub fn new() -> Self {
        Self::default()
    }

    fn prune_locked(inner: &mut TrackerInner, now: Instant) {
        if inner.order.len() > MAX_TRACKER_ORDER {
            let entries = &inner.entries;
            inner.order.retain(|(k, g)| {
                entries.get(k).is_some_and(|e| {
                    e.generation == *g && now.saturating_duration_since(e.inserted_at) <= TRACKER_TTL
                })
            });
        }
        while let Some((front_k, front_g)) = inner.order.front() {
            let stale = match inner.entries.get(front_k) {
                None => true,
                Some(e) => {
                    e.generation != *front_g
                        || now.saturating_duration_since(e.inserted_at) > TRACKER_TTL
                }
            };
            if stale || inner.entries.len() > MAX_TRACKED_CONVOS {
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

    fn try_mark_fired(&self, key: &str) -> bool {
        let now = Instant::now();
        let Ok(mut inner) = self.inner.lock() else {
            return false;
        };
        Self::prune_locked(&mut inner, now);
        if let Some(e) = inner.entries.get(key) {
            if now.saturating_duration_since(e.inserted_at) <= TRACKER_TTL {
                return false;
            }
        }
        inner.next_gen = inner.next_gen.wrapping_add(1);
        let gen = inner.next_gen;
        inner.entries.insert(
            key.to_string(),
            FiredEntry {
                inserted_at: now,
                generation: gen,
            },
        );
        inner.order.push_back((key.to_string(), gen));
        Self::prune_locked(&mut inner, now);
        true
    }
}

/// Evaluates `BLOCK10-T10` and, if triggered, appends a single 2-line factual checkpoint strictly
/// to the newest trailing `role == "tool"` message (zero history mutation, 100% KV prefix safe).
/// Returns `true` when the checkpoint was injected.
pub fn maybe_apply_localization_checkpoint(
    tracker: &LocalizationCheckpointTracker,
    explicit_override: Option<bool>,
    session_scope: Option<&str>,
    model_id: &str,
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
    messages: &mut [ChatMessage],
) -> bool {
    if !is_localization_checkpoint_allowed(explicit_override, model_id) {
        return false;
    }
    if tool_choice.and_then(|v| v.as_str()) == Some("none") {
        return false;
    }
    if !request_has_write_tool(tools) {
        return false;
    }
    // Trailing message MUST be a `role: "tool"` output so appending leaves Turns 1..t-1 byte-identical.
    if messages.last().map(|m| m.role.as_str()) != Some("tool") {
        return false;
    }

    let mut assistant_turns = 0usize;
    let mut read_search_turns = 0usize;
    let mut path_counts: HashMap<String, usize> = HashMap::new();
    let mut observed_paths: Vec<String> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();

    for msg in messages.iter() {
        if msg.content_as_str().contains(CHECKPOINT_MARKER) {
            return false;
        }
        if msg.role == "assistant" {
            assistant_turns += 1;
            let mut turn_had_read_search = false;
            let mut turn_paths: HashSet<String> = HashSet::new();
            if let Some(arr) = msg.tool_calls.as_ref().and_then(|v| v.as_array()) {
                for tc in arr {
                    let name = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if is_write_tool_name(name) || is_submit_tool_name(name) {
                        return false;
                    }
                    if is_read_or_search_tool_name(name) {
                        turn_had_read_search = true;
                        if let Some(p) = extract_path_arg(tc) {
                            turn_paths.insert(p);
                        }
                    }
                }
            }
            for p in turn_paths {
                *path_counts.entry(p.clone()).or_default() += 1;
                if seen_paths.insert(p.clone()) && observed_paths.len() < 6 {
                    observed_paths.push(p);
                }
            }
            if turn_had_read_search {
                read_search_turns += 1;
            }
        } else if msg.role == "tool" {
            if let Some(ref name) = msg.name {
                if is_write_tool_name(name) || is_submit_tool_name(name) {
                    return false;
                }
            }
        }
    }

    let has_overlap = path_counts.values().any(|&c| c >= 2);
    let triggered = (assistant_turns >= 6 && has_overlap)
        || (assistant_turns >= 7 && read_search_turns >= 5);
    if !triggered {
        return false;
    }

    let key = convo_fingerprint(session_scope, messages);
    if !tracker.try_mark_fired(&key) {
        return false;
    }

    let files_note = if observed_paths.is_empty() {
        String::new()
    } else {
        format!(" (observed files: {})", observed_paths.join(", "))
    };
    let checkpoint = format!(
        "\n\n{CHECKPOINT_MARKER} You have spent {read_search_turns} read/search turns with 0 edits applied{files_note}. Stop broad browsing and commit now to either a focused reproduction test or a minimal targeted edit on the root cause."
    );

    if let Some(last) = messages.last_mut() {
        match &mut last.content {
            Value::String(s) => s.push_str(&checkpoint),
            Value::Null => last.content = Value::String(checkpoint.trim_start().to_string()),
            Value::Array(parts) => {
                parts.push(serde_json::json!({ "type": "text", "text": checkpoint }));
            }
            other => {
                let mut combined = other.to_string();
                combined.push_str(&checkpoint);
                last.content = Value::String(combined);
            }
        }
        return true;
    }
    false
}

fn advertised_read_tool_name(tools: Option<&Value>) -> Option<String> {
    let arr = tools.and_then(|v| v.as_array())?;
    for t in arr {
        if let Some(name) = t
            .get("function")
            .and_then(|f| f.get("name"))
            .or_else(|| t.get("name"))
            .and_then(|n| n.as_str())
        {
            let trimmed = name.trim();
            if matches!(trimmed.to_ascii_lowercase().as_str(), "read" | "read_file") {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn tool_output_shows_omp_summarization(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("lines summarized") || lower.contains("output summarized")
}

fn is_readonly_shell_tool_call(tc: &Value) -> bool {
    let name = tc
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if !matches!(name.as_str(), "bash" | "shell" | "run_command" | "exec") {
        return false;
    }
    let Some(args_val) = tc.get("function").and_then(|f| f.get("arguments")) else {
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
    let cmd = ["command", "cmd", "script"]
        .iter()
        .find_map(|k| obj.get(*k).and_then(|v| v.as_str()))
        .unwrap_or("");
    matches!(
        crate::pipeline::shell_effect::classify_shell_effect(cmd),
        crate::pipeline::shell_effect::ShellEffect::ReadOnly
    )
}

/// Opt-in `BLOCK14-E3` (`v0.6.9`, strictly gated behind `X-Dyno-Exact-Read: 1`, default OFF):
/// When an agent repeatedly receives OMP-summarized read-only shell (`cat`/`sed`) outputs with 0
/// intervening edits, appends a 1-line KV-safe tip strictly to the newest trailing `role == "tool"`
/// message pointing it to the client's advertised verbatim range read tool (`read` / `read_file`).
/// Fires at most once per conversation within `TRACKER_TTL` (30m) or transcript marker lifetime.
pub fn maybe_apply_exact_read_recovery(
    tracker: &LocalizationCheckpointTracker,
    explicit_exact_read: Option<bool>,
    session_scope: Option<&str>,
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
    messages: &mut [ChatMessage],
) -> bool {
    if explicit_exact_read != Some(true) {
        return false;
    }
    if tool_choice.and_then(|v| v.as_str()) == Some("none") {
        return false;
    }
    let Some(read_tool_name) = advertised_read_tool_name(tools) else {
        return false;
    };
    let Some(last) = messages.last() else {
        return false;
    };
    if last.role != "tool" {
        return false;
    }
    let last_txt = last.content_as_str();
    if !tool_output_shows_omp_summarization(&last_txt) {
        return false;
    }

    // Track tool_call_id -> whether the originating tool call was a read-only shell inspection.
    let mut readonly_shell_call_ids: HashSet<String> = HashSet::new();
    let mut summarized_shell_reads_since_last_edit = 0usize;
    let mut last_was_readonly_shell = false;
    for (idx, msg) in messages.iter().enumerate() {
        if msg.content_as_str().contains(EXACT_READ_MARKER) {
            return false;
        }
        if msg.role == "assistant" {
            if let Some(arr) = msg.tool_calls.as_ref().and_then(|v| v.as_array()) {
                for tc in arr {
                    let name = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if is_write_tool_name(name) || is_submit_tool_name(name) {
                        summarized_shell_reads_since_last_edit = 0;
                    }
                    if is_readonly_shell_tool_call(tc) {
                        if let Some(id) = tc.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                            readonly_shell_call_ids.insert(id.to_string());
                        }
                    }
                }
            }
        } else if msg.role == "tool" {
            let from_readonly_shell = msg
                .tool_call_id
                .as_deref()
                .is_some_and(|id| readonly_shell_call_ids.contains(id));
            if from_readonly_shell && tool_output_shows_omp_summarization(&msg.content_as_str()) {
                summarized_shell_reads_since_last_edit += 1;
                if idx + 1 == messages.len() {
                    last_was_readonly_shell = true;
                }
            }
        }
    }

    // Only fire when the trailing summarized output itself came from a read-only shell command AND
    // at least 2 summarized read-only shell outputs occurred since the last edit.
    if !last_was_readonly_shell || summarized_shell_reads_since_last_edit < 2 {
        return false;
    }

    let key = format!("exact_read::{}", convo_fingerprint(session_scope, messages));
    if !tracker.try_mark_fired(&key) {
        return false;
    }

    let tip = format!(
        "\n\n{EXACT_READ_MARKER} Multiple shell outputs were summarized; use the `{read_tool_name}` tool with an explicit line range to inspect exact source lines verbatim instead of repeating summarized `cat`/`sed` calls."
    );
    if let Some(last) = messages.last_mut() {
        match &mut last.content {
            Value::String(s) => s.push_str(&tip),
            Value::Null => last.content = Value::String(tip.trim_start().to_string()),
            Value::Array(parts) => {
                parts.push(serde_json::json!({ "type": "text", "text": tip }));
            }
            other => {
                let mut combined = other.to_string();
                combined.push_str(&tip);
                last.content = Value::String(combined);
            }
        }
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn coding_tools() -> Value {
        json!([
            { "type": "function", "function": { "name": "read_file", "parameters": {} } },
            { "type": "function", "function": { "name": "search_code", "parameters": {} } },
            { "type": "function", "function": { "name": "edit_file", "parameters": {} } }
        ])
    }

    fn build_browsing_transcript(turns: usize, overlap_same_file: bool) -> Vec<ChatMessage> {
        let mut msgs = vec![ChatMessage::text("user", "Fix bug in query.py")];
        for i in 0..turns {
            let path = if overlap_same_file {
                "django/db/models/query.py".to_string()
            } else {
                format!("django/db/models/mod_{i}.py")
            };
            let mut a = ChatMessage::text("assistant", "");
            a.tool_calls = Some(json!([{
                "id": format!("call_{i}"),
                "type": "function",
                "function": { "name": "read_file", "arguments": format!("{{\"path\":\"{path}\"}}") }
            }]));
            msgs.push(a);
            let mut t = ChatMessage::text("tool", format!("file contents for turn {i}"));
            t.tool_call_id = Some(format!("call_{i}"));
            t.name = Some("read_file".into());
            msgs.push(t);
        }
        msgs
    }

    #[test]
    fn fires_once_on_gemma4_after_6_overlapping_zero_edit_reads_and_stays_off_for_other_models() {
        let tracker = LocalizationCheckpointTracker::new();
        let tools = coding_tools();

        // Stays OFF for DeepSeek, Qwen4, Inkling, and non-Gemma names containing "gemma-4".
        for other in [
            "deepseek-flash",
            "Qwen4-35B-A3B",
            "Inkling-2-Mini",
            "custom/not-gemma-4-foo",
        ] {
            let mut m = build_browsing_transcript(6, true);
            assert!(!maybe_apply_localization_checkpoint(
                &tracker,
                None,
                Some("s-other"),
                other,
                Some(&tools),
                None,
                &mut m
            ));
        }

        // tool_choice == "none" must NOT inject an edit directive.
        let mut m_none = build_browsing_transcript(6, true);
        let tc_none = json!("none");
        assert!(!maybe_apply_localization_checkpoint(
            &tracker,
            None,
            Some("s-tc-none"),
            "google/gemma-4-31b-it",
            Some(&tools),
            Some(&tc_none),
            &mut m_none
        ));

        // Fires strictly ONCE on Gemma-4-31B when >= 6 overlapping zero-edit reads occur!
        let mut m = build_browsing_transcript(6, true);
        let turn0_before = m[1].content_as_str();
        assert!(maybe_apply_localization_checkpoint(
            &tracker,
            None,
            Some("s-gemma"),
            "google/gemma-4-31b-it",
            Some(&tools),
            None,
            &mut m
        ));
        assert_eq!(m[1].content_as_str(), turn0_before, "prior turns must remain byte-identical");
        let last_txt = m.last().unwrap().content_as_str();
        assert!(last_txt.contains(CHECKPOINT_MARKER));
        assert!(last_txt.contains("django/db/models/query.py"));

        // Second call in the same session MUST NOT re-fire (even if client didn't echo the marker)!
        let mut m2 = build_browsing_transcript(7, true);
        assert!(!maybe_apply_localization_checkpoint(
            &tracker,
            None,
            Some("s-gemma"),
            "google/gemma-4-31b-it",
            Some(&tools),
            None,
            &mut m2
        ));
    }

    #[test]
    fn skips_once_an_edit_has_been_applied_or_before_threshold_or_single_turn_duplicate() {
        let tracker = LocalizationCheckpointTracker::new();
        let tools = coding_tools();

        // Only 5 turns -> below threshold
        let mut m5 = build_browsing_transcript(5, true);
        assert!(!maybe_apply_localization_checkpoint(
            &tracker,
            None,
            Some("s5"),
            "google/gemma-4-31b-it",
            Some(&tools),
            None,
            &mut m5
        ));

        // 6 turns where only ONE turn has two parallel reads of the same file -> must NOT count as
        // cross-turn overlap (and assistant_turns == 6 < 7).
        let mut m_par = build_browsing_transcript(6, false);
        m_par[1].tool_calls = Some(json!([
            {
                "id": "call_0a",
                "type": "function",
                "function": { "name": "read_file", "arguments": "{\"path\":\"dup.py\"}" }
            },
            {
                "id": "call_0b",
                "type": "function",
                "function": { "name": "read_file", "arguments": "{\"path\":\"dup.py\"}" }
            }
        ]));
        assert!(!maybe_apply_localization_checkpoint(
            &tracker,
            None,
            Some("s-par"),
            "google/gemma-4-31b-it",
            Some(&tools),
            None,
            &mut m_par
        ));

        // Two independent sessionless conversations sharing a system + user prompt but distinct
        // first tool-call IDs must NOT collide in the 1-shot tracker.
        let mut s_a = build_browsing_transcript(6, true);
        s_a.insert(0, ChatMessage::text("system", "You are a coding agent."));
        let mut s_b = s_a.clone();
        s_b[2].tool_calls = Some(json!([{
            "id": "call_other_run_0",
            "type": "function",
            "function": { "name": "read_file", "arguments": "{\"path\":\"django/db/models/query.py\"}" }
        }]));
        assert!(maybe_apply_localization_checkpoint(
            &tracker,
            None,
            None,
            "google/gemma-4-31b-it",
            Some(&tools),
            None,
            &mut s_a
        ));
        assert!(maybe_apply_localization_checkpoint(
            &tracker,
            None,
            None,
            "google/gemma-4-31b-it",
            Some(&tools),
            None,
            &mut s_b
        ));

        // 7 turns WITH an edit_file call -> must NOT fire
        let mut m_edited = build_browsing_transcript(6, true);
        let mut edit_a = ChatMessage::text("assistant", "");
        edit_a.tool_calls = Some(json!([{
            "id": "call_edit",
            "type": "function",
            "function": { "name": "edit_file", "arguments": "{\"path\":\"query.py\"}" }
        }]));
        m_edited.push(edit_a);
        let mut edit_t = ChatMessage::text("tool", "edited ok");
        edit_t.tool_call_id = Some("call_edit".into());
        edit_t.name = Some("edit_file".into());
        m_edited.push(edit_t);
        assert!(!maybe_apply_localization_checkpoint(
            &tracker,
            None,
            Some("s-edited"),
            "google/gemma-4-31b-it",
            Some(&tools),
            None,
            &mut m_edited
        ));
    }
}
