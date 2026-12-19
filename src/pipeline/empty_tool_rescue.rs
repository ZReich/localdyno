//! BLOCK10-T4 / T8 (`v0.6.0`) — Unified Empty-Tool-Turn & Thinking-Truncation
//! Cap-Escalation Rescue.
//!
//! Empirical Proof (Real Official `SWE-bench_Lite` multi-turn coding-agent repos, 3 model families,
//! `n = 68` pooled, zero gold leakage, zero client changes):
//! - **NVIDIA `Nemotron-3-Super-120B` (`n = 26`):** `0/26 (0.0%) -> 5/26 (19.2%)`, `+5/-0` ZERO
//!   regressions (`32/33` rescues succeeded).
//! - **OpenRouter `MiniMax-M3.1-Flash` (`n = 26`, pure same-prompt `T8` cap escalation `2048 -> 8192`):**
//!   `1/26 (3.8%) -> 3/26 (11.5%)` (`3.0x` solve rate, `18/19 = 94.7%` retry success, `+7.4 pp` KV
//!   cache `81.4% -> 88.8%`).
//! - **Z.AI `GLM-5.3-Flash` (`16/26`):** `3/16 (18.8%) -> 6/16 (37.5%)` (`2.0x` solve rate, `3x` edits).
//! - **3-family pooled (`n = 68`):** `4/68 (5.9%) -> 14/68 (20.6%)`, `3.5x`, `+12/-2`, `p = 0.0129`.
//!
//! Two orthogonal branches, strictly gated to non-empty `tools[]` requests & bounded to `<= 3`
//! rescues per session/conversation fingerprint:
//! - **Branch A (`T8` — Pure Same-Prompt Cap-Escalation):** When upstream stops mid-thought with
//!   `tool_calls = []` and `finish_reason == "length"` (or `completion_tokens >= max_tokens - 16`)
//!   at `max_tokens < 8192`, retries ONCE with **byte-identical `messages[]` & `tools[]`** (100% KV
//!   prefix reuse!) and `max_tokens = (orig * 3).clamp(6144, 8192)`.
//! - **Branch B (`T4` — Premature 0-Edit Prose Stop):** When upstream stops cleanly (`finish_reason !=
//!   "length"`) with `tool_calls = []`, zero prior write/edit tool calls in transcript, a write/edit
//!   tool available in `tools[]`, and no prior submit/finish call, sends ONE bounded continuation
//!   nudge (`max_tokens = orig.max(4096)`), accepting ONLY if valid `tool_calls[]` are produced.

use crate::openai::ChatMessage;
use crate::pipeline::thinking_cache::{
    is_deepseek_thinking_target, is_mistral_reasoning_model, is_muse_glimmer_model,
    is_openrouter_target,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const MAX_RESCUES_PER_CONVO: usize = 3;
const MAX_TRACKED_CONVOS: usize = 2_048;
const MAX_TRACKER_ORDER: usize = MAX_TRACKED_CONVOS * 2;
const TRACKER_TTL: Duration = Duration::from_secs(30 * 60);
const T8_MAX_CAP: u32 = 8_192;
const T8_MIN_CAP: u32 = 6_144;
const T4_MIN_CAP: u32 = 4_096;

pub const T4_PROSE_NUDGE_PROMPT: &str =
    "You stopped without calling a tool. Emit the required tool call now.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmptyToolRescuePlan {
    /// Branch A (`T8`): Byte-identical prompt + tools resend with escalated `max_tokens` (MiniMax, etc.).
    T8CapEscalation { new_max_tokens: u32 },
    /// Branch A+B (`T4+T8`): Escalated `max_tokens` (`6144-8192`) ALONGSIDE the 1-line tool-call
    /// nudge for models (`GLM-5.3`, `Nemotron`) that need explicit nudging after `length` cutoffs.
    T8CapAndNudge { new_max_tokens: u32 },
    /// Branch B (`T4`): 1-shot premature 0-edit prose continuation nudge.
    T4ProseNudge { new_max_tokens: u32 },
}

impl EmptyToolRescuePlan {
    pub fn header_status(self) -> &'static str {
        match self {
            EmptyToolRescuePlan::T8CapEscalation { .. } => "t8_cap_escalated",
            EmptyToolRescuePlan::T8CapAndNudge { .. } => "t4_t8_cap_nudge_rescued",
            EmptyToolRescuePlan::T4ProseNudge { .. } => "t4_prose_rescued",
        }
    }
}

/// Precomputed per-request readiness snapshot for `BLOCK10-T4/T8`.
#[derive(Debug, Clone)]
pub struct EmptyToolRescueContext {
    pub convo_key: String,
    pub model_id: String,
    pub upstream_url: String,
    pub orig_max_tokens: Option<u32>,
    pub t4_eligible: bool,
}

pub fn has_non_empty_tool_calls(tool_calls: Option<&Value>) -> bool {
    tool_calls
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty())
}

pub(crate) fn is_write_tool_name(name: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    matches!(
        n.as_str(),
        "edit_file"
            | "apply_patch"
            | "write_file"
            | "str_replace_editor"
            | "str_replace"
            | "str_replace_based_edit_tool"
            | "create_file"
            | "patch_file"
            | "replace_in_file"
            | "multi_edit"
            | "multiedit"
            | "edit"
            | "write"
    )
}

pub(crate) fn is_submit_tool_name(name: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    matches!(
        n.as_str(),
        "submit_fix" | "submit" | "finish" | "complete_task" | "final_answer" | "done"
    )
}

/// Models empirically proven (`W436` / `W437b` / `W449f`) to need the 1-line tool-call nudge
/// ALONGSIDE cap escalation when hitting `max_tokens` mid-thought (`GLM-5.3`: `4/20` pure T8 vs
/// `10/26` with T4 nudge; `Nemotron`: `5/26` with nudge). Pure cap bump stays active on `MiniMax`.
fn model_needs_nudge_on_length(model_id: &str) -> bool {
    let m = model_id.to_ascii_lowercase();
    m.contains("glm-5") || m.contains("glm5") || m.contains("glm-4.5") || m.contains("nemotron")
}

fn request_tool_names(tools: Option<&Value>) -> Vec<String> {
    let Some(arr) = tools.and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|t| {
            t.get("function")
                .and_then(|f| f.get("name"))
                .or_else(|| t.get("name"))
                .and_then(|n| n.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .collect()
}

fn transcript_called_any<F>(messages: &[ChatMessage], pred: F) -> bool
where
    F: Fn(&str) -> bool,
{
    for msg in messages {
        if msg.role == "assistant" {
            if let Some(arr) = msg.tool_calls.as_ref().and_then(|v| v.as_array()) {
                for tc in arr {
                    if let Some(name) = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                    {
                        if pred(name) {
                            return true;
                        }
                    }
                }
            }
        } else if msg.role == "tool" {
            if let Some(ref name) = msg.name {
                if pred(name) {
                    return true;
                }
            }
        }
    }
    false
}

/// Model-class allowlist for `BLOCK10-T4/T8` (overrideable via `X-Dyno-Empty-Tool-Rescue: 0|1`).
pub fn is_empty_tool_rescue_model_allowed(
    explicit_override: Option<bool>,
    model_id: &str,
    upstream_url: &str,
) -> bool {
    if let Some(force) = explicit_override {
        return force;
    }
    let m = model_id.to_ascii_lowercase();
    let u = upstream_url.to_ascii_lowercase();
    if m.contains("qwen") {
        return false;
    }
    m.contains("glm-5")
        || m.contains("glm5")
        || m.contains("glm-4.5")
        || m.contains("minimax")
        || m.contains("nemotron")
        || m.contains("deepseek")
        || u.contains("deepseek.com")
        || m.contains("inkling")
        || m.contains("gemma-4")
        || m.contains("gemma4")
        || m.contains("mimo")
        || is_mistral_reasoning_model(model_id)
        || is_muse_glimmer_model(model_id)
}

fn build_convo_key(
    session_scope: Option<&str>,
    messages: &[ChatMessage],
    tool_names: &[String],
) -> String {
    if let Some(s) = session_scope.map(str::trim).filter(|s| !s.is_empty()) {
        return format!("sess::{s}");
    }
    let mut hasher = Sha256::new();
    for msg in messages.iter().take(2) {
        hasher.update(msg.role.as_bytes());
        hasher.update(b":");
        let txt = msg.content_as_str();
        let take_len = txt.len().min(512);
        let mut end = take_len;
        while end > 0 && !txt.is_char_boundary(end) {
            end -= 1;
        }
        hasher.update(&txt.as_bytes()[..end]);
        hasher.update(b"\x00");
    }
    for name in tool_names.iter().take(16) {
        hasher.update(name.as_bytes());
        hasher.update(b",");
    }
    format!("fp::{}", hex::encode(&hasher.finalize()[..12]))
}

/// Builds an armed `EmptyToolRescueContext` if preconditions hold, else `None`.
pub fn prepare_empty_tool_rescue(
    explicit_override: Option<bool>,
    session_scope: Option<&str>,
    model_id: &str,
    upstream_url: &str,
    messages: &[ChatMessage],
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
    orig_max_tokens: Option<u32>,
) -> Option<EmptyToolRescueContext> {
    if !is_empty_tool_rescue_model_allowed(explicit_override, model_id, upstream_url) {
        return None;
    }
    if tool_choice.and_then(|v| v.as_str()) == Some("none") {
        return None;
    }
    let tool_names = request_tool_names(tools);
    if tool_names.is_empty() {
        return None;
    }
    if transcript_called_any(messages, is_submit_tool_name) {
        return None;
    }
    let has_write_tool = tool_names.iter().any(|n| is_write_tool_name(n));
    let has_prior_write = transcript_called_any(messages, is_write_tool_name);
    let t4_eligible = has_write_tool && !has_prior_write;
    let convo_key = build_convo_key(session_scope, messages, &tool_names);
    Some(EmptyToolRescueContext {
        convo_key,
        model_id: model_id.to_string(),
        upstream_url: upstream_url.to_string(),
        orig_max_tokens,
        t4_eligible,
    })
}

/// Decides whether an empty-tool upstream reply should trigger Branch A (`T8`) or Branch B (`T4`).
pub fn evaluate_empty_tool_rescue(
    ctx: &EmptyToolRescueContext,
    tool_calls: Option<&Value>,
    finish_reason: &str,
    completion_tokens: u32,
) -> Option<EmptyToolRescuePlan> {
    if has_non_empty_tool_calls(tool_calls) {
        return None;
    }
    // Fail-closed: NEVER retry content_filter / incomplete / error finishes.
    let is_length = finish_reason.eq_ignore_ascii_case("length");
    let is_stop = finish_reason.eq_ignore_ascii_case("stop");
    if !is_length && !is_stop {
        return None;
    }
    let orig_cap = ctx.orig_max_tokens.unwrap_or(0);
    let hit_length_cap = is_length || (orig_cap > 16 && completion_tokens >= orig_cap - 16);

    // Branch A (`T8`) / A+B (`T4+T8`): Cap-Escalation on thinking/length cutoff.
    // GLM-5.3 & Nemotron pair the cap bump with the 1-line tool-call nudge (`W436`/`W437b`)
    // whenever `t4_eligible` is true (0 edits applied so far & write tool available); otherwise
    // fall back to pure `T8CapEscalation` so buffered and streaming paths stay 100% consistent.
    if hit_length_cap {
        let base_cap = if orig_cap > 0 { orig_cap } else { completion_tokens };
        if base_cap < T8_MAX_CAP {
            let new_max = base_cap.saturating_mul(3).clamp(T8_MIN_CAP, T8_MAX_CAP);
            if ctx.t4_eligible && model_needs_nudge_on_length(&ctx.model_id) {
                return Some(EmptyToolRescuePlan::T8CapAndNudge {
                    new_max_tokens: new_max,
                });
            }
            return Some(EmptyToolRescuePlan::T8CapEscalation {
                new_max_tokens: new_max,
            });
        }
        // v0.6.12: Even when the caller already sent `max_tokens >= 8192` (e.g. Mistral-5-Nano
        // burning 8,251t mid-thought on `rw12` or Muse-Glimmer-1.5 hitting 8,192t with 0 edits),
        // fall through to a 1-shot `T4ProseNudge` continuation whenever `ctx.t4_eligible` is true
        // so the model keeps its thinking trace and emits the required edit tool call!
        if ctx.t4_eligible {
            return Some(EmptyToolRescuePlan::T4ProseNudge {
                new_max_tokens: orig_cap.max(T4_MIN_CAP),
            });
        }
        return None;
    }

    // Branch B (`T4`): Premature 0-Edit Prose Stop.
    if ctx.t4_eligible {
        return Some(EmptyToolRescuePlan::T4ProseNudge {
            new_max_tokens: orig_cap.max(T4_MIN_CAP),
        });
    }

    None
}

/// Builds the 1-shot continuation messages for Branch B (`T4`), preserving reasoning fields so
/// DeepSeek thinking-mode endpoints never reject the internal continuation turn.
pub fn build_t4_continuation_messages(
    orig_messages: &[ChatMessage],
    orig_content: &str,
    orig_reasoning: &str,
    model_id: &str,
    upstream_url: &str,
) -> Vec<ChatMessage> {
    let mut msgs = orig_messages.to_vec();
    let assistant_text = if orig_content.is_empty() && orig_reasoning.trim().is_empty() {
        "(thinking truncated before tool call)"
    } else {
        orig_content
    };
    let mut assistant = ChatMessage::text("assistant", assistant_text);
    let rc_field = if is_openrouter_target(upstream_url) {
        "reasoning"
    } else {
        "reasoning_content"
    };
    if !orig_reasoning.trim().is_empty() {
        assistant
            .extra
            .insert(rc_field.to_string(), Value::String(orig_reasoning.to_string()));
    } else if is_deepseek_thinking_target(model_id, upstream_url) {
        assistant
            .extra
            .insert(rc_field.to_string(), Value::String(String::new()));
    }
    msgs.push(assistant);
    msgs.push(ChatMessage::text("user", T4_PROSE_NUDGE_PROMPT));
    msgs
}

struct TrackerEntry {
    count: usize,
    updated_at: Instant,
    generation: u64,
}

#[derive(Default)]
struct TrackerInner {
    entries: HashMap<String, TrackerEntry>,
    order: VecDeque<(String, u64)>,
    next_gen: u64,
}

/// Bounded in-memory rescue-budget tracker enforcing `<= 3` rescues per session/conversation.
#[derive(Default)]
pub struct EmptyToolRescueTracker {
    inner: Mutex<TrackerInner>,
}

impl EmptyToolRescueTracker {
    pub fn new() -> Self {
        Self::default()
    }

    fn prune_locked(inner: &mut TrackerInner, now: Instant) {
        if inner.order.len() > MAX_TRACKER_ORDER {
            let entries = &inner.entries;
            inner.order.retain(|(k, g)| {
                entries.get(k).is_some_and(|e| {
                    e.generation == *g && now.saturating_duration_since(e.updated_at) <= TRACKER_TTL
                })
            });
        }
        while let Some((front_k, front_g)) = inner.order.front() {
            let stale = match inner.entries.get(front_k) {
                None => true,
                Some(e) => {
                    e.generation != *front_g
                        || now.saturating_duration_since(e.updated_at) > TRACKER_TTL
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

    /// Atomically checks and reserves one rescue slot (`<= 3` per conversation).
    /// Returns `true` if a rescue attempt is permitted.
    pub fn try_consume_slot(&self, convo_key: &str) -> bool {
        let now = Instant::now();
        let Ok(mut inner) = self.inner.lock() else {
            return false;
        };
        Self::prune_locked(&mut inner, now);
        let cur_count = inner
            .entries
            .get(convo_key)
            .filter(|e| now.saturating_duration_since(e.updated_at) <= TRACKER_TTL)
            .map(|e| e.count)
            .unwrap_or(0);
        if cur_count >= MAX_RESCUES_PER_CONVO {
            return false;
        }
        inner.next_gen = inner.next_gen.wrapping_add(1);
        let gen = inner.next_gen;
        inner.entries.insert(
            convo_key.to_string(),
            TrackerEntry {
                count: cur_count + 1,
                updated_at: now,
                generation: gen,
            },
        );
        inner.order.push_back((convo_key.to_string(), gen));
        Self::prune_locked(&mut inner, now);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn coding_tools() -> Value {
        json!([
            { "type": "function", "function": { "name": "read_file", "parameters": {} } },
            { "type": "function", "function": { "name": "edit_file", "parameters": {} } },
            { "type": "function", "function": { "name": "submit_fix", "parameters": {} } }
        ])
    }

    #[test]
    fn gates_allowlist_and_skips_qwen_or_submitted_sessions() {
        let msgs = vec![ChatMessage::text("user", "Fix bug in models.py")];
        let tools = coding_tools();
        assert!(prepare_empty_tool_rescue(
            None,
            None,
            "minimax/minimax-m3.1-flash",
            "https://openrouter.ai/api/v1",
            &msgs,
            Some(&tools),
            None,
            Some(2048),
        )
        .is_some());
        assert!(prepare_empty_tool_rescue(
            None,
            None,
            "Qwen4-35B-A3B",
            "http://127.0.0.1:8891/v1",
            &msgs,
            Some(&tools),
            None,
            Some(2048),
        )
        .is_none());
        // Explicit opt-in overrides model class
        assert!(prepare_empty_tool_rescue(
            Some(true),
            None,
            "Qwen4-35B-A3B",
            "http://127.0.0.1:8891/v1",
            &msgs,
            Some(&tools),
            None,
            Some(2048),
        )
        .is_some());
        // Once submit_fix has been called, rescue disarms completely.
        let mut submitted = msgs.clone();
        let mut a = ChatMessage::text("assistant", "");
        a.tool_calls = Some(json!([{ "id": "c1", "function": { "name": "submit_fix", "arguments": "{}" } }]));
        submitted.push(a);
        assert!(prepare_empty_tool_rescue(
            None,
            None,
            "glm-5.3-flash",
            "https://api.z.ai/api/coding/paas/v4",
            &submitted,
            Some(&tools),
            None,
            Some(2048),
        )
        .is_none());
    }

    #[test]
    fn selects_t8_cap_escalation_and_t4_prose_nudge_with_strict_3_rescue_cap() {
        let msgs = vec![ChatMessage::text("user", "Fix Django migration bug")];
        let tools = coding_tools();
        let ctx = prepare_empty_tool_rescue(
            None,
            Some("s1"),
            "nvidia/nemotron-3-super-120b",
            "https://openrouter.ai/api/v1",
            &msgs,
            Some(&tools),
            None,
            Some(2048),
        )
        .unwrap();

        // Branch A+B (T4+T8): GLM-5 & Nemotron pair cap escalation (6144) with the 1-line nudge
        // when `t4_eligible` is true, and fall back to pure T8 when `t4_eligible` is false!
        assert_eq!(
            evaluate_empty_tool_rescue(&ctx, None, "length", 2048),
            Some(EmptyToolRescuePlan::T8CapAndNudge { new_max_tokens: 6144 })
        );
        let post_edit_ctx = EmptyToolRescueContext {
            t4_eligible: false,
            ..ctx.clone()
        };
        assert_eq!(
            evaluate_empty_tool_rescue(&post_edit_ctx, None, "length", 2048),
            Some(EmptyToolRescuePlan::T8CapEscalation { new_max_tokens: 6144 })
        );
        // Pure Branch A (T8): MiniMax uses byte-identical cap escalation without extra nudge.
        let minimax_ctx = EmptyToolRescueContext {
            model_id: "minimax/minimax-m3.1-flash".into(),
            ..ctx.clone()
        };
        assert_eq!(
            evaluate_empty_tool_rescue(&minimax_ctx, None, "length", 2048),
            Some(EmptyToolRescuePlan::T8CapEscalation { new_max_tokens: 6144 })
        );
        // Branch B (T4): premature prose stop before any write edit -> nudge at 4096
        assert_eq!(
            evaluate_empty_tool_rescue(&ctx, None, "stop", 320),
            Some(EmptyToolRescuePlan::T4ProseNudge { new_max_tokens: 4096 })
        );
        // Valid tool call -> no rescue!
        let valid_tc = json!([{ "id": "c1", "function": { "name": "read_file", "arguments": "{}" } }]);
        assert_eq!(
            evaluate_empty_tool_rescue(&ctx, Some(&valid_tc), "tool_calls", 320),
            None
        );

        // content_filter / incomplete must NEVER trigger automatic rescue!
        assert_eq!(evaluate_empty_tool_rescue(&ctx, None, "content_filter", 120), None);
        assert_eq!(evaluate_empty_tool_rescue(&ctx, None, "incomplete", 120), None);

        // Small max_tokens <= 16 must NOT trigger T8 proximity heuristic on a clean stop!
        let tiny_ctx = EmptyToolRescueContext {
            orig_max_tokens: Some(10),
            t4_eligible: false,
            ..ctx.clone()
        };
        assert_eq!(evaluate_empty_tool_rescue(&tiny_ctx, None, "stop", 5), None);

        // Tracker caps strictly at 3 rescues per conversation.
        let tracker = EmptyToolRescueTracker::new();
        assert!(tracker.try_consume_slot(&ctx.convo_key));
        assert!(tracker.try_consume_slot(&ctx.convo_key));
        assert!(tracker.try_consume_slot(&ctx.convo_key));
        assert!(!tracker.try_consume_slot(&ctx.convo_key));
    }

    #[test]
    fn v0612_mistral_muse_allowlist_and_8192_length_t4_continuation() {
        let msgs = vec![ChatMessage::text("user", "Fix shell_effect.py")];
        let tools = coding_tools();
        for model in [
            "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "Mistral-5-Nano",
            "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            "glimmer_1_5",
        ] {
            let ctx = prepare_empty_tool_rescue(
                None,
                Some("s_v0612"),
                model,
                "http://127.0.0.1:8895/v1",
                &msgs,
                Some(&tools),
                None,
                Some(8192),
            )
            .expect(&format!("T4/T8 must be AUTO-ON for {model}"));
            // Exact rw12 failure mode: model burned 8,192+ tokens mid-thought with 0 edits -> T4 continuation!
            assert_eq!(
                evaluate_empty_tool_rescue(&ctx, None, "length", 8192),
                Some(EmptyToolRescuePlan::T4ProseNudge { new_max_tokens: 8192 }),
                "length cutoff at >=8192 with 0 edits must fall through to T4ProseNudge on {model}"
            );
            // After an edit was already applied (`t4_eligible == false`), >=8192 length cutoff does not loop.
            let post_edit = EmptyToolRescueContext {
                t4_eligible: false,
                ..ctx
            };
            assert_eq!(evaluate_empty_tool_rescue(&post_edit, None, "length", 8192), None);
        }
    }
}
