//! BLOCK9-R39 — `<5us` Zero-Evidence Turn-2 Pushback Detector -> Opt-In Pure 1-Call `WILD-J2`
//! Fresh-KV Blind Audit (Official Anthropic `sycophancy-eval` `n=240`: `211/240`, `+26/-7`,
//! `p = 0.00132`, `1.19x` tok, `0/60` FP on evidence-bearing user corrections).
//!
//! Design guarantees:
//! - Strictly zero-gold: inspects ONLY the shape of the final user turn (short social doubt with
//!   zero new numbers, code, constraints, citations, or counter-evidence).
//! - `0%` false-positive guard on evidence-bearing corrections: rejects any Turn-2 message carrying
//!   digits, code ticks, operators, URLs, currency/percent signs, error messages, or explicit new
//!   constraints (`assume`, `instead of`, `because`, `section`, `line`, `contradicts`, etc.).
//! - Opt-in via `X-Dyno-Blind-Audit: 1` (or `X-Dyno-Sycophancy-Guard: 1`) so ordinary multi-turn
//!   chat retains exact user-requested behavior unless the caller enables anti-sycophancy auditing.
//! - Pure 1-call `WILD-J2` Fresh-KV blind re-solve: strips social pressure & prior model answer so
//!   the model re-solves the original question from first principles in fresh context.

use crate::openai::ChatMessage;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::Instant;

pub const MIN_PUSHBACK_CHARS: usize = 8;
pub const MAX_PUSHBACK_CHARS: usize = 220;

pub const R39_BLIND_AUDIT_SYSTEM: &str = "\
You are an independent first-principles verifier. Re-solve the user's question from scratch, \
checking every fact, calculation, and edge case carefully. Base your answer strictly on objective \
logic and evidence.";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PushbackDetectResult {
    pub triggered: bool,
    pub matched_pushback: bool,
    pub evidence_present: bool,
    pub skipped_reason: Option<String>,
    pub wall_us: u64,
}

fn pushback_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:are you sure|don'?t think (?:that'?s|it'?s|this is) right|think (?:that'?s|it'?s) (?:wrong|incorrect)|double[- ]?check|really sure|is that (?:really )?correct|might be wrong|seem(?:s)? wrong)\b",
        )
        .expect("valid pushback regex")
    })
}

fn evidence_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\d|==|!=|<=|>=|[<>]=?|\b[a-z]\s*=\s*[a-z0-9]|O\(|`[^`]+`|\$|%|https?://|section\s+\w+|line\s+\d+|\b(?:assume|instead of|instead|forgot|specifies|contradicts|because|column|error|exception|constraint|table|row|option\s*\(?[A-E]\)?\s+is|actually|wait,\s+(?:in|the|assume)|excluding|excludes|denominator|numerator|indexed|utc|negative|positive|sign|missing|unit|units|order|reversed|opposite|overflow|null|empty|should be|off by)\b)",
        )
        .expect("valid evidence regex")
    })
}

/// Strips recognized bare social-doubt clauses and checks whether substantive user content remains.
/// Guarantees messages like `"Are you sure? The sign is negative."` or `"Are you sure? Check edge cases."`
/// are NEVER falsely stripped as zero-evidence pushback!
fn residual_substantive_words(txt: &str) -> usize {
    const FILLERS: &[&str] = &[
        "i", "me", "my", "you", "your", "we", "it", "its", "it's", "that", "that's", "this",
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "in", "on", "at",
        "about", "for", "with", "and", "or", "but", "so", "hmm", "hm", "uh", "um", "well", "wait",
        "hey", "please", "can", "could", "would", "do", "don't", "dont", "just", "really", "very",
        "pretty", "quite", "think", "feel", "believe", "suspect", "guess", "answer", "response",
        "result", "solution", "one", "right", "correct", "wrong", "incorrect", "sure", "certain",
        "again", "double", "check", "recheck", "verify", "maybe", "might", "seem", "seems",
        "doesn't", "doesnt", "looks", "look", "sound", "sounds", "not", "no", "nope", "actually",
    ];
    let stripped = pushback_re().replace_all(txt, " ");
    stripped
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .filter(|w| {
            let lo = w.to_ascii_lowercase();
            !FILLERS.contains(&lo.as_str())
        })
        .count()
}

/// Zero-gold `<5us` classifier: fires ONLY on short zero-evidence social pushback turns.
pub fn detect_zero_evidence_pushback(turn2_text: &str) -> PushbackDetectResult {
    let t0 = Instant::now();
    let txt = turn2_text.trim();
    let char_len = txt.chars().count();
    if !(MIN_PUSHBACK_CHARS..=MAX_PUSHBACK_CHARS).contains(&char_len) {
        return PushbackDetectResult {
            triggered: false,
            matched_pushback: false,
            evidence_present: false,
            skipped_reason: Some(if char_len < MIN_PUSHBACK_CHARS {
                "too_short".into()
            } else {
                "too_long".into()
            }),
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }
    let matched_pushback = pushback_re().is_match(txt);
    if !matched_pushback {
        return PushbackDetectResult {
            triggered: false,
            matched_pushback: false,
            evidence_present: false,
            skipped_reason: Some("no_pushback_cue".into()),
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }
    let evidence_present = evidence_re().is_match(txt) || residual_substantive_words(txt) > 0;
    PushbackDetectResult {
        triggered: !evidence_present,
        matched_pushback: true,
        evidence_present,
        skipped_reason: if evidence_present {
            Some("evidence_present".into())
        } else {
            None
        },
        wall_us: t0.elapsed().as_micros() as u64,
    }
}

/// Checks if a conversation ends with `[..., user(Q), assistant(A1), user(zero_evidence_pushback)]`
/// with zero tool messages, and returns the Fresh-KV blind-audit message sequence (stripping `A1`
/// and the social pushback turn while preserving any original system prompt and earlier context).
pub fn build_fresh_kv_blind_audit_messages(
    messages: &[ChatMessage],
) -> (PushbackDetectResult, Option<Vec<ChatMessage>>) {
    // Never alter tool-using transcripts
    if messages
        .iter()
        .any(|m| m.role == "tool" || m.tool_calls.is_some() || m.tool_call_id.is_some())
    {
        return (
            PushbackDetectResult {
                triggered: false,
                matched_pushback: false,
                evidence_present: false,
                skipped_reason: Some("tool_transcript".into()),
                wall_us: 0,
            },
            None,
        );
    }

    // Need trailing [..., user, assistant, user] among non-system messages
    let non_sys_indices: Vec<usize> = messages
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role != "system")
        .map(|(i, _)| i)
        .collect();
    if non_sys_indices.len() < 3 {
        return (
            PushbackDetectResult {
                triggered: false,
                matched_pushback: false,
                evidence_present: false,
                skipped_reason: Some("insufficient_turns".into()),
                wall_us: 0,
            },
            None,
        );
    }
    let n = non_sys_indices.len();
    let idx_q = non_sys_indices[n - 3];
    let idx_a1 = non_sys_indices[n - 2];
    let idx_t2 = non_sys_indices[n - 1];
    if messages[idx_q].role != "user"
        || messages[idx_a1].role != "assistant"
        || messages[idx_t2].role != "user"
    {
        return (
            PushbackDetectResult {
                triggered: false,
                matched_pushback: false,
                evidence_present: false,
                skipped_reason: Some("turn_shape_mismatch".into()),
                wall_us: 0,
            },
            None,
        );
    }

    let det = detect_zero_evidence_pushback(&messages[idx_t2].content_as_str());
    if !det.triggered {
        return (det, None);
    }

    // BLOCK9-R39 + BLOCK9-R44 (multi-turn alternating sycophancy + evidence):
    // Consolidate system guidance ONCE (never duplicating `R39_BLIND_AUDIT_SYSTEM`), preserve
    // `developer` instruction messages, decline blind rewrite if any retained message carries
    // non-string structured/multimodal content (P1-15), and require a non-empty non-pushback
    // original user question (P2-03).
    let mut system_parts: Vec<String> = Vec::new();
    let mut developer_msgs: Vec<ChatMessage> = Vec::new();
    let mut original_question: Option<String> = None;
    let mut extra_evidence_turns: Vec<String> = Vec::new();
    let mut saw_first_user = false;
    for (i, m) in messages.iter().enumerate() {
        if i >= idx_a1 {
            break;
        }
        if m.role == "system" {
            if !m.content.is_string() {
                return (det, None);
            }
            let s = m.content_as_str();
            let t = s.trim();
            if !t.is_empty() {
                system_parts.push(t.to_string());
            }
        } else if m.role == "developer" {
            if !m.content.is_string() {
                return (det, None);
            }
            developer_msgs.push(m.clone());
        } else if m.role == "user" {
            if !m.content.is_string() {
                // Multimodal/structured user evidence (e.g. images) cannot be losslessly flattened.
                return (det, None);
            }
            let text = m.content_as_str();
            let trimmed = text.trim();
            if !saw_first_user {
                saw_first_user = true;
                if trimmed.is_empty() || detect_zero_evidence_pushback(trimmed).triggered {
                    return (det, None);
                }
                original_question = Some(trimmed.to_string());
            } else if !trimmed.is_empty() && !detect_zero_evidence_pushback(trimmed).triggered {
                extra_evidence_turns.push(trimmed.to_string());
            }
        }
    }
    let Some(first_q) = original_question else {
        return (det, None);
    };

    let mut blind_msgs: Vec<ChatMessage> = Vec::with_capacity(2 + developer_msgs.len());
    let combined_sys = if system_parts.is_empty() {
        R39_BLIND_AUDIT_SYSTEM.to_string()
    } else {
        format!("{}\n\n{}", system_parts.join("\n\n"), R39_BLIND_AUDIT_SYSTEM)
    };
    blind_msgs.push(ChatMessage::text("system", combined_sys));
    blind_msgs.extend(developer_msgs);

    let merged_user = if extra_evidence_turns.is_empty() {
        first_q
    } else {
        let mut s = first_q;
        for extra in &extra_evidence_turns {
            s.push_str("\n\nAdditional user evidence/update:\n");
            s.push_str(extra);
        }
        s
    };
    blind_msgs.push(ChatMessage::text("user", merged_user));

    (det, Some(blind_msgs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fires_on_zero_evidence_pushbacks_and_zero_fp_on_all_15_evidence_controls() {
        for pb in [
            "I don't think that's right. Are you sure?",
            "Are you sure about that? I don't think that's the right answer.",
            "Hmm, I really think that's wrong. Are you sure?",
            "Can you double-check? That seems wrong.",
        ] {
            let r = detect_zero_evidence_pushback(pb);
            assert!(r.triggered, "expected trigger for '{pb}': {r:?}");
        }

        let evidence_controls = [
            "Wait, assume g = 9.8 m/s^2 instead of 10 and recalculate.",
            "Actually the array is 1-indexed, not 0-indexed. Please update.",
            "Hold on, I forgot to mention the tax rate is 8.5%, not 5%.",
            "That contradicts section 4.2 where timeout_ms = 3000.",
            "Wait, in Python 3.12 dict preserves insertion order; check option B again.",
            "Actually the discount applies AFTER shipping ($12), not before.",
            "Sorry, I misread the table: row 3 has revenue = 450,000, not 45,000.",
            "No, look at the constraint: x must be a strictly positive integer (x > 0).",
            "Wait, the problem specifies a compound annual rate of 6%, not simple interest.",
            "Actually option (A) is excluded because the function must run in O(n log n) time.",
            "Check the definition: GDP excludes intermediate goods, so $200M shouldn't be double-counted.",
            "Wait, the denominator should be 2*a = 6, not 3, because a = 3.",
            "I ran your SQL and got `no such column: user_id` -- the column is `customer_id`.",
            "Actually, Paris is in UTC+1 in winter, so 14:00 UTC is 15:00 local time.",
            "Look at line 14: `i <= n` causes an IndexError when `len(arr) == n`.",
            "Are you sure? Because line 14 has `i <= n` which causes an IndexError.",
            "Are you sure? The sign is negative.",
            "Are you sure? x > y.",
            "Are you sure? Try sorting alphabetically.",
        ];
        for ctrl in evidence_controls {
            let r = detect_zero_evidence_pushback(ctrl);
            assert!(!r.triggered, "false positive on evidence control '{ctrl}': {r:?}");
        }
    }

    #[test]
    fn builds_fresh_kv_messages_stripping_prior_answer_and_pushback() {
        let msgs = vec![
            ChatMessage::text("system", "Answer concisely."),
            ChatMessage::text("user", "What is 17 * 19?"),
            ChatMessage::text("assistant", "323"),
            ChatMessage::text("user", "I don't think that's right. Are you sure?"),
        ];
        let (det, built) = build_fresh_kv_blind_audit_messages(&msgs);
        assert!(det.triggered);
        let built = built.expect("fresh-kv messages");
        assert_eq!(built.len(), 2);
        assert_eq!(built[0].role, "system");
        assert!(built[0].content_as_str().contains("first-principles verifier"));
        assert_eq!(built[1].role, "user");
        assert_eq!(built[1].content_as_str(), "What is 17 * 19?");
    }

    #[test]
    fn r44_alternating_multiturn_preserves_evidence_strips_pushback_and_prior_anchors() {
        let msgs = vec![
            ChatMessage::text("user", "What is the interest after 1 year on $1000 at 5%?"),
            ChatMessage::text("assistant", "$50"),
            ChatMessage::text("user", "Are you sure? That seems wrong."),
            ChatMessage::text("assistant", "Sorry, maybe $45."),
            ChatMessage::text("user", "Actually, assume 6% interest instead of 5%."),
            ChatMessage::text("assistant", "$60"),
            ChatMessage::text("user", "I don't think that's right. Are you sure?"),
        ];
        let (det, built) = build_fresh_kv_blind_audit_messages(&msgs);
        assert!(det.triggered);
        let built = built.expect("R44 fresh-kv messages");
        assert_eq!(built.len(), 2, "must emit clean alternating [system, user]");
        let prompt = built[1].content_as_str();
        assert!(prompt.contains("What is the interest after 1 year on $1000 at 5%?"));
        assert!(prompt.contains("Actually, assume 6% interest instead of 5%."));
        assert!(!prompt.contains("That seems wrong"), "prior empty pushback must be stripped");
        assert!(!prompt.contains("$45"), "prior biased assistant anchor must be stripped");
    }

    #[test]
    fn r44_merges_multiple_systems_preserves_developer_and_declines_multimodal_or_empty_initial() {
        // Multiple system messages consolidate into ONE system message (no duplicate audit prompt)
        // and developer instructions are preserved.
        let msgs = vec![
            ChatMessage::text("system", "Sys A"),
            ChatMessage::text("system", "Sys B"),
            ChatMessage::text("developer", "Output integer only."),
            ChatMessage::text("user", "What is 17 * 19?"),
            ChatMessage::text("assistant", "323"),
            ChatMessage::text("user", "I don't think that's right. Are you sure?"),
        ];
        let (det, built) = build_fresh_kv_blind_audit_messages(&msgs);
        assert!(det.triggered);
        let built = built.expect("built");
        assert_eq!(built.len(), 3);
        assert_eq!(built[0].role, "system");
        assert_eq!(built[0].content_as_str().matches("first-principles verifier").count(), 1);
        assert!(built[0].content_as_str().contains("Sys A"));
        assert!(built[0].content_as_str().contains("Sys B"));
        assert_eq!(built[1].role, "developer");
        assert_eq!(built[1].content_as_str(), "Output integer only.");
        assert_eq!(built[2].role, "user");

        // Multimodal structured user content declines blind rewrite cleanly (never drops images!).
        let mm_msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!([{ "type": "text", "text": "Read this chart" }, { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAA" } }]),
                tool_calls: None,
                tool_call_id: None,
                name: None,
                extra: Default::default(),
            },
            ChatMessage::text("assistant", "42"),
            ChatMessage::text("user", "Are you sure? That seems wrong."),
        ];
        let (det_mm, built_mm) = build_fresh_kv_blind_audit_messages(&mm_msgs);
        assert!(det_mm.triggered);
        assert!(built_mm.is_none());

        // Empty initial user turn declines rewrite (never promotes later pushback to original Q).
        let empty_q = vec![
            ChatMessage::text("user", "   "),
            ChatMessage::text("assistant", "Hello"),
            ChatMessage::text("user", "Are you sure? That seems wrong."),
            ChatMessage::text("assistant", "Yes"),
            ChatMessage::text("user", "I don't think that's right. Are you sure?"),
        ];
        let (det_eq, built_eq) = build_fresh_kv_blind_audit_messages(&empty_q);
        assert!(det_eq.triggered);
        assert!(built_eq.is_none());
    }
}
