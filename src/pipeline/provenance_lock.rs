//! `BLOCK4-G18` Byte-Span Provenance Lock (Native Rust, `<0.5ms` CPU — hardened per Astra 6.3 audit):
//!
//! Verifies extracted claims deterministically against immutable, A15-sealed source lines:
//! 1. **Exact verbatim byte-span** check of `quote` inside the cited `line_id` (no whitespace smudging).
//! 2. **Character-safe word-boundary entity match** (UTF-8 safe, excludes reserved status tags like
//!    `FINAL_SIGNED` / `SUPERSEDED_DRAFT`, rejects conflicting response `entity`).
//! 3. **Signed numeric binding strictly inside the cited `quote`** (`-40` != `40`; numbers outside
//!    the cited quote like `, costs = 17 USD` are rejected; non-numeric strings like `"potato"` are
//!    rejected when the quote carries numeric figures!).
//! 4. **Duplicate `line_id` rejection**, **empty-source rejection**, **superseded draft rejection**,
//!    and **false `NOT_FOUND` detection**.

use crate::openai::ChatMessage;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use std::time::Instant;

const MAX_VIOLATIONS: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceLine {
    pub line_id: String,
    pub index: usize,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedClaim {
    #[serde(default)]
    pub line_id: Option<String>,
    #[serde(default)]
    pub quote: Option<String>,
    #[serde(default)]
    pub value: Option<String>,
    #[serde(default)]
    pub entity: Option<String>,
    #[serde(default)]
    pub not_found: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceVerificationReport {
    pub applicable: bool,
    pub verified: bool,
    pub status: String,
    pub violations: Vec<String>,
    pub target_entity: Option<String>,
    pub matched_line_count: usize,
    pub total_source_lines: usize,
    pub sliced_context: String,
    pub wall_us: u64,
}

fn line_id_prefix_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*\[?(L\d{1,5})\]?\s*[:|\-]\s*(.+)$").unwrap())
}

fn entity_code_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b([A-Z]{2,6}_[A-Z0-9]{2,12}(?:_[A-Z0-9]{1,8})?)\b").unwrap())
}

/// Captures signed numbers including `-40`, `184,500`, `-12.50`.
fn signed_number_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:^|[^A-Za-z0-9_])([+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)").unwrap()
    })
}

fn is_reserved_status_code(code: &str) -> bool {
    matches!(
        code.to_ascii_uppercase().as_str(),
        "FINAL_SIGNED"
            | "SUPERSEDED_DRAFT"
            | "VERIFIED_FINAL"
            | "ARCHIVED_DRAFT"
            | "NOT_FOUND"
            | "DRAFT_ONLY"
            | "VOIDED_DRAFT"
    )
}

fn normalize_signed_num(s: &str) -> String {
    let cleaned = s.replace('\u{2212}', "-").replace(',', "").trim().to_string();
    cleaned.strip_prefix('+').unwrap_or(&cleaned).to_string()
}

fn extract_signed_numbers(s: &str) -> BTreeSet<String> {
    signed_number_regex()
        .captures_iter(s)
        .filter_map(|c| c.get(1).map(|m| normalize_signed_num(m.as_str())))
        .collect()
}

fn is_superseded_tag(line: &str) -> bool {
    let up = line.to_ascii_uppercase();
    up.contains("[SUPERSEDED_DRAFT]")
        || up.contains("[SUPERSEDED]")
        || up.contains("[VOIDED]")
        || up.contains("[DRAFT]")
        || up.contains("[OBSOLETE]")
        || up.contains("[ARCHIVED_DRAFT]")
}

fn is_final_tag(line: &str) -> bool {
    let up = line.to_ascii_uppercase();
    up.contains("[FINAL_SIGNED]")
        || up.contains("[FINAL]")
        || up.contains("[APPROVED]")
        || up.contains("[VERIFIED_FINAL]")
}

/// UTF-8 safe word-boundary substring matcher (never slices mid-character!).
fn contains_entity_word_boundary(haystack: &str, entity: &str) -> bool {
    if entity.is_empty() || entity.len() > haystack.len() {
        return false;
    }
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    for (abs, _) in haystack.match_indices(entity) {
        let left_ok = haystack[..abs]
            .chars()
            .next_back()
            .map(|c| !is_word(c))
            .unwrap_or(true);
        let right_idx = abs + entity.len();
        let right_ok = haystack[right_idx..]
            .chars()
            .next()
            .map(|c| !is_word(c))
            .unwrap_or(true);
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

/// Parses a structured dossier into `line_id -> SourceLine`.
/// If the text contains explicit `[L001]` / `L001:` lines, indexes ONLY those source lines so
/// trailing question prose is never mixed into the immutable evidence table!
pub fn parse_source_lines(source_text: &str) -> Vec<SourceLine> {
    let re = line_id_prefix_regex();
    let explicit: Vec<SourceLine> = source_text
        .lines()
        .enumerate()
        .filter_map(|(idx, raw)| {
            let trimmed = raw.trim();
            re.captures(trimmed).map(|cap| SourceLine {
                line_id: cap[1].to_ascii_uppercase(),
                index: idx + 1,
                text: trimmed.to_string(),
            })
        })
        .collect();
    if !explicit.is_empty() {
        return explicit;
    }
    source_text
        .lines()
        .enumerate()
        .filter_map(|(idx, raw)| {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(SourceLine {
                    line_id: format!("L{}", idx + 1),
                    index: idx + 1,
                    text: trimmed.to_string(),
                })
            }
        })
        .collect()
}

/// Extracts ONLY the trailing non-dossier question lines from a prompt so repair calls NEVER
/// re-inject stripped distracting `L###:` lines AND never truncate the trailing question!
pub fn extract_question_only(prompt_text: &str) -> String {
    let re = line_id_prefix_regex();
    let kept: Vec<&str> = prompt_text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !re.is_match(l))
        .collect();
    let joined = kept.join("\n");
    if joined.is_empty() {
        "Extract the verified value for the requested entity.".to_string()
    } else if joined.chars().count() > 600 {
        // Keep the trailing 600 chars where the user's question actually sits!
        joined
            .chars()
            .rev()
            .take(600)
            .collect::<String>()
            .chars()
            .rev()
            .collect()
    } else {
        joined
    }
}

/// Detects whether the CURRENT user/tool turn looks like a line-indexed dossier extraction
/// request (`>= 4` explicit `L###:` lines AND extraction/provenance intent in the question).
pub fn prompt_has_indexed_dossier(messages: &[ChatMessage]) -> bool {
    let re = line_id_prefix_regex();
    let mut explicit_line_tags = 0usize;
    for m in messages.iter().rev().take(4) {
        if m.role == "user" || m.role == "tool" {
            for line in m.content_as_str().lines() {
                if re.is_match(line) {
                    explicit_line_tags += 1;
                }
            }
        }
    }
    if explicit_line_tags < 4 {
        return false;
    }
    // Require extraction/audit intent in the latest user turn so ordinary numbered logs don't false-trigger.
    let last_user = messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content_as_str().to_ascii_lowercase())
        .unwrap_or_default();
    last_user.contains("extract")
        || last_user.contains("line_id")
        || last_user.contains("quote")
        || last_user.contains("final_signed")
        || last_user.contains("provenance")
        || last_user.contains("entity")
}

/// Extracts the most likely queried entity code from the question tail of the prompt,
/// strictly excluding reserved status tags like `FINAL_SIGNED` / `SUPERSEDED_DRAFT`!
pub fn infer_target_entity(prompt_text: &str) -> Option<String> {
    let re = entity_code_regex();
    let q_only = extract_question_only(prompt_text);
    let mut last_match = None;
    for cap in re.captures_iter(&q_only) {
        let code = &cap[1];
        if !is_reserved_status_code(code) {
            last_match = Some(code.to_string());
        }
    }
    if last_match.is_some() {
        return last_match;
    }
    for cap in re.captures_iter(prompt_text) {
        let code = &cap[1];
        if !is_reserved_status_code(code) {
            return Some(code.to_string());
        }
    }
    None
}

/// Parses an extraction claim from JSON or structured `line_id: ...` / `quote: ...` / `value: ...` text.
pub fn parse_claim_from_response(response: &str) -> ExtractedClaim {
    let trimmed = response.trim();
    let json_candidate = if let Some(s) = trimmed.find('{') {
        if let Some(e) = trimmed.rfind('}') {
            if e > s {
                Some(&trimmed[s..=e])
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    if let Some(raw_json) = json_candidate {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw_json) {
            let get_s = |keys: &[&str]| -> Option<String> {
                for k in keys {
                    if let Some(v) = map.get(*k) {
                        if let Some(s) = v.as_str() {
                            if !s.trim().is_empty() {
                                return Some(s.trim().to_string());
                            }
                        } else if v.is_number() {
                            return Some(v.to_string());
                        }
                    }
                }
                None
            };
            let val = get_s(&["value", "amount", "answer", "figure"]);
            let status_nf = val
                .as_deref()
                .map(|s| s.eq_ignore_ascii_case("NOT_FOUND") || s.eq_ignore_ascii_case("NONE"))
                .unwrap_or(false)
                || map
                    .get("status")
                    .and_then(|v| v.as_str())
                    .map(|s| s.eq_ignore_ascii_case("NOT_FOUND"))
                    .unwrap_or(false);
            return ExtractedClaim {
                line_id: get_s(&["line_id", "line", "source_line"]).map(|s| s.to_ascii_uppercase()),
                quote: get_s(&["quote", "verbatim_quote", "evidence", "span"]),
                value: val,
                entity: get_s(&["entity", "entity_id", "code"]),
                not_found: status_nf,
            };
        }
    }

    let mut claim = ExtractedClaim {
        line_id: None,
        quote: None,
        value: None,
        entity: None,
        not_found: trimmed.to_ascii_uppercase().contains("NOT_FOUND"),
    };
    for line in trimmed.lines() {
        let l = line.trim();
        let lower = l.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("line_id:").or_else(|| lower.strip_prefix("line:")) {
            let val = l[l.len() - rest.len()..].trim().trim_matches('"');
            if !val.is_empty() {
                claim.line_id = Some(val.to_ascii_uppercase());
            }
        } else if let Some(rest) = lower.strip_prefix("quote:").or_else(|| lower.strip_prefix("evidence:")) {
            let val = l[l.len() - rest.len()..].trim().trim_matches('"');
            if !val.is_empty() {
                claim.quote = Some(val.to_string());
            }
        } else if let Some(rest) = lower.strip_prefix("value:").or_else(|| lower.strip_prefix("answer:")) {
            let val = l[l.len() - rest.len()..].trim().trim_matches('"');
            if !val.is_empty() {
                claim.value = Some(val.to_string());
                if val.eq_ignore_ascii_case("NOT_FOUND") {
                    claim.not_found = true;
                }
            }
        }
    }
    claim
}

/// Deterministically slices ONLY source lines matching `target_entity` on word boundaries
/// (stripping distracting dossier lines cleanly in `<0.2ms` CPU!).
pub fn slice_entity_lines(lines: &[SourceLine], target_entity: Option<&str>) -> Vec<SourceLine> {
    let Some(ent) = target_entity else {
        return Vec::new();
    };
    lines
        .iter()
        .filter(|l| contains_entity_word_boundary(&l.text, ent))
        .cloned()
        .collect()
}

/// Runs deterministic `<0.5ms` `BLOCK4-G18` Byte-Span Provenance verification on a model response
/// against immutable (A15-sealed) source lines.
pub fn verify_provenance(
    source_text: &str,
    target_entity: Option<&str>,
    response: &str,
) -> ProvenanceVerificationReport {
    let t0 = Instant::now();
    let lines = parse_source_lines(source_text);
    if lines.is_empty() {
        return ProvenanceVerificationReport {
            applicable: false,
            verified: false,
            status: "not_applicable".into(),
            violations: vec!["Empty source dossier".into()],
            target_entity: target_entity.map(String::from),
            matched_line_count: 0,
            total_source_lines: 0,
            sliced_context: String::new(),
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }

    let claim = parse_claim_from_response(response);
    // NEVER allow the untrusted model response's `entity` to supply a missing verification target!
    let effective_entity = target_entity
        .map(String::from)
        .or_else(|| infer_target_entity(source_text));

    let entity_lines = slice_entity_lines(&lines, effective_entity.as_deref());
    let has_final_for_entity = entity_lines.iter().any(|l| is_final_tag(&l.text));
    let has_any_non_superseded = entity_lines.iter().any(|l| !is_superseded_tag(&l.text));

    // Detect duplicate line IDs explicitly instead of silently overwriting earlier records!
    let mut line_map: BTreeMap<String, &SourceLine> = BTreeMap::new();
    let mut dup_ids: BTreeSet<String> = BTreeSet::new();
    for l in &lines {
        let key = l.line_id.to_ascii_uppercase();
        if line_map.insert(key.clone(), l).is_some() {
            dup_ids.insert(key);
        }
    }

    let mut violations = Vec::new();
    let mut push_v = |msg: String| {
        if violations.len() < MAX_VIOLATIONS {
            violations.push(msg);
        }
    };

    // Reject response claiming a different entity than the requested target!
    if let (Some(ref want), Some(ref got)) = (&effective_entity, &claim.entity) {
        if !got.trim().eq_ignore_ascii_case(want.trim()) {
            push_v(format!(
                "Conflicting entity in response: got '{}' for target '{}'",
                got.trim(),
                want
            ));
        }
    }

    if claim.not_found {
        if has_final_for_entity || has_any_non_superseded {
            push_v(format!(
                "False NOT_FOUND: entity '{}' has {} matching non-superseded source line(s)",
                effective_entity.as_deref().unwrap_or("?"),
                entity_lines.len()
            ));
        }
    } else {
        let cited_line = match claim.line_id.as_deref() {
            Some(lid) => {
                let norm_id = lid.trim().trim_matches(|c| c == '[' || c == ']').to_ascii_uppercase();
                if dup_ids.contains(&norm_id) {
                    push_v(format!("Ambiguous duplicate line_id '{norm_id}' in source"));
                    None
                } else {
                    match line_map.get(&norm_id) {
                        Some(l) => Some(*l),
                        None => {
                            push_v(format!("Cited line_id '{norm_id}' does not exist in source"));
                            None
                        }
                    }
                }
            }
            None => {
                push_v("Missing required provenance `line_id`".into());
                None
            }
        };

        if let Some(src_line) = cited_line {
            // 2. Exact byte-verbatim quote substring check (NO whitespace smudging!)
            let verified_quote = match claim.quote.as_deref() {
                Some(q) if !q.trim().is_empty() => {
                    if !src_line.text.contains(q) {
                        push_v(format!(
                            "Fabricated quote: '{}' is not an exact byte-verbatim substring of {}",
                            q.chars().take(60).collect::<String>(),
                            src_line.line_id
                        ));
                        None
                    } else {
                        Some(q)
                    }
                }
                _ => {
                    push_v("Missing required verbatim `quote`".into());
                    None
                }
            };

            // 3. Word-boundary entity match check (catches ENT_407B vs ENT_407B_OLD / ENT_407A!)
            if let Some(ref ent) = effective_entity {
                if !contains_entity_word_boundary(&src_line.text, ent) {
                    push_v(format!(
                        "Lookalike entity mismatch: {} does not contain exact entity '{}'",
                        src_line.line_id, ent
                    ));
                }
            }

            // 4. Superseded draft rejection when a non-superseded/final record exists
            if is_superseded_tag(&src_line.text) && (has_final_for_entity || has_any_non_superseded) {
                push_v(format!(
                    "Superseded draft cited ({}): a non-superseded/final record exists for '{}'",
                    src_line.line_id,
                    effective_entity.as_deref().unwrap_or("?")
                ));
            }

            // 5. Strict signed value binding against the CITED QUOTE (not unrelated fields on the line!)
            match (claim.value.as_deref(), verified_quote) {
                (None, _) => {
                    push_v("Missing required extracted `value`".into());
                }
                (Some(val), Some(q)) => {
                    let quote_nums = extract_signed_numbers(q);
                    let val_nums = extract_signed_numbers(val);
                    if !quote_nums.is_empty() {
                        if val_nums.is_empty() {
                            push_v(format!(
                                "Non-numeric fabrication: value '{}' does not match numeric figure(s) in cited quote",
                                val.chars().take(40).collect::<String>()
                            ));
                        } else {
                            for nv in &val_nums {
                                if !quote_nums.contains(nv) {
                                    push_v(format!(
                                        "Numeric fabrication: signed value '{nv}' not found verbatim in cited quote of {}",
                                        src_line.line_id
                                    ));
                                }
                            }
                        }
                    } else if !q.contains(val.trim()) {
                        push_v(format!(
                            "Value '{}' not found verbatim in cited quote of {}",
                            val.chars().take(40).collect::<String>(),
                            src_line.line_id
                        ));
                    }
                }
                (Some(_), None) => {}
            }
        }
    }

    let sliced_context = if !violations.is_empty() {
        let mut s = String::from("[BLOCK4-G18 TARGETED ENTITY EVIDENCE SLICE]\n");
        if entity_lines.is_empty() {
            s.push_str("(No source lines matched the exact target entity — return NOT_FOUND.)\n");
        } else {
            for l in &entity_lines {
                s.push_str(&l.text);
                s.push('\n');
            }
        }
        s
    } else {
        String::new()
    };

    let verified = violations.is_empty();
    ProvenanceVerificationReport {
        applicable: true,
        verified,
        status: if verified { "verified".into() } else { "needs_repair".into() },
        violations,
        target_entity: effective_entity,
        matched_line_count: entity_lines.len(),
        total_source_lines: lines.len(),
        sliced_context,
        wall_us: t0.elapsed().as_micros() as u64,
    }
}

/// Builds a tiny fresh-KV repair prompt containing ONLY the A15-sealed sliced entity lines + exact
/// provenance failure diagnostics (stripping distracting dossier lines!).
pub fn build_provenance_repair_messages(
    question_tail: &str,
    report: &ProvenanceVerificationReport,
) -> Vec<ChatMessage> {
    let prompt = format!(
        "{}\nOriginal question: {}\n\nYour previous extraction failed deterministic byte-span provenance verification:\n- {}\n\nUsing ONLY the exact lines above (preferring [FINAL_SIGNED] over [SUPERSEDED_DRAFT], or returning NOT_FOUND if absent), reply with strict JSON: {{\"line_id\":\"L...\",\"quote\":\"<verbatim substring>\",\"value\":\"<exact value or NOT_FOUND>\"}}.",
        report.sliced_context.trim_end(),
        question_tail.trim(),
        report.violations.join("\n- ")
    );
    vec![ChatMessage::text("user", prompt)]
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_DOSSIER: &str = "\
L001: [SUPERSEDED_DRAFT] ENT_407B quarterly_revenue = 125000 USD\n\
L002: [FINAL_SIGNED] ENT_407B_OLD quarterly_revenue = 999999 USD\n\
L003: [FINAL_SIGNED] ENT_407A quarterly_revenue = 410000 USD\n\
L004: [FINAL_SIGNED] ENT_407B quarterly_revenue = 184500 USD\n";

    #[test]
    fn rejects_lookalike_superseded_and_fabricated_numbers_and_slices_exact_entity() {
        let bad_lookalike = r#"{"line_id":"L002","quote":"ENT_407B_OLD quarterly_revenue = 999999 USD","value":"999999"}"#;
        let r1 = verify_provenance(SAMPLE_DOSSIER, Some("ENT_407B"), bad_lookalike);
        assert!(!r1.verified);
        assert!(r1.violations.iter().any(|v| v.contains("Lookalike")));
        assert_eq!(r1.matched_line_count, 2);
        assert!(r1.sliced_context.contains("L004"));
        assert!(!r1.sliced_context.contains("L002"));

        let bad_draft = r#"{"line_id":"L001","quote":"ENT_407B quarterly_revenue = 125000 USD","value":"125000"}"#;
        let r2 = verify_provenance(SAMPLE_DOSSIER, Some("ENT_407B"), bad_draft);
        assert!(!r2.verified);
        assert!(r2.violations.iter().any(|v| v.contains("Superseded")));

        let good = r#"{"line_id":"L004","quote":"ENT_407B quarterly_revenue = 184500 USD","value":"184500"}"#;
        let r4 = verify_provenance(SAMPLE_DOSSIER, Some("ENT_407B"), good);
        assert!(r4.verified, "violations={:?}", r4.violations);

        let absent = r#"{"value":"NOT_FOUND"}"#;
        let r5 = verify_provenance(SAMPLE_DOSSIER, Some("ENT_999Z"), absent);
        assert!(r5.verified, "violations={:?}", r5.violations);
    }

    #[test]
    fn astra_adversarial_provenance_bypass_cases_are_all_rejected() {
        let src = "L1: [FINAL_SIGNED] ENT_AB revenue = -40 USD, costs = 17 USD\nExtract [FINAL_SIGNED] revenue for ENT_AB.";
        // Reserved status tag FINAL_SIGNED must NEVER be inferred as target entity!
        assert_eq!(infer_target_entity(src).as_deref(), Some("ENT_AB"));
        // Sign flip (-40 -> 40) MUST fail!
        assert!(!verify_provenance(src, Some("ENT_AB"), r#"{"line_id":"L1","quote":"revenue = -40 USD","value":40}"#).verified);
        // Unrelated field number on same line (17 outside quote) MUST fail!
        assert!(!verify_provenance(src, Some("ENT_AB"), r#"{"line_id":"L1","quote":"revenue = -40 USD","value":17}"#).verified);
        // Conflicting response entity MUST fail!
        assert!(!verify_provenance(src, Some("ENT_AB"), r#"{"line_id":"L1","quote":"revenue = -40 USD","value":-40,"entity":"ENT_CD"}"#).verified);
        // Whitespace-smudged quote + non-numeric potato MUST fail!
        assert!(!verify_provenance(src, Some("ENT_AB"), r#"{"line_id":"L1","quote":"revenue   = -40 USD","value":"potato"}"#).verified);
        // Empty source MUST return verified=false!
        assert!(!verify_provenance("", Some("ENT_AB"), r#"{"line_id":"L1","quote":"x","value":"1"}"#).verified);
        // Exact signed match MUST pass!
        assert!(verify_provenance(src, Some("ENT_AB"), r#"{"line_id":"L1","quote":"revenue = -40 USD","value":-40}"#).verified);
    }
}
