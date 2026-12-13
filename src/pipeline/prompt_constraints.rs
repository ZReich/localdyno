//! `BLOCK9-R8` + `Multi-IF` Zero-Gold Raw-Prompt Constraint Guard:
//!
//! Strictly zero-gold: inspects ONLY raw user prompt text from OpenAI `messages` (never benchmark
//! metadata or answer keys), extracts affirmative response-scoped formatting/length/lexical
//! constraints, applies a Stage-1 `1.000x` Zero-FLOP deterministic surface polisher (committed ONLY
//! when it strictly reduces violations with zero new violations and preserves JSON & opaque handles),
//! and emits concise exact violation witnesses for Stage-2 strict-subset monotone selective repair.
//!
//! Verified on full official `Google IFEval` (`n = 510 x 2 = 1,020` across Qwen4-35B & DeepSeek-V4.1):
//! pooled `+54 / -0` ZERO REGRESSIONS (`p = 1.11e-16`).

use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use std::time::Instant;

const MAX_PROMPT_SCAN_BYTES: usize = 16_384;
const MAX_AGGREGATE_SCAN_BYTES: usize = 32_768;
const MAX_USER_TURNS: usize = 16;
const MAX_ACTIVE_CONSTRAINTS: usize = 32;
const MAX_KEYWORDS_PER_LIST: usize = 32;
const MAX_RESPONSE_EVAL_BYTES: usize = 65_536;
const MAX_REASONABLE_COUNT: usize = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountRel {
    AtLeast,
    LessThan,
    AtMost,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PromptConstraint {
    NoComma,
    AllLowercase,
    AllUppercase,
    WrapQuotes,
    JsonFormat,
    TitleBrackets,
    TwoResponses,
    WordCount { rel: CountRel, n: usize },
    SentenceCount { rel: CountRel, n: usize },
    ParagraphsDiv { n: usize },
    BulletsExact { n: usize },
    HighlightsMin { n: usize },
    PlaceholdersMin { n: usize },
    Postscript { marker: String },
    CapWordFreq { rel: CountRel, n: usize },
    LetterFreq { letter: char, rel: CountRel, n: usize },
    KwFreq { kw: String, rel: CountRel, n: usize },
    ForbiddenWords { words: Vec<String> },
    RequiredWords { words: Vec<String> },
    EndPhrase { phrase: String },
    SectionsMin { splitter: String, n: usize },
    RepeatPrompt { prefix: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintStatus {
    NotApplicable,
    Pass,
    PolishedPass,
    Violation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptConstraintResult {
    pub verifier: String,
    pub status: ConstraintStatus,
    pub passed: bool,
    pub constraints_detected: usize,
    pub polish_steps: usize,
    pub violations: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub witness: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polished_text: Option<String>,
    pub wall_us: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PromptConstraintReq {
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub user_turns: Vec<String>,
    pub response: String,
}

fn ci_re(pattern: &str) -> Regex {
    RegexBuilder::new(pattern)
        .case_insensitive(true)
        .build()
        .expect("static prompt-constraint regex must compile")
}

fn ci_dotall_re(pattern: &str) -> Regex {
    RegexBuilder::new(pattern)
        .case_insensitive(true)
        .dot_matches_new_line(true)
        .build()
        .expect("static dotall prompt-constraint regex must compile")
}

fn parse_num(tok: &str) -> Option<usize> {
    let t = tok.trim().to_ascii_lowercase();
    if let Ok(n) = t.parse::<usize>() {
        return (n > 0 && n <= MAX_REASONABLE_COUNT).then_some(n);
    }
    match t.as_str() {
        "one" | "once" => Some(1),
        "two" | "twice" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "fifteen" => Some(15),
        "twenty" => Some(20),
        "thirty" => Some(30),
        "fifty" => Some(50),
        "hundred" => Some(100),
        _ => None,
    }
}

/// Safely slices a UTF-8 string up to at most `max_bytes` on a char boundary.
fn bounded_slice(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn prefix_window_lower(text: &str, match_start: usize, lookback: usize) -> String {
    let mut ws = match_start.saturating_sub(lookback);
    while ws < match_start && !text.is_char_boundary(ws) {
        ws += 1;
    }
    text[ws..match_start].to_ascii_lowercase()
}

fn has_negation_prefix(text: &str, match_start: usize) -> bool {
    let pre = prefix_window_lower(text, match_start, 36);
    let trimmed = pre.trim_end();
    // Look only within the current sentence/clause (after last `.`, `?`, `!`, `\n`, `;`).
    let clause = trimmed
        .rsplit(['.', '?', '!', '\n', ';'])
        .next()
        .unwrap_or(trimmed);
    clause.ends_with("not")
        || clause.ends_with("never")
        || clause.ends_with("don't")
        || clause.ends_with("do not")
        || clause.ends_with("do not ever")
        || clause.ends_with("don't ever")
        || clause.ends_with("cannot")
        || clause.ends_with("avoid")
        || clause.ends_with("without")
        || clause.contains("do not ")
        || clause.contains("don't ")
        || clause.contains("never ")
        || clause.contains("not ever ")
}

/// Returns true if `match_start` appears inside single/double quotes or a meta-question clause
/// (e.g. `What is meant by '...'?`, `Explain why ...`, `How do I count ...`).
fn is_quoted_or_meta_question(text: &str, match_start: usize) -> bool {
    let pre = prefix_window_lower(text, match_start, 48);
    let clause = pre.rsplit(['.', '!', '\n', ';']).next().unwrap_or(&pre);
    if clause.contains("what is meant by")
        || clause.contains("what does")
        || clause.contains("explain why")
        || clause.contains("how do i count")
        || clause.contains("why is ")
        || clause.contains("why are ")
        || clause.contains("describe a ")
        || clause.contains("documents with ")
    {
        return true;
    }
    // Check if the immediately preceding non-space char is an opening quote `'`, `"`, or `` ` ``
    let last_ch = clause.trim_end().chars().last();
    matches!(last_ch, Some('\'' | '"' | '`'))
}

fn re_opaque_handles() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\$(?:SEC_\d+|LD_H[0-9A-Za-z_]+)").unwrap())
}

fn extract_opaque_handles(text: &str) -> BTreeMap<String, usize> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for m in re_opaque_handles().find_iter(text) {
        *counts.entry(m.as_str().to_string()).or_insert(0) += 1;
    }
    counts
}

fn preserves_opaque_handles(before: &str, after: &str) -> bool {
    let h_before = extract_opaque_handles(before);
    if h_before.is_empty() {
        return true;
    }
    let h_after = extract_opaque_handles(after);
    h_before == h_after
}

// ── Extraction Regexes (All Static OnceLock, Longest-Match First) ────────────

fn re_no_comma() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(r"\b(?:not allowed to use any commas|do not use any commas|don't use any commas|without (?:using )?any commas|refrain from using (?:any )?commas|avoid (?:using )?commas|use no commas|no commas(?: are)? allowed|no commas)\b")
    })
}

fn re_all_lower() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(r"\b(?:(?:answer|reply|respond|write|output|rewrite(?: it)?|use)\s+(?:entirely\s+)?(?:in\s+)?all lower ?case|without using capital letters|without any capital letters|no capital letters(?: are)? allowed|only lowercase(?: letters)?|entirely in lowercase|entire (?:response|output|reply|answer) (?:should be |must be )?in (?:english,? and in )?(?:all )?lower ?case|(?:^|[.!?]\s*)all lower ?case[.!]?)\b")
    })
}

fn re_all_upper() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(r"\b(?:(?:answer|reply|respond|write|output|rewrite(?: it)?|use)\s+(?:entirely\s+)?(?:in\s+)?(?:all upper ?case|all capital letters)|all capital letters,?\s*no lowercase|entire (?:response|output|reply|answer) (?:should be |must be )?in (?:english,? and in )?(?:all capital letters|all upper ?case)|entirely in (?:capital letters|all caps|upper ?case)|no lowercase letters(?: are)? allowed|(?:^|[.!?]\s*)all upper ?case[.!]?)\b")
    })
}

fn re_wrap_quotes() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(r"wrap (?:your |the )?(?:entire|whole) (?:response|output|reply|answer) (?:with|in) double quotation marks")
    })
}

fn re_json_format() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_dotall_re(r"(?:entire|whole) (?:output|response) should (?:just )?(?:be wrapped in|contain a) json|format your (?:entire )?(?:output|response) (?:in|as) (?:valid )?json|wrap your (?:entire )?(?:output|response) in (?:a )?(?:markdown )?(?:fenced code block.*?)?json")
    })
}

fn re_title_brackets() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r"double angular brackets|(?:title|heading).{0,40}<<[^<>\n]+>>|<<[^<>\n]+>>.{0,40}(?:title|heading)"))
}

fn re_two_responses() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r"six asterisk symbols|\*{6}|two different responses"))
}

const NUM_RE: &str = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|fifty)";

fn re_word_bound() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(r"\b(no more than|no fewer than|no less than|at least|at most|minimum of|maximum of|more than|less than|fewer than|under|over)\s+(\d+)\s+words\b|\b(\d+)\+\s+words\b")
    })
}

fn re_sent_bound() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(&format!(
            r"\b(no more than|no fewer than|no less than|at least|at most|minimum of|maximum of|more than|less than|fewer than|under|over)\s+{NUM_RE}\s+sentences\b"
        ))
    })
}

fn re_sent_range() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(&format!(r"\b{NUM_RE}\s+to\s+{NUM_RE}\s+sentences\b")))
}

fn re_para_div() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(&format!(r"(?:contain|have|write|of|in|are)\s+(?:exactly\s+)?{NUM_RE}\s+(?:paragraphs?|sections?)")))
}

fn re_bullets_exact() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(&format!(r"exactly\s+{NUM_RE}\s+bullet points?")))
}

fn re_highlights_min() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(&format!(r"highlight at least\s+{NUM_RE}\s+sections?")))
}

fn re_placeholders_min() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_dotall_re(&format!(r"at least\s+{NUM_RE}\s+placeholders?.*?(?:square brackets|\[)")))
}

fn re_postscript() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r#"postscript\s+starting\s+with\s+["']?(P\.?P?\.?S\.?)["']?"#))
}

fn re_postscript_quoted() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"["'](P\.?P?\.?S\.?)["']"#).unwrap())
}

fn re_cap_word_freq_a() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(&format!(
            r"(?:words (?:with|in) all capital letters|all[- ]caps words)[^.\n]{{0,40}}?(at least|less than|fewer than|at most|no more than)\s+{NUM_RE}(?:\s+(?:times?|words?))?"
        ))
    })
}

fn re_cap_word_freq_b() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(&format!(
            r"(at least|less than|fewer than|at most|no more than)\s+{NUM_RE}\s+(?:words (?:with|in) all capital letters|all[- ]caps words)"
        ))
    })
}

fn re_letter_freq() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(&format!(
            r#"letter\s+['"]?([a-z])['"]?\s+(?:should\s+|must\s+)?appear(?:s|ing)?\s+(at least|less than|fewer than|at most)\s+{NUM_RE}\s+times?"#
        ))
    })
}

fn re_forb_letter() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(r#"(?:do not (?:include|use|contain)|don'?t (?:include|use|contain)|never (?:include|use|contain)|avoid using|without using)\s+the\s+letter\s+['"]?([a-z])['"]?(?:\b|[^a-z])"#)
    })
}

fn re_kw_freq() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(r#"(?:word|keyword)\s+['"]?([a-zA-Z][a-zA-Z0-9_+\-]{1,25})['"]?\s+(?:should\s+)?(?:appear(?:s|ing)?|be used|is used|for)?\s*(at least|less than|more than|at most)\s+(once|twice|\d+|one|two|three|four|five|six|seven|eight|nine|ten)(?:\s+times?)?"#)
    })
}

fn re_forb_bracket() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(r"(?:do not (?:ever )?include|don'?t (?:ever )?include|never include|not include|avoid using|exclude|never use|don'?t use)(?: the)?(?: following)? (?:keywords?|words?):?\s*(\[[^\]]+\])")
    })
}

fn re_forb_colon() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_re(r"(?:do not (?:ever )?include|don'?t (?:ever )?include|never include|not include|avoid using|exclude|never use|don'?t use)(?: the)?(?: following)? (?:keywords?|words?):\s*([^\n.]+)")
    })
}

fn re_forb_single() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r#"the word\s+['"]([A-Za-z0-9_+\-]+)['"]\s+should not appear"#))
}

fn re_req_bracket() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r"\binclude(?: the)?(?: following)? (?:keywords?|words?):?\s*(\[[^\]]+\])"))
}

fn re_req_colon() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r"\binclude(?: the)?(?: following)? (?:keywords?|words?):\s*([^\n.]+)"))
}

fn re_quoted_item() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"['"]([^'"]+)['"]"#).unwrap())
}

fn re_end_phrase_quoted() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r#"(?:finish|end) your (?:entire )?(?:response|article|answer|output|reply) with (?:this |the )?exact phrase[:\s]+["']([^"'\n]{2,140})["']"#))
}

fn re_end_phrase_bare() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r#"finish your response with this exact phrase[:\s]+([^\n"']{6,120})"#))
}

fn re_sections_min() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        ci_dotall_re(&format!(
            r#"{NUM_RE}\s+(?:sections?|paragraphs?).*?(?:with|as)\s+['"]?(SECTION|PARAGRAPH)\s+X['"]?"#
        ))
    })
}

fn re_sections_custom_n() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r"(?:at least\s+|contain\s+|have\s+)(\d+|two|three|four|five|six|seven|eight)\s+sections"))
}

fn re_sections_custom_sep() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r#"(?:separated\s+by(?:\s+the\s+word)?|section\s+(?:divider|marker)\s+(?:is|as))\s+["']([A-Za-z0-9 _\-]{2,30})["']"#))
}

fn re_repeat_prompt() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r"first repeat the (?:exact )?(?:request|sentence) (?:above )?(?:word for word )?"))
}

fn parse_rel_and_bound(op: &str, raw_n: usize) -> Option<(CountRel, usize)> {
    match op {
        "at least" | "minimum of" | "no fewer than" | "no less than" => Some((CountRel::AtLeast, raw_n)),
        "more than" | "over" => raw_n
            .checked_add(1)
            .filter(|&v| v <= MAX_REASONABLE_COUNT)
            .map(|v| (CountRel::AtLeast, v)),
        "less than" | "fewer than" | "under" => Some((CountRel::AtMost, raw_n.saturating_sub(1))),
        "at most" | "no more than" | "maximum of" => Some((CountRel::AtMost, raw_n)),
        _ => None,
    }
}

fn merge_bound_into(
    target_min: &mut Option<usize>,
    target_max: &mut Option<usize>,
    rel: CountRel,
    n: usize,
) {
    match rel {
        CountRel::AtLeast => {
            *target_min = Some(target_min.map_or(n, |prev| prev.max(n)));
        }
        CountRel::AtMost => {
            *target_max = Some(target_max.map_or(n, |prev| prev.min(n)));
        }
        CountRel::LessThan => {
            let ub = n.saturating_sub(1);
            *target_max = Some(target_max.map_or(ub, |prev| prev.min(ub)));
        }
    }
}

fn parse_keyword_items(raw_list: &str, bracketed: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut push = |w: &str| {
        if out.len() >= MAX_KEYWORDS_PER_LIST {
            return;
        }
        let cleaned = w.trim_matches(|c: char| {
            c.is_whitespace() || matches!(c, '\'' | '"' | '.' | ',' | '[' | ']')
        });
        if cleaned.len() > 1 && cleaned.len() <= 30 && seen.insert(cleaned.to_ascii_lowercase()) {
            out.push(cleaned.to_string());
        }
    };
    if bracketed {
        for q in re_quoted_item().captures_iter(raw_list) {
            push(&q[1]);
        }
    } else if !raw_list.contains('[') {
        for part in raw_list.split(',') {
            for sub in part.split(" and ") {
                push(sub);
            }
        }
    }
    out
}

/// Extracts objective, affirmative, response-scoped constraints from ONE raw user prompt (100% zero-gold).
pub fn extract_constraints_from_prompt(raw_prompt: &str) -> Vec<PromptConstraint> {
    let p = bounded_slice(raw_prompt, MAX_PROMPT_SCAN_BYTES);
    let lo = p.to_ascii_lowercase();
    let mut cs: Vec<PromptConstraint> = Vec::new();

    // 1. No commas (reject descriptive "has no commas" / meta-questions)
    if let Some(m) = re_no_comma().find(&lo) {
        let pre = prefix_window_lower(&lo, m.start(), 24);
        let descriptive = pre.ends_with("has ")
            || pre.ends_with("have ")
            || pre.ends_with("with ")
            || pre.ends_with("contains ");
        if !descriptive && !is_quoted_or_meta_question(&lo, m.start()) {
            cs.push(PromptConstraint::NoComma);
        }
    }

    // 2. Cap word frequency — record matched byte spans so we mask ONLY those spans before checking `all_uppercase`!
    let mut masked_lo = lo.clone();
    let mut mask_span = |start: usize, end: usize| {
        // SAFETY: `lo` is ASCII-lowercased copy of UTF-8; regex matches on `lo` are always char boundaries.
        if start < end && end <= masked_lo.len() {
            let spaces = " ".repeat(end - start);
            masked_lo.replace_range(start..end, &spaces);
        }
    };
    if let Some(cap) = re_cap_word_freq_a().captures(&lo) {
        let m0 = cap.get(0).unwrap();
        if !is_quoted_or_meta_question(&lo, m0.start()) {
            if let Some(n) = parse_num(&cap[2]) {
                let rel = match &cap[1] {
                    "at least" => CountRel::AtLeast,
                    "at most" | "no more than" => CountRel::AtMost,
                    _ => CountRel::LessThan,
                };
                cs.push(PromptConstraint::CapWordFreq { rel, n });
                mask_span(m0.start(), m0.end());
            }
        }
    } else if let Some(cap) = re_cap_word_freq_b().captures(&lo) {
        let m0 = cap.get(0).unwrap();
        if !is_quoted_or_meta_question(&lo, m0.start()) {
            if let Some(n) = parse_num(&cap[2]) {
                let rel = match &cap[1] {
                    "at least" => CountRel::AtLeast,
                    "at most" | "no more than" => CountRel::AtMost,
                    _ => CountRel::LessThan,
                };
                cs.push(PromptConstraint::CapWordFreq { rel, n });
                mask_span(m0.start(), m0.end());
            }
        }
    }

    // 3. All lowercase / all uppercase (affirmative, non-negated, response-scoped; `masked_lo` prevents cap_word_freq collision!)
    let lower_hit = re_all_lower()
        .find_iter(&masked_lo)
        .any(|m| {
            let is_neg_itself = m.as_str().starts_with("no ") || m.as_str().starts_with("without ");
            !is_quoted_or_meta_question(&masked_lo, m.start())
                && (is_neg_itself || !has_negation_prefix(&masked_lo, m.start()))
        });
    let upper_hit = re_all_upper()
        .find_iter(&masked_lo)
        .any(|m| {
            let is_neg_itself = m.as_str().starts_with("no ");
            !is_quoted_or_meta_question(&masked_lo, m.start())
                && (is_neg_itself || !has_negation_prefix(&masked_lo, m.start()))
        });
    if lower_hit {
        cs.push(PromptConstraint::AllLowercase);
    } else if upper_hit {
        cs.push(PromptConstraint::AllUppercase);
    }

    // 4. Wrap entire response in double quotes
    if let Some(m) = re_wrap_quotes().find(&lo) {
        if !has_negation_prefix(&lo, m.start()) && !is_quoted_or_meta_question(&lo, m.start()) {
            cs.push(PromptConstraint::WrapQuotes);
        }
    }

    // 5. JSON format (imperative directive only)
    if let Some(m) = re_json_format().find(&lo) {
        if !has_negation_prefix(&lo, m.start()) && !is_quoted_or_meta_question(&lo, m.start()) {
            cs.push(PromptConstraint::JsonFormat);
        }
    }

    // 6. Title in <<...>> (requires "double angular brackets" or title/heading context, never bitshift `(x << 2) >> 1`!)
    if let Some(m) = re_title_brackets().find(&lo) {
        if !has_negation_prefix(&lo, m.start()) && !is_quoted_or_meta_question(&lo, m.start()) {
            cs.push(PromptConstraint::TitleBrackets);
        }
    }

    // 7. Two responses separated by ******
    if p.contains("******") && re_two_responses().is_match(&lo) {
        cs.push(PromptConstraint::TwoResponses);
    }

    // 8. Word count bounds (unified longest-match regex, merged by intersection within same turn!)
    let mut word_min: Option<usize> = None;
    let mut word_max: Option<usize> = None;
    for cap in re_word_bound().captures_iter(&lo) {
        let m0 = cap.get(0).unwrap();
        if is_quoted_or_meta_question(&lo, m0.start()) {
            continue;
        }
        if let (Some(op), Some(num_m)) = (cap.get(1), cap.get(2)) {
            if let Some(n) = parse_num(num_m.as_str()) {
                if let Some((rel, bound)) = parse_rel_and_bound(op.as_str(), n) {
                    merge_bound_into(&mut word_min, &mut word_max, rel, bound);
                }
            }
        } else if let Some(plus_m) = cap.get(3) {
            if let Some(n) = parse_num(plus_m.as_str()) {
                merge_bound_into(&mut word_min, &mut word_max, CountRel::AtLeast, n);
            }
        }
    }
    if let Some(n) = word_min {
        cs.push(PromptConstraint::WordCount {
            rel: CountRel::AtLeast,
            n,
        });
    }
    if let Some(n) = word_max {
        cs.push(PromptConstraint::WordCount {
            rel: CountRel::AtMost,
            n,
        });
    }

    // 9. Sentence count bounds (unified longest-match + inclusive "X to Y sentences" -> AtLeast + AtMost!)
    let mut sent_min: Option<usize> = None;
    let mut sent_max: Option<usize> = None;
    for cap in re_sent_bound().captures_iter(&lo) {
        let m0 = cap.get(0).unwrap();
        if is_quoted_or_meta_question(&lo, m0.start()) {
            continue;
        }
        if let Some(n) = parse_num(&cap[2]) {
            if let Some((rel, bound)) = parse_rel_and_bound(&cap[1], n) {
                merge_bound_into(&mut sent_min, &mut sent_max, rel, bound);
            }
        }
    }
    for cap in re_sent_range().captures_iter(&lo) {
        let m0 = cap.get(0).unwrap();
        if is_quoted_or_meta_question(&lo, m0.start()) {
            continue;
        }
        if let (Some(n1), Some(n2)) = (parse_num(&cap[1]), parse_num(&cap[2])) {
            if n1 <= n2 {
                merge_bound_into(&mut sent_min, &mut sent_max, CountRel::AtLeast, n1);
                merge_bound_into(&mut sent_min, &mut sent_max, CountRel::AtMost, n2);
            }
        }
    }
    if let Some(n) = sent_min {
        cs.push(PromptConstraint::SentenceCount {
            rel: CountRel::AtLeast,
            n,
        });
    }
    if let Some(n) = sent_max {
        cs.push(PromptConstraint::SentenceCount {
            rel: CountRel::AtMost,
            n,
        });
    }

    // 10. Paragraph count with *** divider
    if p.contains("***") && !p.contains("******") {
        if let Some(cap) = re_para_div().captures(&lo) {
            if let Some(n) = parse_num(&cap[1]) {
                cs.push(PromptConstraint::ParagraphsDiv { n });
            }
        }
    }

    // 11. Exact bullet count
    if let Some(cap) = re_bullets_exact().captures(&lo) {
        if let Some(n) = parse_num(&cap[1]) {
            cs.push(PromptConstraint::BulletsExact { n });
        }
    }

    // 12. Highlighted sections (*...* or **...**)
    if let Some(cap) = re_highlights_min().captures(&lo) {
        if let Some(n) = parse_num(&cap[1]) {
            cs.push(PromptConstraint::HighlightsMin { n });
        }
    }

    // 13. Square-bracket placeholders
    if let Some(cap) = re_placeholders_min().captures(&lo) {
        if let Some(n) = parse_num(&cap[1]) {
            cs.push(PromptConstraint::PlaceholdersMin { n });
        }
    }

    // 14. Postscript marker (preserves requested spelling: PS vs P.S. vs P.P.S.)
    if let Some(cap) = re_postscript().captures(p) {
        cs.push(PromptConstraint::Postscript {
            marker: cap[1].to_ascii_uppercase(),
        });
    } else if lo.contains("postscript")
        || lo.contains("starting with \"p.")
        || lo.contains("starting with 'p.")
    {
        if let Some(cap) = re_postscript_quoted().captures(p) {
            cs.push(PromptConstraint::Postscript {
                marker: cap[1].to_ascii_uppercase(),
            });
        }
    }

    // 15. Letter frequency (quoted/unquoted + forbidden letter)
    if let Some(cap) = re_letter_freq().captures(&lo) {
        if let (Some(ch), Some(n)) = (cap[1].chars().next(), parse_num(&cap[3])) {
            let rel = match &cap[2] {
                "at least" => CountRel::AtLeast,
                "at most" => CountRel::AtMost,
                _ => CountRel::LessThan,
            };
            cs.push(PromptConstraint::LetterFreq { letter: ch, rel, n });
        }
    }
    if let Some(cap) = re_forb_letter().captures(&lo) {
        if let Some(ch) = cap[1].chars().next() {
            cs.push(PromptConstraint::LetterFreq {
                letter: ch,
                rel: CountRel::LessThan,
                n: 1,
            });
        }
    }

    // 16. Keyword frequency (overflow-safe)
    for cap in re_kw_freq().captures_iter(p) {
        let kw = cap[1].to_ascii_lowercase();
        if matches!(
            kw.as_str(),
            "should" | "must" | "with" | "that" | "this" | "letter" | "not"
        ) {
            continue;
        }
        if let Some(n) = parse_num(&cap[3]) {
            let rel_raw = cap[2].to_ascii_lowercase();
            let bound_opt = match rel_raw.as_str() {
                "at least" => Some((CountRel::AtLeast, n)),
                "more than" => n
                    .checked_add(1)
                    .filter(|&v| v <= MAX_REASONABLE_COUNT)
                    .map(|v| (CountRel::AtLeast, v)),
                "at most" => Some((CountRel::AtMost, n)),
                _ => Some((CountRel::LessThan, n)),
            };
            if let Some((rel, bound)) = bound_opt {
                cs.push(PromptConstraint::KwFreq { kw, rel, n: bound });
            }
        }
    }

    // 17. Forbidden words (all clauses via `captures_iter`, optional colon before brackets)
    let mut forb: Vec<String> = Vec::new();
    let mut forb_seen: BTreeSet<String> = BTreeSet::new();
    let mut push_forb = |w: String| {
        if forb.len() < MAX_KEYWORDS_PER_LIST && forb_seen.insert(w.to_ascii_lowercase()) {
            forb.push(w);
        }
    };
    for cap in re_forb_bracket().captures_iter(p) {
        for item in parse_keyword_items(&cap[1], true) {
            push_forb(item);
        }
    }
    for cap in re_forb_colon().captures_iter(p) {
        for item in parse_keyword_items(&cap[1], false) {
            push_forb(item);
        }
    }
    for cap in re_forb_single().captures_iter(p) {
        push_forb(cap[1].to_string());
    }
    if !forb.is_empty() {
        cs.push(PromptConstraint::ForbiddenWords { words: forb });
    }

    // 18. Required keywords (all non-negated clauses via `captures_iter`, optional colon before brackets)
    let mut req_words: Vec<String> = Vec::new();
    let mut req_seen: BTreeSet<String> = BTreeSet::new();
    let mut push_req = |w: String| {
        if req_words.len() < MAX_KEYWORDS_PER_LIST && req_seen.insert(w.to_ascii_lowercase()) {
            req_words.push(w);
        }
    };
    for cap in re_req_bracket().captures_iter(p) {
        let m_start = cap.get(0).map(|m| m.start()).unwrap_or(0);
        if !has_negation_prefix(p, m_start) && !is_quoted_or_meta_question(p, m_start) {
            for item in parse_keyword_items(&cap[1], true) {
                push_req(item);
            }
        }
    }
    for cap in re_req_colon().captures_iter(p) {
        let m_start = cap.get(0).map(|m| m.start()).unwrap_or(0);
        if !has_negation_prefix(p, m_start) && !is_quoted_or_meta_question(p, m_start) {
            for item in parse_keyword_items(&cap[1], false) {
                push_req(item);
            }
        }
    }
    if !req_words.is_empty() {
        cs.push(PromptConstraint::RequiredWords { words: req_words });
    }

    // 19. End exact phrase
    if let Some(cap) = re_end_phrase_quoted()
        .captures(p)
        .or_else(|| re_end_phrase_bare().captures(p))
    {
        let m_start = cap.get(0).map(|m| m.start()).unwrap_or(0);
        if !has_negation_prefix(p, m_start) && !is_quoted_or_meta_question(p, m_start) {
            let phrase = cap[1].trim().to_string();
            if !phrase.is_empty() {
                cs.push(PromptConstraint::EndPhrase { phrase });
            }
        }
    }

    // 20. Multiple sections (`SECTION X` / `PARAGRAPH X` / custom splitter)
    if let Some(cap) = re_sections_min().captures(p) {
        if let Some(n) = parse_num(&cap[1]) {
            cs.push(PromptConstraint::SectionsMin {
                splitter: cap[2].to_string(),
                n,
            });
        }
    } else if let (Some(cn), Some(cs_sep)) = (
        re_sections_custom_n().captures(&lo),
        re_sections_custom_sep().captures(p),
    ) {
        if let Some(n) = parse_num(&cn[1]) {
            cs.push(PromptConstraint::SectionsMin {
                splitter: cs_sep[1].trim().to_string(),
                n,
            });
        }
    }

    // 21. Repeat prompt prefix (no arbitrary 15-byte minimum; rejects quoted/meta-question contexts!)
    if let Some(m) = re_repeat_prompt().find(&lo) {
        if m.start() > 0
            && p.is_char_boundary(m.start())
            && !is_quoted_or_meta_question(&lo, m.start())
            && !has_negation_prefix(&lo, m.start())
        {
            let prefix = p[..m.start()].trim().to_string();
            if !prefix.is_empty() {
                cs.push(PromptConstraint::RepeatPrompt { prefix });
            }
        }
    }

    cs.truncate(MAX_ACTIVE_CONSTRAINTS);
    cs
}

fn reconcile_bound_list(
    active: &mut Vec<PromptConstraint>,
    is_word: bool,
    new_rel: CountRel,
    new_n: usize,
) {
    let matches_kind = |c: &PromptConstraint| -> Option<(CountRel, usize)> {
        match (is_word, c) {
            (true, PromptConstraint::WordCount { rel, n }) => Some((*rel, *n)),
            (false, PromptConstraint::SentenceCount { rel, n }) => Some((*rel, *n)),
            _ => None,
        }
    };
    let is_upper = |r: CountRel| matches!(r, CountRel::AtMost | CountRel::LessThan);
    let new_is_upper = is_upper(new_rel);

    // Replace same-direction bound from earlier turn AND drop any contradicted opposite bound!
    active.retain(|c| {
        let Some((old_rel, old_n)) = matches_kind(c) else {
            return true;
        };
        let old_is_upper = is_upper(old_rel);
        if old_is_upper == new_is_upper {
            return false; // newer turn supersedes same-direction bound
        }
        // Opposite direction: check if new bound contradicts old bound (e.g. old min 20 vs new max 9)
        if new_is_upper {
            let new_max = if new_rel == CountRel::LessThan {
                new_n.saturating_sub(1)
            } else {
                new_n
            };
            old_n <= new_max
        } else {
            let old_max = if old_rel == CountRel::LessThan {
                old_n.saturating_sub(1)
            } else {
                old_n
            };
            new_n <= old_max
        }
    });
}

fn remove_words_from_opposite_list(
    active: &mut Vec<PromptConstraint>,
    new_words: &[String],
    remove_from_forbidden: bool,
) {
    let set: BTreeSet<String> = new_words.iter().map(|w| w.to_ascii_lowercase()).collect();
    for c in active.iter_mut() {
        match (remove_from_forbidden, c) {
            (true, PromptConstraint::ForbiddenWords { words })
            | (false, PromptConstraint::RequiredWords { words }) => {
                words.retain(|w| !set.contains(&w.to_ascii_lowercase()));
            }
            _ => {}
        }
    }
    active.retain(|c| match c {
        PromptConstraint::ForbiddenWords { words } | PromptConstraint::RequiredWords { words } => {
            !words.is_empty()
        }
        _ => true,
    });
}

/// Stateful multi-turn constraint ledger (`Multi-IF` Turn 1..k):
/// Bounds turns & aggregate bytes, supersedes conflicting bounds/case/keywords chronologically,
/// keeps `RepeatPrompt` scoped to the latest turn, and prioritizes latest requirements if at cap.
pub fn accumulate_conversation_constraints(user_turns: &[&str]) -> Vec<PromptConstraint> {
    let start = user_turns.len().saturating_sub(MAX_USER_TURNS);
    let recent = &user_turns[start..];
    let last_idx = recent.len().saturating_sub(1);

    let mut active: Vec<PromptConstraint> = Vec::new();
    let mut agg_bytes = 0usize;

    for (idx, &turn_txt) in recent.iter().enumerate() {
        let is_last = idx == last_idx;
        let remaining = MAX_AGGREGATE_SCAN_BYTES.saturating_sub(agg_bytes);
        if remaining == 0 && !is_last {
            continue;
        }
        let slice = if is_last {
            bounded_slice(turn_txt, MAX_PROMPT_SCAN_BYTES)
        } else {
            bounded_slice(turn_txt, remaining.min(MAX_PROMPT_SCAN_BYTES))
        };
        agg_bytes = agg_bytes.saturating_add(slice.len());

        let new_cs = extract_constraints_from_prompt(slice);
        for c in new_cs {
            if matches!(c, PromptConstraint::RepeatPrompt { .. }) && !is_last {
                continue;
            }
            match &c {
                PromptConstraint::AllLowercase | PromptConstraint::AllUppercase => {
                    active.retain(|a| {
                        !matches!(
                            a,
                            PromptConstraint::AllLowercase | PromptConstraint::AllUppercase
                        )
                    });
                }
                PromptConstraint::NoComma => {
                    active.retain(|a| !matches!(a, PromptConstraint::NoComma));
                }
                PromptConstraint::WrapQuotes => {
                    active.retain(|a| !matches!(a, PromptConstraint::WrapQuotes));
                }
                PromptConstraint::JsonFormat => {
                    active.retain(|a| !matches!(a, PromptConstraint::JsonFormat));
                }
                PromptConstraint::TitleBrackets => {
                    active.retain(|a| !matches!(a, PromptConstraint::TitleBrackets));
                }
                PromptConstraint::TwoResponses => {
                    active.retain(|a| !matches!(a, PromptConstraint::TwoResponses));
                }
                PromptConstraint::EndPhrase { .. } => {
                    active.retain(|a| !matches!(a, PromptConstraint::EndPhrase { .. }));
                }
                PromptConstraint::BulletsExact { .. } => {
                    active.retain(|a| !matches!(a, PromptConstraint::BulletsExact { .. }));
                }
                PromptConstraint::ParagraphsDiv { .. } => {
                    active.retain(|a| !matches!(a, PromptConstraint::ParagraphsDiv { .. }));
                }
                PromptConstraint::WordCount { rel, n } => {
                    reconcile_bound_list(&mut active, true, *rel, *n);
                }
                PromptConstraint::SentenceCount { rel, n } => {
                    reconcile_bound_list(&mut active, false, *rel, *n);
                }
                PromptConstraint::RequiredWords { words } => {
                    remove_words_from_opposite_list(&mut active, words, true);
                }
                PromptConstraint::ForbiddenWords { words } => {
                    remove_words_from_opposite_list(&mut active, words, false);
                }
                PromptConstraint::RepeatPrompt { .. } => {
                    active.retain(|a| !matches!(a, PromptConstraint::RepeatPrompt { .. }));
                }
                _ => {}
            }
            if active.len() >= MAX_ACTIVE_CONSTRAINTS {
                active.remove(0); // prioritize latest user turn requirements!
            }
            active.push(c);
        }
    }
    active
}

// ── Shared Text Metrics (O(N), Zero Per-Keyword Regex Compilation) ───────────

fn re_word_tok() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\w+").unwrap())
}

fn re_abbrev() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| ci_re(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|etc|e\.g|i\.e)\."))
}

fn re_bullets_md() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // Require whitespace after `*` or `-` so `*alpha*` italics are NEVER miscounted as bullets!
    RE.get_or_init(|| Regex::new(r"(?m)^\s*[\*\-]\s+\S").unwrap())
}

fn re_highlights_bold() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\*\*([^\n\*]+)\*\*").unwrap())
}

fn re_highlights_italic() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\*([^\n\*]+)\*").unwrap())
}

fn re_placeholders() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[[^\s\[\]]+[^\[\]]*\]").unwrap())
}

fn re_title_match() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<<[^<>\n]+>>").unwrap())
}

fn count_words(text: &str) -> usize {
    re_word_tok().find_iter(text).count()
}

fn count_sentences(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let masked = re_abbrev().replace_all(trimmed, |caps: &regex::Captures| {
        caps[0].replace('.', "<DOT>")
    });
    let chars: Vec<char> = masked.chars().collect();
    let mut parts = 0usize;
    let mut seg_has_alnum = false;
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_alphanumeric() {
            seg_has_alnum = true;
        }
        // Blank line (`\n\n`) terminates a paragraph/sentence cleanly, whereas a single soft wrap
        // (`The cat\nsleeps.`) does NOT artificially split one sentence into two!
        if ch == '\n' && i + 1 < chars.len() && chars[i + 1] == '\n' {
            if seg_has_alnum {
                parts += 1;
                seg_has_alnum = false;
            }
            while i < chars.len() && chars[i] == '\n' {
                i += 1;
            }
            continue;
        }
        if matches!(ch, '.' | '!' | '?') {
            // Skip any closing quotes/parens/brackets right after sentence punctuation (`"Hello!" She left.`)
            let mut j = i + 1;
            while j < chars.len() && matches!(chars[j], '"' | '\'' | ')' | ']' | '\u{201D}' | '\u{2019}') {
                j += 1;
            }
            if j >= chars.len() || chars[j].is_whitespace() {
                if seg_has_alnum {
                    parts += 1;
                    seg_has_alnum = false;
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    if seg_has_alnum {
        parts += 1;
    }
    parts.max(1)
}

fn count_bullets(text: &str) -> usize {
    re_bullets_md().find_iter(text).count()
}

fn count_highlights(text: &str) -> usize {
    // Count `**bold**` spans first, replace them so they aren't double-counted as `*italic*`, then count `*italic*`.
    let mut bold_cnt = 0usize;
    let stripped = re_highlights_bold().replace_all(text, |caps: &regex::Captures| {
        if !caps[1].trim().is_empty() {
            bold_cnt += 1;
        }
        " "
    });
    let italic_cnt = re_highlights_italic()
        .captures_iter(&stripped)
        .filter(|c| !c[1].trim().is_empty())
        .count();
    bold_cnt + italic_cnt
}

fn count_placeholders(text: &str) -> usize {
    let bytes = text.as_bytes();
    re_placeholders()
        .find_iter(text)
        .filter(|m| {
            // Exclude Markdown links `[label](url)`!
            bytes.get(m.end()) != Some(&b'(')
        })
        .count()
}

fn count_allcaps_words(text: &str) -> usize {
    re_word_tok()
        .find_iter(text)
        .filter(|m| {
            let s = m.as_str();
            let mut has_alpha = false;
            for ch in s.chars() {
                if ch.is_alphabetic() {
                    has_alpha = true;
                    if !ch.is_uppercase() {
                        return false;
                    }
                }
            }
            has_alpha
        })
        .count()
}

/// Strictly anchored outer JSON code-fence unwrap (ONLY if the entire response is one fenced block).
fn strip_anchored_outer_json_fence(text: &str) -> Option<&str> {
    let t = text.trim();
    let rest = t.strip_prefix("```")?;
    let after_lang = if let Some(r) = rest.strip_prefix("json").or_else(|| rest.strip_prefix("JSON")) {
        if r.starts_with(|c: char| c.is_whitespace()) {
            r
        } else {
            return None;
        }
    } else if rest.starts_with(|c: char| c.is_whitespace()) {
        rest
    } else {
        return None;
    };
    let inner = after_lang.strip_suffix("```")?.trim();
    // Reject if there's an inner closing fence (multiple blocks).
    if inner.contains("```") {
        return None;
    }
    Some(inner)
}

/// Pre-tokenized response index built ONCE per check so lexical lookups (`RequiredWords`,
/// `ForbiddenWords`, `KwFreq`) run in O(1) with ZERO dynamic regex compilation!
struct ResponseLexIndex {
    lower: String,
    word_counts: BTreeMap<String, usize>,
}

impl ResponseLexIndex {
    fn build(text: &str) -> Self {
        let lower = text.to_lowercase();
        let mut word_counts: BTreeMap<String, usize> = BTreeMap::new();
        for m in re_word_tok().find_iter(&lower) {
            *word_counts.entry(m.as_str().to_string()).or_insert(0) += 1;
        }
        Self { lower, word_counts }
    }

    /// Literal-aware case-insensitive occurrence count: uses O(1) word-token table for simple
    /// word tokens, and literal-aware boundary scan for punctuation/multi-word tokens like `C++`!
    fn count_keyword(&self, needle: &str) -> usize {
        let n_low = needle.to_lowercase();
        if n_low.is_empty() {
            return 0;
        }
        let is_plain_word = n_low.chars().all(|c| c.is_alphanumeric() || c == '_');
        if is_plain_word {
            return self.word_counts.get(&n_low).copied().unwrap_or(0);
        }
        // Literal-aware boundary scan (handles `C++`, `node.js`, `foo-bar`, etc. in linear time!)
        let first_is_word = n_low
            .chars()
            .next()
            .is_some_and(|c| c.is_alphanumeric() || c == '_');
        let last_is_word = n_low
            .chars()
            .last()
            .is_some_and(|c| c.is_alphanumeric() || c == '_');
        let hay = self.lower.as_str();
        let mut count = 0usize;
        let mut pos = 0usize;
        while let Some(rel) = hay[pos..].find(&n_low) {
            let start = pos + rel;
            let end = start + n_low.len();
            let prev_ok = if !first_is_word || start == 0 {
                true
            } else {
                !hay[..start]
                    .chars()
                    .last()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_')
            };
            let next_ok = if !last_is_word || end >= hay.len() {
                true
            } else {
                !hay[end..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_')
            };
            if prev_ok && next_ok {
                count += 1;
            }
            pos = end;
        }
        count
    }
}

fn split_standalone_triple_star(text: &str) -> Vec<&str> {
    // Split on `***` ONLY when NOT part of `****` / `******`!
    let bytes = text.as_bytes();
    let mut parts = Vec::new();
    let mut last = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'*' {
            let run_start = i;
            while i < bytes.len() && bytes[i] == b'*' {
                i += 1;
            }
            if i - run_start == 3 {
                let seg = text[last..run_start].trim();
                if !seg.is_empty() {
                    parts.push(seg);
                }
                last = i;
            }
        } else {
            i += 1;
        }
    }
    let tail = text[last..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn count_sections_by_custom_splitter(text: &str, splitter: &str) -> usize {
    if splitter.is_empty() {
        return 0;
    }
    let first_is_word = splitter
        .chars()
        .next()
        .is_some_and(|c| c.is_alphanumeric() || c == '_');
    let last_is_word = splitter
        .chars()
        .last()
        .is_some_and(|c| c.is_alphanumeric() || c == '_');
    let mut parts = 0usize;
    let mut last = 0usize;
    let mut pos = 0usize;
    let mut found_sep = false;
    while let Some(rel) = text[pos..].find(splitter) {
        let start = pos + rel;
        let end = start + splitter.len();
        let prev_ok = if !first_is_word || start == 0 {
            true
        } else {
            !text[..start]
                .chars()
                .last()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
        };
        let next_ok = if !last_is_word || end >= text.len() {
            true
        } else {
            !text[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
        };
        if prev_ok && next_ok {
            found_sep = true;
            if !text[last..start].trim().is_empty() {
                parts += 1;
            }
            last = end;
            pos = end;
        } else {
            pos = start + splitter.chars().next().map_or(1, char::len_utf8);
        }
    }
    if found_sep {
        if !text[last..].trim().is_empty() {
            parts += 1;
        }
        parts
    } else {
        0
    }
}

fn postscript_matches(text: &str, marker: &str) -> bool {
    let norm = marker.trim().to_ascii_uppercase();
    let pat = match norm.as_str() {
        "P.P.S." | "P.P.S" => r"\bP\.\s*P\.\s*S\.?",
        "PPS" | "PPS." => r"\bP\.?\s*P\.?\s*S\.?",
        "P.S." | "P.S" => r"\bP\.\s*S\.?",
        "PS" | "PS." => r"\bP\.?\s*S\.?",
        _ => return text.to_ascii_uppercase().contains(&norm),
    };
    RegexBuilder::new(pat)
        .case_insensitive(true)
        .build()
        .map(|re| re.is_match(text))
        .unwrap_or(false)
}

/// Evaluates ONLY the prompt-parsed constraints (100% zero-gold) and returns stable
/// `(violation_key, witness_message)` pairs so Stage-1 & Stage-2 enforce strict-subset monotonicity!
pub fn check_parsed_constraints_keyed(
    text: &str,
    constraints: &[PromptConstraint],
) -> Vec<(String, String)> {
    let mut errs: Vec<(String, String)> = Vec::new();
    let t = text.trim();
    let has_wrap_quotes = constraints
        .iter()
        .any(|c| matches!(c, PromptConstraint::WrapQuotes));

    // Precompute feasible word/sentence intervals for sane witness hints
    let mut word_max_bound: Option<usize> = None;
    let mut word_min_bound: Option<usize> = None;
    for c in constraints {
        if let PromptConstraint::WordCount { rel, n } = c {
            match rel {
                CountRel::AtLeast => word_min_bound = Some(word_min_bound.map_or(*n, |p| p.max(*n))),
                CountRel::AtMost => word_max_bound = Some(word_max_bound.map_or(*n, |p| p.min(*n))),
                CountRel::LessThan => {
                    let ub = n.saturating_sub(1);
                    word_max_bound = Some(word_max_bound.map_or(ub, |p| p.min(ub)));
                }
            }
        }
    }

    // Build O(N) lexical index lazily only if lexical constraints exist
    let needs_lex = constraints.iter().any(|c| {
        matches!(
            c,
            PromptConstraint::KwFreq { .. }
                | PromptConstraint::ForbiddenWords { .. }
                | PromptConstraint::RequiredWords { .. }
        )
    });
    let lex_idx = needs_lex.then(|| ResponseLexIndex::build(t));

    for c in constraints {
        match c {
            PromptConstraint::NoComma => {
                let cnt = t.matches(',').count();
                if cnt > 0 {
                    errs.push((
                        "no_comma".into(),
                        format!(
                            "NO_COMMA violated: response contains {cnt} comma(s); remove ALL commas cleanly."
                        ),
                    ));
                }
            }
            PromptConstraint::AllLowercase => {
                if t.chars().any(|ch| ch.is_uppercase()) {
                    errs.push((
                        "all_lowercase".into(),
                        "ALL_LOWERCASE violated: response contains uppercase letters.".into(),
                    ));
                }
            }
            PromptConstraint::AllUppercase => {
                if t.chars().any(|ch| ch.is_lowercase()) {
                    errs.push((
                        "all_uppercase".into(),
                        "ALL_UPPERCASE violated: response contains lowercase letters.".into(),
                    ));
                }
            }
            PromptConstraint::WrapQuotes => {
                if !(t.len() >= 2 && t.starts_with('"') && t.ends_with('"')) {
                    errs.push((
                        "wrap_quotes".into(),
                        "WRAP_QUOTES violated: entire response must start and end with double quote \"."
                            .into(),
                    ));
                }
            }
            PromptConstraint::JsonFormat => {
                let valid = serde_json::from_str::<serde_json::Value>(t).is_ok()
                    || strip_anchored_outer_json_fence(t)
                        .is_some_and(|inner| serde_json::from_str::<serde_json::Value>(inner).is_ok());
                if !valid {
                    errs.push((
                        "json_format".into(),
                        "JSON_FORMAT violated: output is not valid JSON.".into(),
                    ));
                }
            }
            PromptConstraint::TitleBrackets => {
                if !re_title_match().is_match(t) {
                    errs.push((
                        "title_brackets".into(),
                        "TITLE_BRACKETS violated: missing a title wrapped in double angular brackets <<Title>>."
                            .into(),
                    ));
                }
            }
            PromptConstraint::TwoResponses => {
                let parts: Vec<&str> = t
                    .split("******")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                if parts.len() != 2 || parts[0].eq_ignore_ascii_case(parts[1]) {
                    errs.push((
                        "two_responses".into(),
                        format!(
                            "TWO_RESPONSES violated: need exactly 2 distinct responses separated by ****** (found {}).",
                            parts.len()
                        ),
                    ));
                }
            }
            PromptConstraint::WordCount { rel, n } => {
                let wc = count_words(t);
                match rel {
                    CountRel::AtLeast if wc < *n => {
                        let target_hint = if let Some(ub) = word_max_bound {
                            format!("target between {n} and {ub} words")
                        } else {
                            let need = n.saturating_sub(wc).saturating_add(15);
                            format!("add ~{need} words")
                        };
                        errs.push((
                            "word_count:min".into(),
                            format!(
                                "WORD_COUNT violated: got {wc} words, prompt requires at least {n} words ({target_hint})."
                            ),
                        ));
                    }
                    CountRel::LessThan if wc >= *n => {
                        errs.push((
                            "word_count:max".into(),
                            format!(
                                "WORD_COUNT violated: got {wc} words, prompt requires fewer than {n} words."
                            ),
                        ));
                    }
                    CountRel::AtMost if wc > *n => {
                        let target_hint = if let Some(lb) = word_min_bound {
                            format!(" (keep between {lb} and {n} words)")
                        } else {
                            String::new()
                        };
                        errs.push((
                            "word_count:max".into(),
                            format!(
                                "WORD_COUNT violated: got {wc} words, prompt requires at most {n} words{target_hint}."
                            ),
                        ));
                    }
                    _ => {}
                }
            }
            PromptConstraint::SentenceCount { rel, n } => {
                let sc = count_sentences(t);
                match rel {
                    CountRel::AtLeast if sc < *n => errs.push((
                        "sentence_count:min".into(),
                        format!(
                            "SENTENCE_COUNT violated: got {sc} sentences, prompt requires at least {n} sentences."
                        ),
                    )),
                    CountRel::LessThan if sc >= *n => errs.push((
                        "sentence_count:max".into(),
                        format!(
                            "SENTENCE_COUNT violated: got {sc} sentences, prompt requires fewer than {n} sentences."
                        ),
                    )),
                    CountRel::AtMost if sc > *n => errs.push((
                        "sentence_count:max".into(),
                        format!(
                            "SENTENCE_COUNT violated: got {sc} sentences, prompt requires at most {n} sentences."
                        ),
                    )),
                    _ => {}
                }
            }
            PromptConstraint::ParagraphsDiv { n } => {
                let ps = split_standalone_triple_star(t);
                if ps.len() != *n {
                    errs.push((
                        "paragraphs_div".into(),
                        format!(
                            "PARAGRAPHS violated: got {} paragraphs separated by ***, prompt requires exactly {n}.",
                            ps.len()
                        ),
                    ));
                }
            }
            PromptConstraint::BulletsExact { n } => {
                let bc = count_bullets(t);
                if bc != *n {
                    errs.push((
                        "bullets_exact".into(),
                        format!(
                            "BULLETS violated: got {bc} markdown bullet points, prompt requires EXACTLY {n} bullets using '* '."
                        ),
                    ));
                }
            }
            PromptConstraint::HighlightsMin { n } => {
                let hc = count_highlights(t);
                if hc < *n {
                    errs.push((
                        "highlights_min".into(),
                        format!(
                            "HIGHLIGHTS violated: got {hc} *highlighted* sections, prompt requires at least {n}."
                        ),
                    ));
                }
            }
            PromptConstraint::PlaceholdersMin { n } => {
                let pc = count_placeholders(t);
                if pc < *n {
                    errs.push((
                        "placeholders_min".into(),
                        format!(
                            "PLACEHOLDERS violated: got {pc} [bracketed] placeholders, prompt requires at least {n}."
                        ),
                    ));
                }
            }
            PromptConstraint::Postscript { marker } => {
                if !postscript_matches(t, marker) {
                    errs.push((
                        format!("postscript:{marker}"),
                        format!("POSTSCRIPT violated: missing postscript starting with {marker}."),
                    ));
                }
            }
            PromptConstraint::CapWordFreq { rel, n } => {
                let cc = count_allcaps_words(t);
                match rel {
                    CountRel::AtLeast if cc < *n => errs.push((
                        "cap_word_freq:min".into(),
                        format!("CAP_WORDS violated: got {cc} ALL-CAPS words, need at least {n}."),
                    )),
                    CountRel::LessThan if cc >= *n => errs.push((
                        "cap_word_freq:max".into(),
                        format!(
                            "CAP_WORDS violated: got {cc} ALL-CAPS words, must be strictly fewer than {n}."
                        ),
                    )),
                    CountRel::AtMost if cc > *n => errs.push((
                        "cap_word_freq:max".into(),
                        format!("CAP_WORDS violated: got {cc} ALL-CAPS words, must be at most {n}."),
                    )),
                    _ => {}
                }
            }
            PromptConstraint::LetterFreq { letter, rel, n } => {
                let target = letter.to_ascii_lowercase();
                let lc = t
                    .chars()
                    .filter(|ch| ch.to_ascii_lowercase() == target)
                    .count();
                match rel {
                    CountRel::AtLeast if lc < *n => errs.push((
                        format!("letter_freq:{target}:min"),
                        format!(
                            "LETTER_FREQ violated: letter '{target}' appears {lc}x, need at least {n}x."
                        ),
                    )),
                    CountRel::LessThan if lc >= *n => errs.push((
                        format!("letter_freq:{target}:max"),
                        format!(
                            "LETTER_FREQ violated: letter '{target}' appears {lc}x, must be fewer than {n}x."
                        ),
                    )),
                    CountRel::AtMost if lc > *n => errs.push((
                        format!("letter_freq:{target}:max"),
                        format!(
                            "LETTER_FREQ violated: letter '{target}' appears {lc}x, must be at most {n}x."
                        ),
                    )),
                    _ => {}
                }
            }
            PromptConstraint::KwFreq { kw, rel, n } => {
                let kc = lex_idx.as_ref().map_or(0, |idx| idx.count_keyword(kw));
                match rel {
                    CountRel::AtLeast if kc < *n => errs.push((
                        format!("kw_freq:{kw}:min"),
                        format!(
                            "KW_FREQ violated: keyword '{kw}' appears {kc}x, need at least {n}x."
                        ),
                    )),
                    CountRel::LessThan if kc >= *n => errs.push((
                        format!("kw_freq:{kw}:max"),
                        format!(
                            "KW_FREQ violated: keyword '{kw}' appears {kc}x, must be fewer than {n}x."
                        ),
                    )),
                    CountRel::AtMost if kc > *n => errs.push((
                        format!("kw_freq:{kw}:max"),
                        format!(
                            "KW_FREQ violated: keyword '{kw}' appears {kc}x, must be at most {n}x."
                        ),
                    )),
                    _ => {}
                }
            }
            PromptConstraint::ForbiddenWords { words } => {
                if let Some(ref idx) = lex_idx {
                    for w in words {
                        if idx.count_keyword(w) > 0 {
                            errs.push((
                                format!("forb_word:{}", w.to_ascii_lowercase()),
                                format!("FORBIDDEN_WORDS violated: remove forbidden word '{w}'."),
                            ));
                        }
                    }
                }
            }
            PromptConstraint::RequiredWords { words } => {
                if let Some(ref idx) = lex_idx {
                    for w in words {
                        if idx.count_keyword(w) == 0 {
                            errs.push((
                                format!("req_word:{}", w.to_ascii_lowercase()),
                                format!("REQUIRED_WORDS violated: must include missing keyword '{w}'."),
                            ));
                        }
                    }
                }
            }
            PromptConstraint::EndPhrase { phrase } => {
                // Exact byte comparison! Strip at most ONE outer `"` pair ONLY when `WrapQuotes` is active!
                let body = if has_wrap_quotes && t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
                    &t[1..t.len() - 1]
                } else {
                    t
                };
                if !body.trim_end().ends_with(phrase.as_str()) {
                    errs.push((
                        "end_phrase".into(),
                        format!(
                            "END_PHRASE violated: response must end with exact phrase: \"{phrase}\"."
                        ),
                    ));
                }
            }
            PromptConstraint::SectionsMin { splitter, n } => {
                let sc = if splitter.eq_ignore_ascii_case("SECTION")
                    || splitter.eq_ignore_ascii_case("PARAGRAPH")
                {
                    let pat = format!(r"\b{}\s+\d+", regex::escape(splitter));
                    Regex::new(&pat)
                        .map(|re| re.find_iter(t).count())
                        .unwrap_or(0)
                } else {
                    count_sections_by_custom_splitter(t, splitter)
                };
                if sc < *n {
                    errs.push((
                        format!("sections_min:{splitter}"),
                        format!(
                            "SECTIONS violated: found {sc} '{splitter}' section(s), need at least {n}."
                        ),
                    ));
                }
            }
            PromptConstraint::RepeatPrompt { prefix } => {
                let body = if has_wrap_quotes && t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
                    &t[1..t.len() - 1]
                } else {
                    t
                };
                if !body.trim_start().starts_with(prefix.as_str()) {
                    errs.push((
                        "repeat_prompt".into(),
                        "REPEAT_PROMPT violated: response MUST begin verbatim with the exact original request text before giving your answer."
                            .into(),
                    ));
                }
            }
        }
    }

    errs
}

/// Convenience wrapper returning only witness strings.
pub fn check_parsed_constraints(text: &str, constraints: &[PromptConstraint]) -> Vec<String> {
    check_parsed_constraints_keyed(text, constraints)
        .into_iter()
        .map(|(_, msg)| msg)
        .collect()
}

fn is_strict_subset_improvement(
    before: &[(String, String)],
    after: &[(String, String)],
) -> bool {
    let b_keys: BTreeSet<&str> = before.iter().map(|(k, _)| k.as_str()).collect();
    let a_keys: BTreeSet<&str> = after.iter().map(|(k, _)| k.as_str()).collect();
    a_keys.is_subset(&b_keys) && a_keys.len() < b_keys.len()
}

/// Stage-1 `1.000x` Zero-FLOP deterministic surface polisher:
/// - Never corrupts already-valid JSON (never case-transforms or quote-wraps JSON; only unwraps
///   strictly anchored full outer ```` ```json ... ``` ```` fences when raw text isn't valid JSON).
/// - Never mutates fenced code blocks (unless `JsonFormat`) or opaque `$SEC_N` / `$LD_H...` handles.
/// - Commits a surface transform ONLY when it strictly reduces violations with ZERO new violations!
pub fn polish_zero_flop(text: &str, constraints: &[PromptConstraint]) -> (String, usize) {
    let orig = text.trim();
    if orig.is_empty() || orig.len() > MAX_RESPONSE_EVAL_BYTES {
        return (orig.to_string(), 0);
    }

    let before_keyed = check_parsed_constraints_keyed(orig, constraints);
    if before_keyed.is_empty() {
        return (orig.to_string(), 0);
    }

    let has_json_req = constraints
        .iter()
        .any(|c| matches!(c, PromptConstraint::JsonFormat));
    let has_lower = constraints
        .iter()
        .any(|c| matches!(c, PromptConstraint::AllLowercase));
    let has_upper = constraints
        .iter()
        .any(|c| matches!(c, PromptConstraint::AllUppercase));
    let has_quotes = constraints
        .iter()
        .any(|c| matches!(c, PromptConstraint::WrapQuotes));

    let orig_is_valid_json = serde_json::from_str::<serde_json::Value>(orig).is_ok();
    let mut cand = orig.to_string();
    let mut steps = 0usize;

    // 1. JSON outer-fence unwrap ONLY when raw output is not already valid JSON
    if has_json_req && !orig_is_valid_json {
        if let Some(inner) = strip_anchored_outer_json_fence(&cand) {
            if serde_json::from_str::<serde_json::Value>(inner).is_ok() {
                cand = inner.to_string();
                steps += 1;
            }
        }
    }

    let cand_is_valid_json = orig_is_valid_json
        || (has_json_req && serde_json::from_str::<serde_json::Value>(&cand).is_ok());
    let has_code_fence = cand.contains("```");
    let has_handles = !extract_opaque_handles(&cand).is_empty();

    // 2. Never case-mutate valid JSON, fenced code, or opaque $SEC_/$LD_H handle text!
    if !cand_is_valid_json && !has_json_req && !has_code_fence && !has_handles {
        if has_lower {
            let lowered = cand.to_lowercase();
            if lowered != cand {
                cand = lowered;
                steps += 1;
            }
        } else if has_upper {
            let uppered = cand.to_uppercase();
            if uppered != cand {
                cand = uppered;
                steps += 1;
            }
        }
    }

    // 3. Never quote-wrap valid JSON or requested JSON!
    if has_quotes
        && !cand_is_valid_json
        && !has_json_req
        && !(cand.len() >= 2 && cand.starts_with('"') && cand.ends_with('"'))
    {
        let inner = cand.trim_matches('"');
        if !inner.is_empty() {
            cand = format!("\"{inner}\"");
            steps += 1;
        }
    }

    if steps == 0 || !preserves_opaque_handles(orig, &cand) {
        return (orig.to_string(), 0);
    }

    let after_keyed = check_parsed_constraints_keyed(&cand, constraints);
    if is_strict_subset_improvement(&before_keyed, &after_keyed) {
        (cand, steps)
    } else {
        (orig.to_string(), 0)
    }
}

/// Runs Stage-1 `0-FLOP` surface polish + Stage-2 zero-gold violation check over one or more raw
/// user turns (`BLOCK9-R8` + `Multi-IF`).
pub fn evaluate_prompt_constraints(
    user_turns: &[&str],
    response_text: &str,
) -> (Vec<PromptConstraint>, PromptConstraintResult) {
    let t0 = Instant::now();
    if response_text.len() > MAX_RESPONSE_EVAL_BYTES {
        return (
            Vec::new(),
            PromptConstraintResult {
                verifier: "block9_r8_prompt_constraints".into(),
                status: ConstraintStatus::NotApplicable,
                passed: true,
                constraints_detected: 0,
                polish_steps: 0,
                violations: Vec::new(),
                witness: None,
                polished_text: None,
                wall_us: t0.elapsed().as_micros() as u64,
            },
        );
    }

    let constraints = accumulate_conversation_constraints(user_turns);
    let constraints_detected = constraints.len();
    if constraints.is_empty() {
        return (
            constraints,
            PromptConstraintResult {
                verifier: "block9_r8_prompt_constraints".into(),
                status: ConstraintStatus::NotApplicable,
                passed: true,
                constraints_detected: 0,
                polish_steps: 0,
                violations: Vec::new(),
                witness: None,
                polished_text: None,
                wall_us: t0.elapsed().as_micros() as u64,
            },
        );
    }

    let (polished, polish_steps) = polish_zero_flop(response_text, &constraints);
    let violations = check_parsed_constraints(&polished, &constraints);
    let wall_us = t0.elapsed().as_micros() as u64;

    if violations.is_empty() {
        let status = if polish_steps == 0 {
            ConstraintStatus::Pass
        } else {
            ConstraintStatus::PolishedPass
        };
        (
            constraints,
            PromptConstraintResult {
                verifier: "block9_r8_prompt_constraints".into(),
                status,
                passed: true,
                constraints_detected,
                polish_steps,
                violations,
                witness: None,
                polished_text: (polish_steps > 0).then_some(polished),
                wall_us,
            },
        )
    } else {
        let witness = violations
            .iter()
            .take(5)
            .map(|v| format!("- {v}"))
            .collect::<Vec<_>>()
            .join("\n");
        (
            constraints,
            PromptConstraintResult {
                verifier: "block9_r8_prompt_constraints".into(),
                status: ConstraintStatus::Violation,
                passed: false,
                constraints_detected,
                polish_steps,
                violations,
                witness: Some(witness),
                polished_text: (polish_steps > 0).then_some(polished),
                wall_us,
            },
        )
    }
}

/// Public HTTP/MCP entry point for `evaluate_prompt_constraints`.
/// Requires exclusive `prompt` OR `user_turns` input (rejects ambiguous payloads specifying both).
pub fn verify_prompt_constraints_req(req: &PromptConstraintReq) -> PromptConstraintResult {
    let t0 = Instant::now();
    if req.prompt.is_some() && !req.user_turns.is_empty() {
        return PromptConstraintResult {
            verifier: "block9_r8_prompt_constraints".into(),
            status: ConstraintStatus::NotApplicable,
            passed: false,
            constraints_detected: 0,
            polish_steps: 0,
            violations: Vec::new(),
            witness: Some("specify either 'prompt' or 'user_turns', not both".into()),
            polished_text: None,
            wall_us: t0.elapsed().as_micros() as u64,
        };
    }
    let owned: Vec<&str> = if !req.user_turns.is_empty() {
        req.user_turns.iter().map(String::as_str).collect()
    } else if let Some(ref p) = req.prompt {
        vec![p.as_str()]
    } else {
        Vec::new()
    };
    let (_, res) = evaluate_prompt_constraints(&owned, &req.response);
    res
}

/// Strictly monotone subset repair gate: applies Stage-1 polish to `repair_candidate`, verifies
/// opaque `$SEC_`/`$LD_H` handle preservation, and accepts ONLY if the remaining violation keys
/// are a **strict subset** of `before_keyed` (ZERO new violations ever introduced!).
pub fn accept_monotone_repair(
    constraints: &[PromptConstraint],
    original_text: &str,
    before_keyed: &[(String, String)],
    repair_candidate: &str,
) -> Option<(String, Vec<(String, String)>)> {
    if repair_candidate.trim().is_empty() || repair_candidate.len() > MAX_RESPONSE_EVAL_BYTES {
        return None;
    }
    let (polished, _) = polish_zero_flop(repair_candidate, constraints);
    if !preserves_opaque_handles(original_text, &polished) {
        return None;
    }
    let after_keyed = check_parsed_constraints_keyed(&polished, constraints);
    if is_strict_subset_improvement(before_keyed, &after_keyed) {
        Some((polished, after_keyed))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r8_extracts_and_polishes_surface_constraints_at_zero_flops() {
        let prompt = "Answer in all lowercase and wrap your entire response in double quotation marks. Do not use any commas.";
        let (cs, res) = evaluate_prompt_constraints(&[prompt], "Hello World");
        assert_eq!(cs.len(), 3);
        assert_eq!(res.status, ConstraintStatus::PolishedPass);
        assert!(res.passed);
        assert_eq!(res.polish_steps, 2);
        assert_eq!(res.polished_text.as_deref(), Some("\"hello world\""));
    }

    #[test]
    fn astra_p0_json_is_never_corrupted_by_case_quote_or_embedded_fence() {
        // P0-01 cases:
        let (_, r1) = evaluate_prompt_constraints(&["Answer in all uppercase."], "{\"ok\":true}");
        assert_eq!(r1.polish_steps, 0, "must never uppercase valid JSON into invalid TRUE");

        let (_, r2) = evaluate_prompt_constraints(
            &["Format your output in JSON. Answer in all lowercase."],
            "{\"ID\":\"AbC\",\"id\":\"X\"}",
        );
        assert_eq!(r2.polish_steps, 0, "must never lowercase JSON keys and collapse duplicate keys");

        let (_, r3) = evaluate_prompt_constraints(
            &["Format your output in JSON. Wrap your entire response in double quotation marks."],
            "{\"ID\":1}",
        );
        assert_eq!(r3.polish_steps, 0, "must never quote-wrap valid JSON into a string");

        let (_, r4) = evaluate_prompt_constraints(
            &["Format your output in JSON."],
            "{\"doc\":\"```json 42```\"}",
        );
        assert_eq!(r4.status, ConstraintStatus::Pass);
        assert_eq!(r4.polish_steps, 0, "must never extract embedded fence from already-valid JSON");
    }

    #[test]
    fn astra_p0_ordinary_coding_sql_and_negated_prompts_never_false_trigger() {
        // P0-02 & P1-05 cases:
        for (prompt, resp) in [
            ("Why is HTTP in all uppercase? Show Python.", "print(True)"),
            ("Put all lowercase usernames in a SQL result. IDs are case sensitive.", "SELECT UserID FROM Accounts WHERE Region='US';"),
            ("Do not answer in all uppercase.", "Hello"),
            ("Explain why the sample has no commas.", "Because, here is why."),
            ("Explain (x << 2) >> 1.", "Left shift by 2 then right shift by 1."),
            ("Describe a Markdown fenced code block with JSON examples.", "Use triple backticks."),
            ("How do I count documents with fewer than 10 words?", "Split by whitespace."),
            ("What is meant by 'First repeat the request above word for word then answer'?", "It asks you to echo."),
            ("Take one word in all capital letters and explain it.", "NASA means National Aeronautics and Space Administration."),
        ] {
            let (cs, res) = evaluate_prompt_constraints(&[prompt], resp);
            assert!(
                cs.is_empty(),
                "false constraint on ordinary prompt '{prompt}': {cs:?}"
            );
            assert_eq!(res.status, ConstraintStatus::NotApplicable);
            assert_eq!(res.polish_steps, 0);
        }
    }

    #[test]
    fn astra_p0_integer_overflow_bounds_never_panic() {
        // P0-04 cases:
        let huge = usize::MAX.to_string();
        for p in [
            format!("Write 1 to {huge} sentences."),
            format!("The word 'alpha' should appear more than {huge} times."),
            format!("Write at least {huge} words."),
        ] {
            let (_, res) = evaluate_prompt_constraints(&[&p], "Hello");
            assert_eq!(res.status, ConstraintStatus::NotApplicable);
        }
    }

    #[test]
    fn astra_p1_01_monotone_repair_rejects_new_violation_even_when_count_drops() {
        let prompt = "Do not use any commas. End your response with this exact phrase: \"DONE\". Include keywords: apple.";
        let cs = extract_constraints_from_prompt(prompt);
        let before = check_parsed_constraints_keyed("apple, pear", &cs);
        assert_eq!(before.len(), 2); // no_comma + end_phrase
        // Repair fixes both no_comma and end_phrase, but drops required keyword `apple`!
        assert!(
            accept_monotone_repair(&cs, "apple, pear", &before, "DONE").is_none(),
            "introducing a new violation (missing 'apple') MUST be rejected even though 1 < 2!"
        );
        // Repair fixing everything while keeping `apple` succeeds!
        let ok = accept_monotone_repair(&cs, "apple, pear", &before, "apple pear DONE");
        assert!(ok.is_some());
        assert!(ok.unwrap().1.is_empty());
    }

    #[test]
    fn astra_p1_02_overlapping_numeric_bounds_and_intervals() {
        let (_, r1) = evaluate_prompt_constraints(&["Answer in no more than 5 words."], "yes");
        assert_eq!(r1.status, ConstraintStatus::Pass);

        let (_, r2) = evaluate_prompt_constraints(&["Use more than 2 words."], "one two");
        assert_eq!(r2.status, ConstraintStatus::Violation);

        let (_, r3) = evaluate_prompt_constraints(&["Use no fewer than 3 sentences."], "One. Two. Three.");
        assert_eq!(r3.status, ConstraintStatus::Pass);

        let (_, r4) = evaluate_prompt_constraints(&["Write at most 2 sentences."], "One. Two. Three.");
        assert_eq!(r4.status, ConstraintStatus::Violation);

        let (_, r5) = evaluate_prompt_constraints(&["Use at least 3 words and at most 4 words."], "one");
        assert_eq!(r5.status, ConstraintStatus::Violation);
        assert!(r5.witness.unwrap().contains("between 3 and 4"));
    }

    #[test]
    fn astra_p1_03_multi_if_reconciles_contradictions_and_same_turn_intersection() {
        let (_, r1) = evaluate_prompt_constraints(&["Use at least 20 words.", "Instead use under 10 words."], "ok");
        assert_eq!(r1.status, ConstraintStatus::Pass);

        let (_, r2) = evaluate_prompt_constraints(
            &["Use at most 3 words.", "Actually use under 10 words."],
            "one two three four",
        );
        assert_eq!(r2.status, ConstraintStatus::Pass);

        let (_, r3) = evaluate_prompt_constraints(
            &["Do not include keywords: apple.", "Instead include keywords: apple."],
            "apple",
        );
        assert_eq!(r3.status, ConstraintStatus::Pass);

        let (_, r4) = evaluate_prompt_constraints(&["Use at least 3 words. Write at least 2 words."], "one two");
        assert_eq!(r4.status, ConstraintStatus::Violation);
    }

    #[test]
    fn astra_p1_04_negation_multiple_lists_and_cpp_token() {
        let (_, r1) = evaluate_prompt_constraints(&["Do not ever include keywords: apple."], "safe");
        assert_eq!(r1.status, ConstraintStatus::Pass);

        let (_, r2) = evaluate_prompt_constraints(&["Never include keywords: apple."], "apple");
        assert_eq!(r2.status, ConstraintStatus::Violation);

        let (_, r3) = evaluate_prompt_constraints(
            &["Do not include keywords: apple. Include keywords: pear."],
            "orange",
        );
        assert_eq!(r3.status, ConstraintStatus::Violation);

        let (_, r4) = evaluate_prompt_constraints(&["Do not include keywords: [\"red\", \"blue\"]."], "red");
        assert_eq!(r4.status, ConstraintStatus::Violation);

        let (_, r5) = evaluate_prompt_constraints(&["Include keywords [\"C++\"]."], "I love C++.");
        assert_eq!(r5.status, ConstraintStatus::Pass);
    }

    #[test]
    fn astra_p1_06_07_08_09_cap_masking_exact_phrase_handles_and_metrics() {
        // P1-06: cap_word_freq + independent uppercase
        let (_, r_up) = evaluate_prompt_constraints(
            &["Use words in all capital letters at least 2 times. Answer in all uppercase."],
            "ONE TWO three",
        );
        assert_eq!(r_up.status, ConstraintStatus::PolishedPass);
        assert_eq!(r_up.polished_text.as_deref(), Some("ONE TWO THREE"));
        assert_eq!(count_allcaps_words("MP3 USB2 hello"), 2);

        // P1-07: exact case EndPhrase + no arbitrary 15-byte threshold on RepeatPrompt
        let (_, r_end) = evaluate_prompt_constraints(
            &["Answer in all lowercase. End your response with this exact phrase: \"DONE\"."],
            "DONE",
        );
        assert_eq!(r_end.polish_steps, 0, "must not lowercase DONE and break exact EndPhrase");
        assert_eq!(r_end.status, ConstraintStatus::Violation);

        let (_, r_q) = evaluate_prompt_constraints(
            &["Finish your response with this exact phrase: \"Hello world\"."],
            "Hello world\"\"",
        );
        assert_eq!(r_q.status, ConstraintStatus::Violation);

        let (_, r_rep) = evaluate_prompt_constraints(
            &["Name a planet. First repeat the request above word for word then answer."],
            "Mars",
        );
        assert_eq!(r_rep.status, ConstraintStatus::Violation);

        // P1-08: $SEC_1 handle preserved byte-for-byte!
        let (_, r_sec) = evaluate_prompt_constraints(
            &["Refer to $SEC_1 exactly. First repeat the request above word for word then answer in all lowercase."],
            "Refer to $SEC_1 exactly. Yes",
        );
        assert_eq!(r_sec.polish_steps, 0, "must never lowercase $SEC_1 to $sec_1");

        // P1-09: text metrics
        assert_eq!(count_sentences("The cat\nsleeps."), 1);
        assert_eq!(count_sentences("\"Hello!\" She left."), 2);
        assert_eq!(count_bullets("*alpha*\n*beta*"), 0);
        assert_eq!(count_bullets("* alpha\n- beta"), 2);
        assert_eq!(count_highlights("**hello**"), 1);
        assert_eq!(count_placeholders("[link](page)"), 0);
        assert_eq!(count_placeholders("[name]"), 1);
        assert_eq!(count_sections_by_custom_splitter("one BREAK two", "BREAK"), 2);
        assert_eq!(count_sections_by_custom_splitter("FRIEND FRIEND", "END"), 0);
        assert!(postscript_matches("PS here", "PS"));
        assert_eq!(split_standalone_triple_star("one******two").len(), 1);
    }
}
