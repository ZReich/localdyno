//! Stage 3: Decode Dialect, Exact Early-Stop & Compact Addressing
//!
//! - `WILD-Z82 · DRAFTER DIALECT`: Detects spec-decode rigs (`SPEC_K >= 5` / DSpark / TensorFold)
//!   and steers output schemas to XML `<patch>` / strict JSON instead of custom `# PATCH` / Markdown.
//! - `WILD-Z79 · CHECKMATE`: Precomputes the exact `4^6 = 4,096`-state Hamming-6 irrevocable-winner
//!   lookup table (`<0.2ms` in Rust!) so Hamming-6 (`Z68`) voting nodes cancel unfinished probes
//!   the instant NO completion over `{0, 1, None}` can flip the decoded winner (`0` bit mismatches).
//! - `WILD-Z57b · CARBON PAPER`: Symbol-anchored content-hashed AST span indexer
//!   (`SPAN S001 (func_name) sha=a93f12`) + deterministic byte-exact span patch applier.
//! - `WILD-Z74b · ROSETTA STENCIL`: Local per-memo positional pointer indexing
//!   (`{0:Name}`, `{$0:$85,400}` -> `M017 O 0>1`, `M019 I 0 $0-$1`) + deterministic RAM relational reducer.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

// ─────────────────────────────────────────────────────────────────────────────
// WILD-Z82 · DRAFTER DIALECT
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrafterDialectDecision {
    pub spec_decode_detected: bool,
    pub detected_spec_k: Option<u32>,
    pub preferred_dialect: Option<String>,
    pub system_hint: Option<String>,
}

/// Detects speculative decoding (`SPEC_K >= 5` / DSpark) from rig telemetry or caller hint and
/// returns the Z82 dialect steering directive (XML `<patch>` / strict JSON over custom `# PATCH` / Markdown).
pub fn select_drafter_dialect(
    engine_guess: &str,
    model_id: &str,
    explicit_spec_k: Option<u32>,
    is_structured_or_coding: bool,
) -> DrafterDialectDecision {
    let eng_l = engine_guess.to_ascii_lowercase();
    let mod_l = model_id.to_ascii_lowercase();
    let inferred_k = explicit_spec_k.or_else(|| {
        if eng_l.contains("dspark") || mod_l.contains("dspark") || eng_l.contains("spec_k=7") {
            Some(7)
        } else if eng_l.contains("tensorfold") && (mod_l.contains("exl3") || mod_l.contains("spec")) {
            Some(5)
        } else {
            None
        }
    });
    let spec_active = inferred_k.map(|k| k >= 5).unwrap_or(false);
    if spec_active && is_structured_or_coding {
        DrafterDialectDecision {
            spec_decode_detected: true,
            detected_spec_k: inferred_k,
            preferred_dialect: Some("xml_patch_or_strict_json".into()),
            system_hint: Some(
                "[Z82 DRAFTER DIALECT] Speculative drafter active (SPEC_K>=5): emit edits as \
                 clean XML `<patch>...</patch>` or strict single-object JSON instead of custom \
                 `# PATCH` headers or prose Markdown fences."
                    .into(),
            ),
        }
    } else {
        DrafterDialectDecision {
            spec_decode_detected: spec_active,
            detected_spec_k: inferred_k,
            preferred_dialect: None,
            system_hint: None,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WILD-Z79 · CHECKMATE (Exact 4^6 = 4,096-State Hamming-6 Early-Stop Table)
// ─────────────────────────────────────────────────────────────────────────────

/// One probe slot in a 6-probe Hamming-6 (`Z68`) voting block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ProbeState {
    /// Probe still running (not yet observed).
    Pending = 0,
    /// Probe resolved to bit `0`.
    Bit0 = 1,
    /// Probe resolved to bit `1`.
    Bit1 = 2,
    /// Probe abstained / failed / returned `None`.
    None = 3,
}

impl ProbeState {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v & 3 {
            0 => ProbeState::Pending,
            1 => ProbeState::Bit0,
            2 => ProbeState::Bit1,
            _ => ProbeState::None,
        }
    }
}

/// Canonical `WILD-Z68` 6-partition binary codebook (`AB, AC, AD, CD, BD, BC`).
/// Bit `i` is `1` iff choice `c` belongs to partition `i`. Pairwise Hamming distance = 4.
/// Kept as an opt-in experimental primitive (`Z79 CHECKMATE` was killed as an Honest Kill in `4e76334`
/// for missing the 10%/15% token-reduction bar, so it is NEVER auto-promoted).
pub const HAMMING6_CODEWORDS: [u8; 4] = [
    0b000111, // Class 0 (A): in AB, AC, AD
    0b110001, // Class 1 (B): in AB, BD, BC
    0b101010, // Class 2 (C): in AC, CD, BC
    0b011100, // Class 3 (D): in AD, CD, BD
];

/// Encodes 6 probe states (`4^6 = 4,096` total states) into a flat table index `0..4096`.
#[inline]
pub fn encode_hamming6_state(probes: &[ProbeState; 6]) -> usize {
    let mut idx = 0usize;
    for (i, p) in probes.iter().enumerate() {
        idx |= (*p as usize) << (2 * i);
    }
    idx
}

#[inline]
pub fn decode_hamming6_state(idx: usize) -> [ProbeState; 6] {
    let mut out = [ProbeState::Pending; 6];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = ProbeState::from_u8(((idx >> (2 * i)) & 3) as u8);
    }
    out
}

/// Exact base Hamming-6 decoder for a completed state (no `Pending` probes).
/// Picks the codeword with minimum Hamming distance over observed `{Bit0, Bit1}` slots
/// (equivalently maximum bit agreement; deterministic lowest-class tie-break).
pub fn decode_completed_hamming6(probes: &[ProbeState; 6]) -> u8 {
    let mut best_cls = 0u8;
    let mut best_dist = u8::MAX;
    for (cls, &cw) in HAMMING6_CODEWORDS.iter().enumerate() {
        let mut dist = 0u8;
        for (bit_idx, p) in probes.iter().enumerate() {
            let expected = (cw >> bit_idx) & 1;
            match p {
                ProbeState::Bit0 => {
                    if expected != 0 {
                        dist += 1;
                    }
                }
                ProbeState::Bit1 => {
                    if expected != 1 {
                        dist += 1;
                    }
                }
                ProbeState::None | ProbeState::Pending => {}
            }
        }
        if dist < best_dist {
            best_dist = dist;
            best_cls = cls as u8;
        }
    }
    best_cls
}

/// Precomputed exact `4^6 = 4,096`-state Hamming-6 irrevocable-winner table (`WILD-Z79 CHECKMATE`).
pub struct CheckmateTable {
    /// Entry `s` is `Some(winner)` iff EVERY completion of all `Pending` probes in state `s`
    /// over `{Bit0, Bit1, None}` decodes to the exact same winner `winner in 0..4`.
    irrevocable: Box<[Option<u8>; 4096]>,
}

static CHECKMATE_GLOBAL: OnceLock<CheckmateTable> = OnceLock::new();

impl CheckmateTable {
    /// Computes the entire 4,096-state table bottom-up by pending count (`<0.2ms` CPU).
    pub fn build() -> Self {
        let mut table = vec![None; 4096].into_boxed_slice();
        let mut by_pending: [Vec<usize>; 7] = std::array::from_fn(|_| Vec::new());

        for idx in 0..4096 {
            let probes = decode_hamming6_state(idx);
            let pending_cnt = probes.iter().filter(|&&p| p == ProbeState::Pending).count();
            by_pending[pending_cnt].push(idx);
        }

        // Base case: 0 pending probes -> deterministic Hamming-6 decode.
        for &idx in &by_pending[0] {
            let probes = decode_hamming6_state(idx);
            table[idx] = Some(decode_completed_hamming6(&probes));
        }

        // Inductive step: state with `k` pending probes is irrevocable iff all 3 completions
        // `{Bit0, Bit1, None}` of the first pending probe yield the exact same irrevocable winner!
        for pending_cnt in 1..=6 {
            for &idx in &by_pending[pending_cnt] {
                let probes = decode_hamming6_state(idx);
                let first_pending = probes
                    .iter()
                    .position(|&p| p == ProbeState::Pending)
                    .unwrap();
                let mut p0 = probes;
                p0[first_pending] = ProbeState::Bit0;
                let mut p1 = probes;
                p1[first_pending] = ProbeState::Bit1;
                let mut pn = probes;
                pn[first_pending] = ProbeState::None;

                let w0 = table[encode_hamming6_state(&p0)];
                let w1 = table[encode_hamming6_state(&p1)];
                let wn = table[encode_hamming6_state(&pn)];

                if w0.is_some() && w0 == w1 && w1 == wn {
                    table[idx] = w0;
                }
            }
        }

        let arr: Box<[Option<u8>; 4096]> = table
            .try_into()
            .expect("checkmate table always has exactly 4096 entries");
        Self { irrevocable: arr }
    }

    pub fn global() -> &'static Self {
        CHECKMATE_GLOBAL.get_or_init(Self::build)
    }

    /// O(1) lookup: returns `Some(winner)` the instant no remaining probe completion can flip it.
    #[inline]
    pub fn irrevocable_winner(&self, probes: &[ProbeState; 6]) -> Option<u8> {
        self.irrevocable[encode_hamming6_state(probes)]
    }

    pub fn irrevocable_state_count(&self) -> usize {
        self.irrevocable.iter().filter(|x| x.is_some()).count()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WILD-Z57b · CARBON PAPER (Symbol-Anchored Content-Hashed Span Index & Patcher)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeSpan {
    pub id: String,
    pub symbol: String,
    pub sha6: String,
    pub start_line: usize,
    pub end_line: usize,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CarbonPaperIndex {
    pub spans: Vec<CodeSpan>,
    pub annotated_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CarbonPaperApplyResult {
    pub applied_ops: usize,
    pub untouched_spans: usize,
    pub rewritten_source: String,
    pub tokens_saved_estimate: usize,
}

fn sha6_of(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    let hex_str = hex::encode(h.finalize());
    hex_str[..6].to_string()
}

fn detect_top_level_symbol(line: &str) -> Option<String> {
    if line.starts_with(' ') || line.starts_with('\t') {
        return None;
    }
    let trimmed = line.trim();
    for prefix in [
        "async def ",
        "def ",
        "class ",
        "pub async fn ",
        "pub fn ",
        "async fn ",
        "fn ",
        "pub struct ",
        "struct ",
        "pub enum ",
        "enum ",
        "export async function ",
        "export function ",
        "async function ",
        "function ",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                return Some(name);
            }
        }
    }
    None
}

/// Indexes top-level code blocks into symbol-anchored content-hashed spans
/// (`SPAN S001 (symbol_name) sha=a93f12`), ready for ultra-compact `REPLACE S### sha=xxxxxx` edits.
pub fn index_code_spans(source: &str) -> CarbonPaperIndex {
    let lines: Vec<&str> = source.split_inclusive('\n').collect();
    if lines.is_empty() {
        return CarbonPaperIndex {
            spans: Vec::new(),
            annotated_source: String::new(),
        };
    }

    let mut boundaries: Vec<(usize, String)> = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if let Some(sym) = detect_top_level_symbol(line) {
            // Attach contiguous decorators (`@...` / `#[...]`) directly above the symbol.
            let mut start = idx;
            while start > 0 {
                let prev = lines[start - 1].trim();
                if prev.starts_with('@') || prev.starts_with("#[") {
                    start -= 1;
                } else {
                    break;
                }
            }
            if boundaries.last().map(|(s, _)| *s != start).unwrap_or(true) {
                boundaries.push((start, sym));
            }
        }
    }

    let mut raw_ranges: Vec<(usize, usize, String)> = Vec::new();
    if boundaries.is_empty() {
        raw_ranges.push((0, lines.len(), "module_body".into()));
    } else {
        if boundaries[0].0 > 0 {
            raw_ranges.push((0, boundaries[0].0, "module_header".into()));
        }
        for i in 0..boundaries.len() {
            let start = boundaries[i].0;
            let end = boundaries.get(i + 1).map(|b| b.0).unwrap_or(lines.len());
            raw_ranges.push((start, end, boundaries[i].1.clone()));
        }
    }

    let mut spans = Vec::with_capacity(raw_ranges.len());
    let mut annotated = String::with_capacity(source.len() + raw_ranges.len() * 48);
    for (idx, (start, end, symbol)) in raw_ranges.into_iter().enumerate() {
        let id = format!("S{:03}", idx + 1);
        let content: String = lines[start..end].concat();
        let sha6 = sha6_of(&content);
        annotated.push_str(&format!("# SPAN {id} ({symbol}) sha={sha6}\n"));
        annotated.push_str(&content);
        if !content.ends_with('\n') {
            annotated.push('\n');
        }
        spans.push(CodeSpan {
            id,
            symbol,
            sha6,
            start_line: start + 1,
            end_line: end,
            content,
        });
    }

    CarbonPaperIndex {
        spans,
        annotated_source: annotated,
    }
}

/// Applies `REPLACE S### [(symbol)] sha=xxxxxx` blocks against the RAM span index.
/// Verifies every content hash before mutating and copies all untouched spans byte-exact from RAM!
pub fn apply_carbon_paper_patch(
    source: &str,
    patch_text: &str,
) -> Result<CarbonPaperApplyResult, String> {
    let index = index_code_spans(source);
    let mut by_id: HashMap<String, usize> = HashMap::new();
    for (i, sp) in index.spans.iter().enumerate() {
        by_id.insert(sp.id.clone(), i);
    }

    let mut replacements: HashMap<usize, String> = HashMap::new();
    let lines: Vec<&str> = patch_text.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(rest) = trimmed
            .strip_prefix("REPLACE ")
            .or_else(|| trimmed.strip_prefix("replace "))
        {
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            let span_id = tokens
                .first()
                .ok_or_else(|| format!("malformed REPLACE header: '{trimmed}'"))?
                .to_ascii_uppercase();
            let sha_tok = tokens
                .iter()
                .find_map(|t| t.strip_prefix("sha="))
                .ok_or_else(|| format!("missing sha=xxxxxx in '{trimmed}'"))?;
            let &span_idx = by_id
                .get(&span_id)
                .ok_or_else(|| format!("unknown span id '{span_id}'"))?;
            // Reject duplicate replacement of the same span ID (never silently overwrite!)
            if replacements.contains_key(&span_idx) {
                return Err(format!("duplicate REPLACE op for span '{span_id}'"));
            }
            // If a symbol anchor `(func_name)` was supplied, verify it matches the indexed symbol!
            if let Some(sym_tok) = tokens
                .iter()
                .find(|t| t.starts_with('(') && t.ends_with(')') && t.len() > 2)
            {
                let claimed = &sym_tok[1..sym_tok.len() - 1];
                if claimed != index.spans[span_idx].symbol {
                    return Err(format!(
                        "symbol mismatch on {span_id}: got ({claimed}), expected ({})",
                        index.spans[span_idx].symbol
                    ));
                }
            }
            let expected_sha = &index.spans[span_idx].sha6;
            if !sha_tok.eq_ignore_ascii_case(expected_sha) {
                return Err(format!(
                    "hash mismatch on {span_id} ({}): got sha={sha_tok}, expected sha={expected_sha}",
                    index.spans[span_idx].symbol
                ));
            }
            i += 1;
            let mut fenced = false;
            if i < lines.len() && lines[i].trim().starts_with("```") {
                fenced = true;
                i += 1;
            }
            let mut body_lines = Vec::new();
            let mut fence_closed = !fenced;
            while i < lines.len() {
                let l_trim = lines[i].trim();
                if fenced && l_trim.starts_with("```") {
                    fence_closed = true;
                    i += 1;
                    break;
                }
                if !fenced
                    && (l_trim == "END_REPLACE"
                        || l_trim == "END"
                        || l_trim == "</patch>"
                        || l_trim.starts_with("REPLACE ")
                        || l_trim.starts_with("replace "))
                {
                    if l_trim == "END_REPLACE" || l_trim == "END" || l_trim == "</patch>" {
                        i += 1;
                    }
                    break;
                }
                body_lines.push(lines[i]);
                i += 1;
            }
            if !fence_closed {
                return Err(format!("unterminated fenced replacement for {span_id}"));
            }
            let eol = if index.spans[span_idx].content.contains("\r\n") {
                "\r\n"
            } else {
                "\n"
            };
            let mut body = body_lines.join(eol);
            if body.trim().is_empty() {
                return Err(format!("refusing empty replacement body for {span_id}"));
            }
            if index.spans[span_idx].content.ends_with('\n') && !body.ends_with('\n') {
                body.push_str(eol);
            }
            replacements.insert(span_idx, body);
        } else {
            i += 1;
        }
    }

    if replacements.is_empty() {
        return Err("no valid REPLACE S### sha=xxxxxx operations found".into());
    }

    let applied_ops = replacements.len();
    let untouched_spans = index.spans.len().saturating_sub(applied_ops);
    let mut rewritten = String::with_capacity(source.len());
    let mut untouched_bytes = 0usize;
    for (idx, sp) in index.spans.iter().enumerate() {
        if let Some(new_body) = replacements.get(&idx) {
            rewritten.push_str(new_body);
        } else {
            rewritten.push_str(&sp.content);
            untouched_bytes += sp.content.len();
        }
    }

    Ok(CarbonPaperApplyResult {
        applied_ops,
        untouched_spans,
        rewritten_source: rewritten,
        tokens_saved_estimate: untouched_bytes / 4,
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// WILD-Z74b · ROSETTA STENCIL (Per-Memo Positional Index + RAM Relational Reducer)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RosettaMemo {
    pub memo_id: String,
    pub entities: Vec<String>,
    pub amounts_cents: Vec<i64>,
    pub tagged_text: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RosettaReductionResult {
    pub ownership_edges: Vec<(String, String)>,
    pub entity_totals_cents: BTreeMap<String, i64>,
    pub root_rollups_cents: BTreeMap<String, i64>,
    pub ops_parsed: usize,
}

/// Tags local per-memo positional pointers (`{0:Name}`, `{$0:$85,400}`) while keeping
/// 100% readable literal prose inside each memo.
pub fn index_rosetta_memo(
    memo_id: impl Into<String>,
    raw_text: &str,
    entities: Vec<String>,
    amounts_raw: Vec<String>,
) -> RosettaMemo {
    let mut tagged = raw_text.to_string();
    for (idx, ent) in entities.iter().enumerate() {
        if let Some(pos) = tagged.find(ent.as_str()) {
            let replacement = format!("{{{idx}:{ent}}}");
            tagged.replace_range(pos..pos + ent.len(), &replacement);
        }
    }
    let mut amounts_cents = Vec::with_capacity(amounts_raw.len());
    for (idx, amt_str) in amounts_raw.iter().enumerate() {
        amounts_cents.push(parse_dollar_cents(amt_str));
        if let Some(pos) = tagged.find(amt_str.as_str()) {
            let replacement = format!("{{${idx}:{amt_str}}}");
            tagged.replace_range(pos..pos + amt_str.len(), &replacement);
        }
    }
    RosettaMemo {
        memo_id: memo_id.into(),
        entities,
        amounts_cents,
        tagged_text: tagged,
    }
}

fn parse_dollar_cents(s: &str) -> i64 {
    let trimmed = s.trim();
    let accounting_neg = trimmed.starts_with('(') && trimmed.ends_with(')');
    let cleaned: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
        .collect();
    let neg = accounting_neg || cleaned.starts_with('-');
    let abs_str = cleaned.trim_start_matches('-');
    let cents = if let Some((whole, frac)) = abs_str.split_once('.') {
        let w: i64 = whole.parse().unwrap_or(0);
        let f_two: String = frac.chars().take(2).collect();
        let f_val: i64 = match f_two.len() {
            0 => 0,
            1 => f_two.parse::<i64>().unwrap_or(0) * 10,
            _ => f_two.parse::<i64>().unwrap_or(0),
        };
        w.saturating_mul(100).saturating_add(f_val)
    } else {
        abs_str.parse::<i64>().unwrap_or(0).saturating_mul(100)
    };
    if neg { -cents } else { cents }
}

/// Deterministic RAM relational reducer for compact `Z74b ROSETTA STENCIL` instructions:
/// - `M017 O 0>1` -> ownership edge `entities[0] -> entities[1]` (child -> parent)
/// - `M019 I 0 $0-$1` or `M019 I 0 $0+$1` or `M019 I 0 $0` -> net invoice cents for `entities[0]`
/// Resolves all entity names & exact cents directly from RAM and computes multi-hop root rollups!
pub fn reduce_rosetta_ops(memos: &[RosettaMemo], ops_text: &str) -> RosettaReductionResult {
    let by_id: HashMap<&str, &RosettaMemo> =
        memos.iter().map(|m| (m.memo_id.as_str(), m)).collect();
    let mut parent_of: HashMap<String, String> = HashMap::new();
    let mut ownership_edges = Vec::new();
    let mut entity_totals_cents: BTreeMap<String, i64> = BTreeMap::new();
    let mut ops_parsed = 0usize;

    for line in ops_text.lines() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() < 3 {
            continue;
        }
        let Some(memo) = by_id.get(toks[0]) else {
            continue;
        };
        match toks[1] {
            "O" | "o" => {
                if let Some((lhs, rhs)) = toks[2].split_once('>') {
                    if let (Ok(li), Ok(ri)) = (lhs.parse::<usize>(), rhs.parse::<usize>()) {
                        if let (Some(child), Some(parent)) =
                            (memo.entities.get(li), memo.entities.get(ri))
                        {
                            parent_of.insert(child.clone(), parent.clone());
                            ownership_edges.push((child.clone(), parent.clone()));
                            ops_parsed += 1;
                        }
                    }
                }
            }
            "I" | "i" if toks.len() >= 4 => {
                if let Ok(ei) = toks[2].parse::<usize>() {
                    if let Some(ent) = memo.entities.get(ei) {
                        // Support both `$0-$1` and `$0 - $1` with internal spaces!
                        let expr_joined: String = toks[3..].concat();
                        if let Some(net) = eval_amount_expr(&expr_joined, &memo.amounts_cents) {
                            *entity_totals_cents.entry(ent.clone()).or_insert(0) += net;
                            ops_parsed += 1;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Multi-hop transitive rollup to ultimate parent root (with cycle guard)
    let mut root_rollups_cents: BTreeMap<String, i64> = BTreeMap::new();
    for (ent, &cents) in &entity_totals_cents {
        let mut cur = ent.clone();
        for _ in 0..32 {
            if let Some(next) = parent_of.get(&cur) {
                cur = next.clone();
            } else {
                break;
            }
        }
        *root_rollups_cents.entry(cur).or_insert(0) += cents;
    }

    RosettaReductionResult {
        ownership_edges,
        entity_totals_cents,
        root_rollups_cents,
        ops_parsed,
    }
}

fn eval_amount_expr(expr: &str, amounts: &[i64]) -> Option<i64> {
    let mut total = 0i64;
    let mut sign = 1i64;
    let mut cur = String::new();
    let mut saw_any = false;

    let flush = |buf: &str, sgn: i64, acc: &mut i64, any: &mut bool| -> Option<()> {
        if buf.is_empty() {
            return Some(());
        }
        let idx_str = buf.strip_prefix('$')?;
        let idx: usize = idx_str.parse().ok()?;
        let val = *amounts.get(idx)?;
        *acc = acc.saturating_add(sgn.saturating_mul(val));
        *any = true;
        Some(())
    };

    for ch in expr.chars() {
        match ch {
            '+' => {
                flush(&cur, sign, &mut total, &mut saw_any)?;
                cur.clear();
                sign = 1;
            }
            '-' => {
                flush(&cur, sign, &mut total, &mut saw_any)?;
                cur.clear();
                sign = -1;
            }
            _ => cur.push(ch),
        }
    }
    flush(&cur, sign, &mut total, &mut saw_any)?;
    saw_any.then_some(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z79_checkmate_table_is_100_percent_bit_exact_across_all_4096_states() {
        let tbl = CheckmateTable::global();
        // Verify that EVERY state claiming an irrevocable winner matches EVERY possible
        // completion over {Bit0, Bit1, None} with ZERO mismatches!
        let mut early_stop_states = 0usize;
        for idx in 0..4096 {
            let probes = decode_hamming6_state(idx);
            let pending_positions: Vec<usize> = probes
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| (p == ProbeState::Pending).then_some(i))
                .collect();

            if let Some(winner) = tbl.irrevocable_winner(&probes) {
                if !pending_positions.is_empty() {
                    early_stop_states += 1;
                }
                // Exhaustively check all 3^k completions!
                let total_completions = 3usize.pow(pending_positions.len() as u32);
                for mut mask in 0..total_completions {
                    let mut completed = probes;
                    for &pos in &pending_positions {
                        completed[pos] = match mask % 3 {
                            0 => ProbeState::Bit0,
                            1 => ProbeState::Bit1,
                            _ => ProbeState::None,
                        };
                        mask /= 3;
                    }
                    assert_eq!(
                        decode_completed_hamming6(&completed),
                        winner,
                        "mismatch on state {idx}"
                    );
                }
            }
        }
        assert!(
            early_stop_states > 0,
            "table must discover early-stop states with pending probes"
        );
        // Concrete Z68 check: choice A (111000 in AB,AC,AD,CD,BD,BC -> bits 0,1,2=1, 3,4=0, 5=pending)
        let five_matching_a = [
            ProbeState::Bit1, // AB
            ProbeState::Bit1, // AC
            ProbeState::Bit1, // AD
            ProbeState::Bit0, // CD
            ProbeState::Bit0, // BD
            ProbeState::Pending, // BC
        ];
        assert_eq!(tbl.irrevocable_winner(&five_matching_a), Some(0));
    }

    #[test]
    fn z57b_carbon_paper_indexes_and_patches_byte_exact() {
        let src = "import math\n\ndef keep_me(x):\n    return x + 1\n\ndef target_fn(x):\n    return x * 2\n";
        let idx = index_code_spans(src);
        assert_eq!(idx.spans.len(), 3);
        let target = &idx.spans[2];
        assert_eq!(target.symbol, "target_fn");

        let patch = format!(
            "REPLACE {} ({}) sha={}\n```python\ndef target_fn(x):\n    return x * 3\n```\n",
            target.id, target.symbol, target.sha6
        );
        let res = apply_carbon_paper_patch(src, &patch).unwrap();
        assert_eq!(res.applied_ops, 1);
        assert_eq!(res.untouched_spans, 2);
        assert!(res.rewritten_source.contains("return x + 1"));
        assert!(res.rewritten_source.contains("return x * 3"));

        // Bad SHA must be rejected!
        let bad = format!("REPLACE {} sha=deadbe\ndef target_fn(x):\n    return 0\n", target.id);
        assert!(apply_carbon_paper_patch(src, &bad).is_err());
    }

    #[test]
    fn z74b_rosetta_stencil_reduces_3hop_rollup_from_ram() {
        let m1 = index_rosetta_memo(
            "M017",
            "Atlantic Division is owned by North Holdings.",
            vec!["Atlantic Division".into(), "North Holdings".into()],
            vec![],
        );
        let m2 = index_rosetta_memo(
            "M018",
            "North Holdings is a subsidiary of Apex Corp.",
            vec!["North Holdings".into(), "Apex Corp".into()],
            vec![],
        );
        let m3 = index_rosetta_memo(
            "M019",
            "Atlantic Division billed $85,400 with a $5,400 credit.",
            vec!["Atlantic Division".into()],
            vec!["$85,400".into(), "$5,400".into()],
        );
        let res = reduce_rosetta_ops(
            &[m1, m2, m3],
            "M017 O 0>1\nM018 O 0>1\nM019 I 0 $0-$1\n",
        );
        assert_eq!(res.ops_parsed, 3);
        assert_eq!(res.root_rollups_cents.get("Apex Corp"), Some(&8_000_000));
    }

    #[test]
    fn z82_drafter_dialect_triggers_on_dspark_spec_k7() {
        let d = select_drafter_dialect("TensorFold DSpark", "DeepSeek-V4.1-Flash-EXL3", Some(7), true);
        assert!(d.spec_decode_detected);
        assert_eq!(d.preferred_dialect.as_deref(), Some("xml_patch_or_strict_json"));
        assert!(d.system_hint.is_some());
    }
}
