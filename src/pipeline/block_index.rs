//! Native Real-Traffic Document, Table & SQL Pre-Processors (Astra 6.3 Roadmap #4 & #6)
//!
//! Operates directly on **ordinary unmodified OpenAI user messages** (ZERO custom XML tags!):
//! - `WILD-Z17d` + `WILD-Z19` **Native Verbatim Block Index & Budgeted 2-Hop Alias Retrieval**:
//!   Segments long user documents (`>= 6,000` chars) into verbatim paragraph/record blocks, indexes
//!   exact identifiers/entities/paths/dates in `<5ms/MB`, pulls matching verbatim blocks (Hop 1) +
//!   explicit cross-referenced alias blocks (Hop 2) without ever summarizing or altering a single byte.
//!   Automatically bypasses exhaustive whole-document tasks ("summarize everything", "translate all").
//! - `WILD-Z43b` **Native CSV/TSV & Markdown Table X-Ray Profiler**:
//!   Detects embedded raw tables directly in user prompts (`<1ms`), profiling row counts, missing/null
//!   cells, mixed numeric/currency formatting anomalies, and candidate-key duplicate counts.
//! - `WILD-Z71` **Native SQL DDL Auto-Profiler**:
//!   Parses `CREATE TABLE ... (PRIMARY KEY / REFERENCES)` DDL directly from ordinary user prompts
//!   to infer 1:1 vs 1:N join grains automatically without requiring `<grain_schema>`!

use crate::pipeline::stage4_compilers::{profile_table_grains, GrainProfile};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

// ─────────────────────────────────────────────────────────────────────────────
// WILD-Z17d / WILD-Z19: Native Verbatim Block Index + 2-Hop Alias Expansion
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerbatimBlock {
    pub index: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
    pub identifiers: BTreeSet<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BlockRetrievalReport {
    pub applied: bool,
    pub total_blocks: usize,
    pub hop1_blocks: usize,
    pub hop2_alias_blocks: usize,
    pub original_bytes: usize,
    pub sliced_bytes: usize,
    pub bypass_reason: Option<String>,
    pub wall_us: u64,
}

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "that", "this", "with", "from", "what", "which", "where", "when", "who",
    "how", "does", "did", "are", "was", "were", "have", "has", "had", "into", "about", "there",
    "their", "they", "them", "been", "being", "will", "would", "could", "should", "can", "may",
    "not", "but", "all", "any", "only", "just", "than", "then", "also", "very", "more", "most",
    "find", "give", "tell", "show", "please", "question", "answer", "based", "above", "below",
    "document", "text", "exact", "value", "total",
];

/// Segments a document along blank-line / section-divider boundaries preserving exact byte offsets.
pub fn segment_verbatim_blocks(doc: &str) -> Vec<VerbatimBlock> {
    let mut blocks = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_end = 0usize;
    let mut offset = 0usize;

    let flush = |blocks: &mut Vec<VerbatimBlock>, start: &mut Option<usize>, end: usize, src: &str| {
        if let Some(s) = start.take() {
            if end > s {
                let slice = &src[s..end];
                if !slice.trim().is_empty() {
                    let ids = extract_salient_identifiers(slice);
                    blocks.push(VerbatimBlock {
                        index: blocks.len(),
                        byte_start: s,
                        byte_end: end,
                        text: slice.to_string(),
                        identifiers: ids,
                    });
                }
            }
        }
    };

    for line in doc.split_inclusive('\n') {
        let trimmed = line.trim();
        let is_sep = trimmed.is_empty()
            || trimmed.starts_with("---")
            || trimmed.starts_with("===");
        if is_sep {
            flush(&mut blocks, &mut cur_start, cur_end, doc);
        } else {
            if cur_start.is_none() {
                cur_start = Some(offset);
            }
            cur_end = offset + line.len();
        }
        offset += line.len();
    }
    flush(&mut blocks, &mut cur_start, cur_end, doc);
    blocks
}

/// Extracts high-signal exact tokens: alphanumeric IDs (`PROJ-42`, `M017`, `INV_901`),
/// file paths (`foo/bar.py`), and rare content words (>= 4 chars, non-stopword).
fn extract_salient_identifiers(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for raw in text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/'))) {
        let tok = raw.trim_matches(|c: char| matches!(c, '.' | '-' | '/'));
        if tok.len() < 3 {
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if STOPWORDS.contains(&low.as_str()) {
            continue;
        }
        let has_digit = tok.chars().any(|c| c.is_ascii_digit());
        let has_upper_code = tok.chars().any(|c| c.is_ascii_uppercase())
            && (has_digit || tok.contains('-') || tok.contains('_'));
        let has_path = tok.contains('/') || tok.ends_with(".py") || tok.ends_with(".rs") || tok.ends_with(".ts");
        if has_upper_code || has_path || has_digit || tok.len() >= 5 {
            out.insert(low);
        }
    }
    out
}

/// Extracts high-specificity code/alias identifiers (`PROJ-42`, `M017`, `ACC_99`) for Hop-2 alias expansion.
fn extract_strict_codes(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for raw in text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))) {
        let tok = raw.trim_matches('-');
        let has_alpha = tok.chars().any(|c| c.is_ascii_alphabetic());
        let has_digit = tok.chars().any(|c| c.is_ascii_digit());
        if tok.len() >= 3 && tok.len() <= 32 && has_alpha && has_digit {
            out.insert(tok.to_ascii_lowercase());
        }
    }
    out
}

/// Native `WILD-Z17d` + `WILD-Z19` verbatim block retriever for long user prompts (`>= 6,000` chars).
/// Splits the query from the long body, selects top verbatim matching blocks (Hop 1) plus any
/// cross-referenced code/alias definition blocks (Hop 2), and returns the sliced prompt ONLY when
/// it meaningfully shrinks prefill (`<= 65%` of original bytes) while preserving 100% verbatim text!
pub fn slice_long_prompt_verbatim(
    prompt: &str,
    min_chars: usize,
    max_selected_blocks: usize,
) -> (String, BlockRetrievalReport) {
    let t0 = std::time::Instant::now();
    if prompt.len() < min_chars {
        return (
            prompt.to_string(),
            BlockRetrievalReport {
                applied: false,
                original_bytes: prompt.len(),
                sliced_bytes: prompt.len(),
                bypass_reason: Some("below_long_context_threshold".into()),
                wall_us: t0.elapsed().as_micros() as u64,
                ..Default::default()
            },
        );
    }

    let blocks = segment_verbatim_blocks(prompt);
    if blocks.len() < 8 {
        return (
            prompt.to_string(),
            BlockRetrievalReport {
                applied: false,
                total_blocks: blocks.len(),
                original_bytes: prompt.len(),
                sliced_bytes: prompt.len(),
                bypass_reason: Some("too_few_blocks_to_slice".into()),
                wall_us: t0.elapsed().as_micros() as u64,
                ..Default::default()
            },
        );
    }

    // Usually the question sits in the first or last block of a long prompt.
    let first_b = &blocks[0];
    let last_b = &blocks[blocks.len() - 1];
    let query_idx = if last_b.text.contains('?') || last_b.text.len() <= first_b.text.len() {
        blocks.len() - 1
    } else {
        0
    };
    let query_text = &blocks[query_idx].text;
    let q_lower = query_text.to_ascii_lowercase();

    // Safety guard: NEVER slice exhaustive whole-document tasks!
    for exhaustive in [
        "summarize the entire",
        "summarize everything",
        "translate the entire",
        "list all ",
        "count every ",
        "rewrite the whole",
    ] {
        if q_lower.contains(exhaustive) {
            return (
                prompt.to_string(),
                BlockRetrievalReport {
                    applied: false,
                    total_blocks: blocks.len(),
                    original_bytes: prompt.len(),
                    sliced_bytes: prompt.len(),
                    bypass_reason: Some("exhaustive_whole_document_query".into()),
                    wall_us: t0.elapsed().as_micros() as u64,
                    ..Default::default()
                },
            );
        }
    }

    let query_terms = extract_salient_identifiers(query_text);
    if query_terms.is_empty() {
        return (
            prompt.to_string(),
            BlockRetrievalReport {
                applied: false,
                total_blocks: blocks.len(),
                original_bytes: prompt.len(),
                sliced_bytes: prompt.len(),
                bypass_reason: Some("no_specific_query_identifiers".into()),
                wall_us: t0.elapsed().as_micros() as u64,
                ..Default::default()
            },
        );
    }

    // Build inverted index -> document frequency for IDF weighting
    let mut df: HashMap<&str, usize> = HashMap::new();
    for b in &blocks {
        for id in &b.identifiers {
            *df.entry(id.as_str()).or_insert(0) += 1;
        }
    }
    let n_docs = blocks.len() as f64;

    // Hop 1: Score all non-query blocks by IDF-weighted exact token overlap (boost exact code matches 3x!)
    let strict_q_codes = extract_strict_codes(query_text);
    let mut scored: Vec<(usize, f64)> = Vec::new();
    for b in &blocks {
        if b.index == query_idx {
            continue;
        }
        let mut score = 0.0f64;
        for qt in &query_terms {
            if b.identifiers.contains(qt) {
                let freq = *df.get(qt.as_str()).unwrap_or(&1) as f64;
                let idf = ((n_docs + 1.0) / (freq + 1.0)).ln() + 1.0;
                let boost = if strict_q_codes.contains(qt) { 3.0 } else { 1.0 };
                score += idf * boost;
            }
        }
        if score > 0.0 {
            scored.push((b.index, score));
        }
    }

    if scored.is_empty() {
        return (
            prompt.to_string(),
            BlockRetrievalReport {
                applied: false,
                total_blocks: blocks.len(),
                original_bytes: prompt.len(),
                sliced_bytes: prompt.len(),
                bypass_reason: Some("zero_matching_blocks".into()),
                wall_us: t0.elapsed().as_micros() as u64,
                ..Default::default()
            },
        );
    }

    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0)));

    let hop1_cap = max_selected_blocks.clamp(2, 16);
    let mut selected: BTreeSet<usize> = BTreeSet::new();
    selected.insert(query_idx);
    let mut hop1_indices = Vec::new();
    for (idx, _) in scored.into_iter().take(hop1_cap) {
        if selected.insert(idx) {
            hop1_indices.push(idx);
        }
    }

    // Hop 2 (Z19 budgeted alias expansion): look for strict alphanumeric codes (`PROJ-42`, `M017`, `ACC_99`)
    // mentioned inside Hop-1 blocks that weren't in the original query, and pull verbatim blocks defining them!
    let mut hop2_codes = BTreeSet::new();
    for &idx in &hop1_indices {
        for code in extract_strict_codes(&blocks[idx].text) {
            if !strict_q_codes.contains(&code) {
                hop2_codes.insert(code);
            }
        }
    }
    let mut hop2_added = 0usize;
    let hop2_cap = (max_selected_blocks / 2).max(2);
    if !hop2_codes.is_empty() {
        let mut hop2_scored: Vec<(usize, usize)> = Vec::new();
        for b in &blocks {
            if selected.contains(&b.index) {
                continue;
            }
            let hits = hop2_codes
                .iter()
                .filter(|c| b.identifiers.contains(*c))
                .count();
            if hits > 0 {
                hop2_scored.push((b.index, hits));
            }
        }
        hop2_scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (idx, _) in hop2_scored.into_iter().take(hop2_cap) {
            if selected.insert(idx) {
                hop2_added += 1;
            }
        }
    }

    // Reassemble selected blocks strictly in original document order with byte-span provenance!
    let mut rebuilt = String::new();
    rebuilt.push_str(&format!(
        "[Z17d/Z19 VERBATIM EVIDENCE SLICE: {}/{} blocks ({} hop-1, {} hop-2 alias)]\n\n",
        selected.len().saturating_sub(1),
        blocks.len(),
        hop1_indices.len(),
        hop2_added
    ));
    for idx in &selected {
        let b = &blocks[*idx];
        if *idx == query_idx {
            continue;
        }
        rebuilt.push_str(&format!(
            "[BLOCK #{} bytes {}..{}]\n{}\n\n",
            b.index, b.byte_start, b.byte_end, b.text.trim_end()
        ));
    }
    rebuilt.push_str(blocks[query_idx].text.trim_start());

    // Only apply if we actually reduced prefill meaningfully (<= 65% of original bytes)!
    if rebuilt.len() * 100 > prompt.len() * 65 {
        return (
            prompt.to_string(),
            BlockRetrievalReport {
                applied: false,
                total_blocks: blocks.len(),
                hop1_blocks: hop1_indices.len(),
                hop2_alias_blocks: hop2_added,
                original_bytes: prompt.len(),
                sliced_bytes: prompt.len(),
                bypass_reason: Some("insufficient_prefill_reduction".into()),
                wall_us: t0.elapsed().as_micros() as u64,
                ..Default::default()
            },
        );
    }

    let sliced_bytes = rebuilt.len();
    (
        rebuilt,
        BlockRetrievalReport {
            applied: true,
            total_blocks: blocks.len(),
            hop1_blocks: hop1_indices.len(),
            hop2_alias_blocks: hop2_added,
            original_bytes: prompt.len(),
            sliced_bytes,
            bypass_reason: None,
            wall_us: t0.elapsed().as_micros() as u64,
        },
    )
}

// ─────────────────────────────────────────────────────────────────────────────
// WILD-Z43b: Native Auto CSV/TSV & Markdown Table X-Ray Profiler (<1ms)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableXrayReport {
    pub row_count: usize,
    pub col_count: usize,
    pub headers: Vec<String>,
    pub null_cells: usize,
    pub mixed_format_columns: Vec<String>,
    pub duplicate_first_col_keys: usize,
    pub summary: String,
}

/// Auto-detects an embedded CSV/TSV or Markdown pipe table inside an ordinary user prompt
/// and computes a deterministic `<1ms` dirty-data X-ray summary (`WILD-Z43b`).
pub fn auto_profile_embedded_table(text: &str) -> Option<TableXrayReport> {
    let rows = extract_markdown_table(text).or_else(|| extract_delimited_table(text, ',')).or_else(|| extract_delimited_table(text, '\t'))?;
    if rows.len() < 3 {
        return None;
    }
    let headers = rows[0].clone();
    let col_count = headers.len();
    if col_count < 2 {
        return None;
    }
    let data_rows = &rows[1..];
    let mut null_cells = 0usize;
    let mut num_hits = vec![0usize; col_count];
    let mut currency_hits = vec![0usize; col_count];
    let mut alpha_hits = vec![0usize; col_count];
    let mut first_col_seen = BTreeSet::new();
    let mut dup_first_col = 0usize;

    for row in data_rows {
        if let Some(first) = row.first() {
            let k = first.trim();
            if !k.is_empty() && !first_col_seen.insert(k.to_string()) {
                dup_first_col += 1;
            }
        }
        for (c, cell) in row.iter().take(col_count).enumerate() {
            let t = cell.trim();
            let low = t.to_ascii_lowercase();
            if t.is_empty() || matches!(low.as_str(), "null" | "none" | "na" | "n/a" | "nan" | "-") {
                null_cells += 1;
                continue;
            }
            if t.starts_with('$') || t.starts_with("-$") || t.ends_with('%') {
                currency_hits[c] += 1;
            } else if t.replace(',', "").parse::<f64>().is_ok() {
                num_hits[c] += 1;
            } else {
                alpha_hits[c] += 1;
            }
        }
    }

    let mut mixed_cols = Vec::new();
    for c in 0..col_count {
        let kinds = usize::from(num_hits[c] > 0)
            + usize::from(currency_hits[c] > 0)
            + usize::from(alpha_hits[c] > 0);
        if kinds >= 2 {
            mixed_cols.push(headers[c].clone());
        }
    }

    let summary = format!(
        "[Z43b TABLE X-RAY] {} data rows x {} cols ({}) | nulls={} | dup_col0_keys={} | mixed_format_cols=[{}]",
        data_rows.len(),
        col_count,
        headers.join(", "),
        null_cells,
        dup_first_col,
        if mixed_cols.is_empty() {
            "none".into()
        } else {
            mixed_cols.join(", ")
        }
    );

    Some(TableXrayReport {
        row_count: data_rows.len(),
        col_count,
        headers,
        null_cells,
        mixed_format_columns: mixed_cols,
        duplicate_first_col_keys: dup_first_col,
        summary,
    })
}

fn extract_markdown_table(text: &str) -> Option<Vec<Vec<String>>> {
    let mut rows = Vec::new();
    let mut saw_sep = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('|') && t.ends_with('|') && t.matches('|').count() >= 3 {
            let cells: Vec<String> = t[1..t.len() - 1]
                .split('|')
                .map(|c| c.trim().to_string())
                .collect();
            if cells.iter().all(|c| c.chars().all(|ch| matches!(ch, '-' | ':' | ' '))) {
                saw_sep = true;
                continue;
            }
            rows.push(cells);
        } else if !rows.is_empty() && saw_sep {
            break;
        } else {
            rows.clear();
            saw_sep = false;
        }
    }
    (saw_sep && rows.len() >= 3).then_some(rows)
}

pub fn split_delimited_row(line: &str, delim: char) -> Vec<String> {
    let mut cols = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_quotes && chars.peek() == Some(&'"') {
                cur.push('"');
                chars.next();
            } else {
                in_quotes = !in_quotes;
            }
        } else if c == delim && !in_quotes {
            cols.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    cols.push(cur.trim().to_string());
    cols
}

fn extract_delimited_table(text: &str, delim: char) -> Option<Vec<Vec<String>>> {
    let mut best: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<Vec<String>> = Vec::new();
    let mut cur_cols = 0usize;

    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("```") || t.contains("SELECT ") || t.contains("def ") {
            if cur.len() > best.len() {
                best = std::mem::take(&mut cur);
            } else {
                cur.clear();
            }
            cur_cols = 0;
            continue;
        }
        let cols = split_delimited_row(t, delim);
        if cols.len() >= 3 && cols.len() <= 40 {
            if cur.is_empty() {
                cur_cols = cols.len();
                cur.push(cols);
            } else if cols.len() == cur_cols {
                cur.push(cols);
            } else {
                if cur.len() > best.len() {
                    best = std::mem::take(&mut cur);
                } else {
                    cur.clear();
                }
                cur_cols = cols.len();
                cur.push(cols);
            }
        } else {
            if cur.len() > best.len() {
                best = std::mem::take(&mut cur);
            } else {
                cur.clear();
            }
            cur_cols = 0;
        }
    }
    if cur.len() > best.len() {
        best = cur;
    }
    (best.len() >= 3).then_some(best)
}

// ─────────────────────────────────────────────────────────────────────────────
// WILD-Z71: Native SQL DDL Auto-Profiler (Zero `<grain_schema>` Tag Required!)
// ─────────────────────────────────────────────────────────────────────────────

/// Parses ordinary `CREATE TABLE ... ( ... PRIMARY KEY ... REFERENCES ... )` DDL embedded
/// in a user prompt to infer 1:1 (PK table) vs 1:N (FK child table) grains automatically!
pub fn auto_profile_sql_ddl(text: &str) -> Option<GrainProfile> {
    let lower = text.to_ascii_lowercase();
    if !lower.contains("create table ") {
        return None;
    }

    let mut table_defs: Vec<(String, String)> = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find("create table ") {
        let after = pos + rel + "create table ".len();
        let rest = lower[after..].trim_start();
        let rest = rest.strip_prefix("if not exists ").unwrap_or(rest).trim_start();
        let name: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if let Some(open_paren) = rest.find('(') {
            if let Some(body) = slice_parens(&rest[open_paren + 1..]) {
                if !name.is_empty() {
                    table_defs.push((name, body.to_string()));
                }
                pos = after + open_paren + body.len();
                continue;
            }
        }
        pos = after;
    }

    if table_defs.len() < 2 {
        return None;
    }

    // Detect parent PK tables and child FK (`REFERENCES parent(key)`) tables
    let mut fk_child_of: BTreeMap<String, (String, String)> = BTreeMap::new();
    for (tbl, body) in &table_defs {
        if let Some(ref_pos) = body.find("references ") {
            let after_ref = body[ref_pos + "references ".len()..].trim_start();
            let parent: String = after_ref
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            let fk_col = after_ref
                .find('(')
                .and_then(|o| slice_parens(&after_ref[o + 1..]))
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| format!("{parent}_id"));
            if !parent.is_empty() && parent != *tbl {
                fk_child_of.insert(tbl.clone(), (parent, fk_col));
            }
        }
    }

    if fk_child_of.is_empty() {
        return None;
    }

    let mut entries: Vec<(String, String, usize, usize)> = Vec::new();
    let mut parents_added = BTreeSet::new();
    for (child, (parent, join_key)) in &fk_child_of {
        if parents_added.insert(parent.clone()) {
            // Parent PK table is 1:1 on its primary key
            entries.push((parent.clone(), join_key.clone(), 1, 1));
        }
        // FK child table is potentially 1:N on the referenced key (unless column itself is UNIQUE/PRIMARY KEY)
        let child_body = table_defs
            .iter()
            .find(|(t, _)| t == child)
            .map(|(_, b)| b.as_str())
            .unwrap_or("");
        let fk_is_unique = child_body.contains(&format!("{join_key} integer unique"))
            || child_body.contains(&format!("{join_key} int unique"))
            || child_body.contains(&format!("unique({join_key})"));
        let rows = if fk_is_unique { 1 } else { 2 };
        entries.push((child.clone(), join_key.clone(), rows, 1));
    }

    let borrowed: Vec<(&str, &str, usize, usize)> = entries
        .iter()
        .map(|(t, k, r, d)| (t.as_str(), k.as_str(), *r, *d))
        .collect();
    Some(profile_table_grains(&borrowed))
}

fn slice_parens(s: &str) -> Option<&str> {
    let mut depth = 1usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[..i]);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z17d_z19_verbatim_block_index_retrieves_hop1_and_hop2_alias_without_xml() {
        let mut doc = String::new();
        for i in 0..40 {
            doc.push_str(&format!(
                "RECORD #{i:03}: Routine quarterly status report for regional warehouse #{i} with normal operating metrics and zero anomalies reported during fiscal review cycle.\n\n"
            ));
        }
        doc.push_str("RECORD #041: Contract PROJ-907 is governed under master alias CODE-77X for settlement terms.\n\n");
        for i in 42..70 {
            doc.push_str(&format!(
                "RECORD #{i:03}: Standard logistics dispatch note for depot #{i} with regular delivery schedule and standard carrier billing.\n\n"
            ));
        }
        doc.push_str("RECORD #071: Master alias CODE-77X specifies an exact cap of $48,250 payable within 15 days.\n\n");
        doc.push_str("What exact dollar cap governs contract PROJ-907?");

        assert!(doc.len() > 6_000);
        let (sliced, rep) = slice_long_prompt_verbatim(&doc, 6_000, 6);
        assert!(rep.applied, "long targeted prompt should be sliced verbatim: {rep:?}");
        assert!(rep.hop1_blocks >= 1);
        assert!(rep.hop2_alias_blocks >= 1, "Hop-2 must pull CODE-77X definition!");
        assert!(sliced.contains("PROJ-907"));
        assert!(sliced.contains("$48,250"));
        assert!(sliced.len() < doc.len() / 2);
    }

    #[test]
    fn z43b_auto_profiles_embedded_dirty_csv_and_z71_auto_profiles_sql_ddl() {
        let csv_prompt = "Compute net revenue:\norder_id,region,amount\n101,US,\"$1,200\"\n102,EU,850\n101,US,N/A\n";
        let xray = auto_profile_embedded_table(csv_prompt).expect("must detect embedded CSV");
        assert_eq!(xray.row_count, 3);
        assert_eq!(xray.null_cells, 1);
        assert_eq!(xray.duplicate_first_col_keys, 1);
        assert!(xray.mixed_format_columns.contains(&"amount".to_string()));

        let ddl_prompt = "CREATE TABLE orders (order_id INT PRIMARY KEY, shipping_fee REAL);\n\
                          CREATE TABLE order_lines (line_id INT PRIMARY KEY, order_id INT REFERENCES orders(order_id), price REAL);\n\
                          Write a query for total shipping and line sales.";
        let grain = auto_profile_sql_ddl(ddl_prompt).expect("must infer PK/FK grains from DDL");
        assert!(grain.tables.iter().any(|t| t.table == "orders" && !t.is_many));
        assert!(grain.tables.iter().any(|t| t.table == "order_lines" && t.is_many));
    }
}
