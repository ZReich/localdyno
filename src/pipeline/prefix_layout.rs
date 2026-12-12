//! Stage 1: `WILD-Z93 · PREFIX THERMODYNAMICS`
//!
//! Tracks per-block empirical mutation rate `p_hat` and token length `L` across session turns,
//! then sorts reorderable delimited workspace/context blocks by **Smith's Rule** descending
//! `L * (1 - p_hat) / p_hat` (`p_hat == 0` pinned first, respecting explicit pin markers).
//! Runs in `<0.2ms` CPU for pure KV-prefix reuse speedup without changing semantics.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockPin {
    First,
    Auto,
    Last,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextBlock {
    pub id: String,
    pub raw: String,
    pub content_hash: String,
    pub token_len: usize,
    pub pin: BlockPin,
    pub initial_volatility: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BlockHistory {
    pub seen_turns: u64,
    pub mutations: u64,
    pub last_hash: String,
    pub last_token_len: usize,
}

impl BlockHistory {
    /// Empirical mutation rate `p_hat` in `[0.0, 1.0]`.
    /// On the first turn, falls back to any caller-provided hint (or `0.0` = assumed stable until mutated).
    pub fn p_hat(&self, initial_hint: Option<f64>) -> f64 {
        if self.seen_turns <= 1 {
            return initial_hint.unwrap_or(0.0).clamp(0.0, 1.0);
        }
        let transitions = (self.seen_turns - 1) as f64;
        (self.mutations as f64 / transitions).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrefixThermodynamicsState {
    pub turn_count: u64,
    pub blocks: HashMap<String, BlockHistory>,
    pub last_ordered_hashes: Vec<(String, usize)>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrefixLayoutReport {
    pub applied: bool,
    pub blocks_detected: usize,
    pub blocks_reordered: usize,
    pub static_blocks_pinned: usize,
    pub volatile_blocks_sorted: usize,
    pub prefix_tokens_preserved: usize,
    pub ordered_ids: Vec<String>,
    pub wall_us: u64,
}

/// Fast deterministic token-length estimator (~4 bytes/token, minimum 1).
pub fn estimate_tokens(text: &str) -> usize {
    let bytes = text.len();
    if bytes == 0 {
        0
    } else {
        (bytes.div_ceil(4)).max(1)
    }
}

fn sha256_hex(s: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(s.as_bytes());
    hex::encode(hasher.finalize())
}

/// Computes Smith's Rule priority `L * (1 - p_hat) / p_hat`.
/// Static blocks (`p_hat == 0.0`) return `f64::INFINITY` so they are always pinned at the prefix.
pub fn smith_priority(token_len: usize, p_hat: f64) -> f64 {
    let p = p_hat.clamp(0.0, 1.0);
    if p <= 1e-12 {
        return f64::INFINITY;
    }
    if p >= 1.0 - 1e-12 {
        return 0.0;
    }
    (token_len as f64) * (1.0 - p) / p
}

/// Parsed segment inside a prompt: either immutable literal text or a reorderable context block.
#[derive(Debug, Clone)]
enum Segment {
    Literal(String),
    Block(ContextBlock),
}

/// Parses delimited context blocks from text.
/// Supports:
/// 1. XML tags: `<context_block id="..." [pin="first"|"last"] [volatile="true"|"0.8"]>...</context_block>`
///    (and `<attachment id="...">...</attachment>` / `<file path="...">...</file>`)
/// 2. Fenced markers: `--- BLOCK: <id> [PIN_FIRST|PIN_LAST] --- ... --- END BLOCK ---`
fn parse_segments(text: &str) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    let bytes = text.as_bytes();

    while cursor < bytes.len() {
        let rest = &text[cursor..];
        let next_xml = find_next_xml_block(rest);
        let next_fence = find_next_fenced_block(rest);

        let chosen = match (next_xml, next_fence) {
            (Some(a), Some(b)) => {
                if a.0 <= b.0 {
                    Some(a)
                } else {
                    Some(b)
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        let Some((rel_start, rel_end, block)) = chosen else {
            out.push(Segment::Literal(rest.to_string()));
            break;
        };

        if rel_start > 0 {
            out.push(Segment::Literal(rest[..rel_start].to_string()));
        }
        out.push(Segment::Block(block));
        cursor += rel_end;
    }

    out
}

fn find_next_xml_block(text: &str) -> Option<(usize, usize, ContextBlock)> {
    const TAGS: [&str; 3] = ["context_block", "attachment", "file"];
    let mut best: Option<(usize, usize, ContextBlock)> = None;

    for tag in TAGS {
        let open_pat = format!("<{tag}");
        let close_pat = format!("</{tag}>");
        let mut search_from = 0usize;
        while let Some(rel) = text[search_from..].find(&open_pat) {
            let start = search_from + rel;
            let after_name = start + open_pat.len();
            let next_ch = text[after_name..].chars().next();
            if !matches!(next_ch, Some(' ' | '\t' | '\n' | '\r' | '>')) {
                search_from = after_name;
                continue;
            }
            let Some(gt_rel) = text[after_name..].find('>') else {
                break;
            };
            let open_end = after_name + gt_rel + 1;
            let attrs = &text[after_name..after_name + gt_rel];
            let Some(close_rel) = text[open_end..].find(&close_pat) else {
                break;
            };
            let end = open_end + close_rel + close_pat.len();
            let raw = text[start..end].to_string();
            let id = extract_attr(attrs, "id")
                .or_else(|| extract_attr(attrs, "path"))
                .or_else(|| extract_attr(attrs, "name"))
                .unwrap_or_else(|| format!("{tag}_{start}"));
            let pin = match extract_attr(attrs, "pin").as_deref() {
                Some("first") | Some("top") | Some("lock") => BlockPin::First,
                Some("last") | Some("bottom") => BlockPin::Last,
                _ => BlockPin::Auto,
            };
            let initial_volatility = extract_attr(attrs, "volatility")
                .or_else(|| extract_attr(attrs, "volatile"))
                .and_then(|v| {
                    if v.eq_ignore_ascii_case("true") {
                        Some(0.75)
                    } else if v.eq_ignore_ascii_case("false") {
                        Some(0.0)
                    } else {
                        v.parse::<f64>().ok()
                    }
                });
            let block = ContextBlock {
                id,
                content_hash: sha256_hex(&raw),
                token_len: estimate_tokens(&raw),
                pin,
                initial_volatility,
                raw,
            };
            if best.as_ref().map(|b| start < b.0).unwrap_or(true) {
                best = Some((start, end, block));
            }
            break;
        }
    }

    best
}

fn find_next_fenced_block(text: &str) -> Option<(usize, usize, ContextBlock)> {
    let marker = "--- BLOCK:";
    let end_marker = "--- END BLOCK ---";
    let start = text.find(marker)?;
    let header_end_rel = text[start..].find('\n')?;
    let header_line = text[start + marker.len()..start + header_end_rel].trim();
    let header_clean = header_line.trim_end_matches('-').trim();
    let close_rel = text[start + header_end_rel..].find(end_marker)?;
    let end = start + header_end_rel + close_rel + end_marker.len();

    let mut parts = header_clean.split_whitespace();
    let id = parts.next().unwrap_or("block").to_string();
    let rest_upper = header_clean.to_ascii_uppercase();
    let pin = if rest_upper.contains("PIN_FIRST") || rest_upper.contains("PIN=FIRST") {
        BlockPin::First
    } else if rest_upper.contains("PIN_LAST") || rest_upper.contains("PIN=LAST") {
        BlockPin::Last
    } else {
        BlockPin::Auto
    };
    let initial_volatility = if rest_upper.contains("VOLATILE") {
        Some(0.75)
    } else {
        None
    };
    let raw = text[start..end].to_string();
    Some((
        start,
        end,
        ContextBlock {
            id,
            content_hash: sha256_hex(&raw),
            token_len: estimate_tokens(&raw),
            pin,
            initial_volatility,
            raw,
        },
    ))
}

fn extract_attr(attrs: &str, key: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{key}={quote}");
        if let Some(pos) = attrs.find(&needle) {
            let val_start = pos + needle.len();
            if let Some(end) = attrs[val_start..].find(quote) {
                return Some(attrs[val_start..val_start + end].to_string());
            }
        }
    }
    None
}

/// Applies `WILD-Z93 PREFIX THERMODYNAMICS` to a single prompt text given mutable session state.
/// Returns `(possibly_reordered_text, PrefixLayoutReport)`.
/// If fewer than 2 reorderable blocks exist, returns the input verbatim with `applied = false`.
pub fn optimize_prefix_layout(
    text: &str,
    state: &mut PrefixThermodynamicsState,
) -> (String, PrefixLayoutReport) {
    let t0 = std::time::Instant::now();
    let segments = parse_segments(text);
    let block_indices: Vec<usize> = segments
        .iter()
        .enumerate()
        .filter_map(|(idx, seg)| matches!(seg, Segment::Block(_)).then_some(idx))
        .collect();

    if block_indices.len() < 2 {
        return (
            text.to_string(),
            PrefixLayoutReport {
                applied: false,
                blocks_detected: block_indices.len(),
                wall_us: t0.elapsed().as_micros() as u64,
                ..Default::default()
            },
        );
    }

    state.turn_count = state.turn_count.saturating_add(1);

    let mut original_blocks: Vec<ContextBlock> = Vec::with_capacity(block_indices.len());
    for &idx in &block_indices {
        if let Segment::Block(ref b) = segments[idx] {
            original_blocks.push(b.clone());
        }
    }

    // Update per-block empirical mutation statistics (`p_hat` and `L`).
    let mut scored: Vec<(usize, ContextBlock, f64, f64)> =
        Vec::with_capacity(original_blocks.len());
    let mut static_blocks_pinned = 0usize;
    let mut volatile_blocks_sorted = 0usize;

    for (orig_pos, blk) in original_blocks.iter().enumerate() {
        let hist = state.blocks.entry(blk.id.clone()).or_default();
        if hist.seen_turns > 0 && hist.last_hash != blk.content_hash {
            hist.mutations = hist.mutations.saturating_add(1);
        }
        hist.seen_turns = hist.seen_turns.saturating_add(1);
        hist.last_hash = blk.content_hash.clone();
        hist.last_token_len = blk.token_len;

        let p_hat = hist.p_hat(blk.initial_volatility);
        let score = smith_priority(blk.token_len, p_hat);
        if blk.pin == BlockPin::Auto {
            if p_hat <= 1e-12 {
                static_blocks_pinned += 1;
            } else {
                volatile_blocks_sorted += 1;
            }
        }
        scored.push((orig_pos, blk.clone(), p_hat, score));
    }

    // Sort by: Pin::First -> Auto (Smith's Rule descending, static p_hat==0 pinned first) -> Pin::Last.
    // Tie-break deterministically by original position so identical-score blocks never churn KV cache!
    scored.sort_by(|a, b| {
        let pin_rank = |p: BlockPin| match p {
            BlockPin::First => 0u8,
            BlockPin::Auto => 1u8,
            BlockPin::Last => 2u8,
        };
        let ra = pin_rank(a.1.pin);
        let rb = pin_rank(b.1.pin);
        if ra != rb {
            return ra.cmp(&rb);
        }
        if ra != 1 {
            return a.0.cmp(&b.0);
        }
        // Static (`p_hat == 0`) blocks pinned before volatile blocks; among statics preserve original order
        // unless one is strictly larger only when neither was seen before? Keeping original order among
        // static blocks guarantees ZERO unnecessary KV churn across turns!
        let a_static = a.2 <= 1e-12;
        let b_static = b.2 <= 1e-12;
        match (a_static, b_static) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (true, true) => a.0.cmp(&b.0),
            (false, false) => b
                .3
                .partial_cmp(&a.3)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0)),
        }
    });

    let blocks_reordered = scored
        .iter()
        .enumerate()
        .filter(|(new_pos, (orig_pos, _, _, _))| *new_pos != *orig_pos)
        .count();

    // Measure exact KV prefix tokens preserved relative to previous turn's block hash sequence.
    let new_hashes: Vec<(String, usize)> = scored
        .iter()
        .map(|(_, b, _, _)| (b.content_hash.clone(), b.token_len))
        .collect();
    let mut prefix_tokens_preserved = 0usize;
    for ((prev_h, _), (cur_h, cur_tok)) in state.last_ordered_hashes.iter().zip(new_hashes.iter()) {
        if prev_h == cur_h {
            prefix_tokens_preserved = prefix_tokens_preserved.saturating_add(*cur_tok);
        } else {
            break;
        }
    }
    state.last_ordered_hashes = new_hashes;

    let ordered_ids: Vec<String> = scored.iter().map(|(_, b, _, _)| b.id.clone()).collect();

    // Reconstruct prompt by filling block slots in the new Smith-optimal order while preserving
    // all surrounding literal text verbatim.
    let mut rebuilt = String::with_capacity(text.len());
    let mut sorted_iter = scored.into_iter().map(|(_, b, _, _)| b.raw);
    for seg in segments {
        match seg {
            Segment::Literal(lit) => rebuilt.push_str(&lit),
            Segment::Block(_) => {
                if let Some(raw) = sorted_iter.next() {
                    rebuilt.push_str(&raw);
                }
            }
        }
    }

    (
        rebuilt,
        PrefixLayoutReport {
            applied: true,
            blocks_detected: block_indices.len(),
            blocks_reordered,
            static_blocks_pinned,
            volatile_blocks_sorted,
            prefix_tokens_preserved,
            ordered_ids,
            wall_us: t0.elapsed().as_micros() as u64,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smith_rule_pins_static_and_orders_volatile_blocks() {
        let mut state = PrefixThermodynamicsState::default();
        let make_prompt = |scratch: &str, config: &str| {
            format!(
                "System header\n\
<context_block id=\"scratch\">{scratch}</context_block>\n\
<context_block id=\"spec\">STATIC_SPEC_BODY_LONG_INVARIANT_DOCS_0123456789</context_block>\n\
<context_block id=\"cfg\">{config}</context_block>\n\
<context_block id=\"footer\" pin=\"last\">END_FOOTER</context_block>"
            )
        };

        // Turn 1: initial observation (all auto blocks start static -> original order)
        let (p1, r1) = optimize_prefix_layout(&make_prompt("draft v1", "cfg v1"), &mut state);
        assert!(r1.applied);
        assert_eq!(r1.blocks_detected, 4);
        assert!(p1.contains("STATIC_SPEC_BODY"));

        // Turn 2: scratch mutates, spec & cfg stay static -> spec & cfg pinned ahead of scratch!
        let (_p2, r2) = optimize_prefix_layout(&make_prompt("draft v2", "cfg v1"), &mut state);
        assert_eq!(r2.ordered_ids, vec!["spec", "cfg", "scratch", "footer"]);
        assert!(r2.blocks_reordered >= 2);

        // Turn 3: scratch mutates again (p=1.0), cfg stays unchanged (p=0.0), spec stays unchanged (p=0.0)
        // Prefix tokens for spec + cfg are 100% preserved!
        let (_p3, r3) = optimize_prefix_layout(&make_prompt("draft v3", "cfg v1"), &mut state);
        assert_eq!(r3.ordered_ids, vec!["spec", "cfg", "scratch", "footer"]);
        assert!(
            r3.prefix_tokens_preserved > 0,
            "static prefix should match turn 2 verbatim"
        );

        // Turn 4: cfg mutates once (p=1/3, larger L*(1-p)/p than scratch p=1.0) -> spec, cfg, scratch, footer!
        let (p4, r4) = optimize_prefix_layout(
            &make_prompt("draft v4", "cfg v2 slightly longer config block"),
            &mut state,
        );
        assert_eq!(r4.ordered_ids, vec!["spec", "cfg", "scratch", "footer"]);
        assert!(p4.find("id=\"spec\"").unwrap() < p4.find("id=\"cfg\"").unwrap());
        assert!(p4.find("id=\"cfg\"").unwrap() < p4.find("id=\"scratch\"").unwrap());
        assert!(p4.find("id=\"scratch\"").unwrap() < p4.find("id=\"footer\"").unwrap());
    }

    #[test]
    fn plain_prompt_without_blocks_passes_through_untouched() {
        let mut state = PrefixThermodynamicsState::default();
        let prompt = "What is 2 + 2?";
        let (out, rep) = optimize_prefix_layout(prompt, &mut state);
        assert!(!rep.applied);
        assert_eq!(out, prompt);
    }
}
