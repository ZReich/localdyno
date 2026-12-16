//! OMP `edit` Tool-Call DSL Guard & Lossless Duplicate-Key Reconstructor (`v0.6.9` / `BLOCK14-R69b`).
//!
//! Forensic Motivation (`L7-dyno` Turn 47 on `GLM-5.3-Flash`):
//! When streaming an OMP `edit` tool call (`{"input": "@@:open ..."}`), `GLM-5.3-Flash` emitted
//! two top-level `"input"` JSON keys inside the same object:
//! - Key #1: `@@:open <path>\n@@:find\n<old1>\n@@:rep\n<new1>\n@@:find\n<old2>` (incomplete `@@:find`)
//! - Key #2: `@@:rep\n<new2>` (the matching replacement body for `<old2>`)
//!
//! Ordinary JSON deserialization (`serde_json::from_str::<Value>`) silently overwrote Key #1 with
//! Key #2, discarding 638 chars of valid edit and causing a 4-turn error cascade (`T47 -> T50`)
//! that directly left 3 net-new TypeScript `TS2304` errors.
//!
//! Safety Invariants:
//! - Activates ONLY on tool calls named `"edit"` whose own OpenAI tool schema explicitly declares
//!   OMP's `input` string contract (`@@:open` + `@@:find`/`@@:rep`). Never activates on Claude Code
//!   (`Edit`), `opencode` (`oldString`/`newString`), or arbitrary schemas.
//! - Uses a bounded custom Serde `MapAccess` visitor (never regex-parsing JSON) to preserve exact
//!   wire order and duplicate keys.
//! - Strictly preserves negative controls like `L7 T42` (where both `"input"` strings were complete
//!   `@@:open` blocks and the second executed cleanly).
//! - Respects OMP `v19.7.0` breaking rules: rejects legacy `@@:begin`/`@@:end`, honors `\`-escaped
//!   literal `@@:` lines, accepts optional trailing `*** End Patch`, and supports empty replacements.

use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::Value;
use std::fmt;

/// Upper bound on raw `arguments` payload scanned for duplicate keys (prevents hostile memory spikes).
const MAX_DUPLICATE_KEY_SCAN_BYTES: usize = 512 * 1024;
/// Upper bound on top-level keys accepted in the duplicate-key visitor.
const MAX_TOP_LEVEL_KEYS: usize = 8;

/// Policy toggles for OMP `edit` handling inside `CompiledToolRegistry` (`Z22b`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OmpEditPolicy {
    /// Default ON: lossless deterministic join of split duplicate `"input"` keys (`L7 T47` fix).
    /// Override per request with `X-Dyno-Omp-Edit-Join: 0|1` (always skipped under `X-Dyno-Bypass: 1`).
    pub join_duplicate_input: bool,
    /// Default OFF (opt-in A/B via `X-Dyno-Omp-Edit-Parse: 1`): flag malformed OMP `@@:` grammar
    /// payloads inside Z22b so a bounded 1-shot retry repairs them before emitting to OMP.
    pub validate_grammar: bool,
}

impl Default for OmpEditPolicy {
    fn default() -> Self {
        Self {
            join_duplicate_input: true,
            validate_grammar: false,
        }
    }
}

/// Returns `true` ONLY when a tool definition explicitly matches OMP's `edit({ input: "@@:open ..." })`
/// contract. Never matches Claude Code's `Edit`, `opencode`'s `oldString`/`newString`, or generic tools.
pub fn is_omp_edit_tool_definition(
    tool_name: &str,
    description: Option<&str>,
    parameters_schema: &Value,
) -> bool {
    if tool_name != "edit" {
        return false;
    }
    let Some(props) = parameters_schema
        .get("properties")
        .and_then(|p| p.as_object())
    else {
        return false;
    };
    let has_string_input = props
        .get("input")
        .and_then(|i| i.get("type"))
        .and_then(|t| t.as_str())
        .is_some_and(|t| t == "string");
    if !has_string_input {
        return false;
    }
    // Exclude competing non-OMP edit schemas (Claude Code / opencode / unified-patch hybrids).
    for competing in [
        "filePath",
        "file_path",
        "path",
        "oldString",
        "newString",
        "old_string",
        "new_string",
        "patch",
        "edits",
    ] {
        if props.contains_key(competing) {
            return false;
        }
    }
    let input_required = parameters_schema
        .get("required")
        .and_then(|r| r.as_array())
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("input")));
    if !input_required {
        return false;
    }
    let mut combined = String::new();
    if let Some(d) = description {
        combined.push_str(d);
        combined.push('\n');
    }
    if let Some(input_desc) = props
        .get("input")
        .and_then(|i| i.get("description"))
        .and_then(|s| s.as_str())
    {
        combined.push_str(input_desc);
    }
    let lower = combined.to_ascii_lowercase();
    lower.contains("@@:open") && (lower.contains("@@:find") || lower.contains("@@:rep"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OmpDirective<'a> {
    Open(&'a str),
    Find,
    Action(&'static str),
    Unknown(&'a str),
}

/// Parses one unescaped OMP `@@:` directive line. Lines prefixed with `\` (e.g. `\@@:find`) are
/// treated as literal content per OMP `v19.7.0` escaping rules and return `None`.
fn parse_directive_line(raw_line: &str) -> Option<OmpDirective<'_>> {
    let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
    if !line.starts_with("@@:") {
        return None;
    }
    let rest = &line[3..];
    if let Some(after_open) = rest.strip_prefix("open") {
        if after_open.is_empty() {
            return Some(OmpDirective::Open(""));
        }
        if after_open.starts_with(' ') || after_open.starts_with('\t') {
            return Some(OmpDirective::Open(after_open.trim()));
        }
    }
    let trimmed = rest.trim();
    match trimmed {
        "find" => Some(OmpDirective::Find),
        "rep" => Some(OmpDirective::Action("rep")),
        "repn" => Some(OmpDirective::Action("repn")),
        "before" => Some(OmpDirective::Action("before")),
        "after" => Some(OmpDirective::Action("after")),
        _ => Some(OmpDirective::Unknown(line)),
    }
}

/// Strips OMP `v19.7.0`'s optional trailing `*** End Patch` trailer line (ignoring trailing blank lines).
fn strip_optional_end_patch_trailer(lines: &mut Vec<&str>) {
    while lines
        .last()
        .is_some_and(|l| l.trim().is_empty())
    {
        lines.pop();
    }
    if lines
        .last()
        .is_some_and(|l| l.trim() == "*** End Patch")
    {
        lines.pop();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmpEditSummary {
    pub files: usize,
    pub operations: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Start,
    AfterOpen { ops_in_file: usize },
    InFind { ops_in_file: usize, has_find_body: bool },
    InAction { ops_in_file: usize },
}

/// Validates an OMP `v19.7.0` `@@:open` / `@@:find` / `@@:rep|repn|before|after` payload.
/// - Rejects unknown `@@:` directives (including removed `@@:begin` / `@@:end` and wrong `@@:replace`).
/// - Rejects missing `@@:open <path>`, dangling `@@:find`, and actions before `@@:find` (`L6 T56`).
/// - Allows valid empty replacement bodies (`@@:rep` followed by next `@@:find`, `@@:open`, or EOF).
/// - Respects `\`-escaped literal `@@:` lines and optional trailing `*** End Patch`.
pub fn validate_omp_edit_payload(input: &str) -> Result<OmpEditSummary, String> {
    let mut lines: Vec<&str> = input.split('\n').collect();
    strip_optional_end_patch_trailer(&mut lines);

    let mut state = ParserState::Start;
    let mut files = 0usize;
    let mut total_ops = 0usize;

    for raw_line in lines {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some(dir) = parse_directive_line(line) {
            match dir {
                OmpDirective::Unknown(tok) => {
                    return Err(format!(
                        "unknown OMP edit directive '{tok}'; valid headers are @@:open <path>, @@:find, @@:rep, @@:repn, @@:before, @@:after (escape literal @@: lines with \\)"
                    ));
                }
                OmpDirective::Open(path) => {
                    if path.is_empty() {
                        return Err("@@:open requires a non-empty relative file path".into());
                    }
                    match state {
                        ParserState::Start => {}
                        ParserState::InAction { ops_in_file } if ops_in_file > 0 => {}
                        ParserState::AfterOpen { .. } => {
                            return Err("@@:open block has no @@:find/@@:rep operations".into());
                        }
                        ParserState::InFind { .. } => {
                            return Err(
                                "incomplete @@:find operation before next @@:open; follow @@:find with @@:rep, @@:repn, @@:before, or @@:after".into(),
                            );
                        }
                        ParserState::InAction { .. } => {
                            return Err("@@:open block has no completed operations".into());
                        }
                    }
                    files += 1;
                    state = ParserState::AfterOpen { ops_in_file: 0 };
                }
                OmpDirective::Find => match state {
                    ParserState::Start => {
                        return Err(
                            "missing file target: start the payload with @@:open relative/path".into(),
                        );
                    }
                    ParserState::AfterOpen { ops_in_file }
                    | ParserState::InAction { ops_in_file } => {
                        state = ParserState::InFind {
                            ops_in_file,
                            has_find_body: false,
                        };
                    }
                    ParserState::InFind { .. } => {
                        return Err(
                            "unexpected @@:find while previous @@:find has no @@:rep, @@:repn, @@:before, or @@:after".into(),
                        );
                    }
                },
                OmpDirective::Action(act) => match state {
                    ParserState::Start => {
                        return Err(format!(
                            "missing file target before @@:{act}: start the payload with @@:open relative/path"
                        ));
                    }
                    ParserState::AfterOpen { .. } | ParserState::InAction { .. } => {
                        return Err(format!(
                            "unexpected @@:{act} without preceding @@:find; use @@:find and literal old text first"
                        ));
                    }
                    ParserState::InFind {
                        ops_in_file,
                        has_find_body,
                    } => {
                        if !has_find_body {
                            return Err(format!(
                                "empty @@:find block before @@:{act}; include literal old text to match"
                            ));
                        }
                        total_ops += 1;
                        state = ParserState::InAction {
                            ops_in_file: ops_in_file + 1,
                        };
                    }
                },
            }
        } else {
            match state {
                ParserState::Start => {
                    if !line.trim().is_empty() {
                        return Err(
                            "missing file target: start the payload with @@:open relative/path".into(),
                        );
                    }
                }
                ParserState::AfterOpen { .. } => {
                    if !line.trim().is_empty() {
                        return Err(
                            "unexpected text after @@:open; expected @@:find before literal old text".into(),
                        );
                    }
                }
                ParserState::InFind {
                    ops_in_file,
                    has_find_body: _,
                } => {
                    // Even a whitespace-only line counts as literal source text inside @@:find.
                    state = ParserState::InFind {
                        ops_in_file,
                        has_find_body: true,
                    };
                }
                ParserState::InAction { .. } => {}
            }
        }
    }

    match state {
        ParserState::InAction { ops_in_file } if files > 0 && ops_in_file > 0 => {
            Ok(OmpEditSummary {
                files,
                operations: total_ops,
            })
        }
        ParserState::Start => Err("empty OMP edit payload".into()),
        ParserState::AfterOpen { .. } => {
            Err("@@:open block has no @@:find/@@:rep operations".into())
        }
        ParserState::InFind { .. } => Err(
            "dangling @@:find at end of payload; follow @@:find with @@:rep, @@:repn, @@:before, or @@:after".into(),
        ),
        ParserState::InAction { .. } => Err("OMP edit payload has no completed operations".into()),
    }
}

/// Checks strictly whether fragment `a` is a valid `@@:open` prefix ending in an open `@@:find`
/// block with non-empty literal old text (missing only its closing `@@:rep|repn|before|after`).
fn ends_in_dangling_find_with_body(a: &str) -> bool {
    let mut lines: Vec<&str> = a.split('\n').collect();
    strip_optional_end_patch_trailer(&mut lines);
    let mut state = ParserState::Start;
    let mut saw_open = false;

    for raw_line in lines {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some(dir) = parse_directive_line(line) {
            match dir {
                OmpDirective::Unknown(_) => return false,
                OmpDirective::Open(path) => {
                    if path.is_empty() {
                        return false;
                    }
                    match state {
                        ParserState::Start => {}
                        ParserState::InAction { ops_in_file } if ops_in_file > 0 => {}
                        _ => return false,
                    }
                    saw_open = true;
                    state = ParserState::AfterOpen { ops_in_file: 0 };
                }
                OmpDirective::Find => match state {
                    ParserState::AfterOpen { ops_in_file }
                    | ParserState::InAction { ops_in_file } => {
                        state = ParserState::InFind {
                            ops_in_file,
                            has_find_body: false,
                        };
                    }
                    _ => return false,
                },
                OmpDirective::Action(_) => match state {
                    ParserState::InFind {
                        ops_in_file,
                        has_find_body: true,
                    } => {
                        state = ParserState::InAction {
                            ops_in_file: ops_in_file + 1,
                        };
                    }
                    _ => return false,
                },
            }
        } else {
            match state {
                ParserState::Start | ParserState::AfterOpen { .. } => {
                    if !line.trim().is_empty() {
                        return false;
                    }
                }
                ParserState::InFind { ops_in_file, .. } => {
                    state = ParserState::InFind {
                        ops_in_file,
                        has_find_body: true,
                    };
                }
                ParserState::InAction { .. } => {}
            }
        }
    }

    saw_open
        && matches!(
            state,
            ParserState::InFind {
                has_find_body: true,
                ..
            }
        )
}

/// Checks strictly whether fragment `b` starts with a single replacement/insert action header
/// (`@@:rep` / `@@:repn` / `@@:before` / `@@:after`) and contains NO additional `@@:` headers.
fn is_single_action_continuation(b: &str) -> bool {
    let mut lines: Vec<&str> = b.split('\n').collect();
    strip_optional_end_patch_trailer(&mut lines);
    let mut iter = lines
        .into_iter()
        .skip_while(|l| l.trim().is_empty());
    let Some(first) = iter.next() else {
        return false;
    };
    if !matches!(parse_directive_line(first), Some(OmpDirective::Action(_))) {
        return false;
    }
    // Fragment `b` must not introduce any additional unescaped `@@:` directives.
    for rest in iter {
        if parse_directive_line(rest).is_some() {
            return false;
        }
    }
    true
}

struct OrderedObjectEntries(Vec<(String, Value)>);

struct OrderedObjectVisitor;

impl<'de> Visitor<'de> for OrderedObjectVisitor {
    type Value = OrderedObjectEntries;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a top-level JSON object")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut entries = Vec::new();
        while let Some((k, v)) = map.next_entry::<String, Value>()? {
            if entries.len() >= MAX_TOP_LEVEL_KEYS {
                return Err(serde::de::Error::custom("too many top-level keys"));
            }
            entries.push((k, v));
        }
        Ok(OrderedObjectEntries(entries))
    }
}

fn parse_top_level_object_preserving_duplicates(raw: &str) -> Option<Vec<(String, Value)>> {
    if raw.len() > MAX_DUPLICATE_KEY_SCAN_BYTES {
        return None;
    }
    let mut de = serde_json::Deserializer::from_str(raw.trim());
    let parsed = de.deserialize_map(OrderedObjectVisitor).ok()?;
    de.end().ok()?;
    Some(parsed.0)
}

/// Losslessly reconstructs a split OMP `edit` call when the model emitted two duplicate top-level
/// `"input"` JSON keys (`{"input": A, "input": B}`) where `A` ends in an incomplete `@@:find` and
/// `B` is its matching `@@:rep|repn|before|after` continuation (`L7-dyno` T47 fix).
///
/// Returns `Some(reconstructed_input_string)` ONLY when every structural invariant passes:
/// - Top-level JSON object has exact keys `["input", "input"]`, both JSON strings, no other keys.
/// - Neither `A` nor `B` is independently a valid complete OMP edit (leaving `L7 T42` untouched!).
/// - `A` starts with `@@:open <path>` and ends in a non-empty dangling `@@:find`.
/// - `B` starts with `@@:rep|repn|before|after` and has no additional unescaped `@@:` directives.
/// - Joining `A + "\n" + B` passes `validate_omp_edit_payload`.
pub fn reconstruct_duplicate_omp_edit_input(raw_args: &str) -> Option<String> {
    let entries = parse_top_level_object_preserving_duplicates(raw_args)?;
    if entries.len() != 2 {
        return None;
    }
    if entries[0].0 != "input" || entries[1].0 != "input" {
        return None;
    }
    let (Some(a), Some(b)) = (entries[0].1.as_str(), entries[1].1.as_str()) else {
        return None;
    };
    // Critical negative control (L7 T42): if either property is already a complete valid edit,
    // NEVER concatenate them!
    if validate_omp_edit_payload(a).is_ok() || validate_omp_edit_payload(b).is_ok() {
        return None;
    }
    if !ends_in_dangling_find_with_body(a) || !is_single_action_continuation(b) {
        return None;
    }
    // Preserve exact literal line boundaries: avoid inserting an extra blank source line when
    // `a` already terminates with a newline or `b` begins with one, and decline ambiguous double
    // newline boundaries.
    let a_has_nl = a.ends_with('\n');
    let b_has_nl = b.starts_with('\n') || b.starts_with("\r\n");
    let joined = match (a_has_nl, b_has_nl) {
        (true, true) => return None,
        (true, false) | (false, true) => format!("{a}{b}"),
        (false, false) => {
            let sep = if a.contains("\r\n") { "\r\n" } else { "\n" };
            format!("{a}{sep}{b}")
        }
    };
    validate_omp_edit_payload(&joined).ok()?;
    Some(joined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn schema_detection_matches_only_omp_edit_contract() {
        let omp_schema = json!({
            "type": "object",
            "properties": {
                "input": {
                    "type": "string",
                    "description": "Start with @@:open path, then @@:find and @@:rep"
                }
            },
            "required": ["input"]
        });
        assert!(is_omp_edit_tool_definition("edit", None, &omp_schema));
        assert!(!is_omp_edit_tool_definition("Edit", None, &omp_schema));

        // Claude Code / opencode Edit schemas must NEVER match.
        let opencode_schema = json!({
            "type": "object",
            "properties": {
                "filePath": { "type": "string" },
                "oldString": { "type": "string" },
                "newString": { "type": "string" }
            }
        });
        assert!(!is_omp_edit_tool_definition("edit", None, &opencode_schema));
        let generic_input = json!({
            "type": "object",
            "properties": { "input": { "type": "string" } },
            "required": ["input"]
        });
        assert!(!is_omp_edit_tool_definition("edit", Some("Generic edit tool"), &generic_input));

        // Hybrid schema with optional input or competing properties must NOT match.
        let hybrid_schema = json!({
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "@@:open @@:find @@:rep" },
                "oldString": { "type": "string" }
            },
            "required": ["input"]
        });
        assert!(!is_omp_edit_tool_definition("edit", None, &hybrid_schema));
        let optional_input = json!({
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": "@@:open @@:find @@:rep" }
            }
        });
        assert!(!is_omp_edit_tool_definition("edit", None, &optional_input));
    }

    #[test]
    fn duplicate_key_join_preserves_lf_and_crlf_boundaries_without_extra_blank_lines() {
        let trailing_nl = r#"{"input":"@@:open a.ts\n@@:find\nold\n","input":"@@:rep\nnew"}"#;
        assert_eq!(
            reconstruct_duplicate_omp_edit_input(trailing_nl).as_deref(),
            Some("@@:open a.ts\n@@:find\nold\n@@:rep\nnew")
        );
        let crlf_split = r#"{"input":"@@:open a.ts\r\n@@:find\r\nold","input":"@@:rep\r\nnew"}"#;
        assert_eq!(
            reconstruct_duplicate_omp_edit_input(crlf_split).as_deref(),
            Some("@@:open a.ts\r\n@@:find\r\nold\r\n@@:rep\r\nnew")
        );
        // Ambiguous double boundary newline is declined conservatively.
        let double_nl = r#"{"input":"@@:open a.ts\n@@:find\nold\n","input":"\n@@:rep\nnew"}"#;
        assert!(reconstruct_duplicate_omp_edit_input(double_nl).is_none());
    }

    #[test]
    fn l7_t47_duplicate_input_is_reconstructed_losslessly() {
        // Exact structural replay of L7-dyno Turn 47 (duplicate top-level "input" keys).
        let raw_t47 = r#"{
  "input": "@@:open full-kit/src/app/api/portfolios/[id]/owner-parcels/route.ts\n@@:find\nimport {\n  OWNER_PARCEL_LIMIT,\n} from \"@/lib/portfolios/campus-owner-parcels\"\n@@:rep\nimport {\n  OWNER_PARCEL_LIMIT,\n  type OwnerParcelMatch,\n} from \"@/lib/portfolios/campus-owner-parcels\"\n@@:find\ntype OwnerParcelMatch = {\n  id: string\n}",
  "input": "@@:rep\n/** Montana cadastral parcels by owner name inside the map bounds, bounded and server-side only. */"
}"#;
        let repaired = reconstruct_duplicate_omp_edit_input(raw_t47)
            .expect("L7 T47 duplicate-input payload must reconstruct cleanly");
        assert!(repaired.starts_with("@@:open full-kit/src/app/api/portfolios/[id]/owner-parcels/route.ts"));
        assert!(repaired.contains("type OwnerParcelMatch,"));
        assert!(repaired.contains("@@:rep\n/** Montana cadastral parcels"));
        let summary = validate_omp_edit_payload(&repaired).unwrap();
        assert_eq!(summary.files, 1);
        assert_eq!(summary.operations, 2);
    }

    #[test]
    fn l7_t42_two_complete_open_blocks_stays_untouched() {
        // Critical negative control: L7 T42 had two complete @@:open inputs; must NOT join!
        let raw_t42 = r#"{
  "input": "@@:open a.ts\n@@:find\nconst x = 1\n@@:rep\nconst x = 2",
  "input": "@@:open a.ts\n@@:find\nconst x = 1\n@@:rep\nconst x = 3"
}"#;
        assert!(
            reconstruct_duplicate_omp_edit_input(raw_t42).is_none(),
            "L7 T42 complete duplicate @@:open blocks must remain untouched"
        );
    }

    #[test]
    fn omp_v197_grammar_handles_escapes_deletions_crlf_and_end_patch_and_rejects_bad_ops() {
        // Valid: empty replacement (deletion), escaped literal \@@:find, CRLF, and *** End Patch.
        let valid_del = "@@:open src/a.ts\r\n@@:find\r\n\\@@:find\r\nold()\r\n@@:rep\r\n*** End Patch\r\n";
        assert_eq!(
            validate_omp_edit_payload(valid_del).unwrap(),
            OmpEditSummary { files: 1, operations: 1 }
        );

        // Rejects L6 T56 (@@:before preceding @@:find).
        let l6_t56 = "@@:open src/a.test.tsx\n@@:before\nimport x\n@@:find\nold\n@@:rep\nnew";
        assert!(validate_omp_edit_payload(l6_t56).is_err());

        // Rejects L7 T48 (missing @@:open target).
        let l7_t48 = "@@:rep\n/** comment */";
        assert!(validate_omp_edit_payload(l7_t48).is_err());

        // Rejects L7 T49 (dangling second @@:find).
        let l7_t49 = "@@:open route.ts\n@@:find\na\n@@:rep\nb\n@@:find\nc";
        assert!(validate_omp_edit_payload(l7_t49).is_err());

        // Rejects legacy removed OMP v19.7.0 markers (@@:begin / @@:end / @@:replace).
        assert!(validate_omp_edit_payload("@@:open a.ts\n@@:begin\nx\n@@:end").is_err());
        assert!(validate_omp_edit_payload("@@:open a.ts\n@@:find\nx\n@@:replace\ny").is_err());
    }
}
