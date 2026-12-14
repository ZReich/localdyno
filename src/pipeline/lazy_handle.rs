//! WILD-Z100 · LAZY MATERIALIZATION ENGINE (Native Rust, `<1ms` CPU)
//!
//! Intercepts oversized `role: "tool"` / `tool_result` payloads (`>= 4,096` bytes) before GPU
//! prefill, retains the exact raw records in bounded session-isolated RAM, and replaces the giant
//! tool payload in the prompt with a compact, deterministic schema + stats + boundary-sample handle
//! (`$LD_H<8hex>`).
//!
//! Key synergies & invariants:
//! - **KV-Prefix Stable (`Z93` synergy):** Handle IDs are derived from SHA-256 of the raw payload,
//!   so re-sending the same giant `role: "tool"` history turn across multi-turn agent loops emits
//!   byte-identical handle summaries and preserves KV prefix cache!
//! - **Strictly Session-Isolated & Memory-Bounded:** Caps at 32 handles / 16 MiB per session with
//!   LRU eviction. Stateless requests never share handles across callers.
//! - **Exact Read-Only Local Operators (`<1ms`):** `slice`, `filter`, `aggregate` (`count`, `sum`,
//!   `min`, `max`, `avg`, `distinct` + optional `group_by`), and `grep` over JSON arrays, wrapper
//!   objects, JSONL, CSV/TSV, or raw text/log lines.

use crate::openai::ChatMessage;
use crate::pipeline::block_index::split_delimited_row;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

/// Minimum raw payload size (bytes) before Z100 lazy-materializes a `role: "tool"` message.
pub const Z100_MIN_BYTES: usize = 4_096;
const MAX_HANDLES_PER_SESSION: usize = 32;
const MAX_BYTES_PER_SESSION: usize = 16 * 1024 * 1024;
const MAX_QUERY_LIMIT: usize = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandleFormat {
    JsonArray,
    JsonObject,
    Jsonl,
    Csv,
    Lines,
}

impl HandleFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            HandleFormat::JsonArray => "json_array",
            HandleFormat::JsonObject => "json_object",
            HandleFormat::Jsonl => "jsonl",
            HandleFormat::Csv => "csv",
            HandleFormat::Lines => "lines",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterializedHandle {
    pub handle_id: String,
    pub format: HandleFormat,
    pub raw_bytes: usize,
    pub record_count: usize,
    pub summary_text: String,
    /// Structured rows (for `json_array`, `jsonl`, `csv`, or extracted primary array inside `json_object`).
    pub records: Vec<Value>,
    /// Verbatim lines fallback (for `lines` or raw grep).
    pub lines: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LazyHandleStore {
    handles: HashMap<String, MaterializedHandle>,
    lru: VecDeque<String>,
    total_bytes: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MaterializationReport {
    pub handles_created: Vec<String>,
    pub original_bytes: usize,
    pub compact_bytes: usize,
    pub prompt_tokens_trimmed: u64,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct HandleQuery {
    pub handle: String,
    /// `"slice"` | `"filter"` | `"aggregate"` | `"grep"`
    #[serde(default = "default_query_op")]
    pub op: String,
    #[serde(default)]
    pub offset: usize,
    #[serde(default = "default_query_limit")]
    pub limit: usize,
    #[serde(default)]
    pub fields: Option<Vec<String>>,
    #[serde(default)]
    pub sort_by: Option<String>,
    #[serde(default)]
    pub desc: bool,
    #[serde(default)]
    pub where_field: Option<String>,
    /// `"eq"` | `"ne"` | `"gt"` | `"gte"` | `"lt"` | `"lte"` | `"contains"` | `"icontains"`
    #[serde(default)]
    pub where_op: Option<String>,
    #[serde(default)]
    pub where_value: Option<Value>,
    /// `"count"` | `"sum"` | `"min"` | `"max"` | `"avg"` | `"distinct"`
    #[serde(default)]
    pub agg_op: Option<String>,
    #[serde(default)]
    pub agg_field: Option<String>,
    #[serde(default)]
    pub group_by: Option<String>,
    #[serde(default)]
    pub pattern: Option<String>,
}

fn default_query_op() -> String {
    "slice".into()
}

fn default_query_limit() -> usize {
    10
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HandleQueryResult {
    pub ok: bool,
    pub handle: String,
    pub op: String,
    pub matched_count: usize,
    pub total_records: usize,
    pub data: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl LazyHandleStore {
    pub fn len(&self) -> usize {
        self.handles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    pub fn get(&self, handle_id: &str) -> Option<&MaterializedHandle> {
        self.handles.get(handle_id)
    }

    /// Deterministically ingests a raw payload into the store (content-addressed `$LD_H<8hex>`)
    /// and returns a reference to the materialized handle with its compact prompt summary.
    pub fn ingest(&mut self, raw: &str) -> &MaterializedHandle {
        let handle_id = content_handle_id(raw);
        if self.handles.contains_key(&handle_id) {
            if let Some(pos) = self.lru.iter().position(|k| k == &handle_id) {
                self.lru.remove(pos);
            }
            self.lru.push_back(handle_id.clone());
            return self.handles.get(&handle_id).expect("checked present");
        }

        let built = build_handle(&handle_id, raw);
        let new_bytes = built.raw_bytes;

        while (self.handles.len() >= MAX_HANDLES_PER_SESSION
            || self.total_bytes.saturating_add(new_bytes) > MAX_BYTES_PER_SESSION)
            && !self.lru.is_empty()
        {
            if let Some(evict) = self.lru.pop_front() {
                if let Some(old) = self.handles.remove(&evict) {
                    self.total_bytes = self.total_bytes.saturating_sub(old.raw_bytes);
                }
            }
        }

        self.total_bytes = self.total_bytes.saturating_add(new_bytes);
        self.lru.push_back(handle_id.clone());
        self.handles.insert(handle_id.clone(), built);
        self.handles.get(&handle_id).expect("just inserted")
    }

    /// Scans `messages` for oversized `role: "tool"` payloads (`>= Z100_MIN_BYTES`), stores them
    /// in `self`, and replaces each giant payload in-place with its compact Z100 handle summary.
    /// Preserves `tool_call_id`, `name`, and message order verbatim.
    pub fn materialize_oversized_tool_messages(
        &mut self,
        messages: &mut [ChatMessage],
    ) -> MaterializationReport {
        let mut rep = MaterializationReport::default();
        for msg in messages.iter_mut() {
            if msg.role != "tool" {
                continue;
            }
            let raw = msg.content_as_str();
            if raw.len() < Z100_MIN_BYTES || raw.starts_with("[LOCALDYNO Z100 LAZY HANDLE ") {
                continue;
            }
            let orig_len = raw.len();
            let handle = self.ingest(&raw);
            let compact = handle.summary_text.clone();
            let hid = handle.handle_id.clone();
            if compact.len() < orig_len {
                rep.original_bytes = rep.original_bytes.saturating_add(orig_len);
                rep.compact_bytes = rep.compact_bytes.saturating_add(compact.len());
                rep.handles_created.push(hid);
                msg.content = Value::String(compact);
            }
        }
        let trimmed = rep.original_bytes.saturating_sub(rep.compact_bytes);
        rep.prompt_tokens_trimmed = (trimmed / 4) as u64;
        rep
    }

    /// Executes an exact read-only local query (`slice`, `filter`, `aggregate`, `grep`) against
    /// a stored handle in `<1ms` CPU with zero GPU calls.
    pub fn query(&self, q: &HandleQuery) -> HandleQueryResult {
        let Some(h) = self.handles.get(q.handle.trim()) else {
            return HandleQueryResult {
                ok: false,
                handle: q.handle.clone(),
                op: q.op.clone(),
                matched_count: 0,
                total_records: 0,
                data: Value::Null,
                error: Some(format!("unknown Z100 handle '{}'", q.handle)),
            };
        };
        execute_handle_query(h, q)
    }
}

/// OpenAI tool definition for `dyno_slice_handle` (read-only local inspection of `$LD_H...` handles).
pub fn dyno_slice_handle_tool_def() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "dyno_slice_handle",
            "description": "Read-only <1ms local query over a LocalDyno Z100 lazy handle ($LD_H...) without resending raw data to the GPU. Supports slice, filter, aggregate (count/sum/min/max/avg/distinct + group_by), and grep.",
            "parameters": {
                "type": "object",
                "required": ["handle", "op"],
                "properties": {
                    "handle": { "type": "string", "description": "Handle ID such as $LD_H1a2b3c4d" },
                    "op": { "type": "string", "enum": ["slice", "filter", "aggregate", "grep"] },
                    "offset": { "type": "integer", "minimum": 0 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50 },
                    "fields": { "type": "array", "items": { "type": "string" } },
                    "sort_by": { "type": "string" },
                    "desc": { "type": "boolean" },
                    "where_field": { "type": "string" },
                    "where_op": { "type": "string", "enum": ["eq", "ne", "gt", "gte", "lt", "lte", "contains", "icontains"] },
                    "where_value": {},
                    "agg_op": { "type": "string", "enum": ["count", "sum", "min", "max", "avg", "distinct"] },
                    "agg_field": { "type": "string" },
                    "group_by": { "type": "string" },
                    "pattern": { "type": "string" }
                }
            }
        }
    })
}

fn content_handle_id(raw: &str) -> String {
    let mut h = Sha256::new();
    h.update(raw.as_bytes());
    let hex_str = hex::encode(h.finalize());
    format!("$LD_H{}", &hex_str[..8])
}

fn build_handle(handle_id: &str, raw: &str) -> MaterializedHandle {
    let trimmed = raw.trim();
    let lines: Vec<String> = raw.lines().map(|l| l.to_string()).collect();

    // 1. Try JSON array or JSON object with primary array field
    if (trimmed.starts_with('[') || trimmed.starts_with('{')) && trimmed.len() <= MAX_BYTES_PER_SESSION {
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            if let Some(arr) = parsed.as_array() {
                let records = arr.clone();
                let summary_text = format_records_summary(
                    handle_id,
                    HandleFormat::JsonArray,
                    raw.len(),
                    &records,
                    None,
                );
                return MaterializedHandle {
                    handle_id: handle_id.to_string(),
                    format: HandleFormat::JsonArray,
                    raw_bytes: raw.len(),
                    record_count: records.len(),
                    summary_text,
                    records,
                    lines,
                };
            }
            if let Some(obj) = parsed.as_object() {
                // Check for common wrapper array field (`items`, `rows`, `results`, `records`, `data`, or largest array)
                let primary_arr = obj
                    .iter()
                    .filter_map(|(k, v)| v.as_array().map(|a| (k.as_str(), a)))
                    .max_by_key(|(_, a)| a.len());
                if let Some((arr_key, arr)) = primary_arr {
                    if !arr.is_empty() {
                        let meta_keys: Vec<String> = obj
                            .iter()
                            .filter(|(k, _)| k.as_str() != arr_key)
                            .take(6)
                            .map(|(k, v)| format!("{k}={}", truncate_val(v, 48)))
                            .collect();
                        let meta_note = if meta_keys.is_empty() {
                            Some(format!("root_array_key={arr_key}"))
                        } else {
                            Some(format!("root_array_key={arr_key}; meta: {}", meta_keys.join(", ")))
                        };
                        let records = arr.clone();
                        let summary_text = format_records_summary(
                            handle_id,
                            HandleFormat::JsonObject,
                            raw.len(),
                            &records,
                            meta_note.as_deref(),
                        );
                        return MaterializedHandle {
                            handle_id: handle_id.to_string(),
                            format: HandleFormat::JsonObject,
                            raw_bytes: raw.len(),
                            record_count: records.len(),
                            summary_text,
                            records,
                            lines,
                        };
                    }
                }
                // Plain large JSON object -> convert top-level entries to `{key, value}` records
                let records: Vec<Value> = obj
                    .iter()
                    .map(|(k, v)| json!({ "key": k, "value": v }))
                    .collect();
                let summary_text = format_records_summary(
                    handle_id,
                    HandleFormat::JsonObject,
                    raw.len(),
                    &records,
                    Some("top_level_entries"),
                );
                return MaterializedHandle {
                    handle_id: handle_id.to_string(),
                    format: HandleFormat::JsonObject,
                    raw_bytes: raw.len(),
                    record_count: records.len(),
                    summary_text,
                    records,
                    lines,
                };
            }
        }
    }

    // 2. Try JSONL / NDJSON (>= 3 non-empty lines, all valid JSON objects)
    let non_empty: Vec<&str> = raw.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if non_empty.len() >= 3 && non_empty.iter().take(5).all(|l| l.starts_with('{')) {
        let mut parsed_rows = Vec::with_capacity(non_empty.len());
        let mut all_ok = true;
        for l in &non_empty {
            if let Ok(v) = serde_json::from_str::<Value>(l) {
                parsed_rows.push(v);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok && !parsed_rows.is_empty() {
            let summary_text = format_records_summary(
                handle_id,
                HandleFormat::Jsonl,
                raw.len(),
                &parsed_rows,
                None,
            );
            return MaterializedHandle {
                handle_id: handle_id.to_string(),
                format: HandleFormat::Jsonl,
                raw_bytes: raw.len(),
                record_count: parsed_rows.len(),
                summary_text,
                records: parsed_rows,
                lines,
            };
        }
    }

    // 3. Try CSV / TSV (>= 4 lines, consistent delimiter >= 2 columns)
    if non_empty.len() >= 4 {
        let delim = if non_empty[0].matches('\t').count() >= 2 {
            Some('\t')
        } else if non_empty[0].matches(',').count() >= 2 {
            Some(',')
        } else {
            None
        };
        if let Some(d) = delim {
            let headers = split_delimited_row(non_empty[0], d);
            if headers.len() >= 2 && headers.len() <= 64 {
                let mut rows = Vec::with_capacity(non_empty.len() - 1);
                let mut matched = 0usize;
                for line in non_empty.iter().skip(1) {
                    let cols = split_delimited_row(line, d);
                    if cols.len() == headers.len() {
                        matched += 1;
                    }
                    let mut map = Map::new();
                    for (idx, h) in headers.iter().enumerate() {
                        let cell = cols.get(idx).map(|s| s.as_str()).unwrap_or("");
                        let val = parse_csv_scalar(cell);
                        map.insert(h.clone(), val);
                    }
                    rows.push(Value::Object(map));
                }
                if matched * 2 >= rows.len() {
                    let summary_text = format_records_summary(
                        handle_id,
                        HandleFormat::Csv,
                        raw.len(),
                        &rows,
                        None,
                    );
                    return MaterializedHandle {
                        handle_id: handle_id.to_string(),
                        format: HandleFormat::Csv,
                        raw_bytes: raw.len(),
                        record_count: rows.len(),
                        summary_text,
                        records: rows,
                        lines,
                    };
                }
            }
        }
    }

    // 4. Fallback: raw text / log lines
    let records: Vec<Value> = lines
        .iter()
        .enumerate()
        .map(|(i, l)| json!({ "line": i + 1, "text": l }))
        .collect();
    let mut summary = format!(
        "[LOCALDYNO Z100 LAZY HANDLE {handle_id}]\n\
         format: lines | lines: {} | raw_bytes: {} (~{} prompt tok saved)\n",
        lines.len(),
        raw.len(),
        raw.len().saturating_sub(420) / 4
    );
    summary.push_str("sample_first_3:\n");
    for (i, l) in lines.iter().take(3).enumerate() {
        summary.push_str(&format!("  [{}] {}\n", i + 1, truncate_str(l, 120)));
    }
    if lines.len() > 5 {
        summary.push_str("sample_last_2:\n");
        let start = lines.len().saturating_sub(2);
        for (off, l) in lines[start..].iter().enumerate() {
            summary.push_str(&format!("  [{}] {}\n", start + off + 1, truncate_str(l, 120)));
        }
    }
    summary.push_str(&format!(
        "query_locally: dyno_slice_handle(handle=\"{handle_id}\", op=\"slice|grep\", ...) or POST /dyno/handle/query\n\
         [/LOCALDYNO Z100 LAZY HANDLE]"
    ));
    MaterializedHandle {
        handle_id: handle_id.to_string(),
        format: HandleFormat::Lines,
        raw_bytes: raw.len(),
        record_count: lines.len(),
        summary_text: summary,
        records,
        lines,
    }
}

fn parse_csv_scalar(raw: &str) -> Value {
    let t = raw.trim();
    if t.is_empty() {
        return Value::Null;
    }
    if t.eq_ignore_ascii_case("true") {
        return Value::Bool(true);
    }
    if t.eq_ignore_ascii_case("false") {
        return Value::Bool(false);
    }
    if let Ok(i) = t.parse::<i64>() {
        return json!(i);
    }
    if let Ok(f) = t.parse::<f64>() {
        if f.is_finite() {
            return json!(f);
        }
    }
    Value::String(t.to_string())
}

fn format_records_summary(
    handle_id: &str,
    format: HandleFormat,
    raw_bytes: usize,
    records: &[Value],
    extra_meta: Option<&str>,
) -> String {
    let schema_line = profile_record_schema(records);
    let mut out = format!(
        "[LOCALDYNO Z100 LAZY HANDLE {handle_id}]\n\
         format: {} | records: {} | raw_bytes: {}\n",
        format.as_str(),
        records.len(),
        raw_bytes
    );
    if let Some(m) = extra_meta {
        out.push_str(&format!("meta: {m}\n"));
    }
    if !schema_line.is_empty() {
        out.push_str(&format!("schema: {schema_line}\n"));
    }
    out.push_str("sample_first_3:\n");
    for (i, r) in records.iter().take(3).enumerate() {
        out.push_str(&format!("  [{i}] {}\n", truncate_val(r, 140)));
    }
    if records.len() > 5 {
        out.push_str("sample_last_2:\n");
        let start = records.len().saturating_sub(2);
        for (off, r) in records[start..].iter().enumerate() {
            out.push_str(&format!("  [{}] {}\n", start + off, truncate_val(r, 140)));
        }
    }
    out.push_str(&format!(
        "query_locally: dyno_slice_handle(handle=\"{handle_id}\", op=\"slice|filter|aggregate|grep\", ...) or POST /dyno/handle/query\n\
         [/LOCALDYNO Z100 LAZY HANDLE]"
    ));
    out
}

fn profile_record_schema(records: &[Value]) -> String {
    let mut col_order: Vec<String> = Vec::new();
    let mut col_seen: BTreeSet<String> = BTreeSet::new();
    let mut num_stats: BTreeMap<String, (f64, f64, usize)> = BTreeMap::new();
    let mut str_distinct: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut null_counts: BTreeMap<String, usize> = BTreeMap::new();

    for rec in records.iter().take(2_000) {
        let Some(obj) = rec.as_object() else {
            continue;
        };
        for (k, v) in obj {
            if col_seen.insert(k.clone()) && col_order.len() < 16 {
                col_order.push(k.clone());
            }
            match v {
                Value::Null => {
                    *null_counts.entry(k.clone()).or_default() += 1;
                }
                Value::Number(n) => {
                    if let Some(f) = n.as_f64() {
                        let e = num_stats.entry(k.clone()).or_insert((f, f, 0));
                        if f < e.0 {
                            e.0 = f;
                        }
                        if f > e.1 {
                            e.1 = f;
                        }
                        e.2 += 1;
                    }
                }
                Value::String(s) => {
                    let set = str_distinct.entry(k.clone()).or_default();
                    if set.len() <= 12 {
                        set.insert(truncate_str(s, 28));
                    }
                }
                Value::Bool(b) => {
                    let set = str_distinct.entry(k.clone()).or_default();
                    set.insert(b.to_string());
                }
                _ => {}
            }
        }
    }

    let mut parts = Vec::new();
    for col in col_order {
        if let Some((mn, mx, cnt)) = num_stats.get(&col) {
            let nulls = null_counts.get(&col).copied().unwrap_or(0);
            let null_note = if nulls > 0 {
                format!(", {nulls} null")
            } else {
                String::new()
            };
            parts.push(format!("{col}(num {mn}..{mx}, n={cnt}{null_note})"));
        } else if let Some(set) = str_distinct.get(&col) {
            if set.len() <= 6 {
                let vals: Vec<&str> = set.iter().map(|s| s.as_str()).collect();
                parts.push(format!("{col}(str: [{}])", vals.join("|")));
            } else {
                parts.push(format!("{col}(str: >{} distinct)", set.len().min(12)));
            }
        } else {
            parts.push(format!("{col}(any)"));
        }
    }
    parts.join(", ")
}

fn execute_handle_query(h: &MaterializedHandle, q: &HandleQuery) -> HandleQueryResult {
    let limit = q.limit.clamp(1, MAX_QUERY_LIMIT);
    let op_lower = q.op.trim().to_ascii_lowercase();

    match op_lower.as_str() {
        "grep" => {
            let pat = q.pattern.as_deref().unwrap_or("").trim();
            if pat.is_empty() {
                return HandleQueryResult {
                    ok: false,
                    handle: h.handle_id.clone(),
                    op: op_lower,
                    matched_count: 0,
                    total_records: h.record_count,
                    data: Value::Null,
                    error: Some("grep requires non-empty `pattern`".into()),
                };
            }
            let pat_lc = pat.to_ascii_lowercase();
            let mut hits = Vec::new();
            let mut total_matched = 0usize;
            for (idx, rec) in h.records.iter().enumerate() {
                let s = rec.to_string();
                if s.to_ascii_lowercase().contains(&pat_lc) {
                    total_matched += 1;
                    if total_matched > q.offset && hits.len() < limit {
                        hits.push(json!({ "index": idx, "record": project_fields(rec, q.fields.as_deref()) }));
                    }
                }
            }
            HandleQueryResult {
                ok: true,
                handle: h.handle_id.clone(),
                op: op_lower,
                matched_count: total_matched,
                total_records: h.record_count,
                data: Value::Array(hits),
                error: None,
            }
        }
        "slice" | "filter" => {
            let mut matched: Vec<&Value> = h
                .records
                .iter()
                .filter(|rec| matches_where(rec, q))
                .collect();
            let total_matched = matched.len();
            if let Some(ref sort_col) = q.sort_by {
                matched.sort_by(|a, b| {
                    let ord = cmp_json_values(a.get(sort_col), b.get(sort_col));
                    if q.desc { ord.reverse() } else { ord }
                });
            }
            let rows: Vec<Value> = matched
                .into_iter()
                .skip(q.offset)
                .take(limit)
                .map(|r| project_fields(r, q.fields.as_deref()))
                .collect();
            HandleQueryResult {
                ok: true,
                handle: h.handle_id.clone(),
                op: op_lower,
                matched_count: total_matched,
                total_records: h.record_count,
                data: Value::Array(rows),
                error: None,
            }
        }
        "aggregate" => {
            let matched: Vec<&Value> = h
                .records
                .iter()
                .filter(|rec| matches_where(rec, q))
                .collect();
            let total_matched = matched.len();
            let agg_op = q
                .agg_op
                .as_deref()
                .unwrap_or("count")
                .trim()
                .to_ascii_lowercase();
            let agg_field = q.agg_field.as_deref();

            if let Some(ref gb) = q.group_by {
                let mut groups: BTreeMap<String, Vec<&Value>> = BTreeMap::new();
                for r in &matched {
                    let key = r
                        .get(gb)
                        .map(scalar_display)
                        .unwrap_or_else(|| "null".into());
                    groups.entry(key).or_default().push(*r);
                }
                let mut result_map = Map::new();
                for (gk, rows) in groups {
                    result_map.insert(gk, compute_agg(&rows, &agg_op, agg_field));
                }
                HandleQueryResult {
                    ok: true,
                    handle: h.handle_id.clone(),
                    op: op_lower,
                    matched_count: total_matched,
                    total_records: h.record_count,
                    data: Value::Object(result_map),
                    error: None,
                }
            } else {
                let val = compute_agg(&matched, &agg_op, agg_field);
                HandleQueryResult {
                    ok: true,
                    handle: h.handle_id.clone(),
                    op: op_lower,
                    matched_count: total_matched,
                    total_records: h.record_count,
                    data: json!({ "agg_op": agg_op, "agg_field": agg_field, "value": val }),
                    error: None,
                }
            }
        }
        other => HandleQueryResult {
            ok: false,
            handle: h.handle_id.clone(),
            op: other.to_string(),
            matched_count: 0,
            total_records: h.record_count,
            data: Value::Null,
            error: Some(format!("unsupported op '{other}' (use slice|filter|aggregate|grep)")),
        },
    }
}

fn matches_where(rec: &Value, q: &HandleQuery) -> bool {
    let Some(ref field) = q.where_field else {
        return true;
    };
    let op = q.where_op.as_deref().unwrap_or("eq").to_ascii_lowercase();
    let lhs = rec.get(field);
    let rhs = q.where_value.as_ref();
    match op.as_str() {
        "eq" => match (lhs, rhs) {
            (Some(l), Some(r)) => json_eq_loose(l, r),
            (None, None) => true,
            _ => false,
        },
        "ne" => match (lhs, rhs) {
            (Some(l), Some(r)) => !json_eq_loose(l, r),
            (None, None) => false,
            _ => true,
        },
        "gt" => cmp_num_opt(lhs, rhs).map(|o| o.is_gt()).unwrap_or(false),
        "gte" => cmp_num_opt(lhs, rhs).map(|o| o.is_ge()).unwrap_or(false),
        "lt" => cmp_num_opt(lhs, rhs).map(|o| o.is_lt()).unwrap_or(false),
        "lte" => cmp_num_opt(lhs, rhs).map(|o| o.is_le()).unwrap_or(false),
        "contains" => match (lhs, rhs) {
            (Some(l), Some(r)) => scalar_display(l).contains(&scalar_display(r)),
            _ => false,
        },
        "icontains" => match (lhs, rhs) {
            (Some(l), Some(r)) => scalar_display(l)
                .to_ascii_lowercase()
                .contains(&scalar_display(r).to_ascii_lowercase()),
            _ => false,
        },
        _ => true,
    }
}

fn compute_agg(rows: &[&Value], agg_op: &str, agg_field: Option<&str>) -> Value {
    match agg_op {
        "count" => json!(rows.len()),
        "distinct" => {
            let mut set = BTreeSet::new();
            for r in rows {
                if let Some(v) = agg_field.and_then(|f| r.get(f)) {
                    set.insert(scalar_display(v));
                }
            }
            json!({ "count": set.len(), "values": set.into_iter().take(25).collect::<Vec<_>>() })
        }
        "sum" | "min" | "max" | "avg" => {
            let nums: Vec<f64> = rows
                .iter()
                .filter_map(|r| agg_field.and_then(|f| r.get(f)).and_then(as_f64_loose))
                .collect();
            if nums.is_empty() {
                return Value::Null;
            }
            match agg_op {
                "sum" => json!(nums.iter().sum::<f64>()),
                "min" => json!(nums.iter().copied().fold(f64::INFINITY, f64::min)),
                "max" => json!(nums.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
                "avg" => json!(nums.iter().sum::<f64>() / nums.len() as f64),
                _ => Value::Null,
            }
        }
        _ => json!(rows.len()),
    }
}

fn project_fields(rec: &Value, fields: Option<&[String]>) -> Value {
    let Some(fs) = fields else {
        return rec.clone();
    };
    if fs.is_empty() {
        return rec.clone();
    }
    let Some(obj) = rec.as_object() else {
        return rec.clone();
    };
    let mut out = Map::new();
    for f in fs {
        if let Some(v) = obj.get(f) {
            out.insert(f.clone(), v.clone());
        }
    }
    Value::Object(out)
}

fn as_f64_loose(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|f| f.is_finite()),
        _ => None,
    }
}

fn json_eq_loose(a: &Value, b: &Value) -> bool {
    if a == b {
        return true;
    }
    if let (Some(fa), Some(fb)) = (as_f64_loose(a), as_f64_loose(b)) {
        return (fa - fb).abs() < 1e-9;
    }
    scalar_display(a) == scalar_display(b)
}

fn cmp_num_opt(a: Option<&Value>, b: Option<&Value>) -> Option<std::cmp::Ordering> {
    let fa = a.and_then(as_f64_loose)?;
    let fb = b.and_then(as_f64_loose)?;
    fa.partial_cmp(&fb)
}

fn cmp_json_values(a: Option<&Value>, b: Option<&Value>) -> std::cmp::Ordering {
    if let Some(ord) = cmp_num_opt(a, b) {
        return ord;
    }
    let sa = a.map(scalar_display).unwrap_or_default();
    let sb = b.map(scalar_display).unwrap_or_default();
    sa.cmp(&sb)
}

fn scalar_display(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "null".into(),
        other => other.to_string(),
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        format!("{}...", s.chars().take(max_chars).collect::<String>())
    }
}

fn truncate_val(v: &Value, max_chars: usize) -> String {
    truncate_str(&v.to_string(), max_chars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z100_materializes_giant_json_tool_payload_deterministically_and_queries_exact() {
        let rows: Vec<Value> = (1..=250)
            .map(|i| {
                json!({
                    "id": i,
                    "region": if i % 2 == 0 { "west" } else { "east" },
                    "status": if i % 10 == 0 { "failed" } else { "ok" },
                    "amount": (i as f64) * 10.0
                })
            })
            .collect();
        let raw_json = serde_json::to_string(&rows).unwrap();
        assert!(raw_json.len() > Z100_MIN_BYTES);

        let mut store = LazyHandleStore::default();
        let mut msgs = vec![
            ChatMessage::text("user", "Sum failed amounts in west region."),
            ChatMessage {
                role: "tool".into(),
                content: Value::String(raw_json.clone()),
                name: Some("fetch_orders".into()),
                tool_calls: None,
                tool_call_id: Some("call_42".into()),
                extra: Default::default(),
            },
        ];

        let rep = store.materialize_oversized_tool_messages(&mut msgs);
        assert_eq!(rep.handles_created.len(), 1);
        assert!(rep.prompt_tokens_trimmed > 2_000, "expected huge token trim, got {}", rep.prompt_tokens_trimmed);
        let hid = rep.handles_created[0].clone();
        assert!(msgs[1].content_as_str().contains(&hid));
        assert_eq!(msgs[1].tool_call_id.as_deref(), Some("call_42"));

        // Re-ingesting identical payload produces the EXACT same handle ID (Z93 prefix stability!).
        let hid2 = store.ingest(&raw_json).handle_id.clone();
        assert_eq!(hid, hid2);

        // Exact aggregate query: sum of `amount` where `status == "failed"` grouped by `region`
        let res = store.query(&HandleQuery {
            handle: hid.clone(),
            op: "aggregate".into(),
            where_field: Some("status".into()),
            where_op: Some("eq".into()),
            where_value: Some(json!("failed")),
            agg_op: Some("sum".into()),
            agg_field: Some("amount".into()),
            group_by: Some("region".into()),
            ..Default::default()
        });
        assert!(res.ok, "query failed: {:?}", res.error);
        assert_eq!(res.matched_count, 25); // 10, 20, ..., 250 -> all even -> all west!
        // Sum of 100 + 200 + ... + 2500 = 100 * (25*26/2) = 32500.0
        assert_eq!(res.data["west"].as_f64(), Some(32500.0));

        // Exact filter + sort + top-2 slice
        let top2 = store.query(&HandleQuery {
            handle: hid,
            op: "filter".into(),
            where_field: Some("status".into()),
            where_op: Some("eq".into()),
            where_value: Some(json!("failed")),
            sort_by: Some("amount".into()),
            desc: true,
            limit: 2,
            fields: Some(vec!["id".into(), "amount".into()]),
            ..Default::default()
        });
        assert!(top2.ok);
        assert_eq!(top2.data.as_array().unwrap()[0]["id"], json!(250));
        assert_eq!(top2.data.as_array().unwrap()[1]["id"], json!(240));
    }
}
