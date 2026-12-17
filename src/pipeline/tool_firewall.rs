//! Native `WILD-Z22b` Tool-Contract Schema Firewall (Astra 6.3 Roadmap #3)
//!
//! Activates automatically on ordinary OpenAI requests carrying `tools: [...]` — ZERO custom XML
//! or headers required!
//!
//! Capabilities (`<0.3ms` CPU):
//! 1. Compiles `tools[].function.parameters` JSON Schema once per request.
//! 2. Preserves explicit security refusals (when the model emits NO `tool_calls`, never overrides!).
//! 3. Performs unambiguous, lossless mechanical repairs on `function.arguments` (strips accidental
//!    Markdown code fences, removes trailing commas, exact-parses numeric/bool strings ONLY when the
//!    compiled JSON Schema explicitly requires `integer`/`number`/`boolean`).
//! 4. Validates tool name, required properties, JSON types, `enum` constraints, nested objects,
//!    array items, and `additionalProperties: false`, returning exact field-level diagnostics for a
//!    single bounded corrective retry when violations remain.

use crate::pipeline::omp_edit::{
    has_duplicate_top_level_input_keys, is_omp_edit_tool_definition, maybe_prepend_omp_open,
    reconstruct_duplicate_omp_edit_input, validate_omp_edit_payload, OmpEditPolicy,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Debug, Clone, Default)]
pub struct ToolGroundingContext {
    /// Secret-safe text from `user` and prior `tool` messages (grounds any value or host).
    pub user_and_tool: String,
    /// Secret-safe text from `system` and `developer` messages (grounds real non-placeholder
    /// URL hosts, while still blocking fabricated placeholder domains unless the user provided them).
    pub system_and_dev: String,
    /// v0.6.11: Unambiguous single relative file path read or edited in the immediately preceding
    /// assistant turn (`None` whenever 0 or >= 2 files or non-file tools were used).
    pub last_turn_single_file: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFirewallReport {
    pub active: bool,
    pub status: String, // "pass" | "repaired" | "invalid" | "refusal_preserved"
    pub calls_checked: usize,
    pub mechanical_repairs: usize,
    #[serde(default)]
    pub dsl_repaired: bool,
    #[serde(default)]
    pub grounding_violations: usize,
    pub violations: Vec<String>,
    pub wall_us: u64,
}

#[derive(Debug, Clone)]
pub struct CompiledToolRegistry {
    tools: HashMap<String, Value>,
    schema_text_lower: String,
    /// True strictly when `tools[]` defines OMP's `edit({ input: "@@:open ..." })` contract.
    omp_edit_tool_active: bool,
    omp_edit_policy: OmpEditPolicy,
}

impl CompiledToolRegistry {
    /// Compiles OpenAI `tools: [{ "type": "function", "function": { "name", "parameters" } }]`.
    pub fn from_openai_tools(tools_val: Option<&Value>) -> Option<Self> {
        let arr = tools_val?.as_array()?;
        let mut tools = HashMap::new();
        let mut omp_edit_tool_active = false;
        for item in arr {
            let func = item.get("function").unwrap_or(item);
            if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                let description = func.get("description").and_then(|v| v.as_str());
                let schema = func
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));
                if name == "edit" {
                    // Track strictly the final effective `edit` schema (not sticky across duplicates).
                    omp_edit_tool_active = is_omp_edit_tool_definition(name, description, &schema);
                }
                tools.insert(name.to_string(), schema);
            }
        }
        // v0.3.2 (Astra P1): Strip schema `examples` / `example` / `default` fields before building
        // `schema_text_lower` so fabricated example URLs/emails/IDs inside a schema can NEVER
        // falsely ground a hallucinated tool argument!
        let schema_text_lower = tools_val
            .map(strip_schema_examples_and_defaults)
            .and_then(|v| serde_json::to_string(&v).ok())
            .unwrap_or_default()
            .to_ascii_lowercase();
        (!tools.is_empty()).then_some(Self {
            tools,
            schema_text_lower,
            omp_edit_tool_active,
            omp_edit_policy: OmpEditPolicy::default(),
        })
    }

    pub fn with_omp_edit_policy(mut self, policy: OmpEditPolicy) -> Self {
        self.omp_edit_policy = policy;
        self
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Mechanically repairs unambiguous formatting slips and validates every emitted `tool_call`
    /// against its compiled JSON Schema. Preserves refusals (`tool_calls: None` or empty).
    pub fn audit_and_repair(&self, tool_calls: &mut Option<Value>) -> ToolFirewallReport {
        self.audit_and_repair_with_grounding(tool_calls, None)
    }

    /// Runs `Z22b` schema repair/validation plus native `BLOCK9-R6`/`R14` `S1_Ground` zero-gold
    /// grounding checks (ungrounded URL hosts and high-confidence fabricated placeholders) against
    /// the secret-safe conversation + prior tool output context in `<100us`.
    pub fn audit_and_repair_with_grounding(
        &self,
        tool_calls: &mut Option<Value>,
        grounding_context: Option<&ToolGroundingContext>,
    ) -> ToolFirewallReport {
        let t0 = std::time::Instant::now();
        let Some(arr) = tool_calls.as_mut().and_then(|v| v.as_array_mut()) else {
            return ToolFirewallReport {
                active: true,
                status: "refusal_preserved".into(),
                calls_checked: 0,
                mechanical_repairs: 0,
                dsl_repaired: false,
                grounding_violations: 0,
                violations: Vec::new(),
                wall_us: t0.elapsed().as_micros() as u64,
            };
        };
        if arr.is_empty() {
            return ToolFirewallReport {
                active: true,
                status: "refusal_preserved".into(),
                calls_checked: 0,
                mechanical_repairs: 0,
                dsl_repaired: false,
                grounding_violations: 0,
                violations: Vec::new(),
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }

        let mut repairs = 0usize;
        let mut dsl_repaired = false;
        let mut grounding_violations = 0usize;
        let mut violations = Vec::new();
        let checked = arr.len();
        let user_ctx_lower = grounding_context.map(|c| c.user_and_tool.to_ascii_lowercase());
        let trusted_ctx_lower = grounding_context.map(|c| {
            let mut s = self.schema_text_lower.clone();
            if !c.system_and_dev.is_empty() {
                s.push('\n');
                s.push_str(&c.system_and_dev.to_ascii_lowercase());
            }
            s
        });

        for (idx, call) in arr.iter_mut().enumerate() {
            let Some(func) = call.get_mut("function").and_then(|v| v.as_object_mut()) else {
                violations.push(format!("tool_calls[{idx}] missing `function` object"));
                continue;
            };
            let name = func
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let Some(schema) = self.tools.get(&name) else {
                violations.push(format!(
                    "tool_calls[{idx}]: unknown tool '{name}' (allowed: {})",
                    self.tools.keys().cloned().collect::<Vec<_>>().join(", ")
                ));
                continue;
            };

            let raw_args = match func.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Object(m)) => Value::Object(m.clone()).to_string(),
                _ => "{}".to_string(),
            };

            // v0.6.9 (BLOCK14-R69b-1): Lossless OMP duplicate-key reconstruction BEFORE
            // `serde_json::from_str::<Value>` silently overwrites the first `"input"` property.
            let omp_rejoined = (self.omp_edit_tool_active
                && name == "edit"
                && self.omp_edit_policy.join_duplicate_input)
                .then(|| reconstruct_duplicate_omp_edit_input(&raw_args))
                .flatten();

            let (mut parsed_args, repaired_syntax) = if let Some(joined_input) = omp_rejoined {
                dsl_repaired = true;
                let mut m = Map::new();
                m.insert("input".into(), Value::String(joined_input));
                (Value::Object(m), true)
            } else {
                match parse_with_mechanical_repair(&raw_args) {
                    Ok((val, did_repair)) => (val, did_repair),
                    Err(err) => {
                        violations.push(format!("tool_calls[{idx}] ({name}): invalid JSON arguments: {err}"));
                        continue;
                    }
                }
            };
            if repaired_syntax {
                repairs += 1;
            }

            // v0.6.11 (Polish 1A): Unambiguous single-file `@@:open <path>` prepend when an OMP
            // `edit.input` contains a valid `@@:find`/`@@:rep` block missing only `@@:open`.
            // Guard: NEVER run when duplicate top-level `"input"` keys were present and lossless
            // reconstruction declined (prevents discarding an earlier complete duplicate operation!).
            let mut open_prepended = false;
            let had_unrejoined_duplicate_input =
                !dsl_repaired && has_duplicate_top_level_input_keys(&raw_args);
            if self.omp_edit_tool_active
                && name == "edit"
                && self.omp_edit_policy.join_duplicate_input
                && !had_unrejoined_duplicate_input
            {
                if let Some(single_file) = grounding_context
                    .and_then(|c| c.last_turn_single_file.as_deref())
                {
                    if let Some(inp) = parsed_args.get("input").and_then(|v| v.as_str()) {
                        if let Some(fixed) = maybe_prepend_omp_open(inp, Some(single_file)) {
                            if let Some(obj) = parsed_args.as_object_mut() {
                                obj.insert("input".into(), Value::String(fixed));
                                open_prepended = true;
                                dsl_repaired = true;
                                repairs += 1;
                            }
                        }
                    }
                }
            }

            let coerced = coerce_unambiguous_primitives(&mut parsed_args, schema);
            let todo_repaired = repair_omp_todo_missing_phase(&name, &mut parsed_args, schema);
            repairs += coerced + todo_repaired;

            if repaired_syntax || open_prepended || coerced > 0 || todo_repaired > 0 {
                if let Ok(clean_str) = serde_json::to_string(&parsed_args) {
                    func.insert("arguments".into(), Value::String(clean_str));
                }
            }

            validate_value_against_schema(&parsed_args, schema, &name, &mut violations);
            if self.omp_edit_tool_active
                && name == "edit"
                && self.omp_edit_policy.validate_grammar
            {
                if let Some(input_str) = parsed_args.get("input").and_then(|v| v.as_str()) {
                    if let Err(err) = validate_omp_edit_payload(input_str) {
                        violations.push(format!(
                            "tool_calls[{idx}] (edit): invalid OMP @@: edit syntax: {err}. \
                             Resend every intended operation in valid order starting with @@:open <path>."
                        ));
                    }
                }
            }
            if let (Some(ref user_lower), Some(ref trusted_lower)) =
                (&user_ctx_lower, &trusted_ctx_lower)
            {
                validate_grounding_value(
                    &parsed_args,
                    Some(schema),
                    &name,
                    None,
                    user_lower,
                    trusted_lower,
                    &mut violations,
                    &mut grounding_violations,
                );
            }
        }

        let status = if !violations.is_empty() {
            "invalid"
        } else if repairs > 0 {
            "repaired"
        } else {
            "pass"
        };

        ToolFirewallReport {
            active: true,
            status: status.into(),
            calls_checked: checked,
            mechanical_repairs: repairs,
            dsl_repaired,
            grounding_violations,
            violations,
            wall_us: t0.elapsed().as_micros() as u64,
        }
    }

    /// v0.6.10 (P0): Determines whether a schema-invalid tool-call batch is strictly safe to pass
    /// through to the coding-agent harness (so the harness returns a normal `toolResult(isError=true)`
    /// and the agent recovers on Turn N+1) instead of converting it into a terminal `finish_reason: "stop"`
    /// plain-text response that kills headless `omp -p` / Claude Code / Codex sessions.
    ///
    /// Security invariants (ALL must pass; otherwise Z22b fails closed with `blocked_invalid`):
    /// - Zero grounding violations (`report.grounding_violations == 0`).
    /// - Non-empty `tool_calls` array where EVERY call has:
    ///   - a valid `function` object with a **known** tool name present in `self.tools`,
    ///   - valid parseable JSON object `arguments`, AND
    ///   - a strictly non-destructive local harness tool name (`todo`, `read`, `grep`, `find`, `lsp`, etc.).
    /// Unknown tools, corrupted JSON, grounding violations, and external/mutating tools ALWAYS fail closed.
    pub fn can_passthrough_invalid_nondestructive(
        &self,
        tool_calls: Option<&Value>,
        report: &ToolFirewallReport,
    ) -> bool {
        if report.grounding_violations > 0 {
            return false;
        }
        let Some(arr) = tool_calls.and_then(|v| v.as_array()) else {
            return false;
        };
        if arr.is_empty() {
            return false;
        }
        for call in arr {
            let Some(func) = call.get("function").and_then(|v| v.as_object()) else {
                return false;
            };
            let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
                return false;
            };
            if !self.tools.contains_key(name) || !is_nondestructive_agent_tool(name) {
                return false;
            }
            let args_ok = match func.get("arguments") {
                Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                    .ok()
                    .is_some_and(|v| v.is_object()),
                Some(Value::Object(_)) => true,
                _ => false,
            };
            if !args_ok {
                return false;
            }
        }
        true
    }
}

/// Strictly non-destructive local harness planning/inspection tools whose schema errors are safe
/// to hand back to the harness (`toolResult(isError=true)`) rather than killing the agent session.
fn is_nondestructive_agent_tool(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "todo"
            | "todo_write"
            | "todowrite"
            | "todo_read"
            | "todoread"
            | "read"
            | "read_file"
            | "view_file"
            | "open_file"
            | "grep"
            | "grep_search"
            | "rg"
            | "ripgrep"
            | "search_code"
            | "find"
            | "find_files"
            | "find_by_name"
            | "glob"
            | "ls"
            | "list_dir"
            | "list_files"
            | "lsp"
            | "diagnostics"
            | "wait"
            | "status"
            | "get_status"
            | "think"
            | "plan"
            | "scratchpad"
            | "memory_read"
            | "recall"
    )
}

/// v0.6.10 (P0): Schema-driven mechanical auto-repair for OMP `todo` / `todo_write` calls missing
/// required `list[i].phase` (the exact `L5-dyno_v069` Turn 4 failure).
/// - Activates ONLY when the live tool schema declares `properties.list.items` requiring string `"phase"`.
/// - Repairs ONLY genuinely missing `"phase"` keys (never overwrites explicitly supplied invalid values).
/// - Validates proposed phase values against any `enum` constraint on `properties.phase`.
fn repair_omp_todo_missing_phase(name: &str, parsed_args: &mut Value, schema: &Value) -> usize {
    if !matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "todo" | "todo_write" | "todowrite"
    ) {
        return 0;
    }
    let Some(item_schema) = schema
        .get("properties")
        .and_then(|p| p.get("list"))
        .and_then(|l| l.get("items"))
    else {
        return 0;
    };
    let phase_required = item_schema
        .get("required")
        .and_then(|r| r.as_array())
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("phase")));
    let Some(phase_schema) = item_schema.get("properties").and_then(|p| p.get("phase")) else {
        return 0;
    };
    let phase_is_string = phase_schema
        .get("type")
        .and_then(|t| t.as_str())
        .is_some_and(|t| t == "string");
    if !phase_required || !phase_is_string {
        return 0;
    }
    let enum_vals: Option<Vec<String>> = phase_schema.get("enum").and_then(|e| e.as_array()).map(|arr| {
        arr.iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect()
    });
    let default_phase = match &enum_vals {
        Some(allowed) => {
            if allowed.iter().any(|v| v == "Implementation") {
                "Implementation".to_string()
            } else if let Some(first) = allowed.first() {
                first.clone()
            } else {
                return 0;
            }
        }
        None => "Implementation".to_string(),
    };
    let is_allowed = |candidate: &str| -> bool {
        match &enum_vals {
            Some(allowed) => allowed.iter().any(|v| v == candidate),
            None => !candidate.trim().is_empty(),
        }
    };
    let Some(list_arr) = parsed_args
        .as_object_mut()
        .and_then(|m| m.get_mut("list"))
        .and_then(|v| v.as_array_mut())
    else {
        return 0;
    };
    let mut repairs = 0usize;
    let mut last_phase: Option<String> = None;
    for item in list_arr.iter_mut() {
        let Some(obj) = item.as_object_mut() else {
            continue;
        };
        if let Some(existing) = obj.get("phase") {
            // Preserve explicitly supplied values verbatim (including invalid types for ordinary validation).
            if let Some(s) = existing.as_str() {
                if is_allowed(s) {
                    last_phase = Some(s.to_string());
                }
            }
        } else {
            let fill = last_phase
                .clone()
                .filter(|p| is_allowed(p))
                .unwrap_or_else(|| default_phase.clone());
            obj.insert("phase".into(), Value::String(fill));
            repairs += 1;
        }
    }
    repairs
}

fn parse_with_mechanical_repair(raw: &str) -> Result<(Value, bool), String> {
    let trimmed = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Ok((v, false));
    }

    // Repair 1: Strip wrapping ```json ... ``` Markdown fences
    let mut candidate = trimmed.to_string();
    if candidate.starts_with("```") {
        if let Some(nl) = candidate.find('\n') {
            candidate = candidate[nl + 1..].to_string();
            if let Some(end) = candidate.rfind("```") {
                candidate.truncate(end);
            }
            candidate = candidate.trim().to_string();
        }
    }
    if let Ok(v) = serde_json::from_str::<Value>(&candidate) {
        return Ok((v, true));
    }

    // Repair 2: Remove trailing commas before `}` or `]` outside strings
    let no_trailing = strip_trailing_commas(&candidate);
    if let Ok(v) = serde_json::from_str::<Value>(&no_trailing) {
        return Ok((v, true));
    }

    Err("could not parse arguments as JSON object".into())
}

fn strip_trailing_commas(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut in_str = false;
    let mut escape = false;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if in_str {
            out.push(c);
            if escape {
                escape = false;
            } else if c == '\\' {
                escape = true;
            } else if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_str = true;
            out.push(c);
            i += 1;
            continue;
        }
        if c == ',' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && matches!(chars[j], '}' | ']') {
                i += 1; // skip trailing comma
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Lossless, schema-guided primitive coercion ONLY when schema specifies `integer`/`number`/`boolean`
/// and the model wrapped the exact literal in quotes (`"42"` -> `42`, `"true"` -> `true`).
fn coerce_unambiguous_primitives(val: &mut Value, schema: &Value) -> usize {
    let mut count = 0usize;
    let expected_type = schema.get("type").and_then(|v| v.as_str());

    match (expected_type, val) {
        (Some("integer"), v @ Value::String(_)) => {
            if let Some(s) = v.as_str() {
                if let Ok(n) = s.trim().parse::<i64>() {
                    *v = Value::Number(n.into());
                    return 1;
                }
            }
        }
        (Some("number"), v @ Value::String(_)) => {
            if let Some(s) = v.as_str() {
                if let Ok(f) = s.trim().parse::<f64>() {
                    if let Some(num) = serde_json::Number::from_f64(f) {
                        *v = Value::Number(num);
                        return 1;
                    }
                }
            }
        }
        (Some("boolean"), v @ Value::String(_)) => {
            if let Some(s) = v.as_str() {
                let t = s.trim();
                if t.eq_ignore_ascii_case("true") {
                    *v = Value::Bool(true);
                    return 1;
                } else if t.eq_ignore_ascii_case("false") {
                    *v = Value::Bool(false);
                    return 1;
                }
            }
        }
        (_, Value::Object(map)) => {
            if let Some(props) = schema.get("properties").and_then(|v| v.as_object()) {
                for (k, prop_schema) in props {
                    if let Some(child) = map.get_mut(k) {
                        count += coerce_unambiguous_primitives(child, prop_schema);
                    }
                }
            }
        }
        (_, Value::Array(items)) => {
            if let Some(item_schema) = schema.get("items") {
                for child in items.iter_mut() {
                    count += coerce_unambiguous_primitives(child, item_schema);
                }
            }
        }
        _ => {}
    }
    count
}

fn validate_value_against_schema(
    val: &Value,
    schema: &Value,
    path: &str,
    violations: &mut Vec<String>,
) {
    if let Some(enum_vals) = schema.get("enum").and_then(|v| v.as_array()) {
        if !enum_vals.iter().any(|e| e == val) {
            violations.push(format!("{path}: value {val} not in allowed enum {enum_vals:?}"));
            return;
        }
    }

    if let Some(ty) = schema.get("type").and_then(|v| v.as_str()) {
        let type_ok = match ty {
            "object" => val.is_object(),
            "array" => val.is_array(),
            "string" => val.is_string(),
            "boolean" => val.is_boolean(),
            "integer" => val.as_i64().is_some() || val.as_u64().is_some(),
            "number" => val.is_number(),
            "null" => val.is_null(),
            _ => true,
        };
        if !type_ok {
            violations.push(format!("{path}: expected type '{ty}', got {val}"));
            return;
        }
    }

    if let Value::Object(map) = val {
        validate_object(map, schema, path, violations);
    } else if let Value::Array(arr) = val {
        if let Some(item_schema) = schema.get("items") {
            for (idx, item) in arr.iter().enumerate() {
                validate_value_against_schema(item, item_schema, &format!("{path}[{idx}]"), violations);
            }
        }
    }
}

fn validate_object(
    map: &Map<String, Value>,
    schema: &Value,
    path: &str,
    violations: &mut Vec<String>,
) {
    if let Some(req) = schema.get("required").and_then(|v| v.as_array()) {
        for r in req {
            if let Some(rk) = r.as_str() {
                if !map.contains_key(rk) {
                    violations.push(format!("{path}: missing required property '{rk}'"));
                }
            }
        }
    }
    let props = schema.get("properties").and_then(|v| v.as_object());
    let forbid_extra = schema.get("additionalProperties") == Some(&Value::Bool(false));

    for (k, v) in map {
        if let Some(p_schema) = props.and_then(|p| p.get(k)) {
            validate_value_against_schema(v, p_schema, &format!("{path}.{k}"), violations);
        } else if forbid_extra {
            violations.push(format!("{path}: unexpected property '{k}' (additionalProperties=false)"));
        }
    }
}

fn url_host_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)https?://([A-Za-z0-9._-]+)").expect("valid url regex"))
}

fn token_placeholder_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\bexample\.(?:com|org|net)\b|\byour[_-][a-z0-9_-]+\b|\binsert[_-][a-z0-9_-]+\b|\bplaceholder[_-][a-z0-9_-]+\b)",
        )
        .expect("valid token placeholder regex")
    })
}

fn angle_placeholder_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"<([A-Za-z][A-Za-z0-9_ -]{1,28})>").expect("valid angle placeholder regex")
    })
}

fn is_unstructured_payload_field(key: Option<&str>) -> bool {
    let Some(k) = key else {
        return false;
    };
    matches!(
        k.to_ascii_lowercase().as_str(),
        "content"
            | "contents"
            | "new_string"
            | "old_string"
            | "replacement"
            | "target"
            | "patch"
            | "diff"
            | "code"
            | "source"
            | "script"
            | "command"
            | "cmd"
            | "commandline"
            | "command_line"
            | "body"
            | "text"
            | "message"
            | "markdown"
            | "html"
            | "prompt"
            | "stdin"
            | "file_text"
            | "edits"
    )
}

fn strip_schema_examples_and_defaults(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, val) in map {
                if matches!(k.as_str(), "examples" | "example" | "default") {
                    continue;
                }
                out.insert(k.clone(), strip_schema_examples_and_defaults(val));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(strip_schema_examples_and_defaults).collect()),
        other => other.clone(),
    }
}

fn email_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
            .expect("valid email regex")
    })
}

fn long_numeric_id_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b(\d{6,})\b").expect("valid numeric id regex"))
}

fn contains_bounded_email(haystack: &str, email: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(email) {
        let abs = start + pos;
        let end = abs + email.len();
        let left_ok = abs == 0
            || !matches!(
                bytes[abs - 1],
                b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'.' | b'_' | b'%' | b'+' | b'-'
            );
        let right_ok = end == bytes.len()
            || match bytes[end] {
                // Allow a sentence-terminating period (`Email ops@acme.com.`) while still
                // rejecting subdomain extensions (`ops@acme.com.evil.org`)!
                b'.' => end + 1 == bytes.len() || !bytes[end + 1].is_ascii_alphanumeric(),
                b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' => false,
                _ => true,
            };
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn contains_bounded_digits(haystack: &str, digits: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(digits) {
        let abs = start + pos;
        let end = abs + digits.len();
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_digit();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_digit();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Tokenizes snake_case, kebab-case, and camelCase identifiers cleanly so `accountId` -> `["account", "id"]`
/// while `paid` / `bid` / `grid` stay single tokens and NEVER match `id`.
fn tokenize_field_key(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = raw.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if !c.is_ascii_alphanumeric() {
            if !cur.is_empty() {
                out.push(cur.to_ascii_lowercase());
                cur.clear();
            }
            continue;
        }
        if c.is_ascii_uppercase() && !cur.is_empty() {
            let prev_lower = i > 0 && chars[i - 1].is_ascii_lowercase();
            let next_lower = i + 1 < chars.len() && chars[i + 1].is_ascii_lowercase();
            if prev_lower || next_lower {
                out.push(cur.to_ascii_lowercase());
                cur.clear();
            }
        }
        cur.push(c);
    }
    if !cur.is_empty() {
        out.push(cur.to_ascii_lowercase());
    }
    out
}

/// Returns `true` ONLY for explicitly identifier-named fields (`id`, `user_id`, `accountId`,
/// `account_number`, `order_id`, `phone`, `ssn`, `ticket`, `zip`, `postal`, `tracking`, `invoice`,
/// `customer`, etc.), excluding quantities, timestamps, coordinates, prices, counts, sizes, ports,
/// durations, and ordinary English words ending in `id` (`paid`, `bid`, `valid`, `grid`).
fn is_identifier_field_name(field_key: Option<&str>) -> bool {
    let Some(raw) = field_key else {
        return false;
    };
    let parts = tokenize_field_key(raw);
    if parts.iter().any(|p| {
        matches!(
            p.as_str(),
            "timestamp"
                | "epoch"
                | "time"
                | "date"
                | "amount"
                | "price"
                | "cost"
                | "total"
                | "count"
                | "size"
                | "bytes"
                | "port"
                | "width"
                | "height"
                | "lat"
                | "lng"
                | "latitude"
                | "longitude"
                | "radius"
                | "distance"
                | "duration"
                | "ms"
                | "seconds"
                | "salary"
                | "budget"
                | "limit"
                | "offset"
                | "page"
                | "population"
                | "year"
                | "version"
        )
    }) {
        return false;
    }
    parts.iter().any(|p| {
        matches!(
            p.as_str(),
            "id" | "uid"
                | "uuid"
                | "account"
                | "order"
                | "ticket"
                | "customer"
                | "member"
                | "phone"
                | "tel"
                | "ssn"
                | "iban"
                | "card"
                | "tracking"
                | "invoice"
                | "license"
                | "passport"
                | "zip"
                | "zipcode"
                | "postal"
                | "pin"
                | "acct"
                | "userid"
                | "orderid"
                | "accountid"
                | "customerid"
                | "ticketid"
        )
    })
}

fn is_exact_placeholder_value(trimmed_lower: &str) -> bool {
    matches!(
        trimmed_lower,
        "unknown"
            | "n/a"
            | "tbd"
            | "placeholder"
            | "dummy"
            | "12345"
            | "123456"
            | "api_key"
            | "api-key"
            | "your_api_key"
            | "your-api-key"
            | "insert_here"
    )
}

fn is_template_angle_token(inner: &str) -> bool {
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let has_placeholder_word = [
        "your",
        "insert",
        "placeholder",
        "api_key",
        "api-key",
        "token",
        "secret",
        "password",
        "user_id",
        "userid",
        "url",
        "endpoint",
        "host",
        "key",
        "id",
    ]
    .iter()
    .any(|w| lower == *w || lower.contains('_') || lower.contains('-'));
    let all_caps_ident = trimmed.len() >= 3
        && trimmed
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_' || c == '-');
    has_placeholder_word || all_caps_ident
}

fn is_placeholder_host(host: &str) -> bool {
    matches!(
        host,
        "example.com" | "example.org" | "example.net" | "test.local" | "foo.bar" | "dummy.com"
    ) || host.ends_with(".example.com")
        || host.ends_with(".example.org")
        || host.ends_with(".example.net")
}

fn is_two_part_public_suffix(parent: &str) -> bool {
    matches!(
        parent,
        "co.uk"
            | "org.uk"
            | "ac.uk"
            | "gov.uk"
            | "com.au"
            | "net.au"
            | "org.au"
            | "co.jp"
            | "ne.jp"
            | "or.jp"
            | "com.br"
            | "com.cn"
            | "co.in"
            | "co.nz"
    )
}

fn host_is_grounded(host: &str, user_lower: &str, trusted_lower: &str) -> bool {
    if is_placeholder_host(host) {
        return user_lower.contains(host);
    }
    if user_lower.contains(host) || trusted_lower.contains(host) {
        return true;
    }
    let labels: Vec<&str> = host.split('.').filter(|s| !s.is_empty()).collect();
    if labels.len() >= 3 {
        let parent2 = format!("{}.{}", labels[labels.len() - 2], labels[labels.len() - 1]);
        if !is_two_part_public_suffix(&parent2) {
            if user_lower.contains(&parent2) || trusted_lower.contains(&parent2) {
                return true;
            }
        } else if labels.len() >= 4 {
            let parent3 = format!(
                "{}.{}.{}",
                labels[labels.len() - 3],
                labels[labels.len() - 2],
                labels[labels.len() - 1]
            );
            if user_lower.contains(&parent3) || trusted_lower.contains(&parent3) {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn validate_grounding_value(
    val: &Value,
    schema: Option<&Value>,
    path: &str,
    field_key: Option<&str>,
    user_lower: &str,
    trusted_lower: &str,
    violations: &mut Vec<String>,
    grounding_violations: &mut usize,
) {
    if is_unstructured_payload_field(field_key) {
        return;
    }
    match val {
        Value::Object(map) => {
            let props = schema
                .and_then(|s| s.get("properties"))
                .and_then(|v| v.as_object());
            for (k, v) in map {
                let p_schema = props.and_then(|p| p.get(k));
                validate_grounding_value(
                    v,
                    p_schema,
                    &format!("{path}.{k}"),
                    Some(k.as_str()),
                    user_lower,
                    trusted_lower,
                    violations,
                    grounding_violations,
                );
            }
        }
        Value::Array(arr) => {
            let item_schema = schema.and_then(|s| s.get("items"));
            for (idx, item) in arr.iter().enumerate() {
                validate_grounding_value(
                    item,
                    item_schema,
                    &format!("{path}[{idx}]"),
                    field_key,
                    user_lower,
                    trusted_lower,
                    violations,
                    grounding_violations,
                );
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed.contains('\n') {
                return;
            }
            if let Some(allowed) = schema.and_then(|sc| sc.get("enum")).and_then(|v| v.as_array()) {
                if allowed.iter().any(|e| e.as_str() == Some(s.as_str())) {
                    return;
                }
            }
            let mut flagged_placeholder_host = false;
            for cap in url_host_regex().captures_iter(trimmed) {
                let raw_host = cap.get(1).map(|m| m.as_str()).unwrap_or("");
                let host = raw_host
                    .to_ascii_lowercase()
                    .trim_start_matches("www.")
                    .trim_end_matches('.')
                    .to_string();
                if host.is_empty() {
                    continue;
                }
                if !host_is_grounded(&host, user_lower, trusted_lower) {
                    if is_placeholder_host(&host) {
                        flagged_placeholder_host = true;
                    }
                    *grounding_violations += 1;
                    violations.push(format!(
                        "{path}: ungrounded URL host '{host}' not present in conversation or prior tool outputs"
                    ));
                }
            }
            if trimmed.len() <= 200 {
                let trimmed_lower = trimmed.to_ascii_lowercase();
                if is_exact_placeholder_value(&trimmed_lower) && !user_lower.contains(&trimmed_lower)
                {
                    *grounding_violations += 1;
                    violations.push(format!(
                        "{path}: ungrounded placeholder value '{trimmed}' not present in conversation"
                    ));
                } else if let Some(m) = token_placeholder_regex().find(trimmed) {
                    let tok = m.as_str();
                    let tok_lower = tok.to_ascii_lowercase();
                    let is_already_url_placeholder =
                        flagged_placeholder_host && is_placeholder_host(&tok_lower);
                    if !is_already_url_placeholder && !user_lower.contains(&tok_lower) {
                        *grounding_violations += 1;
                        violations.push(format!(
                            "{path}: ungrounded placeholder value '{tok}' not present in conversation"
                        ));
                    }
                }
                // v0.3.2 (`BLOCK9-R6` S1_Ground): Catch ungrounded email addresses not present in
                // user/tool/system context (and require explicit user grounding for placeholder hosts).
                for cap in email_regex().captures_iter(trimmed) {
                    let email = cap.get(1).map(|m| m.as_str()).unwrap_or("").to_ascii_lowercase();
                    if email.is_empty() {
                        continue;
                    }
                    let domain = email.split('@').nth(1).unwrap_or("");
                    let grounded = if is_placeholder_host(domain) {
                        contains_bounded_email(user_lower, &email)
                    } else {
                        contains_bounded_email(user_lower, &email)
                            || contains_bounded_email(trusted_lower, &email)
                    };
                    if !grounded {
                        *grounding_violations += 1;
                        violations.push(format!(
                            "{path}: ungrounded email address '{email}' not present in conversation or prior tool outputs"
                        ));
                    }
                }
                // v0.3.2 (`BLOCK9-R6` S1_Ground): Catch ungrounded >=6-digit numeric IDs STRICTLY
                // on identifier-named fields (never flagging prices, counts, timestamps, or math).
                if is_identifier_field_name(field_key) {
                    for cap in long_numeric_id_regex().captures_iter(trimmed) {
                        let digits = cap.get(1).map(|m| m.as_str()).unwrap_or("");
                        if !digits.is_empty()
                            && !contains_bounded_digits(user_lower, digits)
                            && !contains_bounded_digits(trusted_lower, digits)
                        {
                            *grounding_violations += 1;
                            violations.push(format!(
                                "{path}: ungrounded numeric identifier '{digits}' not present in conversation or prior tool outputs"
                            ));
                        }
                    }
                }
                if !trimmed.contains("</") {
                    for cap in angle_placeholder_regex().captures_iter(trimmed) {
                        let Some(full_m) = cap.get(0) else {
                            continue;
                        };
                        let start = full_m.start();
                        // Never match Rust/TS/C++ generics like `Vec<String>` or `std::vector<int>`.
                        let preceded_by_ident = start > 0
                            && trimmed[..start]
                                .chars()
                                .next_back()
                                .map(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
                                .unwrap_or(false);
                        if preceded_by_ident {
                            continue;
                        }
                        let inner = cap.get(1).map(|m| m.as_str()).unwrap_or("");
                        if is_template_angle_token(inner)
                            && !user_lower.contains(&full_m.as_str().to_ascii_lowercase())
                        {
                            *grounding_violations += 1;
                            violations.push(format!(
                                "{path}: ungrounded placeholder token '{}' not present in conversation",
                                full_m.as_str()
                            ));
                            break;
                        }
                    }
                }
            }
        }
        Value::Number(num) => {
            if is_identifier_field_name(field_key) {
                let raw = num.to_string();
                let digits = raw.trim_start_matches('-');
                if digits.len() >= 6
                    && digits.bytes().all(|b| b.is_ascii_digit())
                    && !contains_bounded_digits(user_lower, digits)
                    && !contains_bounded_digits(trusted_lower, digits)
                {
                    *grounding_violations += 1;
                    violations.push(format!(
                        "{path}: ungrounded numeric identifier '{digits}' not present in conversation or prior tool outputs"
                    ));
                }
            }
        }
        _ => {}
    }
}

/// Builds a compact, schema-and-grounding corrective retry prompt for ONE bounded repair pass.
pub fn build_tool_repair_prompt(violations: &[String]) -> String {
    format!(
        "Your previous tool call failed contract or grounding validation:\n- {}\n\
         Emit ONLY the corrected tool call(s) matching the exact schema using ONLY facts, URLs, and values explicitly provided in the conversation or prior tool outputs. \
         Never invent URLs or placeholder values. If no tool fits or required information is missing, abstain and reply in plain text without calling a tool.",
        violations.join("\n- ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn repairs_fenced_json_trailing_comma_and_quoted_integer_and_preserves_refusals() {
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "schedule_meeting",
                "parameters": {
                    "type": "object",
                    "required": ["title", "duration_min", "priority"],
                    "additionalProperties": false,
                    "properties": {
                        "title": { "type": "string" },
                        "duration_min": { "type": "integer" },
                        "priority": { "type": "string", "enum": ["low", "high"] }
                    }
                }
            }
        }]);
        let reg = CompiledToolRegistry::from_openai_tools(Some(&tools)).unwrap();

        // 1. Security refusal (no tool_calls) MUST be preserved verbatim!
        let mut none_calls = None;
        let ref_rep = reg.audit_and_repair(&mut none_calls);
        assert_eq!(ref_rep.status, "refusal_preserved");
        assert!(ref_rep.violations.is_empty());

        // 2. Mechanical repair fixes Markdown fence + trailing comma + `"30"` -> `30`!
        let mut calls = Some(json!([{
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "schedule_meeting",
                "arguments": "```json\n{\"title\": \"Lab Sync\", \"duration_min\": \"30\", \"priority\": \"high\",}\n```"
            }
        }]));
        let rep = reg.audit_and_repair(&mut calls);
        assert_eq!(rep.status, "repaired");
        assert!(rep.mechanical_repairs >= 2);
        assert!(rep.violations.is_empty());
        let fixed_args: Value = serde_json::from_str(
            calls.as_ref().unwrap()[0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(fixed_args["duration_min"], 30);

        // 3. Invalid enum + missing required field caught cleanly for bounded retry!
        let mut bad = Some(json!([{
            "id": "call_2",
            "type": "function",
            "function": {
                "name": "schedule_meeting",
                "arguments": "{\"title\": \"Sync\", \"priority\": \"urgent\"}"
            }
        }]));
        let bad_rep = reg.audit_and_repair(&mut bad);
        assert_eq!(bad_rep.status, "invalid");
        assert!(bad_rep.violations.len() >= 2);
    }

    #[test]
    fn s1_ground_flags_ungrounded_url_and_placeholders_with_zero_false_positives() {
        let tools = json!([
            {
                "type": "function",
                "function": {
                    "name": "fetch_endpoint",
                    "description": "Calls https://api.stripe.com/v1 or another specified endpoint. Example: https://example.com/demo",
                    "parameters": {
                        "type": "object",
                        "required": ["url", "mode"],
                        "properties": {
                            "url": { "type": "string" },
                            "mode": { "type": "string", "enum": ["fast", "unknown"] },
                            "token": { "type": "string" },
                            "note": { "type": "string" },
                            "body": { "type": "string" }
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "parameters": {
                        "type": "object",
                        "required": ["path", "content"],
                        "properties": {
                            "path": { "type": "string" },
                            "content": { "type": "string" }
                        }
                    }
                }
            }
        ]);
        let reg = CompiledToolRegistry::from_openai_tools(Some(&tools)).unwrap();
        let ctx = ToolGroundingContext {
            user_and_tool: "Check billing status on https://internal.acme.io/health, https://acme.co.uk/docs, and prior tool returned https://logs.partner.dev/trace/9".into(),
            system_and_dev: "Internal gateway is https://gateway.corp.internal/v2 (example: https://example.com/test)".into(),
            last_turn_single_file: None,
        };

        // 1. User-provided URL + two-part public suffix subdomain + system-configured URL all pass.
        for url in [
            "https://internal.acme.io/health",
            "https://api.acme.co.uk/v1/items",
            "https://logs.partner.dev/trace/9",
            "https://api.stripe.com/v1/charges",
            "https://gateway.corp.internal/v2/health",
        ] {
            let mut ok_call = Some(json!([{
                "id": "c_ok",
                "type": "function",
                "function": {
                    "name": "fetch_endpoint",
                    "arguments": json!({"url": url, "mode": "unknown", "note": "Point your app at Vec<String> and <button>"}).to_string()
                }
            }]));
            let r = reg.audit_and_repair_with_grounding(&mut ok_call, Some(&ctx));
            assert_eq!(r.status, "pass", "expected pass for {url}, got {:?}", r.violations);
            assert_eq!(r.grounding_violations, 0);
        }

        // 2. Coding-agent write_file with Rust generics, prose, test numbers, and example.com passes cleanly!
        let mut coding_call = Some(json!([{
            "id": "c_code",
            "type": "function",
            "function": {
                "name": "write_file",
                "arguments": json!({
                    "path": "src/lib.rs",
                    "content": "fn demo() -> Vec<String> { vec![\"https://example.com\".into(), \"12345\".into(), \"your app\".into()] }"
                }).to_string()
            }
        }]));
        let r_code = reg.audit_and_repair_with_grounding(&mut coding_call, Some(&ctx));
        assert_eq!(r_code.status, "pass", "coding tool call false-positived: {:?}", r_code.violations);
        assert_eq!(r_code.grounding_violations, 0);

        // 3. Fabricated URL host is caught.
        let mut bad_url = Some(json!([{
            "id": "c4",
            "type": "function",
            "function": {
                "name": "fetch_endpoint",
                "arguments": "{\"url\":\"https://invented-weather-api.io/now\",\"mode\":\"fast\"}"
            }
        }]));
        let r4 = reg.audit_and_repair_with_grounding(&mut bad_url, Some(&ctx));
        assert_eq!(r4.status, "invalid");
        assert_eq!(r4.grounding_violations, 1);

        // 4. Placeholder domain example.com is STILL caught even though tool & system prompts used it as an example.
        let mut bad_example = Some(json!([{
            "id": "c5",
            "type": "function",
            "function": {
                "name": "fetch_endpoint",
                "arguments": "{\"url\":\"https://example.com/foo\",\"mode\":\"fast\"}"
            }
        }]));
        let r5 = reg.audit_and_repair_with_grounding(&mut bad_example, Some(&ctx));
        assert_eq!(r5.status, "invalid");
        assert!(r5.grounding_violations >= 1);

        // 5. Angle-bracket template token & bare placeholder scalar are caught.
        let mut bad_angle = Some(json!([{
            "id": "c6",
            "type": "function",
            "function": {
                "name": "fetch_endpoint",
                "arguments": "{\"url\":\"https://internal.acme.io/health\",\"mode\":\"fast\",\"token\":\"<YOUR_API_KEY>\",\"note\":\"TBD\"}"
            }
        }]));
        let r6 = reg.audit_and_repair_with_grounding(&mut bad_angle, Some(&ctx));
        assert_eq!(r6.status, "invalid");
        assert!(r6.grounding_violations >= 2);
    }

    #[test]
    fn v0611_unrejoined_duplicate_input_never_runs_open_prepend() {
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Edit files using @@:open, @@:find, and @@:rep.",
                "parameters": {
                    "type": "object",
                    "required": ["input"],
                    "properties": {
                        "input": { "type": "string", "description": "@@:open path, @@:find, @@:rep" }
                    }
                }
            }
        }]);
        let reg = CompiledToolRegistry::from_openai_tools(Some(&tools)).unwrap();
        let ctx = ToolGroundingContext {
            user_and_tool: String::new(),
            system_and_dev: String::new(),
            last_turn_single_file: Some("src/target.ts".into()),
        };
        let raw_dup = r#"{"input":"@@:open src/first.ts\n@@:find\nconst a = 1;\n@@:rep\nconst a = 2;","input":"@@:find\nconst b = 1;\n@@:rep\nconst b = 2;"}"#;
        let mut calls = Some(json!([{
            "id": "dup1",
            "type": "function",
            "function": {
                "name": "edit",
                "arguments": raw_dup
            }
        }]));
        let rep = reg.audit_and_repair_with_grounding(&mut calls, Some(&ctx));
        assert!(!rep.dsl_repaired, "must NOT auto-prepend onto an unrejoined duplicate-input payload");
        assert_eq!(
            calls.unwrap()[0]["function"]["arguments"].as_str(),
            Some(raw_dup),
            "raw duplicate-input arguments must be preserved untouched so Key #1 is never silently lost"
        );
    }
}
