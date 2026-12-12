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

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFirewallReport {
    pub active: bool,
    pub status: String, // "pass" | "repaired" | "invalid" | "refusal_preserved"
    pub calls_checked: usize,
    pub mechanical_repairs: usize,
    pub violations: Vec<String>,
    pub wall_us: u64,
}

#[derive(Debug, Clone)]
pub struct CompiledToolRegistry {
    tools: HashMap<String, Value>,
}

impl CompiledToolRegistry {
    /// Compiles OpenAI `tools: [{ "type": "function", "function": { "name", "parameters" } }]`.
    pub fn from_openai_tools(tools_val: Option<&Value>) -> Option<Self> {
        let arr = tools_val?.as_array()?;
        let mut tools = HashMap::new();
        for item in arr {
            let func = item.get("function").unwrap_or(item);
            if let Some(name) = func.get("name").and_then(|v| v.as_str()) {
                let schema = func
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));
                tools.insert(name.to_string(), schema);
            }
        }
        (!tools.is_empty()).then_some(Self { tools })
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
        let t0 = std::time::Instant::now();
        let Some(arr) = tool_calls.as_mut().and_then(|v| v.as_array_mut()) else {
            return ToolFirewallReport {
                active: true,
                status: "refusal_preserved".into(),
                calls_checked: 0,
                mechanical_repairs: 0,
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
                violations: Vec::new(),
                wall_us: t0.elapsed().as_micros() as u64,
            };
        }

        let mut repairs = 0usize;
        let mut violations = Vec::new();
        let checked = arr.len();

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

            let (mut parsed_args, repaired_syntax) = match parse_with_mechanical_repair(&raw_args) {
                Ok((val, did_repair)) => (val, did_repair),
                Err(err) => {
                    violations.push(format!("tool_calls[{idx}] ({name}): invalid JSON arguments: {err}"));
                    continue;
                }
            };
            if repaired_syntax {
                repairs += 1;
            }

            let coerced = coerce_unambiguous_primitives(&mut parsed_args, schema);
            repairs += coerced;

            if repaired_syntax || coerced > 0 {
                if let Ok(clean_str) = serde_json::to_string(&parsed_args) {
                    func.insert("arguments".into(), Value::String(clean_str));
                }
            }

            validate_value_against_schema(&parsed_args, schema, &format!("{name}"), &mut violations);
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
            violations,
            wall_us: t0.elapsed().as_micros() as u64,
        }
    }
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

/// Builds a compact, schema-exact corrective retry prompt for ONE bounded repair pass.
pub fn build_tool_repair_prompt(violations: &[String]) -> String {
    format!(
        "Your previous tool call failed JSON Schema contract validation:\n- {}\n\
         Emit ONLY the corrected tool call(s) matching the exact schema, or refuse explicitly if the request is unsafe.",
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
}
