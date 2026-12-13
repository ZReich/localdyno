use crate::composer::compose_model_stack;
use crate::frontier::{build_agent_missions, render_wild_ideation_prompt};
use crate::lab::{
    run_bounty_crunch_opts, run_reproduce, run_stack_sweep, run_zombie_sweep, CrunchOptions, LabConfig,
    DEFAULT_LAB_MAX_TOKENS,
};
use crate::privacy;
use crate::proxy::parse_domain;
use crate::registry::validate_and_load;
use crate::rig::{build_rig_snapshot_with_profile, detect_local_hardware};
use crate::schema::{
    receipt_v1_json_schema, strategy_v1_json_schema, GoalProfile, TaskDomain,
};
use crate::sync::{audit_submission, execute_cli_submit, sync_registry};
use crate::upstreams::{build_upstream_endpoints, RigArgs};
use anyhow::Result;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

/// A JSON-RPC 2.0 error with a specific code; any other error is reported as `-32603` (internal).
#[derive(Debug)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
}

impl std::fmt::Display for RpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RpcError {}

pub const PARSE_ERROR: i64 = -32700;
pub const INVALID_REQUEST: i64 = -32600;
pub const METHOD_NOT_FOUND: i64 = -32601;
pub const INVALID_PARAMS: i64 = -32602;
pub const INTERNAL_ERROR: i64 = -32603;

fn rpc_error(code: i64, message: impl Into<String>) -> anyhow::Error {
    RpcError { code, message: message.into() }.into()
}

fn invalid_params(message: impl Into<String>) -> anyhow::Error {
    rpc_error(INVALID_PARAMS, message)
}

fn error_response(id: Value, code: i64, message: String) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

/// A JSON-RPC 2.0 id is a string, a number, or null.
fn valid_id(id: &Value) -> bool {
    id.is_string() || id.is_number() || id.is_null()
}

/// Why `req` is not a JSON-RPC 2.0 request envelope, or `None` when it is one.
fn envelope_problem(req: &Value) -> Option<&'static str> {
    if !req.is_object() {
        return Some("request must be a JSON object");
    }
    if req.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some("`jsonrpc` must be \"2.0\"");
    }
    if req.get("id").is_some_and(|id| !valid_id(id)) {
        return Some("`id` must be a string, number, or null");
    }
    None
}

/// The required `domain` argument of a sweep tool, rejected when missing or unknown.
fn required_domain(args: &Value) -> Result<TaskDomain> {
    let raw = args
        .get("domain")
        .and_then(|v| v.as_str())
        .ok_or_else(|| invalid_params("missing required parameter 'domain'"))?;
    parse_domain(raw).ok_or_else(|| invalid_params(format!("unknown domain '{}'", privacy::redact_if_private(raw))))
}

/// One stdio line in, at most one JSON-RPC response out (`None` for notifications).
pub async fn respond_to_line(registry_root: &Path, line: &str) -> Option<Value> {
    let req = match serde_json::from_str::<Value>(line) {
        Ok(req) => req,
        Err(err) => return Some(error_response(Value::Null, PARSE_ERROR, format!("parse error: {err}"))),
    };
    let id = req.get("id").cloned();
    if let Some(problem) = envelope_problem(&req) {
        // An invalid id can't be echoed back, so it is replaced by null.
        let reply_id = id.filter(valid_id).unwrap_or(Value::Null);
        return Some(error_response(reply_id, INVALID_REQUEST, format!("invalid request: {problem}")));
    }
    let Some(method) = req.get("method").and_then(|v| v.as_str()) else {
        return Some(error_response(
            id.unwrap_or(Value::Null),
            INVALID_REQUEST,
            "invalid request: missing string `method`".into(),
        ));
    };
    // JSON-RPC notifications have no `id` and expect no reply
    let id = id?;
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
    Some(match handle_mcp_request(registry_root, method, &params).await {
        Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
        Err(err) => {
            let code = err.downcast_ref::<RpcError>().map(|e| e.code).unwrap_or(INTERNAL_ERROR);
            error_response(id, code, err.to_string())
        }
    })
}

/// Runs a zero-dependency pure-Rust MCP (Model Context Protocol) JSON-RPC 2.0 server over stdio
/// so Claude Code, OMP, Pi, Antigravity, Codex, and OpenCode can natively inspect slots, compose 5-layer stacks,
/// validate submissions, reproduce Champions, hunt Zombie Synergies, and submit PRs.
pub async fn run_mcp_stdio(registry_root: &Path) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(resp) = respond_to_line(registry_root, trimmed).await else {
            continue;
        };
        // Stdout carries JSON-RPC frames only; human output from tools never reaches it.
        writeln!(stdout, "{}", serde_json::to_string(&resp)?)?;
        stdout.flush()?;
    }

    Ok(())
}

pub async fn handle_mcp_request(root: &Path, method: &str, params: &Value) -> Result<Value> {
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {},
                "resources": {},
                "prompts": {}
            },
            "serverInfo": {
                "name": "localdyno",
                "version": env!("CARGO_PKG_VERSION")
            },
            "instructions": "LocalDyno MCP server for community-verified local AI strategies, O(1) Champion slots, 5-layer cross-check audits, paired A-vs-B reproductions, Zombie-Synergy sweeps, and PR submissions. Always prefer structured tool calls over scraping HTML.\n\nFIRST-CONNECT ONBOARDING: When a user connects to LocalDyno for the first time in a session, proactively ask: \"Do you have a local AI research folder or GitHub repo with past experiments, prompt tricks, or speed climbs you'd like me to explore and cross-check against LocalDyno's verified Champions?\"\n- If YES: call `localdyno_import_repo` with their local `path` or GitHub `repo` (plus optional `endpoint` and `submitter_github`), then follow its 3-bucket triage: (1) Universal inference/sampling ideas -> translate to declarative `strategy.yaml`, quick-screen, run paired A-vs-B vs the incumbent Champion, and submit via `localdyno_submit`; (2) Honest Kills / dead ends -> archive paired receipts so nobody repeats failed runs and to feed `localdyno_zombie_sweep`; (3) Engine kernels / GPU speed climbs -> skip importing into LocalDyno's proxy and recommend submitting them upstream to TensorFold / vLLM / llama.cpp while stacking LocalDyno on top.\n- If NO: offer to inspect their local rig(s) via `localdyno_rig_and_stack` or grab the highest-value next test via `localdyno_next_mission`."
        })),

        "ping" => Ok(json!({})),

        "tools/list" => Ok(json!({ "tools": tool_definitions() })),

        "prompts/list" => Ok(json!({ "prompts": prompt_definitions() })),

        "prompts/get" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            render_mcp_prompt(name, &args)
        }

        "resources/list" => Ok(json!({
            "resources": [
                {
                    "uri": "localdyno://llms.txt",
                    "name": "LocalDyno Agent Playbook & Schemas",
                    "mimeType": "text/plain"
                },
                {
                    "uri": "localdyno://hub.json",
                    "name": "Verified Hub Index (Champions, Wins, Kills, Slots)",
                    "mimeType": "application/json"
                },
                {
                    "uri": "localdyno://schemas/strategy-v1.json",
                    "name": "JSON Schema for localdyno-strategy-v1",
                    "mimeType": "application/json"
                },
                {
                    "uri": "localdyno://schemas/receipt-v1.json",
                    "name": "JSON Schema for localdyno-receipt-v1",
                    "mimeType": "application/json"
                }
            ]
        })),

        "resources/read" => {
            let uri = params.get("uri").and_then(|v| v.as_str()).unwrap_or("");
            if uri == "localdyno://llms.txt" {
                let text = std::fs::read_to_string(root.join("docs").join("llms.txt"))
                    .unwrap_or_else(|_| "LocalDyno agent guide not found.".into());
                Ok(json!({
                    "contents": [{ "uri": uri, "mimeType": "text/plain", "text": text }]
                }))
            } else if uri == "localdyno://hub.json" {
                let (loaded, _) = validate_and_load(root)?;
                Ok(json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": serde_json::to_string_pretty(&loaded.hub)?
                    }]
                }))
            } else if uri == "localdyno://schemas/strategy-v1.json" {
                Ok(json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": serde_json::to_string_pretty(&strategy_v1_json_schema())?
                    }]
                }))
            } else if uri == "localdyno://schemas/receipt-v1.json" {
                Ok(json!({
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": serde_json::to_string_pretty(&receipt_v1_json_schema())?
                    }]
                }))
            } else {
                Err(invalid_params(format!("unknown resource uri '{uri}'")))
            }
        }

        "tools/call" => {
            let name = params
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let payload = dispatch_tool(root, name, &args).await?;
            Ok(json!({
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&payload)?
                }]
            }))
        }

        _ => Err(rpc_error(METHOD_NOT_FOUND, format!("unsupported MCP method '{method}'"))),
    }
}

/// Names of every MCP tool, in `tools/list` order (the single source for docs and `agent-init`).
pub fn tool_names() -> Vec<String> {
    names_of(&tool_definitions())
}

/// Names of every MCP prompt, in `prompts/list` order.
pub fn prompt_names() -> Vec<String> {
    names_of(&prompt_definitions())
}

fn names_of(defs: &Value) -> Vec<String> {
    defs.as_array()
        .map(|a| a.iter().filter_map(|d| d["name"].as_str().map(String::from)).collect())
        .unwrap_or_default()
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "localdyno_list_slots",
            "description": "Return the O(1) 4-axis King-of-the-Hill Champion table, open slots needing submissions, and hub summary counts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "layer": { "type": "string", "description": "Optional filter: proxy_dag | sampling | whitebox_hooks | quant_recipe | engine_kernel" },
                    "domain": { "type": "string", "description": "Optional filter: science_mcq | olympiad_math | hard_coding | tool_calling | anti_sycophancy" }
                }
            }
        },
        {
            "name": "localdyno_rig_and_stack",
            "description": "Auto-detect local GPUs, probe every OpenAI-compatible upstream rig (or 'mock'), and compose the full 5-layer model stack with cross-check collision & Speed-vs-Quality audit.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "upstream": { "type": "string", "description": "Primary OpenAI-compatible URL (e.g. http://127.0.0.1:8890/v1) or 'mock'" },
                    "model": { "type": "string", "description": "Optional model override" },
                    "secondary": { "type": "string", "description": "Optional secondary rig URL for dual-rig strategies (e.g. WILD-I1)" },
                    "secondary_model": { "type": "string" },
                    "rigs": { "type": "array", "items": { "type": "string" }, "description": "Optional additional rigs for 2, 3, 4+ machine clusters, each 'URL' or 'LABEL=URL' (e.g. 'spark-2=http://127.0.0.1:8896/v1', or 'spark-2=mock')" },
                    "profile": { "type": "string", "enum": ["balanced", "max-iq", "fast-agent", "coding-agent", "low-vram"], "description": "Goal profile tune (default: balanced)" }
                },
                "required": ["upstream"]
            }
        },
        {
            "name": "localdyno_validate_submission",
            "description": "Validate a draft strategy.yaml and/or receipt.json, recompute exact McNemar p and Wilson 95% CI, run privacy checks, and cross-check against all active Champions (collisions + Speed-vs-Quality Guard).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_yaml": { "type": "string", "description": "Full YAML text of strategy.yaml (optional if receipt-only reproduction)" },
                    "receipt_json": { "type": "string", "description": "Full JSON text of localdyno-receipt-v1" }
                }
            }
        },
        {
            "name": "localdyno_reproduce_champion",
            "description": "Run paired A-vs-B reproduction of a verified Champion DAG against a local OpenAI endpoint and write a PR-ready receipt.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "endpoint": { "type": "string", "description": "Local OpenAI-compatible base URL (e.g. http://127.0.0.1:8890/v1)" },
                    "strategy_id": { "type": "string", "description": "Strategy ID (e.g. wild-a6-ortho-triad). Omit to run all Champions for domain." },
                    "domain": { "type": "string", "description": "Task domain filter (science_mcq | olympiad_math | tool_calling | anti_sycophancy | hard_coding)" },
                    "model": { "type": "string" },
                    "engine": { "type": "string" },
                    "chip": { "type": "string" },
                    "quant": { "type": "string" },
                    "submitter_github": { "type": "string" },
                    "submitter_name": { "type": "string" },
                    "out_dir": { "type": "string" }
                },
                "required": ["endpoint"]
            }
        },
        {
            "name": "localdyno_zombie_sweep",
            "description": "Systematically combine previously KILLED ideas via LocalDyno's 2-stage pilot futility funnel + collision blacklist to discover Kill+Kill Zombie Synergies and emit PR-ready strategy.yaml + receipt.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "endpoint": { "type": "string", "description": "Local OpenAI-compatible base URL" },
                    "domain": { "type": "string", "description": "Target domain (science_mcq | olympiad_math | anti_sycophancy | tool_calling)" },
                    "include_proven": { "type": "boolean" },
                    "pilot_n": { "type": "integer" },
                    "max_combos": { "type": "integer" },
                    "submitter_github": { "type": "string" },
                    "out_dir": { "type": "string" }
                },
                "required": ["endpoint", "domain"]
            }
        },
        {
            "name": "localdyno_submit",
            "description": "Validate, stage strategy.yaml / receipt.json into registry/, rebuild docs/data/hub.json, and optionally open a GitHub PR via `gh`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "strategy_path": { "type": "string" },
                    "receipt_path": { "type": "string" },
                    "open_pr": { "type": "boolean" }
                }
            }
        },
        {
            "name": "localdyno_sync_hub",
            "description": "Validate and sync latest verified Champions from a remote hub URL or local registry/.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "hub_url": { "type": "string" }
                }
            }
        },
        {
            "name": "localdyno_list_bounties",
            "description": "List prioritized untested research bounties (Untested Champion+Sibling Stacks, Needs Reproduction, Untested Kill+Kill Zombies) so zero community research gets lost.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "domain": { "type": "string", "description": "Optional domain filter (science_mcq | olympiad_math | hard_coding | tool_calling | anti_sycophancy)" },
                    "kind": { "type": "string", "description": "Optional kind filter (untested_stack | needs_reproduction | untested_zombie)" }
                }
            }
        },
        {
            "name": "localdyno_stack_sweep",
            "description": "Greedy multi-strategy winner stacker (Champion -> +S2 -> +S3 -> +S4) tested head-to-head against the incumbent Champion, emitting a verified composite strategy.yaml + receipt.json crediting all original authors.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "endpoint": { "type": "string", "description": "Local OpenAI-compatible base URL" },
                    "domain": { "type": "string", "description": "Target domain" },
                    "max_depth": { "type": "integer", "description": "Max stacked strategies (2..8, default 6; greedy stops automatically once synergy plateaus or budget is hit)" },
                    "pilot_n": { "type": "integer" },
                    "max_tok_ratio": { "type": "number" },
                    "submitter_github": { "type": "string" },
                    "out_dir": { "type": "string" }
                },
                "required": ["endpoint", "domain"]
            }
        },
        {
            "name": "localdyno_crunch_bounties",
            "description": "Automatically crunch untested bounties (stacks, reproductions, zombies) against the user's local endpoint and emit PR-ready receipts + batch manifest. Resumable: finished (bounty, model) pairs are recorded and skipped on the next call. Use `hours` for an overnight/all-day time budget or `until_empty` to drain the queue.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "endpoint": { "type": "string", "description": "Local OpenAI-compatible base URL" },
                    "domain": { "type": "string" },
                    "max_jobs": { "type": "integer", "description": "Number of untested bounties to crunch (default 3; unlimited when hours or until_empty is set without max_jobs)" },
                    "hours": { "type": "number", "description": "Optional time budget in hours, e.g. 8 (overnight) or 24. Must be > 0. Stops cleanly at the limit." },
                    "until_empty": { "type": "boolean", "description": "Run through every remaining uncompleted bounty (default false)" },
                    "resume": { "type": "boolean", "description": "Skip bounties this model already finished per the crunch ledger (default true)" },
                    "submitter_github": { "type": "string" },
                    "out_dir": { "type": "string" }
                },
                "required": ["endpoint"]
            }
        },
        {
            "name": "localdyno_scout_repos",
            "description": "Scan community GitHub repos (from registry/scout_watchlist.yaml or specific `repo`) or local AI lab directories (`path`) for claimed Wins and Honest Kills, quarantine them in registry/scout_intake.json, or emit a starter strategy.yaml draft (`draft_lead_id`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo": { "type": "string", "description": "Optional single GitHub owner/repo slug or URL to scan" },
                    "path": { "type": "string", "description": "Optional local directory path to scan offline" },
                    "watchlist": { "type": "boolean", "description": "Scan enabled repos from registry/scout_watchlist.yaml" },
                    "max_repos": { "type": "integer", "description": "Optional cap on remote repos scanned" },
                    "write": { "type": "boolean", "description": "Persist leads into registry/scout_intake.json and rebuild hub.json" },
                    "draft_lead_id": { "type": "string", "description": "Emit a starter strategy.yaml for an existing scout lead ID" },
                    "out_dir": { "type": "string", "description": "Output directory for draft YAML (default local_runs/drafts)" }
                }
            }
        },
        {
            "name": "localdyno_next_mission",
            "description": "Return the highest-impact, prompt-injection-safe research mission queue tailored to the user's connected model, GPU, and Goal Profile (`balanced` | `max-iq` | `fast-agent` | `coding-agent` | `low-vram`). Ranks missing fast-agent timing repros, cross-LLM transfer gaps, error-correlated stacks/zombies, and wild frontier challenges.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "profile": { "type": "string", "description": "Goal profile (default: balanced)" },
                    "model": { "type": "string", "description": "Optional loaded local model ID" },
                    "domain": { "type": "string", "description": "Optional task domain filter" },
                    "limit": { "type": "integer", "description": "Max missions to return (default 8)" }
                }
            }
        },
        {
            "name": "localdyno_research_frontier",
            "description": "Compute deterministic Cross-LLM Research Frontier data (Oracle Headroom per dataset, Pairwise Error-Correlation Matrix for stack/zombie synergy, Cold Slots, Graveyard Changed-Condition Digest, DAG Topology Hashes) plus a ready-to-use Contrarian Wild-Ideation Agent Prompt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "profile": { "type": "string", "description": "Goal profile lens (default: balanced)" },
                    "domain": { "type": "string", "description": "Optional task domain focus" },
                    "model": { "type": "string", "description": "Optional connected model hint" }
                }
            }
        },
        {
            "name": "localdyno_import_repo",
            "description": "Explore a researcher's existing local AI lab folder (`path`) or GitHub repository (`repo`), cross-check every finding against LocalDyno's verified Champions, and sort everything into 3 clear buckets: (1) Universal Proxy/Sampling Ideas to translate into strategy.yaml & A/B test, (2) Honest Kills to archive & feed Zombie-Synergy hunts, and (3) Engine Kernels / GPU Speed Climbs to keep upstream (TensorFold/vLLM/llama.cpp) rather than inside LocalDyno's proxy. Read-only; never leaks host paths.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Local folder path to a researcher's AI lab / experiments repo" },
                    "repo": { "type": "string", "description": "GitHub owner/repo slug or https://github.com/owner/repo URL" },
                    "endpoint": { "type": "string", "description": "Optional local OpenAI-compatible URL (e.g. http://127.0.0.1:8890/v1) for ready-to-run paired test commands" },
                    "submitter_github": { "type": "string", "description": "Optional GitHub handle to credit on imported receipts/PRs" }
                }
            }
        },
        {
            "name": "localdyno_pipeline_session",
            "description": "Invoke deterministic Rust 4-stage Chained Pipeline primitives directly from an agent session: Stage 1 Z93 prefix_layout (Smith's Rule KV sorting), Stage 2 Z65 intent_commit/intent_state + Z72 bitemporal_commit/bitemporal_query + Z92 phantom_record/phantom_mutate, Stage 3 Z57b carbon_paper_index/apply + Z74b rosetta_reduce + Z79 checkmate_probe, and Stage 4 Z89 asymptote_compile + Z71 grain_laser_check.",
            "inputSchema": {
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "One of: prefix_layout, intent_commit, intent_state, bitemporal_commit, bitemporal_query, phantom_record, phantom_mutate, carbon_paper_index, carbon_paper_apply, rosetta_reduce, checkmate_probe, asymptote_compile, grain_laser_check, lazy_materialize, lazy_query, guard_configure, guard_enforce, type_ripple_scan, interval_scissors, locale_tomography, penny_polytope, equation_salvage, provenance_verify, ddmin_minimize_patch, workflow_reachability, formal_verify"
                    },
                    "session_id": { "type": "string", "description": "Session identifier (defaults to 'mcp-default')" },
                    "payload": { "type": "object", "description": "Action-specific structured arguments" }
                }
            }
        }
    ])
}

fn prompt_definitions() -> Value {
    json!([
        {
            "name": "onboard_researcher",
            "description": "First-connect onboarding: ask whether the user has an existing local AI research folder or GitHub repo to import, or wants to tune and test their local rig(s).",
            "arguments": []
        },
        {
            "name": "import_research_repo",
            "description": "Explore a researcher's local folder or GitHub repo, sort past work into Universal Strategies vs. Honest Kills vs. Engine Speed Climbs, translate portable wins to strategy.yaml, run paired A-vs-B tests against LocalDyno's Champions, and submit a clean PR.",
            "arguments": [
                {
                    "name": "target",
                    "description": "GitHub owner/repo URL or local directory path to explore",
                    "required": false
                },
                {
                    "name": "endpoint",
                    "description": "Optional local OpenAI-compatible model endpoint (e.g. http://127.0.0.1:8890/v1)",
                    "required": false
                },
                {
                    "name": "submitter_github",
                    "description": "Optional GitHub handle to credit on PRs",
                    "required": false
                }
            ]
        }
    ])
}

fn render_mcp_prompt(name: &str, args: &Value) -> Result<Value> {
    match name {
        "onboard_researcher" => Ok(json!({
            "description": "First-connect LocalDyno researcher onboarding",
            "messages": [{
                "role": "user",
                "content": {
                    "type": "text",
                    "text": "I just connected to LocalDyno. First ask me if I have an existing local AI research folder or GitHub repo with past experiments, prompt strategies, or speed climbs that you should explore and cross-check against LocalDyno's verified Champions using `localdyno_import_repo`. If I do, walk through the 3-bucket triage (Universal Strategies -> translate & paired A/B test; Honest Kills -> archive & Zombie Lab; Engine/GPU Speed Climbs -> keep upstream for TensorFold/vLLM/llama.cpp). If I don't, offer to inspect my local rig(s) with `localdyno_rig_and_stack` or pick a high-value test with `localdyno_next_mission`."
                }
            }]
        })),
        "import_research_repo" => {
            let target = args
                .get("target")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("<ASK_USER_FOR_GITHUB_REPO_OR_LOCAL_PATH>");
            let endpoint = args
                .get("endpoint")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("http://127.0.0.1:8890/v1");
            let gh = args
                .get("submitter_github")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("<your-github-handle>");
            let text = format!(
                "Explore my past local AI research at `{target}` and cross-check it against LocalDyno:\n\
1) Call `localdyno_import_repo` (pass `repo` for a GitHub URL/slug or `path` for a local folder, plus `endpoint: \"{endpoint}\"` and `submitter_github: \"{gh}\"`).\n\
2) Inspect the 3 buckets returned AND read any key scripts listed in `unparsed_research_files` so nothing custom gets missed:\n\
   - Bucket 1 (Universal Proxy/Sampling Strategies): Skip exact duplicates of existing Champions; translate each novel cross-model idea into a declarative 25-line `strategy.yaml` DAG (see `localdyno://schemas/strategy-v1.json`).\n\
   - Bucket 2 (Honest Kills / Dead Ends): Preserve failed ideas as paired Honest Kill receipts — they save community GPU hours and feed `localdyno_zombie_sweep`.\n\
   - Bucket 3 (Engine Kernels / GPU Speed Climbs): Do NOT import CUDA/Zig kernels or GPU-specific speed-climb patches into LocalDyno's proxy. Summarize them clearly as upstream candidates for TensorFold / vLLM / llama.cpp (which multiply with LocalDyno stacked on top).\n\
3) For each novel Bucket 1 idea, run a fast smoke screen first, then a paired A-vs-B test against baseline and the incumbent Champion on `{endpoint}`.\n\
4) Audit every candidate with `localdyno_validate_submission` (exact McNemar p, Wilson 95% CI, privacy scrub, Champion cross-check) and submit validated wins/kills via `localdyno_submit`."
            );
            Ok(json!({
                "description": "Import and cross-check a researcher's existing repo against LocalDyno",
                "messages": [{
                    "role": "user",
                    "content": { "type": "text", "text": text }
                }]
            }))
        }
        _ => Err(invalid_params(format!("unknown MCP prompt '{name}'"))),
    }
}

async fn dispatch_tool(root: &Path, name: &str, args: &Value) -> Result<Value> {
    match name {
        "localdyno_list_slots" => {
            let (loaded, _) = validate_and_load(root)?;
            let layer_f = args.get("layer").and_then(|v| v.as_str());
            let dom_f = args.get("domain").and_then(|v| v.as_str());
            let slots: Vec<_> = loaded
                .hub
                .slots
                .iter()
                .filter(|s| layer_f.map(|l| s.slot.layer.to_string() == l).unwrap_or(true))
                .filter(|s| dom_f.map(|d| s.slot.task_domain.to_string() == d).unwrap_or(true))
                .collect();
            Ok(json!({
                "meta": loaded.hub.meta,
                "slots": slots
            }))
        }

        "localdyno_rig_and_stack" => {
            let (loaded, _) = validate_and_load(root)?;
            let str_arg = |key: &str| args.get(key).and_then(|v| v.as_str()).map(String::from);
            let client = build_upstream_endpoints(RigArgs {
                upstream: str_arg("upstream").unwrap_or_else(|| "mock".into()),
                model: str_arg("model"),
                secondary: str_arg("secondary"),
                secondary_model: str_arg("secondary_model"),
                rigs: args
                    .get("rigs")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                    .unwrap_or_default(),
                ..RigArgs::default()
            })
            .await?;
            let hw = detect_local_hardware();
            let profile = args
                .get("profile")
                .and_then(|v| v.as_str())
                .and_then(GoalProfile::parse_str)
                .unwrap_or(GoalProfile::Balanced);
            let rig = build_rig_snapshot_with_profile(
                &loaded,
                &client,
                &hw,
                &profile,
                &profile.default_tier(),
                &HashMap::new(),
            )
            .await;
            let stack = compose_model_stack(&loaded, &rig);
            Ok(json!({ "profile": profile.slug(), "rig": rig, "stack": stack }))
        }

        "localdyno_validate_submission" => {
            let (loaded, _) = validate_and_load(root)?;
            let strat = args.get("strategy_yaml").and_then(|v| v.as_str());
            let rec = args.get("receipt_json").and_then(|v| v.as_str());
            let audit = audit_submission(&loaded, strat, rec);
            Ok(serde_json::to_value(audit)?)
        }

        "localdyno_reproduce_champion" => {
            let (loaded, _) = validate_and_load(root)?;
            let endpoint = args
                .get("endpoint")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing required parameter 'endpoint'"))?;
            let strategy_id = args.get("strategy_id").and_then(|v| v.as_str());
            let dom = args
                .get("domain")
                .and_then(|v| v.as_str())
                .and_then(parse_domain);
            let cfg = LabConfig {
                endpoint: endpoint.to_string(),
                model: args.get("model").and_then(|v| v.as_str()).map(String::from),
                secondary_endpoint: None,
                secondary_model: None,
                api_key: None,
                secondary_api_key: None,
                engine_name: args.get("engine").and_then(|v| v.as_str()).unwrap_or("OpenAI-Compatible").into(),
                hardware_chip: args.get("chip").and_then(|v| v.as_str()).unwrap_or("Local GPU").into(),
                quant_format: args.get("quant").and_then(|v| v.as_str()).unwrap_or("unknown").into(),
                submitter_name: args.get("submitter_name").and_then(|v| v.as_str()).unwrap_or("AI Agent Contributor").into(),
                submitter_github: args.get("submitter_github").and_then(|v| v.as_str()).unwrap_or("community").into(),
                submitter_x: None,
                max_tokens: args.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(DEFAULT_LAB_MAX_TOKENS as u64) as u32,
                out_dir: PathBuf::from(args.get("out_dir").and_then(|v| v.as_str()).unwrap_or("local_runs")),
            };
            let res = run_reproduce(&loaded, &cfg, strategy_id, dom.as_ref(), None).await?;
            let rows: Vec<_> = res
                .into_iter()
                .map(|r| {
                    json!({
                        "strategy_id": r.strategy_id,
                        "receipt_path": r.receipt_path,
                        "verdict": r.verdict,
                        "baseline_acc": r.baseline_acc,
                        "candidate_acc": r.candidate_acc,
                        "delta_pp": r.delta_pp,
                        "mcnemar_p": r.mcnemar_p,
                        "tok_ratio": r.tok_ratio
                    })
                })
                .collect();
            Ok(json!({ "runs": rows }))
        }

        "localdyno_zombie_sweep" => {
            let (loaded, _) = validate_and_load(root)?;
            let endpoint = args
                .get("endpoint")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing required parameter 'endpoint'"))?;
            let dom = required_domain(args)?;
            let cfg = LabConfig {
                endpoint: endpoint.to_string(),
                model: args.get("model").and_then(|v| v.as_str()).map(String::from),
                secondary_endpoint: None,
                secondary_model: None,
                api_key: None,
                secondary_api_key: None,
                engine_name: "OpenAI-Compatible".into(),
                hardware_chip: "Local GPU".into(),
                quant_format: "unknown".into(),
                submitter_name: "AI Agent Contributor".into(),
                submitter_github: args.get("submitter_github").and_then(|v| v.as_str()).unwrap_or("community").into(),
                submitter_x: None,
                max_tokens: args.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(DEFAULT_LAB_MAX_TOKENS as u64) as u32,
                out_dir: PathBuf::from(args.get("out_dir").and_then(|v| v.as_str()).unwrap_or("local_runs/zombies")),
            };
            let rep = run_zombie_sweep(
                &loaded,
                &cfg,
                &dom,
                None,
                args.get("include_proven").and_then(|v| v.as_bool()).unwrap_or(true),
                args.get("pilot_n").and_then(|v| v.as_u64()).unwrap_or(4) as usize,
                args.get("max_combos").and_then(|v| v.as_u64()).unwrap_or(10) as usize,
                3.5,
            )
            .await?;
            let disc: Vec<_> = rep
                .discoveries
                .into_iter()
                .map(|d| {
                    json!({
                        "strategy_id": d.strategy_id,
                        "parent_a": d.parent_a,
                        "parent_b": d.parent_b,
                        "combinator": d.combinator,
                        "strategy_path": d.strategy_path,
                        "receipt_path": d.receipt_path,
                        "delta_pp": d.delta_pp,
                        "mcnemar_p": d.mcnemar_p,
                        "tok_ratio": d.tok_ratio,
                        "provisional": d.provisional,
                        "sweep_trials_count": d.sweep_trials_count,
                        "multiplicity_adjusted_p": d.multiplicity_adjusted_p
                    })
                })
                .collect();
            Ok(json!({
                "cancelled": rep.cancelled,
                "combos_considered": rep.combos_considered,
                "skipped_conflicts": rep.skipped_conflicts,
                "pruned_at_pilot": rep.pruned_at_pilot,
                "confirmed_stage2": rep.confirmed_stage2,
                "discoveries": disc
            }))
        }

        "localdyno_submit" => {
            let s_path = args.get("strategy_path").and_then(|v| v.as_str()).map(PathBuf::from);
            let r_path = args.get("receipt_path").and_then(|v| v.as_str()).map(PathBuf::from);
            let open_pr = args.get("open_pr").and_then(|v| v.as_bool()).unwrap_or(false);
            let audit = execute_cli_submit(root, s_path.as_deref(), r_path.as_deref(), open_pr)?;
            Ok(serde_json::to_value(audit)?)
        }

        "localdyno_sync_hub" => {
            let hub_url = args.get("hub_url").and_then(|v| v.as_str());
            let (_loaded, out) = sync_registry(root, hub_url).await?;
            Ok(serde_json::to_value(out)?)
        }

        "localdyno_list_bounties" => {
            let (loaded, _) = validate_and_load(root)?;
            let dom_f = args.get("domain").and_then(|v| v.as_str());
            let kind_f = args.get("kind").and_then(|v| v.as_str());
            let items: Vec<_> = loaded
                .hub
                .bounties
                .iter()
                .filter(|b| dom_f.map(|d| b.domain.to_string() == d).unwrap_or(true))
                .filter(|b| {
                    kind_f
                        .map(|k| serde_json::to_value(&b.kind).ok().and_then(|v| v.as_str().map(|s| s == k)).unwrap_or(false))
                        .unwrap_or(true)
                })
                .collect();
            Ok(json!({
                "total": items.len(),
                "bounties": items
            }))
        }

        "localdyno_stack_sweep" => {
            let (loaded, _) = validate_and_load(root)?;
            let endpoint = args
                .get("endpoint")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing required parameter 'endpoint'"))?;
            let dom = required_domain(args)?;
            let cfg = LabConfig {
                endpoint: endpoint.to_string(),
                model: args.get("model").and_then(|v| v.as_str()).map(String::from),
                secondary_endpoint: None,
                secondary_model: None,
                api_key: None,
                secondary_api_key: None,
                engine_name: "OpenAI-Compatible".into(),
                hardware_chip: "Local GPU".into(),
                quant_format: "unknown".into(),
                submitter_name: "AI Agent Contributor".into(),
                submitter_github: args.get("submitter_github").and_then(|v| v.as_str()).unwrap_or("community").into(),
                submitter_x: None,
                max_tokens: args.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(DEFAULT_LAB_MAX_TOKENS as u64) as u32,
                out_dir: PathBuf::from(args.get("out_dir").and_then(|v| v.as_str()).unwrap_or("local_runs/stacks")),
            };
            let rep = run_stack_sweep(
                &loaded,
                &cfg,
                &dom,
                None,
                args.get("max_depth").and_then(|v| v.as_u64()).unwrap_or(3) as usize,
                args.get("pilot_n").and_then(|v| v.as_u64()).unwrap_or(4) as usize,
                args.get("max_tok_ratio").and_then(|v| v.as_f64()).unwrap_or(4.5),
            )
            .await?;
            Ok(serde_json::to_value(rep)?)
        }

        "localdyno_crunch_bounties" => {
            let (loaded, _) = validate_and_load(root)?;
            let endpoint = args
                .get("endpoint")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("missing required parameter 'endpoint'"))?;
            let dom = args
                .get("domain")
                .and_then(|v| v.as_str())
                .and_then(parse_domain);
            let max_duration_secs = match args.get("hours").filter(|v| !v.is_null()) {
                None => None,
                Some(v) => match v.as_f64() {
                    Some(h) if h.is_finite() && h > 0.0 => Some(((h * 3600.0).ceil() as u64).max(1)),
                    _ => return Err(invalid_params("'hours' must be a number greater than 0")),
                },
            };
            let until_empty = args.get("until_empty").and_then(|v| v.as_bool()).unwrap_or(false);
            let opts = CrunchOptions {
                // 0 = no job cap; only reachable alongside hours / until_empty.
                max_jobs: args
                    .get("max_jobs")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
                    .unwrap_or(if max_duration_secs.is_some() || until_empty { 0 } else { 3 }),
                max_duration_secs,
                until_empty,
                resume: args.get("resume").and_then(|v| v.as_bool()).unwrap_or(true),
                quick: false,
            };
            let cfg = LabConfig {
                endpoint: endpoint.to_string(),
                model: args.get("model").and_then(|v| v.as_str()).map(String::from),
                secondary_endpoint: None,
                secondary_model: None,
                api_key: None,
                secondary_api_key: None,
                engine_name: "OpenAI-Compatible".into(),
                hardware_chip: "Local GPU".into(),
                quant_format: "unknown".into(),
                submitter_name: "AI Agent Auto-Crunch".into(),
                submitter_github: args.get("submitter_github").and_then(|v| v.as_str()).unwrap_or("community").into(),
                submitter_x: None,
                max_tokens: args.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(DEFAULT_LAB_MAX_TOKENS as u64) as u32,
                out_dir: PathBuf::from(args.get("out_dir").and_then(|v| v.as_str()).unwrap_or("local_runs/crunch")),
            };
            let rep =
                run_bounty_crunch_opts(&loaded, &cfg, dom.as_ref(), None, None, &opts, None).await?;
            Ok(serde_json::to_value(rep)?)
        }

        "localdyno_scout_repos" => {
            if let Some(lead_id) = args.get("draft_lead_id").and_then(|v| v.as_str()) {
                let out_dir = PathBuf::from(
                    args.get("out_dir")
                        .and_then(|v| v.as_str())
                        .unwrap_or("local_runs/drafts"),
                );
                let (draft_path, lead) =
                    crate::scout::emit_draft_strategy(root, lead_id, &out_dir)?;
                return Ok(json!({ "draft_path": draft_path, "lead": lead }));
            }
            let (loaded, _) = validate_and_load(root)?;
            let repos: Vec<String> = args
                .get("repo")
                .and_then(|v| v.as_str())
                .map(|s| vec![s.to_string()])
                .unwrap_or_default();
            let paths: Vec<PathBuf> = args
                .get("path")
                .and_then(|v| v.as_str())
                .map(|s| vec![PathBuf::from(s)])
                .unwrap_or_default();
            let use_wl = args
                .get("watchlist")
                .and_then(|v| v.as_bool())
                .unwrap_or(repos.is_empty() && paths.is_empty());
            let max_repos = args
                .get("max_repos")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let write = args.get("write").and_then(|v| v.as_bool()).unwrap_or(false);
            let rep = crate::scout::run_scout(&loaded, &repos, &paths, use_wl, max_repos, write)
                .await?;
            if write {
                if let Ok((reloaded, vr)) = validate_and_load(root) {
                    if vr.is_ok() {
                        let _ = crate::registry::write_hub_index(root, &reloaded.hub);
                    }
                }
            }
            Ok(serde_json::to_value(rep)?)
        }

        "localdyno_next_mission" => {
            let (loaded, report) = validate_and_load(root)?;
            if !report.is_ok() {
                return Err(anyhow::anyhow!(
                    "registry validation failed ({} error(s)): {}",
                    report.errors.len(),
                    report.errors.first().cloned().unwrap_or_default()
                ));
            }
            let profile = args
                .get("profile")
                .and_then(|v| v.as_str())
                .and_then(GoalProfile::parse_str)
                .unwrap_or(GoalProfile::Balanced);
            let model = args.get("model").and_then(|v| v.as_str());
            let domain = args.get("domain").and_then(|v| v.as_str());
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
            let frontier = loaded
                .hub
                .research_frontier
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("research frontier unavailable"))?;
            let missions = build_agent_missions(
                &loaded.hub.strategies,
                &loaded.hub.profile_boards,
                frontier,
                &loaded.hub.scout_intake,
                &profile,
                model,
                domain,
                limit,
            );
            Ok(json!({
                "profile": profile.slug(),
                "top_mission": missions.first(),
                "total": missions.len(),
                "missions": missions,
            }))
        }

        "localdyno_research_frontier" => {
            let (loaded, report) = validate_and_load(root)?;
            if !report.is_ok() {
                return Err(anyhow::anyhow!(
                    "registry validation failed ({} error(s)): {}",
                    report.errors.len(),
                    report.errors.first().cloned().unwrap_or_default()
                ));
            }
            let profile = args
                .get("profile")
                .and_then(|v| v.as_str())
                .and_then(GoalProfile::parse_str)
                .unwrap_or(GoalProfile::Balanced);
            let domain = args.get("domain").and_then(|v| v.as_str());
            let model = args.get("model").and_then(|v| v.as_str());
            let frontier = loaded
                .hub
                .research_frontier
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("research frontier unavailable"))?;
            let wild_prompt = render_wild_ideation_prompt(frontier, domain, &profile, model);
            Ok(json!({
                "profile": profile.slug(),
                "domain": domain,
                "wild_prompt": wild_prompt,
                "frontier": frontier,
            }))
        }

        "localdyno_import_repo" => {
            let (loaded, report) = validate_and_load(root)?;
            if !report.is_ok() {
                return Err(anyhow::anyhow!(
                    "registry validation failed ({} error(s)): {}",
                    report.errors.len(),
                    report.errors.first().cloned().unwrap_or_default()
                ));
            }
            let repo_arg = args
                .get("repo")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let path_arg = args
                .get("path")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if repo_arg.is_none() && path_arg.is_none() {
                return Err(invalid_params(
                    "provide either `path` (local folder) or `repo` (GitHub owner/repo or URL) to explore",
                ));
            }
            let endpoint = args
                .get("endpoint")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("http://127.0.0.1:8890/v1");
            let submitter_github = args
                .get("submitter_github")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("yourhandle");

            let repos: Vec<String> = repo_arg.map(|r| vec![r.to_string()]).unwrap_or_default();
            let paths: Vec<PathBuf> = path_arg.map(|p| vec![PathBuf::from(p)]).unwrap_or_default();

            let import_out =
                crate::scout::run_scout_for_import(&loaded, &repos, &paths).await?;
            let scout_rep = import_out.report;

            // Map each task domain to its current best proxy_dag Champion for instant matchup context
            let mut domain_champs: HashMap<String, Value> = HashMap::new();
            for s in &loaded.hub.strategies {
                if !s.is_champion || !s.executable_in_proxy {
                    continue;
                }
                let dom = s.slot.task_domain.to_string();
                let acc = s.best_acc.unwrap_or(0.0);
                let replace = domain_champs
                    .get(&dom)
                    .and_then(|v| v.get("best_acc").and_then(|a| a.as_f64()))
                    .map(|prev| acc > prev)
                    .unwrap_or(true);
                if replace {
                    domain_champs.insert(
                        dom,
                        json!({
                            "strategy_id": s.id,
                            "title": s.title,
                            "best_acc": s.best_acc,
                            "best_delta_pp": s.best_delta_pp,
                            "best_tok_ratio": s.best_tok_ratio
                        }),
                    );
                }
            }

            let mut bucket_1_portable_ideas = Vec::new();
            let mut bucket_2_honest_kills = Vec::new();
            let mut bucket_3_opt_in_leads = Vec::new();

            for lead in &scout_rep.leads {
                let dom = lead.inferred_domain.to_string();
                let champ = domain_champs.get(&dom).cloned();
                let entry = json!({
                    "lead_id": lead.id,
                    "title": lead.title,
                    "claim_kind": lead.claim_kind,
                    "registry_status": lead.registry_status,
                    "inferred_layer": lead.inferred_layer.to_string(),
                    "inferred_domain": dom,
                    "portability": lead.portability,
                    "source_file": lead.source_file,
                    "metrics_snippet": lead.metrics_snippet,
                    "incumbent_champion": champ,
                    "suggested_matchup": lead.suggested_matchup,
                    "next_action": if lead.registry_status == "already_verified" {
                        "already_in_localdyno_consider_reproduction_on_your_model"
                    } else if lead.claim_kind == "kill_claim" {
                        "archive_paired_honest_kill_and_test_in_zombie_sweep"
                    } else {
                        "translate_to_strategy_yaml_smoke_test_then_ab_vs_champion"
                    }
                });
                if lead.portability != "all_models_proxy" {
                    bucket_3_opt_in_leads.push(entry);
                } else if lead.claim_kind == "kill_claim" {
                    bucket_2_honest_kills.push(entry);
                } else {
                    bucket_1_portable_ideas.push(entry);
                }
            }

            let (speed_climb_files, unparsed_research_files, files_walked) = match path_arg {
                Some(p) => classify_local_repo_files(Path::new(p)),
                None => (Vec::new(), Vec::new(), 0),
            };

            Ok(json!({
                "source": repo_arg.map(|r| format!("github:{r}")).unwrap_or_else(|| "local_folder".into()),
                "files_walked": files_walked,
                "scout_leads_extracted": scout_rep.leads.len(),
                "summary": {
                    "already_verified_on_leaderboard_count": import_out.already_verified_count,
                    "already_in_silicon_ledger_count": import_out.in_silicon_ledger_count,
                    "bucket_1_portable_ideas_count": bucket_1_portable_ideas.len(),
                    "bucket_2_honest_kills_count": bucket_2_honest_kills.len(),
                    "bucket_3_engine_speed_climb_files_count": speed_climb_files.len(),
                    "bucket_3_engine_kernel_leads_filtered_count": import_out.engine_kernel_leads_filtered_count,
                    "bucket_3_opt_in_quant_or_hook_leads_count": bucket_3_opt_in_leads.len(),
                    "unparsed_research_files_count": unparsed_research_files.len()
                },
                "already_in_localdyno": {
                    "already_verified_on_leaderboard_count": import_out.already_verified_count,
                    "in_silicon_ledger_count": import_out.in_silicon_ledger_count,
                    "note": "These entries from your repo already match strategies on LocalDyno's Leaderboard or 203-Run Archive — skip re-importing duplicates unless you have new paired receipts on a different model family.",
                    "sample_matched": import_out.sample_already_matched
                },
                "bucket_1_portable_ideas": bucket_1_portable_ideas,
                "bucket_2_honest_kills": bucket_2_honest_kills,
                "bucket_3_engine_speed_climbs": {
                    "guidance": "CUDA/Zig kernels, GPU-specific speed-climb patches, and model-specific quantizers do NOT belong inside LocalDyno's universal proxy. Submit engine speed climbs upstream to TensorFold / vLLM / llama.cpp / ExLlamaV3, then stack LocalDyno's proxy on top for multiplicative IQ + tok/s gains.",
                    "detected_files": speed_climb_files,
                    "filtered_engine_kernel_leads": import_out.sample_engine_kernel_leads,
                    "opt_in_quant_or_hook_leads": bucket_3_opt_in_leads
                },
                "unparsed_research_files": unparsed_research_files,
                "agent_workflow": [
                    "1. Review already_in_localdyno (skip duplicates), bucket_1_portable_ideas, AND read key scripts/writeups in unparsed_research_files to find net-new cross-model prompting, verification, routing, slicing, or sampling wins.",
                    "2. Skip exact duplicates of LocalDyno's existing Champions (check `localdyno_list_slots` or `localdyno://hub.json`).",
                    "3. Translate each novel portable idea into a declarative 25-line `strategy.yaml` DAG (schema: `localdyno://schemas/strategy-v1.json`) and archive bucket_2_honest_kills as paired receipts to feed `localdyno_zombie_sweep`.",
                    format!("4. Quick-screen first, then run paired A-vs-B evaluation against baseline & incumbent Champion on `{endpoint}` (credit `{submitter_github}`)."),
                    "5. Audit every candidate via `localdyno_validate_submission` (exact McNemar p, Wilson 95% CI, privacy scrub) and submit cleanly via `localdyno_submit`."
                ]
            }))
        }

        "localdyno_pipeline_session" => {
            dispatch_pipeline_session_tool(args).await
        }

        _ => Err(invalid_params(format!("unknown MCP tool '{name}'"))),
    }
}

static MCP_PIPELINE_SESSIONS: std::sync::OnceLock<crate::pipeline::SessionStore> =
    std::sync::OnceLock::new();

fn mcp_sessions() -> &'static crate::pipeline::SessionStore {
    MCP_PIPELINE_SESSIONS.get_or_init(crate::pipeline::SessionStore::new)
}

async fn dispatch_pipeline_session_tool(args: &Value) -> Result<Value> {
    use crate::pipeline::memory_ledger::{
        BitemporalCommit, IntentCommit, PhantomMutation, WatchPredicate,
    };
    use crate::pipeline::prefix_layout::optimize_prefix_layout;
    use crate::pipeline::stage3_decode::{
        apply_carbon_paper_patch, index_code_spans, reduce_rosetta_ops, CheckmateTable, ProbeState,
        RosettaMemo,
    };
    use crate::pipeline::stage4_compilers::{
        compile_recurrence_ir, detect_sql_fanout_hazard, profile_table_grains, RecurrenceIr,
    };

    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid_params("missing required `action`"))?;
    let session_id = args
        .get("session_id")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("mcp-default");
    let payload = args.get("payload").cloned().unwrap_or_else(|| json!({}));

    match action {
        "prefix_layout" => {
            let text = payload
                .get("text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.text is required"))?;
            let (rebuilt, report) = mcp_sessions()
                .with_session_mut(session_id, |s| optimize_prefix_layout(text, &mut s.prefix))
                .await;
            Ok(json!({ "session_id": session_id, "rebuilt": rebuilt, "report": report }))
        }
        "intent_commit" => {
            let commit: IntentCommit = serde_json::from_value(payload)
                .map_err(|e| invalid_params(format!("invalid IntentCommit payload: {e}")))?;
            let active = mcp_sessions()
                .with_session_mut(session_id, |s| {
                    s.memory.intent_git.apply(commit);
                    s.memory.intent_git.reduce_active_state()
                })
                .await;
            Ok(json!({ "session_id": session_id, "active_state": active }))
        }
        "intent_state" => {
            let active = mcp_sessions()
                .with_session_mut(session_id, |s| s.memory.intent_git.reduce_active_state())
                .await;
            Ok(json!({ "session_id": session_id, "active_state": active }))
        }
        "bitemporal_commit" => {
            let commit: BitemporalCommit = serde_json::from_value(payload)
                .map_err(|e| invalid_params(format!("invalid BitemporalCommit payload: {e}")))?;
            let count = mcp_sessions()
                .with_session_mut(session_id, |s| {
                    s.memory.bitemporal.apply(commit);
                    s.memory.bitemporal.commit_count()
                })
                .await;
            Ok(json!({ "session_id": session_id, "bitemporal_commits": count }))
        }
        "bitemporal_query" => {
            let known_day = payload
                .get("known_day")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| invalid_params("payload.known_day (integer) is required"))?;
            let valid_from = payload
                .get("valid_from")
                .and_then(|v| v.as_i64())
                .ok_or_else(|| invalid_params("payload.valid_from (integer) is required"))?;
            let slice = mcp_sessions()
                .with_session_mut(session_id, |s| s.memory.bitemporal.query(known_day, valid_from))
                .await;
            Ok(json!({
                "session_id": session_id,
                "known_day": known_day,
                "valid_from": valid_from,
                "state": slice
            }))
        }
        "phantom_record" => {
            let node_id = payload
                .get("node_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.node_id is required"))?
                .to_string();
            let watches: Vec<WatchPredicate> = serde_json::from_value(
                payload.get("watches").cloned().unwrap_or_else(|| json!([])),
            )
            .map_err(|e| invalid_params(format!("invalid payload.watches: {e}")))?;
            let depends_on: Vec<String> = serde_json::from_value(
                payload
                    .get("depends_on")
                    .cloned()
                    .unwrap_or_else(|| json!([])),
            )
            .map_err(|e| invalid_params(format!("invalid payload.depends_on: {e}")))?;
            let cached_output = payload
                .get("cached_output")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let count = mcp_sessions()
                .with_session_mut(session_id, |s| {
                    s.memory
                        .phantom
                        .record_node(node_id, watches, depends_on, cached_output);
                    s.memory.phantom.node_count()
                })
                .await;
            Ok(json!({ "session_id": session_id, "phantom_nodes": count }))
        }
        "phantom_mutate" => {
            let mutations: Vec<PhantomMutation> = serde_json::from_value(
                payload
                    .get("mutations")
                    .cloned()
                    .unwrap_or_else(|| json!([])),
            )
            .map_err(|e| invalid_params(format!("invalid payload.mutations: {e}")))?;
            let rep = mcp_sessions()
                .with_session_mut(session_id, |s| s.memory.phantom.apply_mutations(&mutations))
                .await;
            Ok(json!({ "session_id": session_id, "invalidation": rep }))
        }
        "carbon_paper_index" => {
            let source = payload
                .get("source")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.source is required"))?;
            Ok(serde_json::to_value(index_code_spans(source))?)
        }
        "carbon_paper_apply" => {
            let source = payload
                .get("source")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.source is required"))?;
            let patch = payload
                .get("patch")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.patch is required"))?;
            let res = apply_carbon_paper_patch(source, patch).map_err(invalid_params)?;
            Ok(serde_json::to_value(res)?)
        }
        "rosetta_reduce" => {
            let memos: Vec<RosettaMemo> = serde_json::from_value(
                payload.get("memos").cloned().unwrap_or_else(|| json!([])),
            )
            .map_err(|e| invalid_params(format!("invalid payload.memos: {e}")))?;
            let ops = payload
                .get("ops")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.ops is required"))?;
            Ok(serde_json::to_value(reduce_rosetta_ops(&memos, ops))?)
        }
        "checkmate_probe" => {
            let arr = payload
                .get("probes")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 6)
                .ok_or_else(|| {
                    invalid_params("payload.probes must be a 6-element array of 'pending'|'0'|'1'|'none'")
                })?;
            let mut states = [ProbeState::Pending; 6];
            for (i, v) in arr.iter().enumerate() {
                states[i] = match v.as_str().unwrap_or("pending").to_ascii_lowercase().as_str() {
                    "0" | "bit0" => ProbeState::Bit0,
                    "1" | "bit1" => ProbeState::Bit1,
                    "none" | "abstain" => ProbeState::None,
                    _ => ProbeState::Pending,
                };
            }
            let tbl = CheckmateTable::global();
            let winner = tbl.irrevocable_winner(&states);
            Ok(json!({
                "irrevocable_winner": winner,
                "winner_letter": winner.map(|w| ["A", "B", "C", "D"][(w as usize).min(3)]),
                "can_cancel_remaining": winner.is_some() && states.iter().any(|&p| p == ProbeState::Pending),
                "table_states": 4096
            }))
        }
        "asymptote_compile" => {
            let ir: RecurrenceIr = serde_json::from_value(payload)
                .map_err(|e| invalid_params(format!("invalid RecurrenceIr payload: {e}")))?;
            Ok(serde_json::to_value(compile_recurrence_ir(&ir))?)
        }
        "grain_laser_check" => {
            #[derive(serde::Deserialize)]
            struct GrainTbl {
                table: String,
                join_key: String,
                total_rows: usize,
                distinct_keys: usize,
            }
            let tables: Vec<GrainTbl> = serde_json::from_value(
                payload.get("tables").cloned().unwrap_or_else(|| json!([])),
            )
            .map_err(|e| invalid_params(format!("invalid payload.tables: {e}")))?;
            let sql = payload.get("sql").and_then(|v| v.as_str()).unwrap_or("");
            let tuples: Vec<(&str, &str, usize, usize)> = tables
                .iter()
                .map(|t| (t.table.as_str(), t.join_key.as_str(), t.total_rows, t.distinct_keys))
                .collect();
            let prof = profile_table_grains(&tuples);
            let hazard = (!sql.is_empty()).then(|| detect_sql_fanout_hazard(sql, &prof)).flatten();
            Ok(json!({
                "profile": prof,
                "fanout_hazard": hazard
            }))
        }
        "lazy_materialize" => {
            let raw = payload
                .get("raw")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.raw (string) is required"))?;
            let (hid, fmt, records, raw_bytes, summary) = mcp_sessions()
                .with_session_mut(session_id, |s| {
                    let h = s.handles.ingest(raw);
                    (
                        h.handle_id.clone(),
                        h.format.as_str().to_string(),
                        h.record_count,
                        h.raw_bytes,
                        h.summary_text.clone(),
                    )
                })
                .await;
            Ok(json!({
                "session_id": session_id,
                "handle_id": hid,
                "format": fmt,
                "record_count": records,
                "raw_bytes": raw_bytes,
                "summary": summary
            }))
        }
        "lazy_query" => {
            let q: crate::pipeline::lazy_handle::HandleQuery = serde_json::from_value(payload)
                .map_err(|e| invalid_params(format!("invalid HandleQuery payload: {e}")))?;
            let res = mcp_sessions().query_lazy_handle(session_id, &q).await;
            Ok(serde_json::to_value(res)?)
        }
        "forced_slot_compile" => {
            let rf = payload
                .get("response_format")
                .ok_or_else(|| invalid_params("payload.response_format is required"))?;
            let plan = crate::pipeline::forced_slot::compile_forced_slot_plan(rf);
            Ok(json!({ "eligible": plan.is_some(), "plan": plan }))
        }
        "forced_slot_reconstruct" => {
            let plan: crate::pipeline::forced_slot::ForcedSlotPlan = serde_json::from_value(
                payload
                    .get("plan")
                    .cloned()
                    .ok_or_else(|| invalid_params("payload.plan is required"))?,
            )
            .map_err(|e| invalid_params(format!("invalid ForcedSlotPlan: {e}")))?;
            let raw = payload
                .get("raw")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.raw is required"))?;
            Ok(serde_json::to_value(
                crate::pipeline::forced_slot::reconstruct_forced_slot_json(&plan, raw),
            )?)
        }
        "diode_seal" => {
            let text = payload
                .get("text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.text is required"))?;
            let (sealed, count) = mcp_sessions()
                .with_session_mut(session_id, |s| s.guard.diode.seal_text(text))
                .await;
            Ok(json!({ "session_id": session_id, "sealed_text": sealed, "secrets_sealed": count }))
        }
        "delegation_intersect" => {
            let chain: Vec<Vec<String>> = serde_json::from_value(
                payload
                    .get("chain")
                    .cloned()
                    .ok_or_else(|| invalid_params("payload.chain (array of string arrays) is required"))?,
            )
            .map_err(|e| invalid_params(format!("invalid payload.chain: {e}")))?;
            let eff = mcp_sessions()
                .with_session_mut(session_id, |s| {
                    s.guard.delegation.set_chain(chain);
                    s.guard.delegation.effective_capabilities()
                })
                .await;
            Ok(json!({ "session_id": session_id, "effective_capabilities": eff }))
        }
        "budget_reserve" => {
            let auth = payload.get("authorized_cents").and_then(|v| v.as_u64());
            let op_id = payload
                .get("op_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.op_id is required"))?;
            let cents = payload
                .get("cents")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| invalid_params("payload.cents is required"))?;
            let res = mcp_sessions()
                .with_session_mut(session_id, |s| {
                    if let Some(a) = auth {
                        s.guard.budget.set_authorized_cents(a);
                    }
                    s.guard.budget.reserve(op_id, cents)
                })
                .await;
            match res {
                Ok((_, rem)) => Ok(json!({ "ok": true, "session_id": session_id, "remaining_cents": rem })),
                Err(e) => Ok(json!({ "ok": false, "session_id": session_id, "error": e })),
            }
        }
        "commit_check" => {
            let tool_name = payload
                .get("tool_name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.tool_name is required"))?;
            let tool_args = payload.get("args").cloned().unwrap_or_else(|| json!({}));
            let outcome = mcp_sessions()
                .with_session_mut(session_id, |s| s.guard.commits.check_or_record(tool_name, &tool_args))
                .await;
            Ok(json!({ "session_id": session_id, "outcome": outcome }))
        }
        "type_ripple_scan" => {
            let text = payload
                .get("text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.text is required"))?;
            Ok(serde_json::to_value(
                crate::pipeline::type_ripple::analyze_type_ripple(text),
            )?)
        }
        "interval_scissors" | "locale_tomography" | "penny_polytope" => {
            crate::pipeline::exact_ops::dispatch_exact_operator(action, &payload)
                .map_err(invalid_params)
        }
        "equation_salvage" => {
            let finish_reason = payload
                .get("finish_reason")
                .and_then(|v| v.as_str())
                .unwrap_or("length");
            let reasoning = payload.get("reasoning").and_then(|v| v.as_str());
            let content = payload
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let force_extract = payload
                .get("force_extract")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Ok(serde_json::to_value(
                crate::pipeline::equation_salvage::salvage_equations_from_trace(
                    finish_reason,
                    reasoning,
                    content,
                    force_extract,
                ),
            )?)
        }
        "provenance_verify" => {
            let source_text = payload
                .get("source_text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.source_text is required"))?;
            let response = payload
                .get("response")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.response is required"))?;
            let target_entity = payload.get("target_entity").and_then(|v| v.as_str());
            Ok(serde_json::to_value(
                crate::pipeline::provenance_lock::verify_provenance(
                    source_text,
                    target_entity,
                    response,
                ),
            )?)
        }
        "ddmin_minimize_patch" => {
            let req: crate::pipeline::patch_minimizer::PatchMinimizeRequest =
                serde_json::from_value(payload)
                    .map_err(|e| invalid_params(format!("invalid ddmin_minimize_patch payload: {e}")))?;
            Ok(serde_json::to_value(
                crate::pipeline::patch_minimizer::minimize_patch_declarative(&req),
            )?)
        }
        "workflow_reachability" => {
            let mode = payload
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("check");
            if mode == "configure" {
                let init = payload
                    .get("initial_state")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| invalid_params("payload.initial_state is required"))?
                    .to_string();
                let goals: Vec<String> = serde_json::from_value(
                    payload.get("goal_states").cloned().unwrap_or(Value::Array(vec![])),
                )
                .map_err(|e| invalid_params(format!("invalid goal_states: {e}")))?;
                let trans: Vec<crate::pipeline::agent_guard::WorkflowTransition> =
                    serde_json::from_value(
                        payload.get("transitions").cloned().unwrap_or(Value::Array(vec![])),
                    )
                    .map_err(|e| invalid_params(format!("invalid transitions: {e}")))?;
                let res = mcp_sessions()
                    .with_session_mut(session_id, |sess| {
                        sess.guard.workflow.configure(init.clone(), goals, trans);
                        json!({
                            "ok": true,
                            "session_id": session_id,
                            "current_state": sess.guard.workflow.current_state,
                            "safe_actions": sess.guard.workflow.safe_actions_from(&init),
                        })
                    })
                    .await;
                Ok(res)
            } else {
                let action_name = payload
                    .get("tool_name")
                    .or_else(|| payload.get("action_name"))
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| invalid_params("payload.tool_name is required"))?;
                let dec = mcp_sessions()
                    .with_session_mut(session_id, |sess| {
                        sess.guard.workflow.check_action(action_name)
                    })
                    .await;
                Ok(serde_json::to_value(dec)?)
            }
        }
        "formal_verify" => {
            let verifier = payload
                .get("verifier")
                .and_then(|v| v.as_str())
                .ok_or_else(|| invalid_params("payload.verifier is required"))?;
            let inner = payload.get("args").unwrap_or(&payload);
            let res = crate::pipeline::formal_verifiers::dispatch_formal_verifier(verifier, inner)
                .map_err(invalid_params)?;
            Ok(serde_json::to_value(res)?)
        }
        _ => Err(invalid_params(format!("unknown pipeline action '{action}'"))),
    }
}

/// Read-only relative-path triage of a local research repo so the agent immediately sees
/// (a) engine/GPU speed-climb files to keep upstream vs. (b) custom research scripts/logs
/// worth reading to translate into declarative `strategy.yaml` DAGs.
/// Never returns absolute host paths.
fn classify_local_repo_files(root: &Path) -> (Vec<String>, Vec<String>, usize) {
    let mut speed_climb = Vec::new();
    let mut research_files = Vec::new();
    let mut walked = 0usize;
    let mut stack: Vec<(PathBuf, usize)> = vec![(root.to_path_buf(), 0)];
    const MAX_FILES: usize = 400;
    const MAX_DEPTH: usize = 4;
    let Ok(canon_root) = std::fs::canonicalize(root) else {
        return (speed_climb, research_files, walked);
    };

    while let Some((dir, depth)) = stack.pop() {
        if walked >= MAX_FILES || depth > MAX_DEPTH {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|x| x.path())).collect();
        children.sort();
        for p in children {
            if walked >= MAX_FILES {
                break;
            }
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_lowercase();
            // Links and junctions could lead outside the chosen repo root: never follow them.
            if crate::scout::is_symlink(&p) || !crate::scout::is_inside_root(&canon_root, &p) {
                continue;
            }
            if p.is_dir() {
                if matches!(
                    name.as_str(),
                    ".git"
                        | "target"
                        | "node_modules"
                        | ".venv"
                        | "venv"
                        | "__pycache__"
                        | "dist"
                        | "build"
                        | ".next"
                        | ".pytest_cache"
                ) || name.starts_with('.')
                {
                    continue;
                }
                stack.push((p, depth + 1));
                continue;
            }
            walked += 1;
            let rel = p
                .strip_prefix(root)
                .ok()
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|| name.clone());
            let rel_low = rel.to_lowercase();
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_lowercase();

            let is_speed_climb = matches!(ext.as_str(), "cu" | "cuh" | "ptx" | "zig" | "patch" | "cpp" | "c")
                || rel_low.contains("kernel")
                || rel_low.contains("speed_climb")
                || rel_low.contains("speed-climb")
                || rel_low.contains("climb_bench")
                || rel_low.contains("roofline")
                || rel_low.contains("quantize")
                || rel_low.contains("exl3")
                || rel_low.contains("nvfp4")
                || rel_low.contains("mxfp")
                || rel_low.contains("cudagraph")
                || rel_low.contains("sm120")
                || rel_low.contains("sm121")
                || rel_low.contains("dsmem")
                || rel_low.contains("triton");

            let is_research_script = matches!(ext.as_str(), "py" | "ipynb" | "md" | "yaml" | "yml" | "json")
                && (rel_low.starts_with("writeups/")
                    || rel_low.starts_with("reports/")
                    || rel_low.starts_with("notes/")
                    || rel_low.starts_with("experiments/")
                    || rel_low.contains("/exp0")
                    || rel_low.contains("/exp1")
                    || rel_low.contains("/exp2")
                    || rel_low.contains("experiments.json")
                    || rel_low.contains("eval")
                    || rel_low.contains("bench")
                    || rel_low.contains("experiment")
                    || rel_low.contains("wave")
                    || rel_low.contains("strategy")
                    || rel_low.contains("prompt")
                    || rel_low.contains("aime")
                    || rel_low.contains("gpqa")
                    || rel_low.contains("lcb")
                    || rel_low.contains("bfcl")
                    || rel_low.contains("sycoph")
                    || rel_low.contains("ablat")
                    || rel_low.contains("result")
                    || rel_low.contains("report")
                    || rel_low.contains("notebook")
                    || name == "readme.md");

            if is_speed_climb {
                if speed_climb.len() < 60 {
                    speed_climb.push(rel);
                }
            } else if is_research_script && research_files.len() < 60 {
                research_files.push(rel);
            }
        }
    }

    speed_climb.sort();
    research_files.sort();
    (speed_climb, research_files, walked)
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn rpc(line: &str) -> Option<Value> {
        respond_to_line(Path::new(env!("CARGO_MANIFEST_DIR")), line).await
    }

    #[test]
    fn inventory_is_fifteen_tools_and_two_prompts() {
        let tools = tool_names();
        assert_eq!(tools.len(), 15, "{tools:?}");
        assert!(tools.contains(&"localdyno_import_repo".to_string()));
        assert!(tools.contains(&"localdyno_pipeline_session".to_string()));
        assert_eq!(prompt_names(), ["onboard_researcher", "import_research_repo"]);
        let agents = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("AGENTS.md")).unwrap();
        for name in tools.iter().chain(&prompt_names()) {
            assert!(agents.contains(&format!("`{name}`")), "AGENTS.md is missing {name}");
        }
    }

    #[tokio::test]
    async fn json_rpc_errors_use_standard_codes() {
        let parse = rpc("{not json").await.unwrap();
        assert_eq!(parse["error"]["code"], PARSE_ERROR);
        assert_eq!(parse["id"], Value::Null);

        let no_method = rpc(r#"{"jsonrpc":"2.0","id":1}"#).await.unwrap();
        assert_eq!(no_method["error"]["code"], INVALID_REQUEST);

        for bad in [
            r#"{"id":6,"method":"ping"}"#,
            r#"{"jsonrpc":"1.0","id":7,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":{"x":1},"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":[1],"method":"ping"}"#,
            r#"[1,2]"#,
        ] {
            let resp = rpc(bad).await.unwrap();
            assert_eq!(resp["error"]["code"], INVALID_REQUEST, "{bad} -> {resp}");
            assert!(resp["id"].is_number() || resp["id"].is_null(), "{resp}");
        }

        let unknown = rpc(r#"{"jsonrpc":"2.0","id":2,"method":"no/such"}"#).await.unwrap();
        assert_eq!(unknown["error"]["code"], METHOD_NOT_FOUND);
        assert_eq!(unknown["id"], 2);

        let bad_tool =
            rpc(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"nope"}}"#).await.unwrap();
        assert_eq!(bad_tool["error"]["code"], INVALID_PARAMS);

        let missing = rpc(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"localdyno_reproduce_champion","arguments":{}}}"#,
        )
        .await
        .unwrap();
        assert_eq!(missing["error"]["code"], INVALID_PARAMS, "{missing}");

        for tool in ["localdyno_zombie_sweep", "localdyno_stack_sweep"] {
            for domain in [None, Some("not_a_domain")] {
                let mut arguments = json!({ "endpoint": "http://127.0.0.1:9/v1" });
                if let Some(d) = domain {
                    arguments["domain"] = json!(d);
                }
                let line = json!({
                    "jsonrpc": "2.0", "id": 8, "method": "tools/call",
                    "params": { "name": tool, "arguments": arguments }
                })
                .to_string();
                let resp = rpc(&line).await.unwrap();
                assert_eq!(resp["error"]["code"], INVALID_PARAMS, "{tool} {domain:?} -> {resp}");
            }
        }

        assert!(rpc(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).await.is_none());
        let ok = rpc(r#"{"jsonrpc":"2.0","id":5,"method":"ping"}"#).await.unwrap();
        assert_eq!(ok["result"], json!({}));
    }

    #[tokio::test]
    async fn mcp_initialize_and_tools_list_work() {
        let root = Path::new(".");
        let init = handle_mcp_request(root, "initialize", &json!({})).await.unwrap();
        assert_eq!(init["serverInfo"]["name"], "localdyno");
        assert!(init["capabilities"]["prompts"].is_object());
        let instr = init["instructions"].as_str().unwrap_or("");
        assert!(
            instr.contains("localdyno_import_repo"),
            "initialize instructions must guide first-connect repo import onboarding"
        );
        let list = handle_mcp_request(root, "tools/list", &json!({})).await.unwrap();
        assert_eq!(list["tools"].as_array().unwrap().len(), 15);

        let prompts = handle_mcp_request(root, "prompts/list", &json!({})).await.unwrap();
        let prompt_names: Vec<&str> = prompts["prompts"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|p| p["name"].as_str())
            .collect();
        assert!(prompt_names.contains(&"onboard_researcher"));
        assert!(prompt_names.contains(&"import_research_repo"));

        let rendered = handle_mcp_request(
            root,
            "prompts/get",
            &json!({ "name": "import_research_repo", "arguments": { "target": "alice/my-ai-lab" } }),
        )
        .await
        .unwrap();
        let msg = rendered["messages"][0]["content"]["text"].as_str().unwrap();
        assert!(msg.contains("alice/my-ai-lab"));
        assert!(msg.contains("localdyno_import_repo"));
    }

    #[tokio::test]
    async fn import_repo_triages_portable_kills_and_speed_climbs() {
        let tmp = std::env::temp_dir().join(format!(
            "localdyno_import_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("kernels")).unwrap();
        std::fs::create_dir_all(tmp.join("experiments")).unwrap();
        std::fs::write(
            tmp.join("README.md"),
            "# My Lab\n\n| Experiment | Result |\n|---|---|\n\
             | Fresh-KV Reverse-Check Prompt on AIME | +14.0pp (72.0% -> 86.0%) |\n\
             | Repeated Same-Context Nagging on GPQA | -6.0pp HONEST KILL |\n",
        )
        .unwrap();
        std::fs::write(tmp.join("kernels").join("nvfp4_experts.cu"), "// cuda kernel\n").unwrap();
        std::fs::write(tmp.join("experiments").join("eval_aime_reverse.py"), "# py eval\n").unwrap();

        let out = handle_mcp_request(
            Path::new("."),
            "tools/call",
            &json!({
                "name": "localdyno_import_repo",
                "arguments": { "path": tmp.to_string_lossy(), "submitter_github": "alice" }
            }),
        )
        .await
        .unwrap();
        let _ = std::fs::remove_dir_all(&tmp);

        let text = out["content"][0]["text"].as_str().expect("tool result text");
        let parsed: Value = serde_json::from_str(text).unwrap();
        let speed_files: Vec<&str> = parsed["bucket_3_engine_speed_climbs"]["detected_files"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(
            speed_files.contains(&"kernels/nvfp4_experts.cu"),
            "CUDA kernel should land in Bucket 3: {speed_files:?}"
        );
        let research_files: Vec<&str> = parsed["unparsed_research_files"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(
            research_files.contains(&"experiments/eval_aime_reverse.py"),
            "custom eval script should be surfaced for agent translation: {research_files:?}"
        );
        assert!(
            !text.contains(&tmp.to_string_lossy().to_string()),
            "import report must never leak absolute host paths"
        );
    }

    #[tokio::test]
    async fn rig_and_stack_probes_every_rig_in_the_rigs_array() {
        let out = handle_mcp_request(
            Path::new("."),
            "tools/call",
            &json!({
                "name": "localdyno_rig_and_stack",
                "arguments": { "upstream": "mock", "rigs": ["spark-1=mock", "spark-2=mock"] }
            }),
        )
        .await
        .unwrap();
        let text = out["content"][0]["text"].as_str().expect("tool result text");
        let rig = &serde_json::from_str::<Value>(text).unwrap()["rig"];
        assert_eq!(rig["total_rig_count"], 3);
        assert_eq!(rig["connected_rig_count"], 3);
        assert_eq!(rig["multi_rig_active"], true);
        assert_eq!(rig["rigs"][2]["label"], "spark-2");
        assert_eq!(rig["rigs"][2]["active_model"], "Inkling-2-Mini-Mock");
        assert_eq!(rig["connected_families"], json!(["inkling", "qwen"]));
    }
}
