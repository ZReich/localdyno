use crate::composer::compose_model_stack;
use crate::frontier::{build_agent_missions, render_wild_ideation_prompt};
use crate::lab::{
    run_bounty_crunch_opts, run_reproduce, run_stack_sweep, run_zombie_sweep, CrunchOptions, LabConfig,
    DEFAULT_LAB_MAX_TOKENS,
};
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
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        // JSON-RPC notifications have no `id` and expect no reply
        if id.is_none() {
            continue;
        }

        let resp = match handle_mcp_request(registry_root, method, &params).await {
            Ok(result) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            }),
            Err(err) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {
                    "code": -32603,
                    "message": err.to_string()
                }
            }),
        };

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
                "resources": {}
            },
            "serverInfo": {
                "name": "localdyno",
                "version": env!("CARGO_PKG_VERSION")
            },
            "instructions": "LocalDyno MCP server for community-verified local AI strategies, O(1) Champion slots, 5-layer cross-check audits, paired A-vs-B reproductions, Zombie-Synergy sweeps, and PR submissions. Always prefer structured tool calls over scraping HTML."
        })),

        "ping" => Ok(json!({})),

        "tools/list" => Ok(json!({ "tools": tool_definitions() })),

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
                Err(anyhow::anyhow!("unknown resource uri '{uri}'"))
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

        _ => Err(anyhow::anyhow!("unsupported MCP method '{method}'")),
    }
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
        }
    ])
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
                api_key: None,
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
                .ok_or_else(|| anyhow::anyhow!("missing required parameter 'endpoint'"))?;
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
                .ok_or_else(|| anyhow::anyhow!("missing required parameter 'endpoint'"))?;
            let dom_str = args
                .get("domain")
                .and_then(|v| v.as_str())
                .unwrap_or("science_mcq");
            let dom = parse_domain(dom_str).unwrap_or(TaskDomain::ScienceMcq);
            let cfg = LabConfig {
                endpoint: endpoint.to_string(),
                model: args.get("model").and_then(|v| v.as_str()).map(String::from),
                secondary_endpoint: None,
                secondary_model: None,
                api_key: None,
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
                .ok_or_else(|| anyhow::anyhow!("missing required parameter 'endpoint'"))?;
            let dom_str = args
                .get("domain")
                .and_then(|v| v.as_str())
                .unwrap_or("science_mcq");
            let dom = parse_domain(dom_str).unwrap_or(TaskDomain::ScienceMcq);
            let cfg = LabConfig {
                endpoint: endpoint.to_string(),
                model: args.get("model").and_then(|v| v.as_str()).map(String::from),
                secondary_endpoint: None,
                secondary_model: None,
                api_key: None,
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
                .ok_or_else(|| anyhow::anyhow!("missing required parameter 'endpoint'"))?;
            let dom = args
                .get("domain")
                .and_then(|v| v.as_str())
                .and_then(parse_domain);
            let max_duration_secs = match args.get("hours").filter(|v| !v.is_null()) {
                None => None,
                Some(v) => match v.as_f64() {
                    Some(h) if h.is_finite() && h > 0.0 => Some(((h * 3600.0).ceil() as u64).max(1)),
                    _ => return Err(anyhow::anyhow!("'hours' must be a number greater than 0")),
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

        _ => Err(anyhow::anyhow!("unknown MCP tool '{name}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mcp_initialize_and_tools_list_work() {
        let root = Path::new(".");
        let init = handle_mcp_request(root, "initialize", &json!({})).await.unwrap();
        assert_eq!(init["serverInfo"]["name"], "localdyno");
        let list = handle_mcp_request(root, "tools/list", &json!({})).await.unwrap();
        assert_eq!(list["tools"].as_array().unwrap().len(), 13);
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
