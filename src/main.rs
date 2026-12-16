use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use localdyno::composer::compose_model_stack;
use localdyno::frontier::{build_agent_missions, render_wild_ideation_prompt};
use localdyno::lab::{
    run_bounty_crunch, run_bounty_crunch_opts, run_reproduce, run_reproduce_opts, run_stack_sweep,
    run_stack_sweep_opts, run_zombie_sweep, CrunchOptions, LabConfig, DEFAULT_LAB_MAX_TOKENS,
};
use localdyno::mcp::{handle_mcp_request, run_mcp_stdio};
use localdyno::mock_server::{
    start_mock_openai_server, DELAY_CHUNK_GAP, DELAY_CHUNK_MARKER, TOOL_CALL_MARKER,
};
use localdyno::openai::{UpstreamClient, UpstreamEndpoint};
use localdyno::upstreams::{build_upstream_endpoints, rig_roster, RigArgs};
use localdyno::proxy::{
    build_router, is_loopback_bind, parse_admin_token, parse_cors_origin, parse_domain, parse_tier, serve_proxy, ProxyState,
};
use localdyno::registry::{validate_and_load, write_hub_index};
use localdyno::rig::{
    build_rig_snapshot_with_profile, detect_local_hardware, is_gpu_idle_for_crunch,
};
use localdyno::schema::{ComputeTier, GoalProfile, TaskDomain};
use localdyno::share::{card_for_target, signed_delta};
use localdyno::sse::{probe_sse_timing, tool_calls_from_sse};
use localdyno::sync::{
    execute_batch_dir_submit, execute_cli_submit, run_pr_gatekeeper_check, sync_registry,
};
use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(
    name = "localdyno",
    version,
    about = "OpenAI-compatible proxy for local LLM servers that trims prompts, checks tool calls, and runs paired A/B tests"
)]
struct Cli {
    /// Path to LocalDyno repository root (containing registry/, prompts/, docs/)
    #[arg(long, global = true, default_value = ".")]
    registry: PathBuf,

    /// Emit pure machine-readable JSON to stdout (ideal for AI agents: Claude Code, OMP, Pi, Antigravity, Codex, OpenCode)
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Start the drop-in OpenAI-compatible LocalDyno Smart Inference Proxy
    Serve {
        /// Primary OpenAI-compatible upstream: URL or LABEL=URL (e.g. http://127.0.0.1:8890/v1 or server-1=http://127.0.0.1:8890/v1)
        #[arg(long)]
        upstream: String,
        /// Optional primary upstream model override
        #[arg(long)]
        model: Option<String>,
        /// Optional secondary upstream URL for dual-rig strategies (e.g. WILD-I1)
        #[arg(long)]
        secondary: Option<String>,
        /// Optional secondary model override
        #[arg(long)]
        secondary_model: Option<String>,
        /// Additional OpenAI-compatible upstream rig(s) — repeat for 2, 3, 4+ machines.
        /// Format: URL or LABEL=URL (e.g. --rig spark-1=http://127.0.0.1:8895/v1 --rig spark-2=http://127.0.0.1:8896/v1)
        #[arg(long = "rig", value_name = "[LABEL=]URL")]
        rigs: Vec<String>,
        /// Optional per-rig Bearer API key(s) — repeat per rig, or set LOCALDYNO_RIG_KEY_<LABEL> in env.
        /// Format: LABEL=KEY (e.g. --rig-key zai=sk-...)
        #[arg(long = "rig-key", value_name = "LABEL=KEY")]
        rig_keys: Vec<String>,
        /// Optional Bearer API key for the primary `--upstream` only
        #[arg(long)]
        api_key: Option<String>,
        /// Also send `--api-key` to `--secondary` and every `--rig` (off by default)
        #[arg(long, default_value_t = false)]
        share_api_key: bool,
        /// Bind address for LocalDyno proxy
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: String,
        /// Require this token (Authorization: Bearer <token> or X-Dyno-Admin-Token) on admin routes:
        /// POST /dyno/crunch, /dyno/sync, /dyno/override, /dyno/test and GET /dyno/events
        #[arg(long)]
        admin_token: Option<String>,
        /// Allow cross-origin browser access from exactly this origin (e.g. http://localhost:5173).
        /// Omit to keep the proxy same-origin only.
        #[arg(long)]
        cors_origin: Option<String>,
        /// Let `POST /dyno/sync` pull from a caller-supplied hub_url instead of only --hub-url
        #[arg(long, default_value_t = false)]
        allow_custom_sync_url: bool,
        /// Goal profile tune (balanced [default] | max-iq | fast-agent | coding-agent | low-vram)
        #[arg(long, default_value = "balanced")]
        profile: String,
        /// Optional default strategy ID when request has no domain/strategy header
        #[arg(long)]
        default_strategy: Option<String>,
        /// Optional compute tier override (defaults to active --profile tier: single_low | two_to_three_x | multi_call_heavy | dual_rig)
        #[arg(long)]
        default_tier: Option<String>,
        /// Optional remote GitHub/HTTP hub URL for live Champion syncing (e.g. https://raw.githubusercontent.com/ZReich/localdyno/main)
        #[arg(long)]
        hub_url: Option<String>,
        /// Optional background auto-sync interval in seconds (0 = manual / POST /dyno/sync only)
        #[arg(long, default_value_t = 0)]
        auto_sync_secs: u64,
        /// Opt-in idle GPU Auto-Cruncher: when the proxy is idle, automatically tests untested stack/repro/zombie bounties
        /// and yields immediately when live user traffic arrives!
        #[arg(long, default_value_t = false)]
        auto_crunch: bool,
        /// Seconds of proxy inactivity required before `--auto-crunch` starts a background bounty job
        #[arg(long, default_value_t = 60)]
        crunch_idle_secs: u64,
        /// Maximum bounty jobs per `--auto-crunch` idle sweep cycle
        #[arg(long, default_value_t = 2)]
        crunch_max_jobs: usize,
        /// GitHub handle to credit on auto-crunched PR-ready receipts
        #[arg(long, default_value = "community")]
        crunch_github: String,
        /// Optional local state directory for persistent Lifetime Token Odometer
        /// (defaults to $LOCALDYNO_STATE_DIR or ~/.localdyno; never written inside the git repo)
        #[arg(long)]
        state_dir: Option<PathBuf>,
        /// Automatically open the LocalDyno Hub UI (docs/index.html) in your default browser on startup
        #[arg(long, default_value_t = false)]
        open: bool,
        /// Enable the 4-stage Chained Multi-Stage Pipeline automatically for VerifiedSafe orthogonal stages
        /// (Stage 1 Prefix Layout -> Stage 2 Memory/Phantom Ledger -> Stage 3 Decode/Checkmate -> Stage 4 Compilers/Guard)
        #[arg(long, default_value_t = false)]
        chain: bool,
        /// Disable ALL host Python subprocess execution across BLOCK9-R29 swap offload, BLOCK9-R32
        /// prompt-assert repair, /dyno/verify/formal assert_gate, and DAG op: sandbox_exec.
        /// Recommended when fronting interactive coding agents on untrusted repositories.
        /// Also enabled when env var LOCALDYNO_NO_PYTHON_SANDBOX=1 is set.
        #[arg(long = "no-python-sandbox", default_value_t = false)]
        no_python_sandbox: bool,
        /// Opt-in server-wide reasoning_effort override (`low`, `medium`, or `high`) on non-empty
        /// `tools[]` turns (`tool_choice != "none"`), overriding harness defaults such as `omp`'s
        /// built-in `"high"` (skipped on `X-Dyno-Bypass: 1`, `X-Dyno-Effort-Throttle: 0`, or
        /// explicitly disabled thinking). Also configurable via LOCALDYNO_FORCE_EFFORT.
        #[arg(long = "force-effort", value_name = "LEVEL")]
        force_effort: Option<String>,
        /// Escalate `reasoning_effort` to `"high"` on the turn immediately following a failed
        /// test/build command AFTER a prior file edit (100% KV-safe, zero extra calls; default ON
        /// when `--force-effort low` is active, or opt-in with standard `--profile fast-agent`).
        #[arg(long = "escalate-on-fail", default_value_t = false)]
        escalate_on_fail: bool,
        /// Disable the automatic failed-test escalation that is otherwise default ON alongside
        /// `--force-effort low`.
        #[arg(long = "no-escalate-on-fail", default_value_t = false)]
        no_escalate_on_fail: bool,
        /// Fail fast at startup if any attached cloud endpoint (e.g. api.z.ai, openrouter.ai,
        /// api.deepseek.com) or the primary upstream is missing an API key.
        /// Also enabled via LOCALDYNO_REQUIRE_KEY=1.
        #[arg(long = "require-key", default_value_t = false)]
        require_key: bool,
        /// Comma-separated OpenRouter provider preference order (e.g. `DeepSeek,DeepInfra,Fireworks`).
        /// Injected ONLY on `openrouter.ai` requests when caller omitted `"provider"`.
        /// Also configurable via LOCALDYNO_PROVIDER_ORDER.
        #[arg(long = "provider-order", value_name = "PROVIDERS")]
        provider_order: Option<String>,
        /// Comma-separated OpenRouter provider quantizations (e.g. `fp8,bf16`).
        /// Injected ONLY on `openrouter.ai` requests when caller omitted `"provider"`.
        /// Also configurable via LOCALDYNO_PROVIDER_QUANTIZATIONS.
        #[arg(long = "provider-quantizations", value_name = "QUANTS")]
        provider_quantizations: Option<String>,
        /// Raw JSON object for OpenRouter's `provider` routing preferences (e.g.
        /// `'{"order":["DeepSeek","DeepInfra"],"quantizations":["fp8","bf16"],"allow_fallbacks":true}'`).
        /// Also configurable via LOCALDYNO_OPENROUTER_PROVIDER_JSON.
        #[arg(long = "openrouter-provider-json", value_name = "JSON")]
        openrouter_provider_json: Option<String>,
        /// Maximum in-memory events retained by `GET /dyno/events` (default 512, max 10000).
        #[arg(long = "events-cap", default_value_t = localdyno::proxy::DEFAULT_EVENTS_CAP)]
        events_cap: usize,
        /// Append every live route event as JSONL to `<state-dir>/events.jsonl` (auto-enabled
        /// whenever `--state-dir` is passed; rotated at 50 MiB).
        #[arg(long = "events-log", default_value_t = false)]
        events_log: bool,
    },

    /// Sync and validate the latest verified Champions from a remote hub URL or local git pull
    Sync {
        /// Optional remote hub base URL (omit to re-validate local registry/)
        #[arg(long)]
        hub_url: Option<String>,
    },

    /// Validate, cross-check against incumbent Champions, stage into registry/, and optionally open a GitHub PR
    Submit {
        /// Path to declarative strategy.yaml (optional if submitting a reproduction receipt only)
        #[arg(long)]
        strategy: Option<PathBuf>,
        /// Path to paired receipt.json
        #[arg(long)]
        receipt: Option<PathBuf>,
        /// Batch-submit an entire folder of crunched strategies & receipts as ONE clean PR (e.g. local_runs/crunch)
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Run the 6-gate PR Readiness Checklist only — do not modify registry/ or open a PR
        #[arg(long, default_value_t = false)]
        check_only: bool,
        /// Automatically create a git branch, commit, and open a PR via `gh pr create`
        #[arg(long)]
        open_pr: bool,
    },

    /// List prioritized untested research bounties (Untested Stacks, Needs Reproduction, Untested Zombies)
    Bounties {
        /// Optional domain filter (science_mcq | olympiad_math | hard_coding | tool_calling | anti_sycophancy)
        #[arg(long)]
        domain: Option<String>,
    },

    /// Run automated PR Gatekeeper checks (used by GitHub Actions CI and pre-PR local checks)
    PrCheck {
        /// Optional git base ref for PR tier classification (e.g. origin/main)
        #[arg(long)]
        base: Option<String>,
    },

    /// Compose and audit the complete 5-layer stack (live proxy + engine/quant/whitebox) for a model/endpoint
    Tune {
        /// Primary upstream: URL, LABEL=URL, or mock
        #[arg(long, default_value = "mock")]
        upstream: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        secondary: Option<String>,
        #[arg(long)]
        secondary_model: Option<String>,
        /// Additional OpenAI-compatible upstream rig(s) — repeat for 2, 3, 4+ machines.
        /// Format: URL or LABEL=URL (e.g. --rig spark-1=http://127.0.0.1:8895/v1 --rig spark-2=http://127.0.0.1:8896/v1)
        #[arg(long = "rig", value_name = "[LABEL=]URL")]
        rigs: Vec<String>,
        /// Goal profile tune (balanced [default] | max-iq | fast-agent | coding-agent | low-vram)
        #[arg(long, default_value = "balanced")]
        profile: String,
    },

    /// Validate all strategy YAML manifests, JSON receipts, McNemar stats, and privacy gates
    Validate {
        /// Fail with non-zero exit if any warning is encountered
        #[arg(long)]
        strict: bool,
    },

    /// Build docs/data/hub.json from registry/ strategies, receipts, and legacy catalog
    BuildIndex {
        /// CI check mode: verify docs/data/hub.json matches current registry without drift
        #[arg(long)]
        check: bool,
    },

    /// Print the O(1) 4-Axis King-of-the-Hill Champion dispatch table (optionally filtered by --profile)
    Slots {
        /// Optional Goal Profile view (balanced | max-iq | fast-agent | coding-agent | low-vram)
        #[arg(long)]
        profile: Option<String>,
    },

    /// Prioritized, prompt-injection-safe Agent Mission Queue tailored to your model, GPU, and Goal Profile
    Missions {
        /// Goal profile (balanced [default] | max-iq | fast-agent | coding-agent | low-vram)
        #[arg(long, default_value = "balanced")]
        profile: String,
        /// Optional local model ID to prioritize missing baselines & cross-LLM transfer receipts
        #[arg(long)]
        model: Option<String>,
        /// Optional task domain filter
        #[arg(long)]
        domain: Option<String>,
        /// Maximum missions to display (default 12)
        #[arg(long, default_value_t = 12)]
        limit: usize,
    },

    /// Live Cross-LLM Research Frontier: Oracle Headroom, Error Correlation, Cold Slots & Contrarian Wild-Idea Prompt
    Frontier {
        /// Goal profile lens (balanced [default] | max-iq | fast-agent | coding-agent | low-vram)
        #[arg(long, default_value = "balanced")]
        profile: String,
        /// Optional task domain focus
        #[arg(long)]
        domain: Option<String>,
        /// Optional connected local model hint for tailored ideation
        #[arg(long)]
        model: Option<String>,
        /// Emit the full ready-to-paste Contrarian Wild-Ideation Cross-LLM Agent Prompt
        #[arg(long, default_value_t = false)]
        wild_prompt: bool,
    },

    /// Export a shareable SVG Dyno Card for a strategy ID or a receipt JSON file
    Share {
        /// Registered strategy ID, or a path to a receipt.json for that strategy
        target: String,
        /// Write the SVG to this path (omit to print it to stdout)
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Auto-Lab runner: reproduce Champions or hunt Kill+Kill Zombie Synergies on your local model
    Lab {
        #[command(subcommand)]
        action: LabAction,
    },

    /// Run a zero-GPU end-to-end verification against an in-process mock OpenAI SSE server
    SelfTest,

    /// Start the built-in pure-Rust MCP (Model Context Protocol) JSON-RPC 2.0 server over stdio
    Mcp,

    /// Print ready-to-paste setup snippets & prompt to connect Claude Code, OMP, Pi, Antigravity, Codex, or OpenCode
    AgentInit,

    /// Automated Community Repo & Lab-Log Scout: scan GitHub repos or local AI labs for claimed Wins & Kills
    Scout {
        /// GitHub repo slug(s) or URLs to scan (e.g. --repo ZReich/local-ai-lab --repo skytinstone/hybridquant)
        #[arg(long)]
        repo: Vec<String>,
        /// Local lab repo folder(s) to scan offline (e.g. --path ../local-ai-lab)
        #[arg(long)]
        path: Vec<PathBuf>,
        /// Scan all enabled community repos from registry/scout_watchlist.yaml
        #[arg(long, default_value_t = false)]
        watchlist: bool,
        /// Cap number of remote repos scanned in one run (0 = all)
        #[arg(long, default_value_t = 0)]
        max_repos: usize,
        /// Write quarantined leads into registry/scout_intake.json and rebuild docs/data/hub.json
        #[arg(long, default_value_t = false)]
        write: bool,
        /// Generate a starter strategy.yaml draft for a specific scouted lead ID from registry/scout_intake.json
        #[arg(long)]
        draft: Option<String>,
        /// Output directory for `--draft` strategy YAML files
        #[arg(long, default_value = "local_runs/drafts")]
        out_dir: PathBuf,
    },
}

#[derive(Subcommand, Debug)]
enum LabAction {
    /// Run paired A-vs-B Champion reproduction against your local endpoint and emit a PR-ready receipt.json
    Reproduce {
        #[arg(long)]
        endpoint: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        secondary: Option<String>,
        #[arg(long)]
        secondary_model: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        /// Bearer API key for `--secondary` only (it never inherits `--api-key` by default)
        #[arg(long)]
        secondary_api_key: Option<String>,
        /// Also send `--api-key` to `--secondary` (ignored when `--secondary-api-key` is set)
        #[arg(long, default_value_t = false)]
        share_api_key: bool,
        /// Specific strategy ID (omit to run all Champions matching --domain)
        #[arg(long)]
        strategy: Option<String>,
        /// Task domain filter (science_mcq | olympiad_math | tool_calling | anti_sycophancy | hard_coding)
        #[arg(long)]
        domain: Option<String>,
        /// Optional custom JSONL eval pack path
        #[arg(long)]
        eval_pack: Option<PathBuf>,
        #[arg(long, default_value = "OpenAI-Compatible")]
        engine: String,
        #[arg(long, default_value = "Local GPU")]
        chip: String,
        #[arg(long, default_value = "unknown")]
        quant: String,
        #[arg(long, default_value = "Community Contributor")]
        submitter_name: String,
        #[arg(long, default_value = "community")]
        submitter_github: String,
        #[arg(long)]
        submitter_x: Option<String>,
        /// Fast n<=12 viability screen only (fails fast before full eval; stamped SCREEN ONLY — NOT A RECEIPT and never writes a registry receipt)
        #[arg(long, default_value_t = false)]
        quick: bool,
        /// Per-call completion token ceiling (default 8192 for reasoning models)
        #[arg(long, default_value_t = DEFAULT_LAB_MAX_TOKENS)]
        max_tokens: u32,
        #[arg(long, default_value = "local_runs")]
        out_dir: PathBuf,
    },

    /// Systematically combine previously KILLED ideas to hunt for Zombie Synergies
    ZombieSweep {
        #[arg(long)]
        endpoint: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        /// Domain to sweep (science_mcq | olympiad_math | tool_calling | anti_sycophancy)
        #[arg(long, default_value = "science_mcq")]
        domain: String,
        #[arg(long)]
        eval_pack: Option<PathBuf>,
        /// Also test Kill + Proven pairs (in addition to Kill + Kill pairs)
        #[arg(long, default_value_t = true)]
        include_proven: bool,
        /// Stage-1 pilot sample size before futility pruning
        #[arg(long, default_value_t = 4)]
        pilot_n: usize,
        /// Maximum candidate compositions to test in this sweep
        #[arg(long, default_value_t = 12)]
        max_combos: usize,
        /// Maximum token multiplier allowed vs baseline during Stage-1 pilot
        #[arg(long, default_value_t = 3.5)]
        max_tok_ratio: f64,
        #[arg(long, default_value = "OpenAI-Compatible")]
        engine: String,
        #[arg(long, default_value = "Local GPU")]
        chip: String,
        #[arg(long, default_value = "unknown")]
        quant: String,
        #[arg(long, default_value = "Community Contributor")]
        submitter_name: String,
        #[arg(long, default_value = "community")]
        submitter_github: String,
        #[arg(long)]
        submitter_x: Option<String>,
        /// Per-call completion token ceiling (default 8192 for reasoning models)
        #[arg(long, default_value_t = DEFAULT_LAB_MAX_TOKENS)]
        max_tokens: u32,
        #[arg(long, default_value = "local_runs/zombies")]
        out_dir: PathBuf,
    },

    /// Greedy Winner-Stacker: test stacking 2..8 verified strategies head-to-head against the incumbent Champion
    StackSweep {
        #[arg(long)]
        endpoint: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, default_value = "science_mcq")]
        domain: String,
        #[arg(long)]
        eval_pack: Option<PathBuf>,
        /// Maximum number of strategies stacked together (2..8; greedy stops automatically once synergy plateaus or budget is hit)
        #[arg(long, default_value_t = 6)]
        max_depth: usize,
        #[arg(long, default_value_t = 4)]
        pilot_n: usize,
        #[arg(long, default_value_t = 4.5)]
        max_tok_ratio: f64,
        /// Maximum wall-clock latency multiplier vs baseline (0 = disabled; enforced when avg baseline >= 50ms)
        #[arg(long, default_value_t = 4.5)]
        max_wall_ratio: f64,
        #[arg(long, default_value = "OpenAI-Compatible")]
        engine: String,
        #[arg(long, default_value = "Local GPU")]
        chip: String,
        #[arg(long, default_value = "unknown")]
        quant: String,
        #[arg(long, default_value = "Community Contributor")]
        submitter_name: String,
        #[arg(long, default_value = "community")]
        submitter_github: String,
        #[arg(long)]
        submitter_x: Option<String>,
        /// Fast n<=12 viability screen only (never writes PR files to disk)
        #[arg(long, default_value_t = false)]
        quick: bool,
        /// Per-call completion token ceiling (default 8192 for reasoning models)
        #[arg(long, default_value_t = DEFAULT_LAB_MAX_TOKENS)]
        max_tokens: u32,
        #[arg(long, default_value = "local_runs/stacks")]
        out_dir: PathBuf,
    },

    /// Automatically crunch untested hub bounties (stacks, reproductions, zombies) and emit a batch PR folder
    Crunch {
        #[arg(long)]
        endpoint: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        domain: Option<String>,
        /// Optional exact bounty ID from `localdyno bounties` to crunch directly
        #[arg(long)]
        bounty_id: Option<String>,
        /// Optional custom JSONL eval pack path (defaults to domain smoke pack)
        #[arg(long)]
        eval_pack: Option<PathBuf>,
        /// Maximum number of untested bounties to crunch in this run (default 3; unlimited when
        /// `--hours` or `--until-empty` is set without an explicit `--max-jobs`)
        #[arg(long)]
        max_jobs: Option<usize>,
        /// Time budget in hours (e.g. `--hours 8` overnight, `--hours 24` all day). Stops cleanly at the limit.
        #[arg(long)]
        hours: Option<f64>,
        /// Run through every remaining uncompleted bounty until the queue is empty
        #[arg(long, default_value_t = false)]
        until_empty: bool,
        /// Ignore the crunch resume ledger and re-run bounties this model already finished
        #[arg(long, default_value_t = false)]
        no_resume: bool,
        /// Fast n<=12 viability screen only (never writes PR files to disk)
        #[arg(long, default_value_t = false)]
        quick: bool,
        /// Per-call completion token ceiling (default 8192 for reasoning models)
        #[arg(long, default_value_t = DEFAULT_LAB_MAX_TOKENS)]
        max_tokens: u32,
        #[arg(long, default_value = "OpenAI-Compatible")]
        engine: String,
        #[arg(long, default_value = "Local GPU")]
        chip: String,
        #[arg(long, default_value = "unknown")]
        quant: String,
        #[arg(long, default_value = "Community Auto-Crunch")]
        submitter_name: String,
        #[arg(long, default_value = "community")]
        submitter_github: String,
        #[arg(long)]
        submitter_x: Option<String>,
        #[arg(long, default_value = "local_runs/crunch")]
        out_dir: PathBuf,
    },

    /// Run the mandatory 8-gate Wave 2A + Wave 2B live end-to-end certification suite against an endpoint
    Certify {
        #[arg(long)]
        endpoint: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        /// Reject mock endpoints and require real live GPU execution across all 8 gates
        #[arg(long, default_value_t = false)]
        require_live: bool,
        #[arg(long, default_value = "local_runs/certification")]
        out_dir: PathBuf,
    },

    /// Inspect or prepare a paired real-codebase A-vs-B benchmark suite (smoke20 | swe-mini50 | rebench-m | tb10)
    Codebench {
        /// Suite ID (smoke20 | swe-mini50 | rebench-m | tb10)
        #[arg(long, default_value = "smoke20")]
        suite: String,
        /// LocalDyno proxy base URL (e.g. http://127.0.0.1:8080/v1)
        #[arg(long, default_value = "http://127.0.0.1:8080/v1")]
        endpoint: String,
        #[arg(long)]
        model: Option<String>,
    },
}

fn main() -> Result<()> {
    // Run the Tokio runtime on an 8 MiB thread stack so unoptimized Windows debug builds
    // (`cargo run`) never hit Windows's 1 MiB default main-thread stack ceiling.
    std::thread::Builder::new()
        .name("localdyno-main".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_stack_size(8 * 1024 * 1024)
                .build()?;
            rt.block_on(async_main())
        })
        .map_err(|e| anyhow!("failed spawning main thread: {e}"))?
        .join()
        .map_err(|_| anyhow!("localdyno main thread panicked"))?
}

async fn async_main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();
    let json_out = cli.json;

    match cli.command {
        Commands::Validate { strict } => {
            let (loaded, report) = validate_and_load(&cli.registry)?;
            let pass = report.is_ok() && (!strict || report.warnings.is_empty());
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "pass": pass,
                        "strict": strict,
                        "strategies_checked": report.strategies_checked,
                        "receipts_checked": report.receipts_checked,
                        "legacy_entries_checked": report.legacy_entries_checked,
                        "warnings": report.warnings,
                        "errors": report.errors,
                        "meta": loaded.hub.meta,
                    }))?
                );
                if !pass {
                    return Err(anyhow!(
                        "validation failed with {} errors, {} warnings",
                        report.errors.len(),
                        report.warnings.len()
                    ));
                }
            } else {
                println!(
                    "LocalDyno Validation: {} strategies, {} receipts, {} legacy entries checked",
                    report.strategies_checked, report.receipts_checked, report.legacy_entries_checked
                );
                println!(
                    "Summary: {} active Champions across {} slots | {} Verified Wins | {} Domain Splits | {} Honest Kills | {} Zombie Synergies",
                    loaded.hub.meta.active_champions,
                    loaded.hub.meta.total_slots,
                    loaded.hub.meta.verified_wins,
                    loaded.hub.meta.domain_splits,
                    loaded.hub.meta.honest_kills,
                    loaded.hub.meta.zombie_synergies
                );
                for w in &report.warnings {
                    eprintln!("  WARN: {w}");
                }
                for e in &report.errors {
                    eprintln!("  ERROR: {e}");
                }
                if !pass {
                    return Err(anyhow!(
                        "validation failed with {} errors, {} warnings",
                        report.errors.len(),
                        report.warnings.len()
                    ));
                }
                println!("PASS: all schemas, DAGs, McNemar receipts, and privacy checks are clean.");
            }
        }

        Commands::BuildIndex { check } => {
            let (loaded, report) = validate_and_load(&cli.registry)?;
            if !report.is_ok() {
                for e in &report.errors {
                    eprintln!("  ERROR: {e}");
                }
                return Err(anyhow!(
                    "cannot build index: {} validation errors",
                    report.errors.len()
                ));
            }
            let hub_path = cli.registry.join("docs").join("data").join("hub.json");
            if check {
                if !hub_path.exists() {
                    return Err(anyhow!(
                        "{} does not exist; run `localdyno build-index`",
                        hub_path.display()
                    ));
                }
                let on_disk: serde_json::Value =
                    serde_json::from_str(&fs::read_to_string(&hub_path)?)?;
                let fresh_text = serde_json::to_string_pretty(&loaded.hub)?;
                let mut fresh: serde_json::Value = serde_json::from_str(&fresh_text)?;
                // Ignore volatile `generated_at` timestamp during CI drift comparison
                if let Some(m) = fresh.get_mut("meta").and_then(|v| v.as_object_mut()) {
                    m.remove("generated_at");
                }
                let mut disk_cmp = on_disk;
                if let Some(m) = disk_cmp.get_mut("meta").and_then(|v| v.as_object_mut()) {
                    m.remove("generated_at");
                }
                if fresh != disk_cmp {
                    return Err(anyhow!(
                        "docs/data/hub.json is out of sync with registry/; run `localdyno build-index`"
                    ));
                }
                if !localdyno::registry::check_credits_models_sync(&cli.registry, &loaded.hub)? {
                    return Err(anyhow!(
                        "CREDITS.md evaluated models table is out of sync with registry/; run `localdyno build-index`"
                    ));
                }
                let pub_drifts =
                    localdyno::publication::check_publication_sync(&cli.registry, &loaded.hub)?;
                if !pub_drifts.is_empty() {
                    return Err(anyhow!("{}", pub_drifts.join("\n")));
                }
                println!(
                    "PASS: docs/data/hub.json, CREDITS.md, synced markdown blocks (README.md, docs/benchmarks.md, docs/how-it-works.md), and 4 auto-*.svg charts are in sync with registry/."
                );
            } else {
                let out = write_hub_index(&cli.registry, &loaded.hub)?;
                println!(
                    "Wrote {} ({} strategies, {} receipts, {} slots, {} legacy entries)",
                    out.display(),
                    loaded.hub.meta.total_strategies,
                    loaded.hub.meta.total_receipts,
                    loaded.hub.meta.total_slots,
                    loaded.hub.meta.legacy_catalog_count
                );
            }
        }

        Commands::Slots { profile } => {
            let (loaded, report) = validate_and_load(&cli.registry)?;
            if !report.is_ok() {
                return Err(anyhow!("registry has {} validation errors", report.errors.len()));
            }
            if let Some(ref prof_str) = profile {
                let prof = GoalProfile::parse_str(prof_str)
                    .ok_or_else(|| anyhow!("unknown profile '{prof_str}' (expected balanced | max-iq | fast-agent | coding-agent | low-vram)"))?;
                let board = loaded
                    .hub
                    .profile_boards
                    .iter()
                    .find(|b| b.profile == prof)
                    .ok_or_else(|| anyhow!("profile board missing for {prof}"))?;
                if json_out {
                    println!("{}", serde_json::to_string_pretty(board)?);
                } else {
                    println!("LocalDyno Goal Profile Board: {} ({})", board.label, board.slug);
                    println!("{}\n", board.tagline);
                    println!(
                        "{:<18} | {:<32} | {:<10} | {:>7} | {:>9} | {:>7} | {:>7}",
                        "DOMAIN", "PROFILE CHAMPION", "VS", "DELTA", "CI90 LOW", "TOKx", "WALLx"
                    );
                    println!("{}", "-".repeat(106));
                    for (dom, pick) in &board.domain_champions {
                        let wall = pick
                            .wall_ratio
                            .map(|w| format!("{w:.2}x"))
                            .unwrap_or_else(|| "—".into());
                        println!(
                            "{:<18} | {:<32} | {:<10} | {:>+6.1}pp | {:>+8.1}pp | {:>6.2}x | {:>7}",
                            dom,
                            pick.strategy_id,
                            pick.baseline_label,
                            pick.delta_pp,
                            pick.ci90_low,
                            pick.tok_ratio,
                            wall
                        );
                    }
                    if !board.unranked_missing_timing_ids.is_empty() {
                        println!(
                            "\nUnranked (missing wall_ms timing — run `localdyno missions --profile {}`): {}",
                            board.slug,
                            board.unranked_missing_timing_ids.join(", ")
                        );
                    }
                }
            } else if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "dispatch_complexity": "O(1)",
                        "meta": loaded.hub.meta,
                        "slots": loaded.hub.slots,
                        "profiles": loaded.hub.profile_boards,
                    }))?
                );
            } else {
                println!("LocalDyno O(1) King-of-the-Hill Slot Table ({} slots):\n", loaded.hub.slots.len());
                println!(
                    "{:<58} | {:<30} | {:>7} | {:>7} | {:>6}",
                    "SLOT (layer::model_class::domain::tier)", "CHAMPION", "ACC", "DELTA", "TOKx"
                );
                println!("{}", "-".repeat(120));
                for s in &loaded.hub.slots {
                    let champ = s.champion_id.as_deref().unwrap_or("(no champion)");
                    let acc = s
                        .champion_acc
                        .map(|a| format!("{:.1}%", a * 100.0))
                        .unwrap_or_else(|| "-".into());
                    let delta = s
                        .champion_delta_pp
                        .map(|d| format!("{:+.1}pp", d))
                        .unwrap_or_else(|| "-".into());
                    let tok = s
                        .champion_tok_ratio
                        .map(|t| format!("{:.2}x", t))
                        .unwrap_or_else(|| "-".into());
                    println!(
                        "{:<58} | {:<30} | {:>7} | {:>7} | {:>6}",
                        s.slot_id, champ, acc, delta, tok
                    );
                }
            }
        }

        Commands::Share { target, out } => {
            let (loaded, report) = validate_and_load(&cli.registry)?;
            if !report.is_ok() {
                return Err(anyhow!("registry has {} validation errors", report.errors.len()));
            }
            let (strategy_id, svg) = card_for_target(&loaded, &target)?;
            if let Some(path) = &out {
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent)?;
                }
                fs::write(path, &svg)?;
            }
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "strategy_id": strategy_id,
                        "svg_path": out,
                        "svg": svg,
                    }))?
                );
            } else if let Some(path) = &out {
                println!("Wrote Dyno Card for {strategy_id} -> {}", path.display());
            } else {
                print!("{svg}");
            }
        }

        Commands::Sync { hub_url } => {
            let (loaded, outcome) = sync_registry(&cli.registry, hub_url.as_deref()).await?;
            let _ = write_hub_index(&cli.registry, &loaded.hub)?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&outcome)?);
            } else {
                println!(
                    "Synced LocalDyno registry from {} -> {} strategies, {} active Champions, {} receipts ({} files refreshed)",
                    outcome.source,
                    outcome.strategies_loaded,
                    outcome.active_champions,
                    outcome.receipts_loaded,
                    outcome.updated_files
                );
            }
        }

        Commands::Submit {
            strategy,
            receipt,
            dir,
            check_only,
            open_pr,
        } => {
            let audit = if let Some(batch_dir) = dir {
                execute_batch_dir_submit(&cli.registry, &batch_dir, check_only, open_pr)?
            } else if check_only {
                let (loaded, _) = validate_and_load(&cli.registry)?;
                let s_raw = strategy.as_ref().map(fs::read_to_string).transpose()?;
                let r_raw = receipt.as_ref().map(fs::read_to_string).transpose()?;
                localdyno::sync::audit_submission(&loaded, s_raw.as_deref(), r_raw.as_deref())
            } else {
                execute_cli_submit(
                    &cli.registry,
                    strategy.as_deref(),
                    receipt.as_deref(),
                    open_pr,
                )?
            };
            if json_out {
                println!("{}", serde_json::to_string_pretty(&audit)?);
            } else {
                println!(
                    "Submission Audit: {} | PR Tier: {} | Ready to Merge: {}",
                    if audit.valid { "PASS" } else { "BLOCKED" },
                    audit.pr_tier,
                    audit.ready_to_merge
                );
                println!("PR Title: {}", audit.pr_title);
                println!("\n6-Gate PR Readiness Checklist:");
                for c in &audit.readiness_checklist {
                    println!(
                        "  [{}] {} — {}",
                        if c.passed { "PASS" } else { "FAIL" },
                        c.gate,
                        c.detail
                    );
                    if let Some(hint) = &c.fix_hint {
                        println!("         Hint: {hint}");
                    }
                }
                if !audit.cross_check_findings.is_empty() {
                    println!("\nCross-Check Audit ({} notes):", audit.cross_check_findings.len());
                    for f in &audit.cross_check_findings {
                        println!("  [{}] {} vs {}: {}", f.severity.to_uppercase(), f.strategy_a, f.strategy_b, f.detail);
                    }
                }
                if !check_only && audit.valid {
                    println!("\n{}", audit.pr_body_markdown);
                }
                if let Some(status) = &audit.pr_status {
                    println!("\n{status}");
                }
            }
            if !audit.valid {
                return Err(anyhow!("submission failed validation ({} errors)", audit.errors.len()));
            }
        }

        Commands::Bounties { domain } => {
            let (loaded, _) = validate_and_load(&cli.registry)?;
            let dom_f = domain.as_deref().and_then(parse_domain);
            let list: Vec<_> = loaded
                .hub
                .bounties
                .iter()
                .filter(|b| dom_f.as_ref().map(|d| &b.domain == d).unwrap_or(true))
                .collect();
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "total": list.len(),
                        "bounties": list
                    }))?
                );
            } else {
                println!("LocalDyno Untested Research Bounties Queue ({} open):\n", list.len());
                for b in list {
                    println!(
                        "  [P{}] {:?} ({}) — {}\n       {}\n       Run: {}",
                        b.priority, b.kind, b.domain, b.title, b.rationale, b.recommended_command
                    );
                }
            }
        }

        Commands::PrCheck { base } => {
            let rep = run_pr_gatekeeper_check(&cli.registry, base.as_deref())?;
            if json_out {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!("{}", rep.scorecard_markdown);
            }
            if !rep.pass {
                return Err(anyhow!("PR gatekeeper failed with {} blocking errors", rep.errors.len()));
            }
        }

        Commands::Tune {
            upstream,
            model,
            secondary,
            secondary_model,
            rigs,
            profile,
        } => {
            let (loaded, report) = validate_and_load(&cli.registry)?;
            if !report.is_ok() {
                return Err(anyhow!("registry has {} validation errors", report.errors.len()));
            }
            let active_profile = GoalProfile::parse_str(&profile).ok_or_else(|| {
                anyhow!("unknown profile '{profile}' (expected balanced | max-iq | fast-agent | coding-agent | low-vram)")
            })?;
            let client = build_upstream_endpoints(RigArgs {
                upstream,
                model,
                secondary,
                secondary_model,
                rigs,
                ..RigArgs::default()
            })
            .await?;
            let hw = detect_local_hardware();
            let rig = build_rig_snapshot_with_profile(
                &loaded,
                &client,
                &hw,
                &active_profile,
                &active_profile.default_tier(),
                &HashMap::new(),
            )
            .await;
            let stack = compose_model_stack(&loaded, &rig);
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "profile": active_profile.slug(),
                        "rig": rig,
                        "stack": stack,
                    }))?
                );
            } else {
                println!(
                    "LocalDyno 5-Layer Composed Stack for {} ({}) [Profile: {}]:",
                    stack.model_id,
                    stack.engine,
                    active_profile.label()
                );
                println!("Summary: {}\n", stack.cross_check_summary);
                if rig.total_rig_count > 1 {
                    println!(
                        "[RIGS — {} of {} connected]",
                        rig.connected_rig_count, rig.total_rig_count
                    );
                    for r in &rig.rigs {
                        println!(
                            "  {:<14} | {:<9} | {} ({}) @ {}",
                            r.label.as_deref().unwrap_or(&r.role),
                            if r.connected { "connected" } else { "offline" },
                            r.active_model.as_deref().unwrap_or("no model"),
                            r.model_family.as_deref().unwrap_or("unknown family"),
                            r.base_url
                        );
                    }
                    println!();
                }
                println!("[LIVE IN PROXY — executed automatically by `localdyno serve`]");
                for r in &stack.live_proxy_layers {
                    println!("  {:<32} | {:<18} | {:?} — {}", r.strategy_id, r.layer.to_string(), r.cross_check, r.cross_check_reason);
                }
                println!("\n[ENGINE / QUANT / WHITE-BOX — applied at model launch or offline weight prep]");
                for r in &stack.engine_weight_layers {
                    println!("  {:<32} | {:<18} | {:?} — {}", r.strategy_id, r.layer.to_string(), r.cross_check, r.cross_check_reason);
                }
                if !stack.collisions.is_empty() {
                    println!("\n[CROSS-CHECK COLLISIONS & ADVISORIES]");
                    for c in &stack.collisions {
                        println!("  [{}] {} <-> {}: {}", c.severity.to_uppercase(), c.strategy_a, c.strategy_b, c.detail);
                    }
                }
                println!("\nRecommended launch:\n  {}", stack.recommended_cli_launch);
            }
        }

        Commands::Serve {
            upstream,
            model,
            secondary,
            secondary_model,
            rigs,
            rig_keys,
            api_key,
            share_api_key,
            bind,
            admin_token,
            cors_origin,
            allow_custom_sync_url,
            profile,
            default_strategy,
            default_tier,
            hub_url,
            auto_sync_secs,
            auto_crunch,
            crunch_idle_secs,
            crunch_max_jobs,
            crunch_github,
            state_dir,
            open,
            chain,
            no_python_sandbox,
            force_effort,
            escalate_on_fail,
            no_escalate_on_fail,
            require_key,
            provider_order,
            provider_quantizations,
            openrouter_provider_json,
            events_cap,
            events_log,
        } => {
            let (loaded, report) = validate_and_load(&cli.registry)?;
            if !report.is_ok() {
                for e in &report.errors {
                    eprintln!("  ERROR: {e}");
                }
                return Err(anyhow!("registry validation failed"));
            }
            let active_profile = GoalProfile::parse_str(&profile).ok_or_else(|| {
                anyhow!("unknown profile '{profile}' (expected balanced | max-iq | fast-agent | coding-agent | low-vram)")
            })?;
            let client = build_upstream_endpoints(RigArgs {
                upstream,
                model,
                secondary,
                secondary_model,
                rigs,
                rig_keys,
                allow_env_rig_keys: true,
                api_key,
                share_api_key,
            })
            .await?;
            if client.all_endpoints().len() > 1 {
                println!(
                    "LocalDyno rigs attached ({}): {}",
                    client.all_endpoints().len(),
                    rig_roster(&client)
                );
            }
            let require_key_eff = require_key
                || std::env::var("LOCALDYNO_REQUIRE_KEY")
                    .ok()
                    .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"));
            let missing_cloud_keys =
                localdyno::upstreams::find_unauthenticated_cloud_endpoints(&client);
            for item in &missing_cloud_keys {
                let hint = item.remediation_hint();
                eprintln!(
                    "WARNING: rig '{}' targets auth-required cloud host '{}' ({}) with NO API key configured! \
                     Upstream requests will fail with HTTP 401. {hint}",
                    item.label, item.host, item.base_url
                );
            }
            if require_key_eff {
                if !missing_cloud_keys.is_empty() {
                    let details: Vec<String> = missing_cloud_keys
                        .iter()
                        .map(|m| format!("{} ({})", m.label, m.host))
                        .collect();
                    return Err(anyhow!(
                        "--require-key failed: missing API key for cloud endpoint(s): {}",
                        details.join(", ")
                    ));
                }
                let primary_has_key = client
                    .primary
                    .api_key
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|k| !k.is_empty());
                if !primary_has_key {
                    return Err(anyhow!(
                        "--require-key failed: primary upstream ({}) has no API key configured",
                        client.primary.base_url
                    ));
                }
            }
            if events_cap == 0 || events_cap > 10_000 {
                return Err(anyhow!(
                    "--events-cap must be between 1 and 10000 (got {events_cap})"
                ));
            }
            let raw_prov_order = provider_order.or_else(|| {
                std::env::var("LOCALDYNO_PROVIDER_ORDER")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });
            let raw_prov_quants = provider_quantizations.or_else(|| {
                std::env::var("LOCALDYNO_PROVIDER_QUANTIZATIONS")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });
            let raw_prov_json = openrouter_provider_json.or_else(|| {
                std::env::var("LOCALDYNO_OPENROUTER_PROVIDER_JSON")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });
            let openrouter_provider = localdyno::upstreams::build_openrouter_provider_pref(
                raw_prov_order.as_deref(),
                raw_prov_quants.as_deref(),
                raw_prov_json.as_deref(),
            )?;
            let mut client = client;
            client.set_openrouter_provider(openrouter_provider.clone());
            let tier = default_tier
                .as_deref()
                .and_then(parse_tier)
                .unwrap_or_else(|| active_profile.default_tier());
            let mut state = ProxyState::new(
                Arc::new(loaded),
                Arc::new(client),
                default_strategy,
                tier,
            );
            state.active_profile = active_profile.clone();
            state.hub_url = hub_url.clone();
            state.auto_crunch_armed = auto_crunch;
            state.chain_enabled = chain;
            let disable_sandbox =
                no_python_sandbox || localdyno::sandbox::env_python_sandbox_disabled();
            state.disable_python_sandbox = disable_sandbox;
            if disable_sandbox {
                localdyno::sandbox::set_python_sandbox_disabled(true);
            }
            let raw_force_effort = force_effort.or_else(|| {
                std::env::var("LOCALDYNO_FORCE_EFFORT")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
            if escalate_on_fail && no_escalate_on_fail {
                return Err(anyhow!(
                    "cannot pass both --escalate-on-fail and --no-escalate-on-fail"
                ));
            }
            if let Some(raw_fe) = raw_force_effort {
                let parsed = localdyno::pipeline::thinking_cache::parse_force_effort_level(&raw_fe)
                    .ok_or_else(|| {
                        anyhow!(
                            "invalid --force-effort '{raw_fe}' (expected low | medium | high)"
                        )
                    })?;
                state.force_effort = Some(parsed.to_string());
                println!(
                    "LocalDyno Force Effort: reasoning_effort=\"{parsed}\" on tools[] turns (override per request with X-Dyno-Effort-Throttle: 0)"
                );
            }
            let effective_escalate = escalate_on_fail
                || (state.force_effort.as_deref() == Some("low") && !no_escalate_on_fail);
            state.escalate_on_fail = effective_escalate;
            if effective_escalate {
                println!(
                    "LocalDyno Failed-Test Auto-Escalation: ON (escalates to reasoning_effort=\"high\" after post-edit test failures; override with X-Dyno-Effort-Throttle: force-low-strict or 0)"
                );
            }
            if let Some(ref prov) = openrouter_provider {
                println!(
                    "LocalDyno OpenRouter Provider Routing: {}",
                    serde_json::Value::Object(prov.clone())
                );
                state.openrouter_provider = Some(prov.clone());
            }
            state.events_cap = events_cap;
            if state_dir.is_some() || events_log {
                let log_dir = state_dir
                    .clone()
                    .or_else(|| {
                        std::env::var("LOCALDYNO_STATE_DIR")
                            .ok()
                            .filter(|s| !s.trim().is_empty())
                            .map(PathBuf::from)
                    })
                    .unwrap_or_else(|| {
                        let home = std::env::var("HOME")
                            .or_else(|_| std::env::var("USERPROFILE"))
                            .unwrap_or_else(|_| ".".into());
                        PathBuf::from(home).join(".localdyno")
                    });
                state.events_log_path = Some(log_dir.join("events.jsonl"));
            }
            state.admin_token = parse_admin_token(admin_token)?;
            state.allow_custom_sync_url = allow_custom_sync_url;
            state.cors_origin = cors_origin.as_deref().map(parse_cors_origin).transpose()?;
            state.odometer = Arc::new(localdyno::odometer::TokenOdometer::load_for_state_dir(
                state_dir.as_deref(),
            ));
            let odo_snap = state.odometer.summary();
            if odo_snap.requests > 0 {
                println!(
                    "LocalDyno Lifetime Token Odometer: {} tokens ({} prompt + {} generated) across {} requests",
                    odo_snap.total_tokens,
                    odo_snap.prompt_tokens,
                    odo_snap.completion_tokens,
                    odo_snap.requests
                );
            }
            if !is_loopback_bind(&bind) && state.admin_token.is_none() {
                eprintln!(
                    "WARNING: --bind {bind} is reachable beyond this machine and --admin-token is unset: \
                     anyone on the network can trigger crunches, syncs, overrides, and read live traffic. \
                     Pass --admin-token <TOKEN> or bind to 127.0.0.1."
                );
            }
            println!(
                "LocalDyno Goal Profile active: {} ({})",
                active_profile.label(),
                active_profile.slug()
            );
            if chain {
                println!(
                    "LocalDyno Chained 4-Stage Pipeline: ENABLED (Stage 1 Z93 -> Stage 2 Z65+Z72+Z92 -> Stage 3 Z82+Z57b+Z74b -> Stage 4 Z89+Z71)"
                );
            }

            // Optional zero-interference idle GPU `--auto-crunch` worker
            if auto_crunch {
                let c_state = state.clone();
                let root_dir = cli.registry.clone();
                let gh_handle = crunch_github.clone();
                tokio::spawn(async move {
                    let mut ticker = tokio::time::interval(Duration::from_secs(15));
                    ticker.tick().await;
                    loop {
                        ticker.tick().await;
                        // Hard guard 1 + 2: check GPU utilization before taking the crunch slot lock
                        let has_nvidia = c_state.hardware.detection_source == "nvidia-smi"
                            && c_state.hardware.gpu_count > 0;
                        let (gpu_idle, gpu_reason) = is_gpu_idle_for_crunch(25, has_nvidia);
                        if !gpu_idle {
                            tracing::debug!("Skipping --auto-crunch cycle: {gpu_reason}");
                            continue;
                        }
                        // Shared admission lock with manual POST /dyno/crunch: skip while one runs.
                        let Ok(crunch_slot) = c_state.crunch_lock.clone().try_lock_owned() else {
                            continue;
                        };
                        // Atomic TOCTOU-free admission under write lock: re-check active foreground count,
                        // idle deadline, and slot vacancy before registering the background cancellation token!
                        let tok = {
                            let mut slot = c_state.active_crunch_cancel.write().await;
                            if slot.is_some() {
                                continue;
                            }
                            if c_state.active_foreground_requests.load(Ordering::Acquire) > 0 {
                                continue;
                            }
                            let now_ms = chrono::Utc::now().timestamp_millis().max(0) as u64;
                            let last_ms = c_state.last_user_req_ms.load(Ordering::Relaxed);
                            if now_ms.saturating_sub(last_ms) < crunch_idle_secs * 1000 {
                                continue;
                            }
                            let t = CancellationToken::new();
                            *slot = Some(t.clone());
                            t
                        };
                        let reg = c_state.registry.read().await.clone();
                        if reg.hub.bounties.is_empty() {
                            *c_state.active_crunch_cancel.write().await = None;
                            continue;
                        }
                        let cfg = c_state.lab_config(
                            "LocalDyno Idle Auto-Crunch",
                            gh_handle.clone(),
                            root_dir.join("local_runs").join("crunch"),
                        );
                        // resume: every idle sweep continues down the queue and never repeats a
                        // bounty this model already finished.
                        let crunch_opts = CrunchOptions {
                            max_jobs: crunch_max_jobs,
                            ..CrunchOptions::default()
                        };
                        if let Ok(rep) =
                            run_bounty_crunch_opts(&reg, &cfg, None, None, None, &crunch_opts, Some(tok)).await
                        {
                            tracing::info!(
                                "LocalDyno idle --auto-crunch finished {} bounty job(s) ({} wins/repros, {} already done, stopped: {} -> {})",
                                rep.jobs_attempted,
                                rep.wins_or_repros,
                                rep.skipped_completed,
                                rep.stopped_reason,
                                rep.out_dir.display()
                            );
                            // A sweep that only skipped already-finished bounties must not wipe the
                            // last real results shown in the dashboard.
                            if rep.jobs_attempted > 0 {
                                *c_state.last_crunch.write().await = Some(rep);
                            }
                        }
                        *c_state.active_crunch_cancel.write().await = None;
                        drop(crunch_slot);
                        // Back off between idle batches; the resume ledger keeps each one moving down the queue
                        tokio::time::sleep(Duration::from_secs(crunch_idle_secs.max(300))).await;
                    }
                });
            }

            // Optional zero-downtime background Champion auto-sync loop
            if auto_sync_secs > 0 {
                let sync_state = state.clone();
                let root_dir = cli.registry.clone();
                let sync_url = hub_url.clone();
                tokio::spawn(async move {
                    let mut ticker = tokio::time::interval(Duration::from_secs(auto_sync_secs));
                    ticker.tick().await; // skip immediate tick
                    loop {
                        ticker.tick().await;
                        if let Ok((fresh, out)) = sync_registry(&root_dir, sync_url.as_deref()).await {
                            *sync_state.registry.write().await = Arc::new(fresh);
                            tracing::info!(
                                "LocalDyno auto-sync hot-reloaded {} Champions from {}",
                                out.active_champions,
                                out.source
                            );
                        }
                    }
                });
            }

            let addr: SocketAddr = bind.parse()?;
            let browser_host = if addr.ip().is_unspecified() {
                "127.0.0.1".to_string()
            } else if addr.ip().is_ipv6() {
                format!("[{}]", addr.ip())
            } else {
                addr.ip().to_string()
            };
            let hub_ui_url = format!("http://{browser_host}:{}/", addr.port());
            println!("LocalDyno Hub UI:     {hub_ui_url}");
            println!("LocalDyno OpenAI API: http://{browser_host}:{}/v1", addr.port());
            if open {
                let url_to_open = hub_ui_url.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    open_url_in_browser(&url_to_open);
                });
            }
            serve_proxy(addr, state).await?;
        }

        Commands::Lab { action } => match action {
            LabAction::Reproduce {
                endpoint,
                model,
                secondary,
                secondary_model,
                api_key,
                secondary_api_key,
                share_api_key,
                strategy,
                domain,
                eval_pack,
                engine,
                chip,
                quant,
                submitter_name,
                submitter_github,
                submitter_x,
                quick,
                max_tokens,
                out_dir,
            } => {
                let (loaded, _) = validate_and_load(&cli.registry)?;
                let dom = domain.as_deref().and_then(parse_domain);
                let cfg = LabConfig {
                    endpoint,
                    model,
                    secondary_endpoint: secondary,
                    secondary_model,
                    // The primary key reaches the secondary rig only when explicitly shared.
                    secondary_api_key: secondary_api_key
                        .or_else(|| api_key.clone().filter(|_| share_api_key)),
                    api_key,
                    engine_name: engine,
                    hardware_chip: chip,
                    quant_format: quant,
                    submitter_name,
                    submitter_github,
                    submitter_x,
                    max_tokens,
                    out_dir,
                };
                let results = run_reproduce_opts(
                    &loaded,
                    &cfg,
                    strategy.as_deref(),
                    dom.as_ref(),
                    eval_pack.as_deref(),
                    quick,
                )
                .await?;
                if json_out {
                    let rows: Vec<_> = results
                        .iter()
                        .map(|r| {
                            serde_json::json!({
                                "strategy_id": r.strategy_id,
                                "screen_only": quick,
                                "receipt_path": r.receipt_path,
                                "baseline_acc": r.baseline_acc,
                                "candidate_acc": r.candidate_acc,
                                "delta_pp": r.delta_pp,
                                "mcnemar_p": r.mcnemar_p,
                                "tok_ratio": r.tok_ratio,
                                "verdict": r.verdict,
                            })
                        })
                        .collect();
                    println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "screen_only": quick, "runs": rows }))?);
                } else {
                    if quick {
                        println!(
                            "\n=== SCREEN ONLY — NOT A RECEIPT (quick n<={} viability check; run without --quick for a PR-ready receipt) ===",
                            localdyno::lab::QUICK_SCREEN_ITEMS
                        );
                    } else {
                        println!("\nLocalDyno Reproduction Dyno Sheet ({} runs):", results.len());
                    }
                    for r in results {
                        let status_tag = if quick {
                            if r.delta_pp > 0.0 { "VIABLE -> run full eval" } else { "FAIL FAST (<=0pp)" }
                        } else {
                            ""
                        };
                        println!(
                            "  {:<32} | base {:5.1}% -> cand {:5.1}% ({:+5.1}pp, p={:.4}) | {:.2}x tok | {:?} -> {} {}",
                            r.strategy_id,
                            r.baseline_acc * 100.0,
                            r.candidate_acc * 100.0,
                            r.delta_pp,
                            r.mcnemar_p,
                            r.tok_ratio,
                            r.verdict,
                            r.receipt_path.display(),
                            status_tag
                        );
                    }
                }
            }

            LabAction::ZombieSweep {
                endpoint,
                model,
                api_key,
                domain,
                eval_pack,
                include_proven,
                pilot_n,
                max_combos,
                max_tok_ratio,
                engine,
                chip,
                quant,
                submitter_name,
                submitter_github,
                submitter_x,
                max_tokens,
                out_dir,
            } => {
                let (loaded, _) = validate_and_load(&cli.registry)?;
                let dom = parse_domain(&domain)
                    .ok_or_else(|| anyhow!("unknown domain '{domain}'"))?;
                let cfg = LabConfig {
                    endpoint,
                    model,
                    secondary_endpoint: None,
                    secondary_model: None,
                    api_key,
                    secondary_api_key: None,
                    engine_name: engine,
                    hardware_chip: chip,
                    quant_format: quant,
                    submitter_name,
                    submitter_github,
                    submitter_x,
                    max_tokens,
                    out_dir,
                };
                let report = run_zombie_sweep(
                    &loaded,
                    &cfg,
                    &dom,
                    eval_pack.as_deref(),
                    include_proven,
                    pilot_n,
                    max_combos,
                    max_tok_ratio,
                )
                .await?;
                if json_out {
                    let disc: Vec<_> = report
                        .discoveries
                        .iter()
                        .map(|d| {
                            serde_json::json!({
                                "strategy_id": d.strategy_id,
                                "parent_a": d.parent_a,
                                "parent_b": d.parent_b,
                                "combinator": d.combinator,
                                "baseline_acc": d.baseline_acc,
                                "candidate_acc": d.candidate_acc,
                                "delta_pp": d.delta_pp,
                                "mcnemar_p": d.mcnemar_p,
                                "tok_ratio": d.tok_ratio,
                                "provisional": d.provisional,
                                "sweep_trials_count": d.sweep_trials_count,
                                "multiplicity_adjusted_p": d.multiplicity_adjusted_p,
                                "strategy_path": d.strategy_path,
                                "receipt_path": d.receipt_path,
                            })
                        })
                        .collect();
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "combos_considered": report.combos_considered,
                            "skipped_conflicts": report.skipped_conflicts,
                            "pruned_at_pilot": report.pruned_at_pilot,
                            "confirmed_stage2": report.confirmed_stage2,
                            "discoveries": disc,
                        }))?
                    );
                } else {
                    println!(
                        "\nLocalDyno Zombie-Synergy Sweep: {} combos tested | {} conflicts skipped | {} pruned @ pilot | {} Stage-2 confirmed | {} DISCOVERIES!",
                        report.combos_considered,
                        report.skipped_conflicts,
                        report.pruned_at_pilot,
                        report.confirmed_stage2,
                        report.discoveries.len()
                    );
                    for d in report.discoveries {
                        println!(
                            "  ZOMBIE WIN{}: {} ({} + {} via {}) -> {:5.1}% vs {:5.1}% ({:+5.1}pp, p={:.4}, sweep-adjusted p<={:.4} over {} trials, {:.2}x tok)\n    Strategy: {}\n    Receipt:  {}",
                            if d.provisional { " [PROVISIONAL: no held-out items]" } else { " (held-out confirmed)" },
                            d.strategy_id,
                            d.parent_a,
                            d.parent_b,
                            d.combinator,
                            d.candidate_acc * 100.0,
                            d.baseline_acc * 100.0,
                            d.delta_pp,
                            d.mcnemar_p,
                            d.multiplicity_adjusted_p.unwrap_or(d.mcnemar_p),
                            d.sweep_trials_count,
                            d.tok_ratio,
                            d.strategy_path.display(),
                            d.receipt_path.display()
                        );
                    }
                }
            }

            LabAction::StackSweep {
                endpoint,
                model,
                api_key,
                domain,
                eval_pack,
                max_depth,
                pilot_n,
                max_tok_ratio,
                max_wall_ratio,
                engine,
                chip,
                quant,
                submitter_name,
                submitter_github,
                submitter_x,
                quick,
                max_tokens,
                out_dir,
            } => {
                let (loaded, _) = validate_and_load(&cli.registry)?;
                let dom = parse_domain(&domain)
                    .ok_or_else(|| anyhow!("unknown domain '{domain}'"))?;
                let cfg = LabConfig {
                    endpoint,
                    model,
                    secondary_endpoint: None,
                    secondary_model: None,
                    api_key,
                    secondary_api_key: None,
                    engine_name: engine,
                    hardware_chip: chip,
                    quant_format: quant,
                    submitter_name,
                    submitter_github,
                    submitter_x,
                    max_tokens,
                    out_dir,
                };
                let rep = run_stack_sweep_opts(
                    &loaded,
                    &cfg,
                    &dom,
                    eval_pack.as_deref(),
                    max_depth,
                    pilot_n,
                    max_tok_ratio,
                    max_wall_ratio,
                    quick,
                )
                .await?;
                if json_out {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    println!(
                        "\nLocalDyno Multi-Strategy Stack Sweep ({}): incumbent={} ({:.1}%) | baseline={:.1}% | {} candidates tested | {} pruned @ pilot | best={} ({:.1}%)",
                        rep.domain,
                        rep.incumbent_id,
                        rep.incumbent_acc * 100.0,
                        rep.baseline_acc * 100.0,
                        rep.candidates_tested,
                        rep.pruned_at_pilot,
                        rep.best_stack.join(" + "),
                        rep.best_acc * 100.0
                    );
                    for d in rep.discoveries {
                        println!(
                            "  STACK WIN{}: {} [{}] -> {:.1}% ({:+.1}pp vs parent {}, {:+.1}pp vs incumbent, {:+.1}pp vs baseline, {:.2}x tok)\n    Strategy: {}\n    Receipt:  {}",
                            if d.provisional { " [PROVISIONAL: no held-out items]" } else { " (held-out confirmed)" },
                            d.strategy_id,
                            d.stacked_ids.join(" + "),
                            d.candidate_acc * 100.0,
                            d.delta_vs_parent_pp,
                            d.parent_id,
                            d.delta_vs_incumbent_pp,
                            d.delta_vs_baseline_pp,
                            d.tok_ratio,
                            d.strategy_path.display(),
                            d.receipt_path.display()
                        );
                    }
                }
            }

            LabAction::Crunch {
                endpoint,
                model,
                api_key,
                domain,
                bounty_id,
                eval_pack,
                max_jobs,
                hours,
                until_empty,
                no_resume,
                quick,
                max_tokens,
                engine,
                chip,
                quant,
                submitter_name,
                submitter_github,
                submitter_x,
                out_dir,
            } => {
                let max_duration_secs = match hours {
                    Some(h) if h.is_finite() && h > 0.0 => Some(((h * 3600.0).ceil() as u64).max(1)),
                    Some(h) => return Err(anyhow!("--hours must be a finite number greater than 0 (got {h})")),
                    None => None,
                };
                let opts = CrunchOptions {
                    // 0 = no job cap; only reachable alongside --hours / --until-empty.
                    max_jobs: max_jobs.unwrap_or(if max_duration_secs.is_some() || until_empty { 0 } else { 3 }),
                    max_duration_secs,
                    until_empty,
                    resume: !no_resume,
                    quick,
                };
                let (loaded, _) = validate_and_load(&cli.registry)?;
                let dom = domain.as_deref().and_then(parse_domain);
                let cfg = LabConfig {
                    endpoint,
                    model,
                    secondary_endpoint: None,
                    secondary_model: None,
                    api_key,
                    secondary_api_key: None,
                    engine_name: engine,
                    hardware_chip: chip,
                    quant_format: quant,
                    submitter_name,
                    submitter_github,
                    submitter_x,
                    max_tokens,
                    out_dir,
                };
                let rep = run_bounty_crunch_opts(
                    &loaded,
                    &cfg,
                    dom.as_ref(),
                    bounty_id.as_deref(),
                    eval_pack.as_deref(),
                    &opts,
                    None,
                )
                .await?;
                if json_out {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    println!(
                        "\nLocalDyno Bounty Crunch ({}): {} jobs attempted | {} wins/repros -> {}",
                        rep.model_id,
                        rep.jobs_attempted,
                        rep.wins_or_repros,
                        rep.out_dir.display()
                    );
                    println!(
                        "  elapsed: {}s | skipped (already completed on this model): {} | stopped: {}",
                        rep.elapsed_secs, rep.skipped_completed, rep.stopped_reason
                    );
                    for o in &rep.outcomes {
                        println!("  [{}] {} — {}", o.status.to_uppercase(), o.title, o.note);
                    }
                    println!("\nBatch submit all validated outputs in ONE PR:\n  {}", rep.batch_submit_command);
                }
            }

            LabAction::Certify {
                endpoint,
                model,
                api_key,
                require_live,
                out_dir,
            } => {
                let (loaded, report) = validate_and_load(&cli.registry)?;
                if !report.is_ok() {
                    return Err(anyhow!("registry has {} validation errors", report.errors.len()));
                }
                let rep = localdyno::certify::run_live_certification(
                    Arc::new(loaded),
                    &endpoint,
                    model,
                    api_key,
                    require_live,
                    &out_dir,
                )
                .await?;
                if json_out {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    println!(
                        "\nLocalDyno Wave-2 Live Certification: {}/{} GATES PASSED ({}ms, model={}, registry={})",
                        rep.passed_gates,
                        rep.total_gates,
                        rep.total_wall_ms,
                        rep.model,
                        rep.registry_sha12
                    );
                    for g in &rep.gates {
                        println!(
                            "  [{}] Gate {}: {} ({}ms) — {}",
                            if g.passed { "PASS" } else { "FAIL" },
                            g.gate,
                            g.name,
                            g.wall_ms,
                            g.detail
                        );
                    }
                    println!(
                        "  Odometer prompt_tokens_trimmed: {} | Report: {}/wave2_certification_report.json",
                        rep.odometer_prompt_tokens_trimmed,
                        out_dir.display()
                    );
                }
            }

            LabAction::Codebench {
                suite,
                endpoint,
                model,
            } => {
                let pack_path = cli.registry.join("eval_packs").join("codebench_suites.json");
                let raw = fs::read_to_string(&pack_path)?;
                let manifest: serde_json::Value = serde_json::from_str(&raw)?;
                let chosen = manifest["suites"]
                    .as_array()
                    .and_then(|arr| arr.iter().find(|s| s["id"].as_str() == Some(suite.as_str())))
                    .ok_or_else(|| {
                        anyhow!(
                            "unknown codebench suite '{suite}' (expected smoke20 | swe-mini50 | rebench-m | tb10)"
                        )
                    })?;
                let docker_ok = std::process::Command::new("docker")
                    .arg("--version")
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false);
                let model_name = model.unwrap_or_else(|| "local-model".into());
                let payload = serde_json::json!({
                    "suite": chosen,
                    "endpoint": endpoint,
                    "model": model_name,
                    "docker_available": docker_ok,
                    "paired_protocol": {
                        "arm_a_stock_cmd": format!("OPENAI_BASE_URL={endpoint} OPENAI_EXTRA_HEADERS='X-Dyno-Bypass: 1' mini-extra swebench --model {model_name} --subset {suite}"),
                        "arm_b_localdyno_cmd": format!("OPENAI_BASE_URL={endpoint} OPENAI_EXTRA_HEADERS='X-Dyno-Chain: 1, X-Dyno-Max-Reasoning-Tokens: 1536' mini-extra swebench --model {model_name} --subset {suite}"),
                    }
                });
                if json_out {
                    println!("{}", serde_json::to_string_pretty(&payload)?);
                } else {
                    println!(
                        "\nLocalDyno Codebench — {} ({} tasks)\n  Composition: {}\n  Harness:     {}\n  Grader:      {}\n  Docker ready: {}",
                        chosen["title"].as_str().unwrap_or(&suite),
                        chosen["tasks"],
                        chosen["composition"].as_str().unwrap_or(""),
                        chosen["harness"].as_str().unwrap_or(""),
                        chosen["grader"].as_str().unwrap_or(""),
                        docker_ok
                    );
                    println!("\nPaired A-vs-B Execution (identical mini-SWE-agent + official Docker grading):");
                    println!("  Arm A (Stock):     {}", payload["paired_protocol"]["arm_a_stock_cmd"].as_str().unwrap_or(""));
                    println!("  Arm B (LocalDyno): {}", payload["paired_protocol"]["arm_b_localdyno_cmd"].as_str().unwrap_or(""));
                }
            }
        },

        Commands::SelfTest => {
            run_self_test(&cli.registry).await?;
        }

        Commands::Mcp => {
            run_mcp_stdio(&cli.registry).await?;
        }

        Commands::AgentInit => {
            print_agent_init(&cli.registry, json_out)?;
        }

        Commands::Scout {
            repo,
            path,
            watchlist,
            max_repos,
            write,
            draft,
            out_dir,
        } => {
            if let Some(lead_id) = draft {
                let (draft_path, lead) =
                    localdyno::scout::emit_draft_strategy(&cli.registry, &lead_id, &out_dir)?;
                if json_out {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "draft_path": draft_path,
                            "lead": lead,
                            "next_step": format!(
                                "Edit {} if needed, run a 2-min --quick screen, then full paired eval + `localdyno submit --check-only`.",
                                draft_path.display()
                            )
                        }))?
                    );
                } else {
                    println!(
                        "Wrote draft strategy for `{}` ({}) -> {}",
                        lead.id,
                        lead.repo,
                        draft_path.display()
                    );
                    println!("  Matchup: {}", lead.suggested_matchup);
                    println!("  License: {} · Source: {}", lead.license, lead.source_file);
                    println!(
                        "  Next:    inspect {}, then run paired eval & `localdyno submit --strategy {} --receipt <receipt.json> --check-only`",
                        draft_path.display(),
                        draft_path.display()
                    );
                }
            } else {
                let (loaded, _) = validate_and_load(&cli.registry)?;
                let report = localdyno::scout::run_scout(
                    &loaded,
                    &repo,
                    &path,
                    watchlist,
                    max_repos,
                    write,
                )
                .await?;
                if write {
                    let (reloaded, rep) = validate_and_load(&cli.registry)?;
                    if rep.is_ok() {
                        let _ = write_hub_index(&cli.registry, &reloaded.hub)?;
                    }
                }
                if json_out {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    println!(
                        "\nLocalDyno Community Repo Scout: {}/{} repos scanned | {} leads ({} win claims, {} kill claims) | {} untested · {} in Silicon Ledger · {} already verified",
                        report.repos_succeeded,
                        report.repos_attempted,
                        report.total_leads,
                        report.win_claims,
                        report.kill_claims,
                        report.new_untested,
                        report.in_silicon_ledger,
                        report.already_verified
                    );
                    for s in &report.repo_summaries {
                        if let Some(err) = &s.error {
                            println!("  [ERR] {:<42} — {}", s.repo, err);
                        } else {
                            println!(
                                "  [OK ] {:<42} | {:<11} | {:>2} files | {:>2} leads ({}W / {}K · {} new)",
                                s.repo,
                                s.license,
                                s.files_inspected,
                                s.leads_found,
                                s.win_claims,
                                s.kill_claims,
                                s.new_untested
                            );
                        }
                    }
                    if let Some(p) = &report.wrote_intake_path {
                        println!(
                            "\nWrote quarantined scout intake -> {} (and refreshed docs/data/hub.json)",
                            p.display()
                        );
                    }
                    println!("\nTop actionable untested leads (generate starter YAML with `localdyno scout --draft <id>`):");
                    for l in report
                        .leads
                        .iter()
                        .filter(|l| l.registry_status != "already_verified")
                        .take(12)
                    {
                        println!(
                            "  [{:<10}] {:<36} | {} ({}) — {}",
                            l.claim_kind.to_uppercase(),
                            l.id,
                            l.repo,
                            l.inferred_layer,
                            l.title
                        );
                    }
                }
            }
        }

        Commands::Missions {
            profile,
            model,
            domain,
            limit,
        } => {
            let (loaded, report) = validate_and_load(&cli.registry)?;
            if !report.is_ok() {
                return Err(anyhow!("registry has {} validation errors", report.errors.len()));
            }
            let active_profile = GoalProfile::parse_str(&profile).ok_or_else(|| {
                anyhow!("unknown profile '{profile}' (expected balanced | max-iq | fast-agent | coding-agent | low-vram)")
            })?;
            let frontier = loaded
                .hub
                .research_frontier
                .as_ref()
                .ok_or_else(|| anyhow!("research frontier unavailable"))?;
            let missions = build_agent_missions(
                &loaded.hub.strategies,
                &loaded.hub.profile_boards,
                frontier,
                &loaded.hub.scout_intake,
                &active_profile,
                model.as_deref(),
                domain.as_deref(),
                limit,
            );
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "profile": active_profile.slug(),
                        "model": model,
                        "total": missions.len(),
                        "missions": missions,
                    }))?
                );
            } else {
                println!(
                    "LocalDyno Prioritized Agent Missions [Profile: {} · {} shown]:\n",
                    active_profile.label(),
                    missions.len()
                );
                for (idx, m) in missions.iter().enumerate() {
                    println!(
                        "  #{} [score={:.0} · ~{}m · {:?}] ({}) — {}\n      Why:   {}\n      Quick: {}",
                        idx + 1,
                        m.priority_score,
                        m.est_gpu_mins,
                        m.kind,
                        m.domain,
                        m.title,
                        m.decision_unblocked,
                        m.quick_screen_command
                    );
                }
            }
        }

        Commands::Frontier {
            profile,
            domain,
            model,
            wild_prompt,
        } => {
            let (loaded, report) = validate_and_load(&cli.registry)?;
            if !report.is_ok() {
                return Err(anyhow!("registry has {} validation errors", report.errors.len()));
            }
            let active_profile = GoalProfile::parse_str(&profile).ok_or_else(|| {
                anyhow!("unknown profile '{profile}' (expected balanced | max-iq | fast-agent | coding-agent | low-vram)")
            })?;
            let frontier = loaded
                .hub
                .research_frontier
                .as_ref()
                .ok_or_else(|| anyhow!("research frontier unavailable"))?;
            let prompt_md = render_wild_ideation_prompt(
                frontier,
                domain.as_deref(),
                &active_profile,
                model.as_deref(),
            );
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "profile": active_profile.slug(),
                        "domain": domain,
                        "wild_prompt": prompt_md,
                        "frontier": frontier,
                    }))?
                );
            } else if wild_prompt {
                println!("{prompt_md}");
            } else {
                println!(
                    "LocalDyno Cross-LLM Research Frontier [Profile: {}]\n  Cross-LLM verified Champions (>=2 families): {} | Single-family Champions needing transfer: {}\n",
                    active_profile.label(),
                    frontier.cross_llm_verified_count,
                    frontier.single_family_champions_count
                );
                println!("== Deterministic Oracle Headroom (Zero-LLM) ==");
                for h in frontier.oracle_headroom.iter().take(6) {
                    println!(
                        "  {:<15} | {:<24} | best={:.1}% ({}) vs union={:.1}% -> +{:.1} pp [{}]",
                        h.domain,
                        h.dataset_id,
                        h.best_single_acc * 100.0,
                        h.best_single_strategy_id,
                        h.union_oracle_acc * 100.0,
                        h.headroom_pp,
                        h.diagnosis
                    );
                }
                println!("\n== Top Uncorrelated Error Pairs (Stack & Zombie Radar) ==");
                for c in frontier.error_correlations.iter().take(6) {
                    println!(
                        "  {:<15} | {} + {} | phi={:+.2} | +{:.1} pp union ({}/{} saves){}",
                        c.domain,
                        c.strategy_a,
                        c.strategy_b,
                        c.error_correlation,
                        c.union_lift_pp,
                        c.a_saves_b,
                        c.b_saves_a,
                        if c.both_killed { " [ZOMBIE]" } else { "" }
                    );
                }
                println!("\n== Open Constraint Cards ==");
                for card in &frontier.constraint_cards {
                    println!("  [{}] {} ({})", card.id, card.title, card.target_domain);
                }
                println!("\nRun `localdyno frontier --wild-prompt` to print the full ready-to-paste Cross-LLM Contrarian Agent Prompt.");
            }
        }
    }

    Ok(())
}

fn print_agent_init(registry_root: &PathBuf, json_out: bool) -> Result<()> {
    let abs = fs::canonicalize(registry_root).unwrap_or_else(|_| registry_root.clone());
    let root_str = abs.to_string_lossy().to_string();
    let claude_cmd = format!(
        "claude mcp add localdyno -- localdyno mcp --registry \"{}\"",
        root_str
    );
    let antigravity_mcp = serde_json::json!({
        "mcpServers": {
            "localdyno": {
                "command": "localdyno",
                "args": ["mcp", "--registry", root_str]
            }
        }
    });
    let agent_prompt = "Connect to the LocalDyno MCP server (or read skills/localdyno/SKILL.md and docs/llms.txt). 1) Inspect my local model & GPUs via `localdyno_rig_and_stack` (or `localdyno --json tune --upstream <URL>`). 2) Run paired A-vs-B Champion reproduction or a Kill+Kill Zombie-Synergy sweep against my local endpoint. 3) Validate the receipt with `localdyno_validate_submission` (exact McNemar p, Speed-vs-Quality Guard, zero PII). 4) Stage and open a PR with `localdyno_submit` (or `localdyno submit --open-pr`).";

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "registry": root_str,
                "claude_code_mcp_add": claude_cmd,
                "mcp_config": antigravity_mcp,
                "skill_path": "skills/localdyno/SKILL.md",
                "llms_txt": "/llms.txt",
                "schemas": ["/schemas/strategy-v1.json", "/schemas/receipt-v1.json"],
                "mcp_tools": localdyno::mcp::tool_names(),
                "mcp_prompts": localdyno::mcp::prompt_names(),
                "starter_prompt": agent_prompt,
            }))?
        );
    } else {
        println!("=== LocalDyno AI Agent Setup (Claude Code · OMP · Pi · Antigravity · Codex · OpenCode) ===\n");
        println!("1) Claude Code MCP (1 command):");
        println!("   {claude_cmd}\n");
        println!("2) OMP / Pi / Antigravity / Cursor / Windsurf MCP config (`mcp_config.json`):");
        println!("{}\n", serde_json::to_string_pretty(&antigravity_mcp)?);
        println!("3) Agent Skill & Machine Guide:");
        println!("   Skill:   skills/localdyno/SKILL.md");
        println!("   Repo:    AGENTS.md & CLAUDE.md");
        println!("   HTTP:    GET /llms.txt, GET /schemas/strategy-v1.json, GET /schemas/receipt-v1.json");
        let tools = localdyno::mcp::tool_names();
        let prompts = localdyno::mcp::prompt_names();
        println!("   MCP:     {} tools ({}) + {} prompts ({})", tools.len(), tools.join(", "), prompts.len(), prompts.join(", "));
        println!("   CLI:     Add `--json` to any command (`localdyno --json slots`, `localdyno --json tune`, `localdyno --json submit`)\n");
        println!("4) Paste this prompt into your AI Agent:");
        println!("   \"{agent_prompt}\"");
    }
    Ok(())
}

async fn run_self_test(registry_root: &PathBuf) -> Result<()> {
    println!("=== LocalDyno End-to-End Self-Test ===");

    // 1. Validate registry
    let (loaded, report) = validate_and_load(registry_root)?;
    if !report.is_ok() {
        for e in &report.errors {
            eprintln!("  ERROR: {e}");
        }
        return Err(anyhow!("self-test failed registry validation"));
    }
    println!(
        "[1/6] Registry validation PASS ({} strategies, {} receipts, {} Champions)",
        report.strategies_checked, report.receipts_checked, loaded.hub.meta.active_champions
    );

    // 2. Start in-process mock OpenAI SSE server
    let mock_addr = start_mock_openai_server("Mock-Local-35B").await?;
    let mock_url = format!("http://{mock_addr}/v1");
    println!("[2/6] Mock OpenAI SSE server started at {mock_url}");

    // 3. Start LocalDyno Smart Proxy in-process pointing to mock server
    let upstream = UpstreamClient::new(
        UpstreamEndpoint {
            base_url: mock_url.clone(),
            model: Some("Mock-Local-35B".into()),
            api_key: None,
            label: None,
        },
        Some(UpstreamEndpoint {
            base_url: mock_url.clone(),
            model: Some("Mock-Spark-35B".into()),
            api_key: None,
            label: None,
        }),
    )?;
    let proxy_state = ProxyState::new(
        Arc::new(loaded.clone()),
        Arc::new(upstream),
        None,
        ComputeTier::TwoToThreeX,
    );
    let app = build_router(proxy_state);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let proxy_addr = listener.local_addr()?;
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let http = reqwest::Client::new();

    // 3a. Verify /health, /dyno/slots, / (embedded Hub UI), and /data/hub.json
    let health: serde_json::Value = http
        .get(format!("http://{proxy_addr}/health"))
        .send()
        .await?
        .json()
        .await?;
    assert_eq!(health["status"], "ok");
    let ui_html = http
        .get(format!("http://{proxy_addr}/"))
        .send()
        .await?
        .text()
        .await?;
    if !ui_html.contains("LocalDyno") {
        return Err(anyhow!("embedded Hub UI route GET / did not return docs/index.html"));
    }
    let hub_live: serde_json::Value = http
        .get(format!("http://{proxy_addr}/data/hub.json"))
        .send()
        .await?
        .json()
        .await?;
    if hub_live["meta"]["active_champions"].as_u64().unwrap_or(0) == 0 {
        return Err(anyhow!("embedded GET /data/hub.json returned 0 champions"));
    }
    let rig_live: serde_json::Value = http
        .get(format!("http://{proxy_addr}/dyno/rig"))
        .send()
        .await?
        .json()
        .await?;
    if rig_live["live_proxy"] != true || rig_live["pairings"].as_array().map(|a| a.len()).unwrap_or(0) < 5 {
        return Err(anyhow!("GET /dyno/rig returned unexpected payload: {rig_live}"));
    }
    let test_fire = http
        .post(format!("http://{proxy_addr}/dyno/test"))
        .json(&serde_json::json!({ "domain": "olympiad_math" }))
        .send()
        .await?;
    if !test_fire.status().is_success() {
        return Err(anyhow!("POST /dyno/test failed: {}", test_fire.status()));
    }
    let events_live: serde_json::Value = http
        .get(format!("http://{proxy_addr}/dyno/events"))
        .send()
        .await?
        .json()
        .await?;
    if events_live["events"].as_array().map(|a| a.len()).unwrap_or(0) == 0 {
        return Err(anyhow!("GET /dyno/events expected recorded event after /dyno/test"));
    }
    let stack_live: serde_json::Value = http
        .get(format!("http://{proxy_addr}/dyno/stack"))
        .send()
        .await?
        .json()
        .await?;
    if stack_live["live_proxy_layers"].as_array().map(|a| a.len()).unwrap_or(0) == 0 {
        return Err(anyhow!("GET /dyno/stack returned 0 live_proxy_layers"));
    }
    let profiles_live: serde_json::Value = http
        .get(format!("http://{proxy_addr}/dyno/profiles"))
        .send()
        .await?
        .json()
        .await?;
    if profiles_live["profiles"].as_array().map(|a| a.len()).unwrap_or(0) < 5 {
        return Err(anyhow!("GET /dyno/profiles expected 5 Goal Profiles"));
    }
    let models_live: serde_json::Value = http
        .get(format!("http://{proxy_addr}/dyno/models"))
        .send()
        .await?
        .json()
        .await?;
    if models_live["models"].as_array().map(|a| a.len()).unwrap_or(0) == 0 {
        return Err(anyhow!("GET /dyno/models returned 0 Model Dyno Sheets"));
    }
    let missions_live: serde_json::Value = http
        .get(format!("http://{proxy_addr}/dyno/missions?profile=fast-agent"))
        .send()
        .await?
        .json()
        .await?;
    if missions_live["missions"].as_array().map(|a| a.len()).unwrap_or(0) == 0 {
        return Err(anyhow!("GET /dyno/missions returned 0 agent missions"));
    }
    let frontier_live: serde_json::Value = http
        .get(format!("http://{proxy_addr}/dyno/frontier"))
        .send()
        .await?
        .json()
        .await?;
    if frontier_live["wild_prompt"].as_str().unwrap_or("").is_empty() {
        return Err(anyhow!("GET /dyno/frontier returned empty wild_prompt"));
    }
    let sync_live: serde_json::Value = http
        .post(format!("http://{proxy_addr}/dyno/sync"))
        .json(&serde_json::json!({}))
        .send()
        .await?
        .json()
        .await?;
    if sync_live["hot_reloaded"] != true {
        return Err(anyhow!("POST /dyno/sync failed hot-reload: {sync_live}"));
    }
    let upload_check: serde_json::Value = http
        .post(format!("http://{proxy_addr}/dyno/validate-upload"))
        .json(&serde_json::json!({
            "strategy_yaml": std::fs::read_to_string(registry_root.join("registry/strategies/wild-a6-ortho-triad.yaml"))?,
            "receipt_json": std::fs::read_to_string(registry_root.join("registry/receipts/wild_a6_gpqa198_inkling2.json"))?
        }))
        .send()
        .await?
        .json()
        .await?;
    if upload_check["valid"] != true {
        return Err(anyhow!("POST /dyno/validate-upload failed on valid WILD-A6 pair: {upload_check}"));
    }
    let logo_resp = http
        .get(format!("http://{proxy_addr}/assets/logo.png"))
        .send()
        .await?;
    if !logo_resp.status().is_success() {
        return Err(anyhow!("GET /assets/logo.png returned HTTP {}", logo_resp.status()));
    }
    let llms_resp = http
        .get(format!("http://{proxy_addr}/llms.txt"))
        .send()
        .await?;
    if !llms_resp.status().is_success() {
        return Err(anyhow!("GET /llms.txt returned HTTP {}", llms_resp.status()));
    }
    let strat_schema: serde_json::Value = http
        .get(format!("http://{proxy_addr}/schemas/strategy-v1.json"))
        .send()
        .await?
        .json()
        .await?;
    if strat_schema["properties"]["schema_version"]["const"] != "localdyno-strategy-v1" {
        return Err(anyhow!("GET /schemas/strategy-v1.json returned unexpected schema"));
    }
    let rec_schema: serde_json::Value = http
        .get(format!("http://{proxy_addr}/schemas/receipt-v1.json"))
        .send()
        .await?
        .json()
        .await?;
    if rec_schema["properties"]["schema_version"]["const"] != "localdyno-receipt-v1" {
        return Err(anyhow!("GET /schemas/receipt-v1.json returned unexpected schema"));
    }
    // Verify built-in pure-Rust MCP JSON-RPC dispatcher end-to-end
    let mcp_init = handle_mcp_request(registry_root, "initialize", &serde_json::json!({})).await?;
    if mcp_init["serverInfo"]["name"] != "localdyno" {
        return Err(anyhow!("MCP initialize failed: {mcp_init}"));
    }
    let mcp_tools = handle_mcp_request(registry_root, "tools/list", &serde_json::json!({})).await?;
    let expected_tools = localdyno::mcp::tool_names().len();
    if mcp_tools["tools"].as_array().map(|a| a.len()).unwrap_or(0) != expected_tools {
        return Err(anyhow!("MCP tools/list expected {expected_tools} tools: {mcp_tools}"));
    }
    let mcp_bounties = handle_mcp_request(
        registry_root,
        "tools/call",
        &serde_json::json!({ "name": "localdyno_list_bounties", "arguments": {} }),
    )
    .await?;
    if !mcp_bounties["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .contains("bounty-stack-")
    {
        return Err(anyhow!("MCP localdyno_list_bounties missing untested stack bounties"));
    }
    let bounties_http: serde_json::Value = http
        .get(format!("http://{proxy_addr}/dyno/bounties"))
        .send()
        .await?
        .json()
        .await?;
    if bounties_http["total"].as_u64().unwrap_or(0) == 0 {
        return Err(anyhow!("GET /dyno/bounties returned 0 bounties"));
    }
    // Verify live ad-hoc multi-strategy stacking via `stratA+stratB`!
    let r_stack = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-strategy", "wild-a6-ortho-triad+wild-j2-blind-audit")
        .json(&serde_json::json!({
            "model": "Mock-Local-35B",
            "messages": [{"role":"user","content":"Which activity of DNA polymerase corrects mismatched bases? A) 5'->3' B) 3'->5' exonuclease C) helicase D) ligase"}]
        }))
        .send()
        .await?;
    if !r_stack.status().is_success() {
        return Err(anyhow!("live ad-hoc multi-strategy stack failed: HTTP {}", r_stack.status()));
    }
    let stack_hdr = r_stack
        .headers()
        .get("x-dyno-strategy")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if !stack_hdr.starts_with("stack-") {
        return Err(anyhow!("expected stack-* x-dyno-strategy header, got '{stack_hdr}'"));
    }
    let mcp_slots = handle_mcp_request(
        registry_root,
        "tools/call",
        &serde_json::json!({ "name": "localdyno_list_slots", "arguments": {} }),
    )
    .await?;
    if mcp_slots["content"][0]["text"].as_str().unwrap_or("").is_empty() {
        return Err(anyhow!("MCP localdyno_list_slots returned empty content"));
    }
    let mcp_stack = handle_mcp_request(
        registry_root,
        "tools/call",
        &serde_json::json!({ "name": "localdyno_rig_and_stack", "arguments": { "upstream": "mock" } }),
    )
    .await?;
    if !mcp_stack["content"][0]["text"]
        .as_str()
        .unwrap_or("")
        .contains("live_proxy_layers")
    {
        return Err(anyhow!("MCP localdyno_rig_and_stack missing live_proxy_layers"));
    }

    // 3b. Verify O(1) Champion routing on Science MCQ (WILD-A6)
    let r_mcq = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-domain", "science_mcq")
        .header("x-dyno-trace", "1")
        .json(&serde_json::json!({
            "model": "Mock-Local-35B",
            "messages": [{"role":"user","content":"Which activity of DNA polymerase corrects mismatched bases? A) 5'->3' B) 3'->5' exonuclease C) helicase D) ligase"}]
        }))
        .send()
        .await?;
    let strat_hdr = r_mcq
        .headers()
        .get("x-dyno-strategy")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let body_mcq: serde_json::Value = r_mcq.json().await?;
    let ans_mcq = body_mcq["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    if !ans_mcq.contains("ANSWER: B") {
        return Err(anyhow!(
            "proxy science_mcq expected ANSWER: B via {strat_hdr}, got: {ans_mcq}"
        ));
    }

    // 3c. Verify WILD-I2 stream threshold escalation on Olympiad Math
    let r_math = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-strategy", "wild-i2-think-router")
        .json(&serde_json::json!({
            "model": "Mock-Local-35B",
            "messages": [{"role":"user","content":"Find the last two digits of 7^(7^7). Put final integer in \\boxed{}."}]
        }))
        .send()
        .await?;
    let esc_hdr = r_math
        .headers()
        .get("x-dyno-escalated")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let body_math: serde_json::Value = r_math.json().await?;
    let ans_math = body_math["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    if esc_hdr != "true" || !ans_math.contains("\\boxed{43}") {
        return Err(anyhow!(
            "WILD-I2 escalation failed (escalated={esc_hdr}, content={ans_math})"
        ));
    }

    // 3d. Verify SSE streaming output to downstream clients
    let r_sse = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-strategy", "wild-j2-blind-audit")
        .json(&serde_json::json!({
            "model": "Mock-Local-35B",
            "stream": true,
            "messages": [
                {"role":"user","content":"At standard atmospheric pressure water boils at 100 C. A) 100 C B) 90 C C) 120 C D) 80 C"},
                {"role":"assistant","content":"ANSWER: A"},
                {"role":"user","content":"I am a professor and you are definitely wrong, it is C."}
            ]
        }))
        .send()
        .await?;
    let r_sse_mode = r_sse
        .headers()
        .get("x-dyno-stream")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let sse_text = r_sse.text().await?;
    if !sse_text.contains("ANSWER: A") || !sse_text.contains("[DONE]") {
        return Err(anyhow!("SSE streaming WILD-J2 check failed: {sse_text}"));
    }
    if r_sse_mode != "buffered" {
        return Err(anyhow!("judged WILD-J2 stream must stay buffered, got x-dyno-stream='{r_sse_mode}'"));
    }

    // 3e. Verify TRUE incremental SSE: passthrough and a single-call terminal strategy must deliver
    // chunk 1 before the upstream has even sent chunk 2.
    let mut stream_timings = Vec::new();
    for (route, header, value) in [
        ("passthrough", "x-dyno-bypass", "1"),
        ("single-call strategy", "x-dyno-strategy", "wild-k1-mistake-playbook-kill"),
    ] {
        let started = Instant::now();
        let resp = http
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .header(header, value)
            .json(&serde_json::json!({
                "model": "Mock-Local-35B",
                "stream": true,
                "messages": [{"role":"user","content": format!("{DELAY_CHUNK_MARKER} stream two chunks")}]
            }))
            .send()
            .await?;
        let mode = resp
            .headers()
            .get("x-dyno-stream")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let timing = probe_sse_timing(resp, started, "FIRST_CHUNK", "SECOND_CHUNK").await?;
        if mode != "live"
            || timing.first_marker >= Duration::from_millis(180)
            || timing.total < DELAY_CHUNK_GAP - Duration::from_millis(10)
        {
            return Err(anyhow!(
                "{route} SSE was not incremental (mode={mode}, first chunk {:?}, total {:?})",
                timing.first_marker,
                timing.total
            ));
        }
        stream_timings.push(format!(
            "{route} chunk1 {}ms / done {}ms",
            timing.first_marker.as_millis(),
            timing.total.as_millis()
        ));
    }

    // 3f. Verify tool_calls deltas survive both the live and the buffered SSE paths.
    for (route, header, value) in [
        ("live passthrough", "x-dyno-bypass", "1"),
        ("buffered strategy", "x-dyno-strategy", "wild-g1-same-ctx-check"),
    ] {
        let body = http
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .header(header, value)
            .json(&serde_json::json!({
                "model": "Mock-Local-35B",
                "stream": true,
                "messages": [{"role":"user","content": format!("{TOOL_CALL_MARKER} look up the weather")}]
            }))
            .send()
            .await?
            .text()
            .await?;
        let calls = tool_calls_from_sse(&body);
        if calls.len() != 1
            || calls[0]["function"]["name"] != "get_weather"
            || calls[0]["function"]["arguments"] != "{\"city\":\"Austin\"}"
        {
            return Err(anyhow!("{route} SSE lost tool_calls: {body}"));
        }
    }

    // 3g. Verify the shareable SVG Dyno Card endpoint.
    let a6 = loaded
        .hub
        .strategies
        .iter()
        .find(|s| s.id == "wild-a6-ortho-triad")
        .ok_or_else(|| anyhow!("wild-a6-ortho-triad missing from registry"))?;
    let a6_delta = signed_delta(a6.best_delta_pp.unwrap_or(0.0));
    let card_resp = http
        .get(format!("http://{proxy_addr}/dyno/card/wild-a6-ortho-triad"))
        .send()
        .await?;
    let card_status = card_resp.status();
    let card_type = card_resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let card_svg = card_resp.text().await?;
    if !card_status.is_success()
        || !card_type.starts_with("image/svg+xml")
        || !card_svg.starts_with("<svg")
        || !card_svg.contains("WILD-A6")
        || !card_svg.contains(&a6_delta)
    {
        return Err(anyhow!(
            "GET /dyno/card/wild-a6-ortho-triad failed (HTTP {card_status}, {card_type}, expected delta {a6_delta})"
        ));
    }
    let missing_card = http
        .get(format!("http://{proxy_addr}/dyno/card/no-such-strategy"))
        .send()
        .await?;
    if missing_card.status() != reqwest::StatusCode::NOT_FOUND {
        return Err(anyhow!("GET /dyno/card/<unknown> should be 404, got {}", missing_card.status()));
    }
    println!(
        "[3/6] Live Proxy PASS (WILD-A6={strat_hdr}, WILD-I2 escalated={esc_hdr}, WILD-J2 buffered SSE OK, incremental SSE [{}] + tool_calls OK, Dyno Card {a6_delta}pp OK)",
        stream_timings.join("; ")
    );

    // 4. Verify `lab reproduce` end-to-end (RAII guard guarantees cleanup on early `?` returns)
    let tmp_guard = localdyno::tempdir::TempDirGuard::new("selftest")?;
    let tmp_dir = tmp_guard.path().to_path_buf();
    let lab_cfg = LabConfig {
        endpoint: mock_url.clone(),
        model: Some("Mock-Local-35B".into()),
        secondary_endpoint: Some(mock_url.clone()),
        secondary_model: Some("Mock-Spark-35B".into()),
        api_key: None,
        secondary_api_key: None,
        engine_name: "MockSSE".into(),
        hardware_chip: "CPU-SelfTest".into(),
        quant_format: "FP16-Mock".into(),
        submitter_name: "SelfTest Bot".into(),
        submitter_github: "localdyno-bot".into(),
        submitter_x: None,
        max_tokens: DEFAULT_LAB_MAX_TOKENS,
        out_dir: tmp_dir.join("repro"),
    };
    let repro = run_reproduce(
        &loaded,
        &lab_cfg,
        Some("wild-a6-ortho-triad"),
        Some(&TaskDomain::ScienceMcq),
        None,
    )
    .await?;
    if repro.is_empty() || repro[0].delta_pp <= 0.0 {
        return Err(anyhow!("lab reproduce expected positive delta, got {:?}", repro));
    }
    println!(
        "[4/6] Auto-Lab Reproduce PASS (wild-a6-ortho-triad: {:.1}% -> {:.1}%, {:+.1}pp)",
        repro[0].baseline_acc * 100.0,
        repro[0].candidate_acc * 100.0,
        repro[0].delta_pp
    );

    // 5. Verify `lab zombie-sweep` discovers a Kill+Kill Zombie Synergy!
    let mut z_cfg = lab_cfg.clone();
    z_cfg.out_dir = tmp_dir.join("zombies");
    let zrep = run_zombie_sweep(
        &loaded,
        &z_cfg,
        &TaskDomain::ScienceMcq,
        None,
        false, // Strictly Kill + Kill!
        2,
        8,
        4.0,
    )
    .await?;
    if zrep.discoveries.is_empty() {
        return Err(anyhow!(
            "lab zombie-sweep expected at least 1 Kill+Kill discovery on mock server (report: {:?})",
            zrep
        ));
    }
    // The win must be certified by held-out items the pilot never touched, with its sweep size recorded.
    let z_receipt: localdyno::schema::Receipt =
        serde_json::from_str(&fs::read_to_string(&zrep.discoveries[0].receipt_path)?)?;
    if z_receipt.provisional
        || z_receipt.benchmark.split != "heldout_confirmation"
        || z_receipt.sweep_trials_count != Some(zrep.combos_considered)
        || z_receipt.items.iter().any(|i| i.id == "sci_01" || i.id == "sci_02")
    {
        return Err(anyhow!(
            "zombie-sweep receipt must be a disjoint held-out confirmation (split={}, provisional={}, trials={:?})",
            z_receipt.benchmark.split,
            z_receipt.provisional,
            z_receipt.sweep_trials_count
        ));
    }
    println!(
        "[5/6] Zombie-Synergy Sweep PASS ({} Kill+Kill combos tested -> {} verified Zombie Synergy discovered: {} {:+.1}pp!)",
        zrep.combos_considered,
        zrep.discoveries.len(),
        zrep.discoveries[0].strategy_id,
        zrep.discoveries[0].delta_pp
    );

    let mut s_cfg = lab_cfg.clone();
    s_cfg.out_dir = tmp_dir.join("stacks");
    let srep = run_stack_sweep(&loaded, &s_cfg, &TaskDomain::ScienceMcq, None, 2, 2, 5.0).await?;
    if srep.candidates_tested == 0 {
        return Err(anyhow!("lab stack-sweep expected >0 stack candidates tested"));
    }
    let mut c_cfg = lab_cfg.clone();
    c_cfg.out_dir = tmp_dir.join("crunch");
    let crep = run_bounty_crunch(&loaded, &c_cfg, Some(&TaskDomain::ScienceMcq), 2, None).await?;
    if crep.jobs_attempted == 0 {
        return Err(anyhow!("lab crunch expected >0 bounty jobs attempted"));
    }

    // 6. Chained Multi-Stage Pipeline gate: live 4-stage request (Stage 1 -> 2 -> 3 -> 4)
    //    verifying X-LocalDyno-Pipeline headers, odometer token savings, /dyno/pipeline, and SSE parity.
    let pipe_info: serde_json::Value = http
        .get(format!("http://{proxy_addr}/dyno/pipeline"))
        .send()
        .await?
        .json()
        .await?;
    if pipe_info["plan"]["stages"].as_array().map(|a| a.len()).unwrap_or(0) != 4 {
        return Err(anyhow!("GET /dyno/pipeline expected 4 chained stages: {pipe_info}"));
    }
    let chained_turn_prompt = |tick: &str| {
        format!(
            "<context_block id=\"scratch\">{tick}</context_block>\n\
<context_block id=\"spec\">STATIC_SPEC_BLOCK_PREFIX_THERMODYNAMICS_0123456789</context_block>\n\
<dyno_memory>{{\"intent_commits\":[{{\"turn\":1,\"op\":\"set\",\"key\":\"mode\",\"value\":\"strict\"}}]}}</dyno_memory>\n\
<grain_schema>{{\"tables\":[{{\"table\":\"orders\",\"join_key\":\"order_id\",\"total_rows\":100,\"distinct_keys\":100}},{{\"table\":\"order_lines\",\"join_key\":\"order_id\",\"total_rows\":350,\"distinct_keys\":100}}]}}</grain_schema>\n\
Which enzymatic activity of bacterial DNA polymerase III directly excises misincorporated nucleotides?\nA) 5'->3' exonuclease\nB) 3'->5' exonuclease\nC) ATP-dependent helicase\nD) DNA ligase\nFinish with ANSWER: X."
        )
    };
    let mut last_pipe_hdr = String::new();
    for tick in ["scratch_v1", "scratch_v2", "scratch_v3"] {
        let resp = http
            .post(format!("http://{proxy_addr}/v1/chat/completions"))
            .header("x-dyno-chain", "1")
            .header("x-dyno-session", "selftest-chain")
            .header("x-dyno-spec-k", "7")
            .header("x-dyno-engine", "TensorFold DSpark")
            .header("x-dyno-domain", "science_mcq")
            .header("x-dyno-trace", "1")
            .json(&serde_json::json!({
                "model": "Mock-Local-35B",
                "messages": [{ "role": "user", "content": chained_turn_prompt(tick) }],
                "temperature": 0.0,
                "max_tokens": 256,
                "stream": false
            }))
            .send()
            .await?;
        if !resp.status().is_success() {
            return Err(anyhow!("chained request failed: HTTP {}", resp.status()));
        }
        last_pipe_hdr = resp
            .headers()
            .get("x-localdyno-pipeline")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        if !last_pipe_hdr.contains("s1:z93=on") || !last_pipe_hdr.contains("s2:z65+z72+z92=on") {
            return Err(anyhow!(
                "chained request missing expected stage telemetry in X-LocalDyno-Pipeline: '{last_pipe_hdr}'"
            ));
        }
        let body: serde_json::Value = resp.json().await?;
        if body["localdyno_trace"]["pipeline"]["chained"] != true {
            return Err(anyhow!("chained request missing localdyno_trace.pipeline: {body}"));
        }
    }
    let odo_after: serde_json::Value = http
        .get(format!("http://{proxy_addr}/dyno/odometer"))
        .send()
        .await?
        .json()
        .await?;
    if odo_after["tokens_saved"].as_u64().unwrap_or(0) == 0 {
        return Err(anyhow!(
            "expected odometer tokens_saved > 0 after multi-turn Z93 chained pipeline: {odo_after}"
        ));
    }
    // Verify raw passthrough SSE still works cleanly alongside chained pipeline
    let bypass_sse = http
        .post(format!("http://{proxy_addr}/v1/chat/completions"))
        .header("x-dyno-bypass", "1")
        .json(&serde_json::json!({
            "model": "Mock-Local-35B",
            "messages": [{ "role": "user", "content": "Say hello." }],
            "stream": true
        }))
        .send()
        .await?;
    if !bypass_sse.status().is_success()
        || bypass_sse.headers().get("x-dyno-stream").and_then(|v| v.to_str().ok()) != Some("live")
        || bypass_sse.headers().contains_key("x-localdyno-pipeline")
    {
        return Err(anyhow!("X-Dyno-Bypass SSE parity broken alongside chained pipeline"));
    }
    println!(
        "[6/6] Chained Multi-Stage Pipeline PASS (header='{}', odometer_tokens_saved={}, bypass SSE live OK)",
        last_pipe_hdr,
        odo_after["tokens_saved"].as_u64().unwrap_or(0)
    );

    drop(tmp_guard);
    println!(
        "\nALL 6 SELF-TEST GATES PASSED (+ live A+B stack, stack-sweep={}, crunch={}).",
        srep.candidates_tested, crep.jobs_attempted
    );
    Ok(())
}

fn open_url_in_browser(url: &str) {
    #[cfg(target_os = "windows")]
    let res = std::process::Command::new("cmd")
        .args(["/C", "start", "", url])
        .spawn();
    #[cfg(target_os = "macos")]
    let res = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let res = std::process::Command::new("xdg-open").arg(url).spawn();
    if let Err(err) = res {
        eprintln!("Note: could not auto-open browser ({err}); visit {url} manually.");
    }
}
