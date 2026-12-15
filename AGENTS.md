# AGENTS.md — AI Agent Operating Guide for LocalDyno

This repository is built **Agent-First**. Whether you are **Claude Code, OMP (Oh My Pi), Pi, Antigravity, Codex, Cursor, Windsurf, or OpenCode**, use the structured Rust interfaces below instead of hand-editing generated files or scraping HTML.

## Supported Upstreams (Local Engines AND Hosted OpenAI-Compatible APIs)

LocalDyno is **not restricted to local inference engines**. It sits in front of **any OpenAI-compatible upstream** -- local servers (`TensorFold`, `vLLM`, `SGLang`, `llama.cpp`, `ExLlamaV3/TabbyAPI`) **or** hosted cloud APIs (`Z.AI` / GLM Coding Plan, `OpenRouter`, `DeepSeek API`, `Together`, `Fireworks`, `Groq`, etc.) -- or mixes both behind one single port with isolated per-rig API keys:

```bash
# Hosted API directly (e.g. Z.AI):
localdyno serve --upstream https://api.z.ai/api/paas/v4 --api-key "$ZAI_API_KEY" --chain --profile fast-agent

# Local GPU rig + hosted API together behind one port (full native guards + isolated keys):
localdyno serve \
  --upstream http://127.0.0.1:8890/v1 \
  --rig zai=https://api.z.ai/api/paas/v4 \
  --rig-key zai="$ZAI_API_KEY" \
  --chain
```

- **Prompt caching preserved:** Multi-turn, `tools[]`, and `cache_control` requests preserve byte-identical Turn 1->2 prefixes and pass through `prompt_tokens_details.cached_tokens`, Anthropic `cache_control` / `cache_read_input_tokens` / `cache_creation_input_tokens`, and OpenAI Responses `prompt_cache_key` / `input_tokens_details.cached_tokens`.
- **Interactive coding-agent safety:** Pass `--no-python-sandbox` (or `LOCALDYNO_NO_PYTHON_SANDBOX=1`) to globally disable ALL host Python subprocesses (`R29`, `R32`, `/dyno/verify/formal` `assert_gate`, and DAG `op: sandbox_exec`; verified via `GET /dyno/pipeline` `"python_sandbox_enabled": false`). Without that flag, `tools[]` turns still never trigger `R29`, and `X-Dyno-Swap-Router: 0` / `X-Dyno-Assert-Gate: 0` disable them per request.

## Quick Start for Agents

1. **MCP Server (Recommended):** Run `localdyno mcp --registry .` (pure-Rust stdio JSON-RPC 2.0, zero external runtimes). Exposes **15 tools** (`localdyno_list_slots`, `localdyno_rig_and_stack`, `localdyno_validate_submission`, `localdyno_reproduce_champion`, `localdyno_zombie_sweep`, `localdyno_submit`, `localdyno_sync_hub`, `localdyno_list_bounties`, `localdyno_stack_sweep`, `localdyno_crunch_bounties`, `localdyno_scout_repos`, `localdyno_next_mission`, `localdyno_research_frontier`, `localdyno_import_repo`, `localdyno_pipeline_session`), **2 prompts** (`onboard_researcher`, `import_research_repo`), and 4 resources (`localdyno://llms.txt`, `localdyno://hub.json`, `localdyno://schemas/strategy-v1.json`, `localdyno://schemas/receipt-v1.json`).
2. **CLI with `--json`:** Every inspection/lab/submit command accepts global `--json` and emits clean JSON to stdout (logs go to stderr).
   - `localdyno --json slots [--profile balanced|max-iq|fast-agent|coding-agent|low-vram]`
   - `localdyno --json missions [--profile balanced|max-iq|fast-agent] [--model <id>]`
   - `localdyno --json frontier [--profile balanced|max-iq|fast-agent] [--wild-prompt]`
   - `localdyno --json bounties`
   - `localdyno --json tune --upstream <http://host:port/v1 | mock> [--rig [LABEL=]URL]... [--profile <profile>]` (repeat `--rig` for 2, 3, 4+ machines; the snapshot lists every rig under `rig.rigs`)
   - `localdyno --json lab stack-sweep --endpoint <URL> --domain <domain> --max-depth 3`
   - `localdyno --json lab crunch --endpoint <URL> --max-jobs 3`
   - `localdyno --json submit --dir local_runs/crunch --check-only` (6-Gate PR Readiness Checklist!)
   - `localdyno --json pr-check --base origin/main`
3. **Live Proxy Machine Endpoints:** When `localdyno serve --chain --open` is running:
   - `GET /` — Live Interactive Hub Cockpit (`docs/index.html`)
   - `GET /llms.txt` — concise machine playbook
   - `GET /schemas/strategy-v1.json` & `GET /schemas/receipt-v1.json` — exact JSON Schemas
   - `GET /data/hub.json` — full verified registry index
   - `GET /dyno/rig`, `GET /dyno/odometer`, `GET /dyno/pipeline`, `GET /dyno/stack`, `GET /dyno/profiles`, `GET /dyno/models`, `GET /dyno/missions`, `GET /dyno/frontier` — live GPU/model auto-detection, persistent Lifetime Token Odometer (measured `prompt_tokens_trimmed` / `avoided_upstream_calls` / `expanded_output_bytes` vs `estimated_prefix_tokens_reused`), 4-Stage Chained Pipeline plan, 5-layer stack, Goal Profile Champion boards, Model Dyno Sheets, prioritized prompt-injection-safe Agent Missions, and Cross-LLM Research Frontier + Contrarian Wild-Ideation Prompt
   - `POST /v1/chat/completions`, `POST /v1/messages` (Anthropic Messages), and `POST /v1/responses` (OpenAI Responses): OpenAI-compatible smart proxy with automatic workload routing, streaming and buffered tool-call schema + grounding firewall, loop detection and recovery, long-document slicing, prefix reordering, lazy tool-result handles, agent security policies, exact operators, and zero-gold formal verifiers. Full flag, header, and endpoint reference: [docs/configuration.md](docs/configuration.md). Compiled mechanism map: [docs/how-it-works.md](docs/how-it-works.md).
   - Runtime guarantees: transparent lazy-handle loop (`X-LocalDyno-Z100-Loop`), in-memory odometer with coalesced disk flush (`GET /dyno/odometer`), staged 2-first science escrow (`escalated_2way_agree` skips third vote), strict truncation propagation, faithful DAG executability filtering (never auto-dispatches placeholder `depends_on` manifests), and `X-Dyno-Bypass: 1` clean streaming and buffered passthrough. See `docs/llms.txt`.
   - `POST /dyno/validate-upload` — instant schema + McNemar + collision + privacy audit
   - `POST /dyno/sync` — zero-downtime hot-reload of verified Champions

## Repo Layout & Invariants

- `registry/strategies/*.yaml` — Declarative `localdyno-strategy-v1` manifests (no untrusted code).
- `registry/receipts/*.json` — Paired A-vs-B `localdyno-receipt-v1` evidence files (Wins AND Honest Kills).
- `registry/scout_watchlist.yaml` & `registry/scout_intake.json` — Automated community repo watchlist & quarantined scout leads (unverified external wins/kills until paired LocalDyno eval passes).
- `docs/data/hub.json`, `docs/assets/readme/auto-*.svg`, and auto-synced blocks in `README.md`, `docs/benchmarks.md`, and `docs/how-it-works.md` are **generated artifacts**; never hand-edit them. Always rebuild via `localdyno build-index` and verify via `localdyno build-index --check`.
- `skills/localdyno/SKILL.md` — Portable Agent Skill ready to copy into `.agents/skills/` or `.claude/skills/`.
- `docs/testing-and-promotion.md` — Full testing battery, exact Rust verdict/ranking formulas, and always-on synergy stacking lifecycle.

## Mandatory Pre-PR Verification Gates

Before opening any PR or committing registry changes, run and pass:

```bash
cargo test
localdyno validate --strict
localdyno build-index --check
localdyno self-test
```

## Non-Negotiable Safety & Scientific Gates

- **Never leak local host PII:** `src/privacy.rs` fails validation if any file contains home paths (`/home/...`, `C:\Users\...`), RFC1918 LAN IPs, Tailscale `100.x` IPs, or API keys.
- **Never inflate verdicts:** `src/stats.rs` recomputes exact log-space two-sided McNemar `p`, Wilson 95% CI, cap-guard, and `Verdict` from per-item binary outcomes.
- **Respect the 5-layer boundary:** `proxy_dag` and `sampling` run live in `localdyno serve`; `engine_kernel`, `quant_recipe`, and `whitebox_hooks` are cross-checked and rendered as engine-launch/weight-prep blueprints.

## Disk Ownership & Cleanup Hygiene

- **Clean up every temporary resource you create:** Every agent session owns its own disposable git worktrees, temp `CARGO_TARGET_DIR` build caches, benchmark state dirs, and superseded binaries. Remove them immediately on completion, failure, or cancellation (`git worktree remove` + `git worktree prune`), and never leave finished pushed-to-GitHub scratch builds behind.
- **Never leak temp dirs from tests/CLI:** Always allocate test/CLI scratch dirs through `localdyno::tempdir::TempDirGuard` (RAII drop cleanup on both panics and early `?` returns) instead of manual `remove_dir_all` at the end of a function.
- **Prevent Rust `target/debug` bloat:** On disk-constrained hosts (especially Windows MSVC), configure `[profile.dev] debug = 0; incremental = false` in `~/.cargo/config.toml` and run `cargo clean --profile dev` whenever `target/debug` grows past `5–10 GiB`.
- **Safe deletion only:** Never delete by broad wildcard across shared `%TEMP%` or another active session's live binary/worktree/state dir — verify ownership and inactivity before removing.
