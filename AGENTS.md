# AGENTS.md — AI Agent Operating Guide for LocalDyno

This repository is built **Agent-First**. Whether you are **Claude Code, OMP (Oh My Pi), Pi, Antigravity, Codex, Cursor, Windsurf, or OpenCode**, use the structured Rust interfaces below instead of hand-editing generated files or scraping HTML.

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
   - `POST /v1/chat/completions`, `POST /v1/messages` (Anthropic Messages / Claude Code), & `POST /v1/responses` (OpenAI Responses / Codex) — multi-protocol smart proxy with Zero-XML workload routing (`X-LocalDyno-Workload`), streaming + non-streaming fail-closed `Z22b` Tool Schema Firewall (`X-LocalDyno-Tool-Firewall`), DeepSeek/Qwen4/Inkling/GLM Model Rescue (`X-LocalDyno-Model-Rescue`), `Z96` Forced-Slot Express (`X-LocalDyno-Forced-Slot`), `A15` Information Diode + `Z97` Commit Receipt + `Z113` Delegation Intersection + `Z114` Budget Conservation (`POST /dyno/guard/policy`, `GET /dyno/guard/state`, `X-LocalDyno-Agent-Guard`), `Z100` Lazy Materialization on oversized tool outputs (`X-LocalDyno-Lazy-Handles` + `POST /dyno/handle/query`), `Z101` Type Ripple (`X-LocalDyno-Type-Ripple` + `POST /dyno/ripple/scan`), `Z106` Adaptive Science Escrow (`X-Dyno-Escrow: 1`, `X-LocalDyno-Escrow`), `Z98`/`Z111`/`Z112` Exact Operators (`POST /dyno/exact/solve`, `X-LocalDyno-Exact-Ops`), `BLOCK4-A2` Equation Salvage (`POST /dyno/salvage/extract`, `X-LocalDyno-Equation-Salvage`), `BLOCK4-G18` Byte-Span Provenance Lock (`POST /dyno/provenance/verify`, `X-Dyno-Provenance: 1`, `X-LocalDyno-Provenance-Lock`), `BLOCK4-G5` ddmin Patch Minimizer (`POST /dyno/patch/minimize`), `BLOCK4-A16` Point-of-No-Return Backward Reachability Guard (admin-gated `POST /dyno/guard/policy`), Wave 5 zero-gold formal verifiers (`POST /dyno/verify/formal`, `X-LocalDyno-Formal-Verify`: `N26` HM unify, `N38` CFG `LL(1)`, `N35` live SQL Window/CTE guard, `N58` VLSM CIDR, `N36` SemVer CVE SAT, `N53` Fencing-CAS/VClock, Tier-3 Zero-FLOP constraint polisher), multi-turn tool-history preservation, opt-in `X-Dyno-Compiler: z89`, strict session isolation (`X-Dyno-Session`), and `X-Dyno-Bypass: 1` A/B toggle
   - Wave 4 shim guarantees: transparent `Z100` loop (the proxy answers `dyno_slice_handle` itself, max 2 rounds, `X-LocalDyno-Z100-Loop: resolved(N_rounds)`; clients never see the synthetic tool), in-memory odometer with a coalesced background disk flush (`GET /dyno/odometer` and shutdown flush), staged 2-first `Z106` escrow (`X-LocalDyno-Escrow: escalated_2way_agree` skips the third vote), strict truncation/error propagation (`finish_reason: "incomplete"` on dropped streams, Anthropic `max_tokens` + `event: error`, Responses `status: "incomplete"`), and DAG single-flight execution of shared nodes. See `docs/llms.txt`.
   - `POST /dyno/validate-upload` — instant schema + McNemar + collision + privacy audit
   - `POST /dyno/sync` — zero-downtime hot-reload of verified Champions

## Repo Layout & Invariants

- `registry/strategies/*.yaml` — Declarative `localdyno-strategy-v1` manifests (no untrusted code).
- `registry/receipts/*.json` — Paired A-vs-B `localdyno-receipt-v1` evidence files (Wins AND Honest Kills).
- `registry/scout_watchlist.yaml` & `registry/scout_intake.json` — Automated community repo watchlist & quarantined scout leads (unverified external wins/kills until paired LocalDyno eval passes).
- `docs/data/hub.json`, `docs/assets/readme/auto-*.svg`, & `README.md` (`<!-- LOCALDYNO:AUTO-STATS:START -->`) — **Generated artifacts**; never hand-edit. Always rebuild via `localdyno build-index` and verify via `localdyno build-index --check`.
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
