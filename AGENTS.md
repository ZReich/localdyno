# AGENTS.md — AI Agent Operating Guide for LocalDyno

This repository is built **Agent-First**. Whether you are **Claude Code, Antigravity, Codex, Cursor, Windsurf, or OpenCode**, use the structured Rust interfaces below instead of hand-editing generated files or scraping HTML.

## Quick Start for Agents

1. **MCP Server (Recommended):** Run `localdyno mcp --registry .` (pure-Rust stdio JSON-RPC 2.0, zero external runtimes). Exposes 7 tools (`localdyno_list_slots`, `localdyno_rig_and_stack`, `localdyno_validate_submission`, `localdyno_reproduce_champion`, `localdyno_zombie_sweep`, `localdyno_submit`, `localdyno_sync_hub`) and 4 resources (`localdyno://llms.txt`, `localdyno://hub.json`, `localdyno://schemas/strategy-v1.json`, `localdyno://schemas/receipt-v1.json`).
2. **CLI with `--json`:** Every inspection/lab/submit command accepts global `--json` and emits clean JSON to stdout (logs go to stderr).
   - `localdyno --json slots`
   - `localdyno --json tune --upstream <http://host:port/v1 | mock>`
   - `localdyno --json validate --strict`
   - `localdyno --json submit --strategy <yaml> --receipt <json> [--open-pr]`
   - `localdyno --json agent-init`
3. **Live Proxy Machine Endpoints:** When `localdyno serve` is running:
   - `GET /llms.txt` — concise machine playbook
   - `GET /schemas/strategy-v1.json` & `GET /schemas/receipt-v1.json` — exact JSON Schemas
   - `GET /data/hub.json` — full verified registry index
   - `GET /dyno/rig` & `GET /dyno/stack` — live GPU/model auto-detection & 5-layer cross-checked stack
   - `POST /dyno/validate-upload` — instant schema + McNemar + collision + privacy audit
   - `POST /dyno/sync` — zero-downtime hot-reload of verified Champions

## Repo Layout & Invariants

- `registry/strategies/*.yaml` — Declarative `localdyno-strategy-v1` manifests (no untrusted code).
- `registry/receipts/*.json` — Paired A-vs-B `localdyno-receipt-v1` evidence files (Wins AND Honest Kills).
- `docs/data/hub.json` — **Generated file**; never hand-edit. Always rebuild via `localdyno build-index` and verify via `localdyno build-index --check`.
- `skills/localdyno/SKILL.md` — Portable Agent Skill ready to copy into `.agents/skills/` or `.claude/skills/`.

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
