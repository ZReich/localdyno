# CLAUDE.md — Claude Code Instructions for LocalDyno

See [`AGENTS.md`](./AGENTS.md) and [`skills/localdyno/SKILL.md`](./skills/localdyno/SKILL.md) for the full agent playbook.

## Fast Claude Code Setup (1 Command)

Connect LocalDyno's built-in pure-Rust stdio MCP server directly to Claude Code:

```bash
claude mcp add localdyno -- localdyno mcp --registry .
```

Once connected, prefer MCP tool calls (`localdyno_rig_and_stack`, `localdyno_list_slots`, `localdyno_validate_submission`, `localdyno_reproduce_champion`, `localdyno_zombie_sweep`, `localdyno_submit`, `localdyno_sync_hub`) over manual YAML/JSON guesswork.

## Supported Upstreams (Local Engines and Hosted Cloud APIs)

LocalDyno works in front of **any OpenAI-compatible upstream** -- local GPU engines (`TensorFold`, `vLLM`, `SGLang`, `llama.cpp`, `ExLlamaV3`) **and** hosted cloud providers (`Z.AI`, `OpenRouter`, `DeepSeek API`, `Together`, `Fireworks`, `Groq`), or both behind one port with isolated `--rig-key LABEL=KEY` credentials and full prompt-cache preservation:

```bash
localdyno serve --upstream https://api.z.ai/api/paas/v4 --api-key "$ZAI_API_KEY" --chain --profile fast-agent
```

Interactive streaming and `tools[]` agent turns preserve Turn 1->2 KV caches; pass `--no-python-sandbox` (or `LOCALDYNO_NO_PYTHON_SANDBOX=1`) to globally disable all host Python subprocesses (`R29`, `R32`, `/dyno/verify/formal` `assert_gate`, and DAG `sandbox_exec`).

## CLI Workflow (with `--json`)

```bash
# Detect hardware & compose 5-layer cross-checked stack for a local model
localdyno --json tune --upstream http://127.0.0.1:8890/v1

# Run paired A-vs-B Champion reproduction & generate PR-ready receipt.json
localdyno --json lab reproduce --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --submitter-github <your-handle>

# Hunt Kill + Kill Zombie Synergies
localdyno --json lab zombie-sweep --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --submitter-github <your-handle>

# Validate, cross-check, stage, rebuild hub.json, and open a PR
localdyno --json submit --strategy path/to/strategy.yaml --receipt path/to/receipt.json --open-pr
```

## Required CI Checks Before Committing

```bash
cargo test
localdyno validate --strict
localdyno build-index --check
localdyno self-test
```

Never hand-edit `docs/data/hub.json` (regenerate with `localdyno build-index`). Never commit local usernames, `/home/...` or `C:\Users\...` paths, private LAN/Tailscale IPs, or secrets.
