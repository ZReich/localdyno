# CLAUDE.md — Claude Code Instructions for LocalDyno

See [`AGENTS.md`](./AGENTS.md) and [`skills/localdyno/SKILL.md`](./skills/localdyno/SKILL.md) for the full agent playbook.

## Fast Claude Code Setup (1 Command)

Connect LocalDyno's built-in pure-Rust stdio MCP server directly to Claude Code:

```bash
claude mcp add localdyno -- localdyno mcp --registry .
```

Once connected, prefer MCP tool calls (`localdyno_rig_and_stack`, `localdyno_list_slots`, `localdyno_validate_submission`, `localdyno_reproduce_champion`, `localdyno_zombie_sweep`, `localdyno_submit`, `localdyno_sync_hub`) over manual YAML/JSON guesswork.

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
