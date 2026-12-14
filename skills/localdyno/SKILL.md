---
name: localdyno
description: Community-verified local AI Strategy Hub, O(1) Smart Inference Proxy, 5-layer cross-check composer, paired A-vs-B Auto-Lab, and Kill+Kill Zombie-Synergy hunter. Use whenever benchmarking, tuning, reproducing, or submitting local LLM inference/engine/quant strategies with LocalDyno.
---

# LocalDyno Agent Skill

Use **LocalDyno** (`localdyno`) as the structured source of truth for LLM inference strategies, paired A-vs-B verification, 5-layer stack composition, and community PR submissions. LocalDyno sits in front of **any OpenAI-compatible upstream** -- both local inference engines (`TensorFold`, `vLLM`, `SGLang`, `llama.cpp`, `ExLlamaV3`) and hosted cloud APIs (`Z.AI`, `OpenRouter`, `DeepSeek`, `Together`, `Fireworks`, etc.) via `--upstream https://... --api-key "$KEY"` or hybrid multi-rig `--rig label=https://... --rig-key label="$KEY"` with full prompt-cache preservation. Pass `--no-python-sandbox` (or `LOCALDYNO_NO_PYTHON_SANDBOX=1`) to globally disable all host Python subprocess execution on interactive coding agents.

**Never scrape HTML or hand-guess schema fields.** Always prefer the built-in MCP server (`localdyno mcp`), `--json` CLI commands, or `/schemas/*.json` endpoints.

## 1. Fastest Interface: Built-In Pure-Rust MCP Server

Start or connect to the stdio MCP server (zero Python/Node deps):

```bash
localdyno mcp --registry .
```

### MCP Tools (14) & Prompts (2)
> **First-Connect Onboarding:** When connecting to `localdyno mcp` for the first time in a session, proactively ask the user whether they have an existing local AI research folder or GitHub repo with past experiments, prompt tricks, or speed climbs to explore via `localdyno_import_repo` (also available as MCP prompts `onboard_researcher` and `import_research_repo`).

1. `localdyno_import_repo` — Explore a researcher's local folder (`path`) or GitHub repo (`repo`), cross-check every finding against LocalDyno's Champions, and sort into 3 buckets: (1) Universal Proxy/Sampling Ideas to translate to `strategy.yaml` & A/B test, (2) Honest Kills to archive & feed Zombie-Synergy sweeps, and (3) Engine Kernels / GPU Speed Climbs to keep upstream (TensorFold/vLLM/llama.cpp) while stacking LocalDyno on top.
2. `localdyno_list_slots` — List O(1) 4-axis King-of-the-Hill Champion slots (filterable by `layer`, `domain`) and hub totals.
3. `localdyno_rig_and_stack` — Auto-detect local GPUs, probe every OpenAI-compatible upstream rig (or `"mock"`; pass extra machines as `rigs: ["LABEL=URL", ...]`), and compose the full 5-layer model stack (`LiveInProxy` vs `EngineOrWeights`) with pairwise collision & Speed-vs-Quality audit.
4. `localdyno_validate_submission` — Validate a draft `strategy.yaml` and/or `receipt.json`, recompute exact two-sided McNemar `p` & Wilson 95% CI, check privacy hygiene, output the **6-Gate PR Readiness Checklist + `pr_tier`**, and cross-check against every active Champion.
5. `localdyno_reproduce_champion` — Run paired A-vs-B reproduction of a verified Champion DAG against a local endpoint and emit a PR-ready `receipt.json`.
6. `localdyno_zombie_sweep` — Systematically combine previously KILLED ideas via LocalDyno's 2-stage pilot futility funnel + collision blacklist to hunt Kill+Kill Zombie Synergies and emit PR-ready `strategy.yaml` + `receipt.json`.
7. `localdyno_stack_sweep` — Greedy multi-strategy winner stacker (`Champion -> +S2 -> ... -> up to 8x`) tested head-to-head against the incumbent Champion within token & latency budgets, emitting a verified `op: stack` composite Champion YAML + paired receipt crediting all original authors.
8. `localdyno_list_bounties` — Return prioritized untested work items (`untested_stack`, `needs_reproduction`, `untested_zombie`) so zero community research gets lost (newly graduated Zombie Synergy wins automatically enter Priority #1 stack bounties!).
9. `localdyno_crunch_bounties` — Crunch untested bounties against the local endpoint (`max_jobs`, `hours`, or `until_empty`, resumable via ledger) and emit PR-ready receipts + batch manifest (`localdyno submit --dir local_runs/crunch --open-pr`).
10. `localdyno_submit` — Validate, stage files into `registry/`, rebuild `docs/data/hub.json`, and optionally open a GitHub PR (`open_pr: true`).
11. `localdyno_sync_hub` — Sync and validate the latest verified Champions from a remote hub URL or local `registry/`.
12. `localdyno_scout_repos` — Automatically scan community GitHub repos (`registry/scout_watchlist.yaml` or `repo`) or local AI lab folders (`path`) for claimed Wins & Kills, quarantine them in `registry/scout_intake.json`, or scaffold a starter `strategy.yaml` (`draft_lead_id`).
13. `localdyno_next_mission` — Return the highest-impact research mission queue tailored to the user's connected model, GPU, and Goal Profile.
14. `localdyno_research_frontier` — Compute Oracle Headroom, Pairwise Error-Correlation Matrix, Cold Slots, Graveyard Digest, and a Contrarian Wild-Ideation Agent Prompt.

### MCP Resources (4)
- `localdyno://llms.txt` — Compact agent operating guide & enum reference.
- `localdyno://hub.json` — Complete live hub index (Champions, Wins, Kills, Slots, Contributors).
- `localdyno://schemas/strategy-v1.json` — Exact JSON Schema for `localdyno-strategy-v1`.
- `localdyno://schemas/receipt-v1.json` — Exact JSON Schema for `localdyno-receipt-v1`.

## 2. CLI Fallback (Global `--json` Flag)

Every automation command supports `--json` for clean machine-readable stdout (logs go to stderr):

```bash
# Inspect hardware, upstream model, and full 5-layer composed stack + collisions
localdyno --json tune --upstream http://127.0.0.1:8890/v1

# Inspect the O(1) 4-axis Champion slot table
localdyno --json slots

# Reproduce a Champion on the user's local endpoint (writes PR-ready receipt.json)
localdyno --json lab reproduce --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --submitter-github <handle>

# Hunt Kill + Kill Zombie Synergies (2-stage pilot futility funnel)
localdyno --json lab zombie-sweep --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --submitter-github <handle>

# Validate, cross-check, stage into registry/, rebuild hub.json, and open PR
localdyno --json submit --strategy path/to/strategy.yaml --receipt path/to/receipt.json --open-pr

# Inspect prioritized Untested Bounties (stacks, reproductions, zombies)
localdyno --json bounties

# Greedy Winner-Stacker: test stacking 2..8 strategies head-to-head against the incumbent Champion (guarded by held-out gains + --max-tok-ratio & --max-wall-ratio; default --max-tokens 8192; add --quick for fast n<=4 screen)
localdyno --json lab stack-sweep --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --max-depth 6 --max-tokens 8192 --submitter-github <handle>

# Auto-crunch untested bounties (optional --bounty-id / --eval-pack / --quick / --max-tokens 8192) and batch-submit in ONE clean PR
localdyno --json lab crunch --endpoint http://127.0.0.1:8890/v1 --max-jobs 3 --max-tokens 8192 --submitter-github <handle>
localdyno --json submit --dir local_runs/crunch --check-only
localdyno --json submit --dir local_runs/crunch --open-pr

# Or opt-in to idle GPU crunching while serving the proxy (yields instantly on live user traffic):
localdyno serve --upstream http://127.0.0.1:8890/v1 --auto-crunch --crunch-idle-secs 60 --crunch-github <handle>

# Pre-flight PR Gatekeeper check
localdyno --json pr-check --base origin/main

# Hot-sync latest verified Champions without stopping the proxy
localdyno --json sync --hub-url https://raw.githubusercontent.com/ZReich/localdyno/main
```

## 3. Mandatory Verification & Scientific Rules

1. **Both Wins AND Honest Kills are first-class contributions.** Never hide failed ideas; recording an Honest Kill feeds the Zombie-Synergy combinator and saves the community GPU hours.
2. **Paired A-vs-B only:** Always evaluate baseline and candidate on the exact same item IDs (`items[].baseline_ok` vs `items[].candidate_ok`). LocalDyno recomputes exact McNemar `p`, Wilson 95% CI, token ratio, cap-guard, and `Verdict` from raw per-item outcomes — never fabricate summary numbers.
3. **5-Layer Composition & Speed-vs-Quality Guard:**
   - `proxy_dag` and `sampling` execute live inside `localdyno serve` at O(1) lookup cost.
   - `engine_kernel`, `quant_recipe`, and `whitebox_hooks` are verified, cross-checked, and rendered as engine-launch/weight-prep blueprints (never silently claimed as proxy-executed).
   - **Bidirectional guard:** Speed-climb (`engine_kernel` / `quant_recipe`) submissions MUST verify zero accuracy regression (or flag a tradeoff); reasoning (`proxy_dag`) submissions MUST record token multiplier and cap-guard delta.
4. **Collision Check:** Always declare known incompatibilities in `conflicts_with` (e.g., `WILD-D1 <-> WILD-B7`, or `EXP-163` same-tensor quant collisions).
5. **Strict Privacy Gate (CI enforced):** Never include local usernames, home paths (`/home/...`, `C:\Users\...`), RFC1918 LAN IPs, Tailscale `100.x` IPs, API keys, or bearer tokens in any YAML, JSON receipt, or commit.

## 4. Exact Enum Reference (`localdyno-strategy-v1`)

- **Layer (`slot.layer`):** `proxy_dag` | `sampling` | `whitebox_hooks` | `quant_recipe` | `engine_kernel`
- **ModelClass (`slot.model_class`):** `universal` | `moe_500b_plus` | `moe_30b_a3b` | `dense_7b_32b` | `dual_rig_heterogeneous`
- **TaskDomain (`slot.task_domain`):** `science_mcq` | `olympiad_math` | `hard_coding` | `tool_calling` | `anti_sycophancy` | `premise_safety` | `long_context` | `general`
- **ComputeTier (`slot.compute_tier`):** `zero_extra_flops` | `single_low` | `two_to_three_x` | `multi_call_heavy` | `dual_rig`
- **Typed 11-Op DAG (`dag.nodes[].op`):** `chat_call` | `parallel` (with `early_cancel: { min_agree, on_sandbox_pass }`) | `stream_watch` | `detox_relay` (with `skip_if_input_passed`) | `blind_judge` | `same_ctx_verify` | `vote` | `select` | `call_strategy` | `stack` | `sandbox_exec` (best-effort restricted Python subprocess (AST allowlist + restricted builtins + wall timeout; not an OS/VM container boundary): `mode: stdout_verify | unit_test_gate`, `timeout_ms: 100..=30000`, optional `test_node`)
- **Orthogonal Subsystem Key (`subsystem`):** Optional string for non-proxy layers (`prefill_attn`, `moe_gemm`, `kv_cache`, `sampling_temp`) allowing multiple disjoint speed/quant/hook Champions to stack simultaneously.
