# LocalDyno Architecture, CLI & Methodology Reference

This document holds the full technical reference for **LocalDyno** so the root [README.md](../README.md) stays concise.

---

## 1. The 5-Layer Stack & Where Each Layer Runs

| Layer | Execution Surface | What It Changes | Stacking Rule |
| :--- | :--- | :--- | :--- |
| **`proxy_dag`** | Live inside `localdyno serve` | Multi-step request orchestration (parallel fresh-KV fan-out, early SSE cancel, stream length watch, detox relay, randomized blind judge, sandboxed Python verification, 2–8× composite stacks) | 1 verified Pareto Champion per 4-axis slot (`O(1)` lookup); verified 2–8× stacks (`op: stack`) replace the incumbent when they beat it head-to-head within token & latency budgets |
| **`sampling`** | Live inside `localdyno serve` (layered under `proxy_dag`) | Default sampler presets (`temperature`, `top_p`, grammar/shortlist rules) applied unless overridden by the caller | Layered transparently underneath active `proxy_dag` |
| **`whitebox_hooks`** | Engine launch / runtime hook | Opt-in layer/head weight scaling or state hooks | Multiple disjoint `subsystem` Champions stack simultaneously; conflicting pairs blocked via `conflicts_with` / `target_module` |
| **`quant_recipe`** | Offline weight prep or KV cache config | Bit-width allocation (`bpw`), mixed-precision KV / weight trellis recipes | Tracked in real physical units (`bpw`, `kld`); disjoint `subsystem` Champions stack simultaneously |
| **`engine_kernel`** | Engine build / launch flags | Fused CUDA / Zig / C++ decode & prefill kernels, speculative drafters | Speed climbs require paired quality guards (bit-exactness, `KLD`, or paired accuracy); disjoint `subsystem` Champions stack simultaneously |

---

## 2. 4-Axis Constant-Time (`O(1)`) Dispatch

Every registered strategy maps to a canonical 4-axis slot key:

```text
layer :: model_class :: task_domain :: compute_tier
```

- **`layer`**: `proxy_dag` | `sampling` | `whitebox_hooks` | `quant_recipe` | `engine_kernel`
- **`model_class`**: `universal` | `moe_500b_plus` | `moe_30b_a3b` | `dense_7b_32b` | `dual_rig_heterogeneous`
- **`task_domain`**: `science_mcq` | `olympiad_math` | `hard_coding` | `tool_calling` | `anti_sycophancy` | `premise_safety` | `long_context` | `general`
- **`compute_tier`**: `zero_extra_flops` | `single_low` | `two_to_three_x` | `multi_call_heavy` | `dual_rig`

The registry can hold thousands of community strategies and honest kills, while `localdyno serve` loads **one active Pareto Champion per slot** into a flat hash map.

### Per-Request Headers & Routing Controls
- `X-Dyno-Domain`: `science_mcq | olympiad_math | hard_coding | tool_calling | anti_sycophancy`
- `X-Dyno-Strategy`: explicit strategy ID (e.g. `wild-a6-ortho-triad`) OR live ad-hoc stack (`stratA+stratB`), or virtual model alias `model@strategy_id`
- `X-Dyno-Tier`: `single_low | two_to_three_x | multi_call_heavy | dual_rig`
- `X-Dyno-Bypass: 1`: clean baseline passthrough (live incremental SSE streaming)
- `X-Dyno-Trace: 1`: attach full per-node token/latency trace (`localdyno_trace`) to JSON response
- **Response headers:** `X-Dyno-Strategy`, `X-Dyno-Stream` (`live | buffered`), `X-Dyno-Tokens`, `X-Dyno-Escalated`, `X-Dyno-Cancelled-Branches`, `X-Dyno-Wall-Ms`

### Live SSE Streaming Semantics
- **Passthrough** and **single-call terminal strategies** stream `content`, `reasoning_content`, and `tool_calls` deltas incrementally to the client as soon as upstream sends them, propagating client disconnects upstream via `CancellationToken`.
- **Multi-branch / judged strategies** buffer safely until the winning branch is chosen (never emitting text that would have to be retracted), then emit complete SSE chunks including `tool_calls`.

---

## 3. Declarative 11-Op Strategy YAML (`localdyno-strategy-v1`)

Contributors never write Rust or untrusted Python to add proxy strategies. Every `proxy_dag` manifest composes 11 strictly typed primitives (`GET /schemas/strategy-v1.json`):

1. `chat_call` — Fresh-KV or stateful upstream call with reusable frame from `prompts/frames.yaml`
2. `parallel` — Concurrent fan-out with optional `early_cancel: { min_agree: k, on_sandbox_pass: true }` SSE/TCP abort
3. `stream_watch` — Monitor live `<think>` / completion tokens and escalate on threshold crossing
4. `detox_relay` — Strip rambling reasoning trace and hand off clean state to a fresh-KV solver (optional `skip_if_input_passed: true` skips repair when upstream `sandbox_exec` passed)
5. `blind_judge` — Randomized-order fresh-KV arbiter (optional authority-framing strip; auto-pairs with sibling `parallel` fan-out or prefix disagreement gate)
6. `same_ctx_verify` — In-context schema/constraint self-audit (`fresh_kv: false`)
7. `vote` — Majority vote across named branch nodes
8. `select` — Route a specific node output
9. `call_strategy` — Invoke another registered declarative strategy by ID (cycle-checked, max depth 8)
10. `stack` — Compose 2–8 registered strategies (`sequential_refine` | `parallel_vote` | `escalate_on_disagree`) — gated by held-out parent beats + token/wall-clock budgets
11. `sandbox_exec` — Python verification in a best-effort restricted Python subprocess (AST allowlist + restricted builtins + wall timeout; not an OS/VM container boundary) (`mode: stdout_verify | unit_test_gate`, `timeout_ms` `100..=30000` default `5000`, optional `test_node` for differential fuzzing, AST + allowlist import guard + clean `CancellationToken` kill)

---

## 4. Statistical Rigor & Anti-Overfitting Controls

- **Exact Paired Statistics (`src/stats.rs`):** Two-sided exact log-space McNemar `p` from discordant pairs (`+n01 / -n10`), Wilson 95% CI, truncation cap-rate guard, and honest `DomainSplit` / `ControlRejected` / `HonestKill` / `Inconclusive` / `VerifiedWin` classification.
- **Disjoint Held-Out Sweep Confirmation (`src/lab.rs`):** Both `lab zombie-sweep` (combining two failed solo ideas to test for a synergy) and `lab stack-sweep` (greedy 2–4× winner stacker) select candidates on pilot items (`--pilot-n`) and confirm strictly on the **disjoint held-out slice** (`heldout_confirmation`) with Bonferroni multiplicity adjustment and immediate parent comparator (`parent_comparator`, `parent_acc`, `parent_delta_pp`). Pilot-only results are stamped `provisional: true` and cannot dethrone confirmed Champions.
- **3-State Coding Grader (`src/evals.rs`):** Distinguishes `Pass`, `Fail`, and `InfraError` (with known-pass/known-fail preflight and a verdict sentinel so candidate code calling `sys.exit(0)` cannot cheat). Unresolved infra errors block both `VerifiedWin` and `HonestKill` verdicts.
- **Typed Physical Measurements:** Quantization and speed receipts record typed `measurements[]` (`kv_bitwidth_bpw`, `kl_divergence`, `throughput_tok_s`, `ttft_ms`, `speedup_pct`) rather than overloading token counts.

---

## 5. Full CLI & Built-In MCP Reference

All inspection, lab, validation, and submission commands accept `--json` for pure machine-readable stdout (logs go to stderr).

### Core CLI Commands
```bash
# Start proxy + embedded Cockpit UI (use --upstream mock for zero-GPU demo)
localdyno serve --upstream http://127.0.0.1:8890/v1 --bind 127.0.0.1:8080

# Opt-in idle GPU auto-cruncher (yields immediately when real user traffic arrives)
localdyno serve --upstream http://127.0.0.1:8890/v1 --auto-crunch --crunch-idle-secs 60 --crunch-github <handle>

# Inspect detected GPUs, probed model, and full 5-layer cross-checked stack
localdyno tune --upstream http://127.0.0.1:8890/v1

# Inspect O(1) slots & prioritized untested bounties
localdyno slots
localdyno bounties

# Fast n<=4 viability screen (prints SCREEN ONLY — NOT A RECEIPT; never writes to registry)
localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --strategy wild-a6-ortho-triad --quick --max-tokens 8192

# Full paired reproduction -> PR-ready receipt.json (default --max-tokens 8192)
localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --max-tokens 8192 --submitter-github <handle> --submitter-x @<xhandle>

# Greedy 2..8-way multi-strategy stacker & Kill+Kill Zombie-Synergy sweep (--quick, --max-tok-ratio & --max-wall-ratio supported)
localdyno lab stack-sweep --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --max-depth 6 --max-tokens 8192 --submitter-github <handle>
localdyno lab zombie-sweep --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --max-tokens 8192 --submitter-github <handle>

# Crunch untested bounties (optionally target a specific --bounty-id / --eval-pack / --quick) and batch-submit in ONE PR
localdyno lab crunch --endpoint http://127.0.0.1:8890/v1 --max-jobs 3 --max-tokens 8192 --submitter-github <handle>
localdyno submit --dir local_runs/crunch --check-only
localdyno submit --dir local_runs/crunch --open-pr

# Scout community GitHub repos or local AI lab logs for claimed Wins & Kills (quarantined in registry/scout_intake.json)
localdyno scout --watchlist --write
localdyno scout --repo owner/repo --write
localdyno scout --path ../local-ai-lab --write
localdyno scout --draft <lead_id> --out-dir local_runs/drafts

# Export a self-contained 800x420 SVG Dyno Card
localdyno share registry/receipts/wild_a6_gpqa198_inkling2.json --out card.svg

# Hot-sync Champions & run CI gates locally
localdyno sync --hub-url https://raw.githubusercontent.com/ZReich/localdyno/main
localdyno validate --strict
localdyno build-index --check
localdyno pr-check --base origin/main
localdyno self-test
```

### Built-In Pure-Rust MCP Server (`localdyno mcp --registry .`)
Exposes **14 tools** (`localdyno_list_slots`, `localdyno_rig_and_stack`, `localdyno_validate_submission`, `localdyno_reproduce_champion`, `localdyno_zombie_sweep`, `localdyno_submit`, `localdyno_sync_hub`, `localdyno_list_bounties`, `localdyno_stack_sweep`, `localdyno_crunch_bounties`, `localdyno_scout_repos`, `localdyno_next_mission`, `localdyno_research_frontier`, `localdyno_import_repo`), **2 prompts** (`onboard_researcher`, `import_research_repo`), and **4 resources** (`localdyno://llms.txt`, `localdyno://hub.json`, `localdyno://schemas/strategy-v1.json`, `localdyno://schemas/receipt-v1.json`). Run `localdyno agent-init` for ready-to-paste Claude Code, OMP, Pi, Antigravity, Cursor, and Windsurf configs.
