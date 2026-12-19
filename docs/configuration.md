# LocalDyno Configuration, CLI, Headers, and Endpoints

This page lists every `localdyno serve` option, profile cap, HTTP header, `/dyno/*` endpoint, CLI command, and MCP tool.

## Running the Proxy (`localdyno serve`)

```sh
./target/release/localdyno serve \
  --upstream http://127.0.0.1:8890/v1 \
  --rig spark1=http://127.0.0.1:8895/v1 \
  --chain \
  --profile balanced \
  --bind 127.0.0.1:8080 \
  --open
```

Key flags:

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--upstream <URL \| LABEL=URL>` | required | Primary OpenAI-compatible upstream (local engine like `http://127.0.0.1:8890/v1`, hosted API like `https://api.z.ai/api/paas/v4`, or `mock` for zero-GPU demo) |
| `--model <id>` | none | Optional primary upstream model override |
| `--rig <[LABEL=]URL>` | none | Repeatable additional local or hosted OpenAI-compatible upstreams (`--rig spark1=... --rig zai=https://api.z.ai/api/paas/v4`) |
| `--rig-key <LABEL=KEY>` | none | Repeatable isolated Bearer API key for a named `--rig` (CLI `serve` also reads `LOCALDYNO_RIG_KEY_<LABEL>` env vars; keys never leak across rigs) |
| `--secondary <URL>` | none | Optional secondary upstream URL for dual-rig strategies |
| `--api-key <key>` | none | Bearer API key sent to `--upstream` only |
| `--share-api-key` | off | Opt in to sharing `--api-key` across additional `--rig` upstreams when they all use the same provider key (off by default for key isolation) |
| `--chain` | off | Enable the 4-stage native Rust request pipeline (`Z93`, `Z17d/Z19`, `Z43b`, `Z71`, `Z100`, `Z96`, `A15`, `ExecGuard`, `R60`, `R55/R69`, `BLOCK8-N35`, etc.) |
| `--no-python-sandbox` | off | Master safety switch: guarantees **zero model-written Python** can ever run on your machine (disables `BLOCK9-R29`, `BLOCK9-R32/R1`, `/dyno/verify/formal` `assert_gate`, and DAG `op: sandbox_exec`; also via `LOCALDYNO_NO_PYTHON_SANDBOX=1`). Every pure-Rust guard (`ExecGuard`, `Z22b`, `R60`, `R55/R69`, `R56b`, `LoopBreaker`, `A15`) stays 100% active. Recommended for interactive coding agents |
| `--force-effort <low\|medium\|high>` | unset | Opt-in server-wide `BLOCK10-T16` override rewriting incoming `reasoning_effort` (e.g. `omp`'s default `"high"`) on non-empty `tools[]` turns (`tool_choice != "none"`); respects `X-Dyno-Bypass: 1`, `X-Dyno-Effort-Throttle: 0`, and explicitly disabled thinking (also via `LOCALDYNO_FORCE_EFFORT`) |
| `--escalate-on-fail` / `--no-escalate-on-fail` | auto ON with `--force-effort low` | Zero-gold, 100% KV-safe failed-test auto-escalation: when a post-edit test/compiler/runtime tool output shows a real failure signature (ignoring bare shell exit codes and `126`/`127`/`EIO:` glitches; requiring 2 consecutive failures above ~40k tokens / `160k` chars to protect long-context KV caches), escalates that turn to `reasoning_effort="high"` (`X-LocalDyno-Effort-Throttle: escalated=high(reason=failed_test)`), dropping back to `"low"` once tests pass or file reads resume |
| `--require-key` | off | Fail fast at startup if any attached cloud endpoint (`api.z.ai`, `openrouter.ai`, `api.deepseek.com`, etc.) or primary upstream lacks an API key (even without this flag, LocalDyno warns loudly on `stderr` for unauthenticated cloud hosts; also via `LOCALDYNO_REQUIRE_KEY=1`) |
| `--provider-order <CSV>` | none | Comma-separated OpenRouter provider order (e.g. `DeepSeek,DeepInfra,Fireworks`), injected into `"provider.order"` ONLY on `openrouter.ai` requests when caller omitted `"provider"` (also via `LOCALDYNO_PROVIDER_ORDER`) |
| `--provider-quantizations <CSV>` | none | Comma-separated OpenRouter quantizations (e.g. `fp8,bf16`), injected into `"provider.quantizations"` ONLY on `openrouter.ai` requests when caller omitted `"provider"` (also via `LOCALDYNO_PROVIDER_QUANTIZATIONS`) |
| `--openrouter-provider-json <JSON>` | none | Raw JSON object for full OpenRouter `"provider"` routing preferences (merged with `--provider-order` / `--provider-quantizations`; also via `LOCALDYNO_OPENROUTER_PROVIDER_JSON`) |
| `--events-cap <N>` | `512` | Max in-memory route events retained by `GET /dyno/events` (`1..=10000`) |
| `--events-log` | auto with `--state-dir` | Append every `LiveRouteEvent` (with `ts`, `effort_escalated`, `upstream_prompt_tokens`, `upstream_cached_tokens`, `upstream_completion_tokens`, `upstream_reasoning_tokens`) as JSONL to `<state-dir>/events.jsonl` (rotated at `50 MiB`) |
| `--profile <name>` | `balanced` | Compute and latency budget profile (see below) |
| `--bind <addr:port>` | `127.0.0.1:8080` | Bind address for the proxy and local Hub UI |
| `--registry <path>` | `.` | Path to the LocalDyno repo root containing `registry/`, `prompts/`, and `docs/` |
| `--admin-token <token>` | none | Require `Authorization: Bearer <token>` or `X-Dyno-Admin-Token` on mutating admin routes |
| `--cors-origin <origin>` | same-origin | Allow cross-origin browser access from one explicit origin |
| `--open` | off | Open the local Hub Cockpit UI in your default browser on startup |
| `--auto-crunch` | off | Opt-in idle GPU bounty runner (yields immediately when foreground traffic arrives) |

## Hosted OpenAI-Compatible APIs and Hybrid Local + Cloud Routing

LocalDyno works identically in front of **hosted OpenAI-compatible providers** (Z.AI / GLM Coding Plan or standard API, OpenRouter, DeepSeek API, Together, Fireworks, Groq, etc.) as well as local inference engines.

**Single hosted provider (for example Z.AI):**

```sh
./target/release/localdyno serve \
  --upstream https://api.z.ai/api/paas/v4 \
  --api-key "$ZAI_API_KEY" \
  --chain \
  --profile fast-agent
```

If your provider uses a plan-specific base URL (such as Z.AI's coding endpoint), pass that exact OpenAI-compatible base URL to `--upstream` (or `--rig zai=<base-url>`).

**Hybrid local GPUs + hosted API behind one proxy port:**

```sh
./target/release/localdyno serve \
  --upstream http://127.0.0.1:8890/v1 \
  --rig spark1=http://127.0.0.1:8895/v1 \
  --rig zai=https://api.z.ai/api/paas/v4 \
  --rig-key zai="$ZAI_API_KEY" \
  --chain
```

- Every `--rig` gets full LocalDyno native guards (`x-dyno-rig` identifies which rig served the request) and isolated credentials (`--rig-key LABEL=KEY` or `LOCALDYNO_RIG_KEY_<LABEL>`).
- Requests route automatically by model name or explicitly with `X-Dyno-Rig: zai`.
- **Prompt caching preserved:** Multi-turn, tool-calling, and `cache_control` requests keep Turn 1's `[system, user_1]` + `tools[]` prefix byte-identical across turns and pass through cached-token telemetry (`prompt_tokens_details.cached_tokens`, Anthropic `cache_control` / `cache_read_input_tokens` / `cache_creation_input_tokens`, and OpenAI Responses `prompt_cache_key` / `input_tokens_details.cached_tokens`).
- **Interactive coding-agent safety:** Pass `--no-python-sandbox` (or `LOCALDYNO_NO_PYTHON_SANDBOX=1`) to globally guarantee zero host Python subprocesses can ever spawn (disables `BLOCK9-R29`, `BLOCK9-R32`, `/dyno/verify/formal` `assert_gate`, and DAG `op: sandbox_exec`; visible in `GET /dyno/pipeline` as `"python_sandbox_enabled": false`). Even without that flag, `tools[]` turns never trigger `R29`, and `X-Dyno-Swap-Router: 0` / `X-Dyno-Assert-Gate: 0` disable them per request.

## Goal Profiles

| Profile | Default Tier | Max Token Ratio | Max Wall Ratio | Requires Wall Timing |
| :--- | :--- | ---: | ---: | :--- |
| `balanced` (default) | `two_to_three_x` | `2.5x` | `2.5x` | No |
| `fast-agent` | `single_low` | `1.15x` | `1.25x` | Yes |
| `coding-agent` | `two_to_three_x` | `2.5x` | `2.5x` | No |
| `low-vram` | `single_low` | `1.15x` | `1.5x` | No |
| `max-iq` | `multi_call_heavy` | uncapped | uncapped | No |

## Per-Request Headers

| Header | Values / Format | Effect |
| :--- | :--- | :--- |
| `X-Dyno-Bypass` | `1` / `true` | Clean baseline passthrough (skips `--chain`, DAGs, `LoopBreaker`, and `Z22b`) |
| `X-Dyno-Chain` | `1` / `0` | Per-request override for `--chain` |
| `X-Dyno-Profile` | `balanced \| fast-agent \| coding-agent \| low-vram \| max-iq` | Per-request profile override |
| `X-Dyno-Domain` | `science_mcq \| olympiad_math \| hard_coding \| tool_calling \| anti_sycophancy \| premise_safety \| long_context \| general` | Explicit task domain override |
| `X-Dyno-Strategy` | `<strategy_id>` or `stratA+stratB` | Explicit strategy ID or ad-hoc live stack (also via virtual model alias `model@strategy_id`) |
| `X-Dyno-Tier` | `zero_extra_flops \| single_low \| two_to_three_x \| multi_call_heavy \| dual_rig` | Compute tier override |
| `X-Dyno-Rig` | `<label>` | Route directly to a named `--rig` |
| `X-Dyno-Session` | `<session_id>` | Enable stateful Stage-2 ledger and `WILD-Z100` lazy handles (omitting keeps request strictly stateless) |
| `X-Dyno-Escrow` | `1` / `0` | Enable or disable `WILD-Z106` adaptive science escrow |
| `X-Dyno-Cross-Family` | `1` / `0` | Opt in or opt out of `BLOCK9-R41/R42/R46` cross-family heterogeneous escalation across attached `--rig` endpoints during `WILD-Z106` escrow (auto-enabled across local rigs when a different model family is attached; remote `https://` rigs always require explicit `X-Dyno-Cross-Family: 1`) |
| `X-Dyno-Exec-Guard` | `1` / `0` | Enable or disable pure-Rust cross-turn Execution-Feedback and False-Completion Guard (`ExecGuard`, active by default when `--chain` is enabled; runs strictly before `Z22b` and `AgentGuard` and works with `--no-python-sandbox`) |
| `X-Dyno-Compiler` | `z89` | Opt-in `WILD-Z89` recurrence-IR DP compiler lowering |
| `X-Dyno-Provenance` | `1` | Force `BLOCK4-G18` byte-span citation verification |
| `X-Dyno-Forced-Slot` | `1` / `0` | Override `WILD-Z96` flat `response_format` slot compilation |
| `X-Dyno-Constraints` | `1` / `0` | Enable or disable `BLOCK9-R8` + `BLOCK9-R27` zero-gold raw-prompt and multi-turn constraint guard |
| `X-Dyno-Swap-Router` | `1` / `0` | Enable or disable `BLOCK9-R29` swap-chain Python offload (supports JSON and buffered SSE since `v0.2.5`; off on `tools[]` turns and `--no-python-sandbox`) |
| `X-Dyno-Assert-Gate` | `1` / `0` | Enable or disable `BLOCK9-R32/R47/R1` prompt-visible `assert`, `>>>` doctest, and `Sample Input/Output` gate + 1-shot strict-superset repair (off on streaming turns and `--no-python-sandbox`) |
| `X-Dyno-Schema-Guard` | `1` / `0` | Enable or disable `BLOCK9-R60` pure-Rust local JSON-Schema validation + 1-shot surgical repair on non-streaming `response_format.json_schema` replies (active by default with `--chain`) |
| `X-Dyno-Patch-Guard` | `1` / `0` | Enable or disable `BLOCK9-R55/R69` pure-Rust `SEARCH/REPLACE` patch integrity + `rustpython-parser` AST syntax + advisory undefined-symbol guard (active by default with `--chain`, `--no-python-sandbox` compatible) |
| `X-Dyno-Repo-Slice` | `1` / `0` | Opt in to `BLOCK9-R56b` pure-Rust multi-file AST + whole-repo symbol skeleton slicer with automatic 1-shot `NEED_MORE_CONTEXT` full-context fallback |
| `X-Dyno-Neuro-Symbolic` | `1` / `0` | Opt in to `BLOCK9-R50` pure-Rust closed-schema Neuro-Symbolic exact solver (`ObjectPlacements` + `TeamAllocation`) with ambiguity fallback |
| `X-Dyno-Tool-Micro-Audit` | `1` / `0` | Opt in to `BLOCK9-R6` Stage-2 full-schema selected-tool invocation semantic MicroAudit (`KEEP` vs `ABSTAIN`, alias `X-Dyno-Tool-MicroAudit`) running after `Z22b` + `S1_Ground` |
| `X-Dyno-Thinking-Cache` | `1` / `0` | Override `BLOCK10-T1` stateful `tool_call_id`-keyed interleaved-thinking (`reasoning_content` / OpenRouter `reasoning`) cache (AUTO-ON for `inkling*`, `deepseek-reasoner`/`deepseek-r1`, `glm-5*`, `gemma-4*`, `mimo*`, `kimi*`, `minimax*`, `nemotron*`, `mistral*`/`nemochonk*`, `muse*`/`glimmer*` + DeepSeek reasoner hybrid 400-guard; AUTO-OFF for `qwen*` and non-reasoner `deepseek-flash`/`deepseek-chat`; skipped on `X-Dyno-Bypass: 1`) |
| `X-Dyno-Empty-Tool-Rescue` | `1` / `0` | Override `BLOCK10-T4/T8` empty-tool-turn & thinking-truncation cap-escalation rescue on `tools[]` requests (AUTO-ON for `glm-5*`, `minimax*`, `nemotron*`, `deepseek*`, `inkling*`, `gemma-4*`, `mimo*`, `mistral*`/`nemochonk*`, `muse*`/`glimmer*`; pairs cap bump + nudge on `GLM-5`/`Nemotron` `length` cutoffs, pure cap bump on `MiniMax`, and `T4` continuation nudge at `max_tokens >= 8192` with 0 edits; AUTO-OFF for `qwen*`; max 3 rescues/convo; skipped on `X-Dyno-Bypass: 1`) |
| `X-Dyno-Effort-Throttle` | `0` / `1` / `low` / `medium` / `high` / `force-low` / `force-low-strict` / `force-medium` / `force-high` | Override `BLOCK10-T16` reasoning-effort throttle on non-empty `tools[]` turns (`tool_choice != "none"`). `low`/`medium`/`high` fill omitted effort only (AUTO-ON for local `qwen*`/`inkling*`/`mistral*`/`nemochonk*`/`muse*`/`glimmer*` and `glm-5*`/`glm-4.5*`; AUTO-OFF for `mimo*`/`deepseek*`). `force-low`/`force-medium`/`force-high` (or server `--force-effort <lvl>`) overwrite harness defaults like `omp`'s `"high"` and emit `X-LocalDyno-Effort-Throttle: forced=<lvl>[;was=<prev>]` (or `escalated=high(reason=failed_test)` / `escalated=high(reason=failed_test_sticky_2)` for bounded 2-turn sticky failed-test escalation, or `escalated=high(reason=repeated_edit_failure)` after 2 consecutive `edit` errors when escalation is active). On `mistral*`/`nemochonk*`, unsupported values are clamped to `low|high|max` (`medium->high`, `xhigh->max`, `minimal|none|off->low`). `force-low-strict` forces `"low"` without escalation; request header takes precedence over `--force-effort`; `0` disables all injection/override/escalation; skipped on `X-Dyno-Bypass: 1` or disabled thinking. |
| `X-Dyno-Loc-Checkpoint` | `1` / `0` | Override `BLOCK10-T10` zero-extra-call 1-shot KV-safe localization checkpoint appended to the newest `role: "tool"` output after `>= 6` zero-edit overlapping reads (strictly AUTO-ON for `gemma-4*` only; skipped on `X-Dyno-Bypass: 1`) |
| `X-Dyno-Omp-Edit-Join` | `1` / `0` | Override `BLOCK14-R69b-1` lossless OMP `edit` duplicate-`"input"` JSON key reconstruction and unambiguous single-file `@@:open <path>` auto-prepend inside `Z22b` (default ON strictly on OMP `@@:open`/`@@:find`/`@@:rep` edit schemas; preserves complete duplicate `@@:open` blocks and never guesses across multi-file turns; logs `dsl_repaired: true` in `/dyno/events`; skipped on `X-Dyno-Bypass: 1`) |
| `X-Dyno-Omp-Edit-Parse` | `1` / `0` | Opt in (default OFF) to strict OMP `v19.7.0` `@@:` DSL grammar validation inside `Z22b` triggering 1 bounded corrective retry on malformed `edit` payloads before emission |
| `X-Dyno-Exact-Read` | `1` / `0` | Opt in (default OFF) to `BLOCK14-E3` 1-shot KV-safe summarized-source recovery tip appended to the newest `role: "tool"` output after repeated OMP-summarized shell reads (`"lines summarized"`) |
| `X-Dyno-Lazy-Handles` | `1` / `0` | Override Stage-1b `WILD-Z100` oversized tool-output `$LD_H` handle materialization (automatically disabled under `--profile fast-agent` to protect multi-turn KV prefix caches even when `X-Dyno-Session` is sent) |
| `X-Dyno-Fast-Escrow` | `1` / `0` | Toggle `BLOCK9-R62` fast `low`-effort Stage-1 votes inside `WILD-Z106` escrow (escalates to `high` only on Stage-2 disagreement) |
| `X-Dyno-Blind-Audit` | `1` / `0` | Opt in to `BLOCK9-R39/R44 + WILD-J2` zero-evidence single-turn and multi-turn alternating pushback Fresh-KV blind audit |
| `X-Dyno-Max-Reasoning-Tokens` | integer | Cap reasoning tokens before `LoopBreaker` trips |
| `X-Dyno-Trace` | `1` | Attach full per-node token, latency, and pipeline telemetry (`localdyno_trace`) to JSON responses |

## Response Headers

- `X-Dyno-Strategy`: Active strategy ID or `passthrough`
- `X-Dyno-Stream`: `live` (incremental SSE) or `buffered`
- `X-Dyno-Tokens`, `X-Dyno-Escalated`, `X-Dyno-Cancelled-Branches`, `X-Dyno-Wall-Ms`
- `X-Dyno-Rig`: Target rig label when multi-rig routing ran
- `X-LocalDyno-Workload`: Classified workload (`plain_chat`, `tool_dispatch`, `source_edit`, `test_failure`, `algorithmic_dp`, `sql_analytics`, `tabular_analytics`, `targeted_document`, `relational_audit`, `science_mcq`, `olympiad_math`, `anti_sycophancy`, `unknown`)
- `X-LocalDyno-Tool-Firewall`: `pass`, `repaired`, `retried_pass`, `refusal_preserved`, `passthrough_invalid_nondestructive`, `blocked_invalid`, `streaming_guarded`, `micro_audit_keep`, or `micro_audit_abstained`
- `X-LocalDyno-Pipeline`: Compact summary of active pipeline stages and CPU overhead
- `X-LocalDyno-Agent-Guard`, `X-LocalDyno-Model-Rescue`, `X-LocalDyno-Empty-Rescue`, `X-LocalDyno-Effort-Throttle`, `X-LocalDyno-Loc-Checkpoint`, `X-LocalDyno-Exact-Read`, `X-LocalDyno-Forced-Slot`, `X-LocalDyno-Lazy-Handles`, `X-LocalDyno-Z100-Loop`, `X-LocalDyno-Escrow`, `X-LocalDyno-Exec-Guard`, `X-LocalDyno-Schema-Guard`, `X-LocalDyno-Patch-Guard`, `X-LocalDyno-Repo-Slice`, `X-LocalDyno-Neuro-Symbolic`, `X-LocalDyno-Thinking-Cache`, `X-LocalDyno-Formal-Verify`, `X-LocalDyno-Constraint-Guard`, `X-LocalDyno-Swap-Router`, `X-LocalDyno-Assert-Gate`, `X-LocalDyno-Assert-Repair`, `X-LocalDyno-Blind-Audit`, `X-LocalDyno-Z89-Fallback`

## HTTP Endpoints

### Inference Protocols
- `POST /v1/chat/completions`: OpenAI Chat Completions (JSON and SSE)
- `POST /v1/messages`: Anthropic Messages API adapter (JSON and SSE)
- `POST /v1/responses`: OpenAI Responses API adapter (JSON and SSE)
- `GET /v1/models`: Aggregated models across primary upstream and attached `--rig` endpoints

### Inspection, Odometer, and Deterministic Tools
- `GET /`: Embedded Live Hub Cockpit UI (`docs/index.html`)
- `GET /llms.txt`, `GET /data/hub.json`, `GET /schemas/strategy-v1.json`, `GET /schemas/receipt-v1.json`
- `GET /dyno/odometer`: Lifetime token odometer persisted to `~/.localdyno/token_odometer.json`, separating measured counters (`prompt_tokens_trimmed`, `avoided_upstream_calls`, `expanded_output_bytes`) from estimated cache reuse (`estimated_prefix_tokens_reused`)
- `GET /dyno/rig`, `GET /dyno/pipeline`, `GET /dyno/stack`, `GET /dyno/profiles`, `GET /dyno/models`, `GET /dyno/missions`, `GET /dyno/frontier`
- `POST /dyno/guard/policy`, `GET /dyno/guard/state`: Configure and inspect `AgentGuard` (`Z97`, `Z113`, `Z114`, `A16`) policies
- `POST /dyno/handle/query`: Query materialized `WILD-Z100` handles in slices
- `POST /dyno/ripple/scan`: Run `WILD-Z101` refactored signature caller analysis
- `POST /dyno/exact/solve`: Run `WILD-Z98/Z111/Z112` exact interval, date, and matrix solvers
- `POST /dyno/salvage/extract`: Run `BLOCK4-A2` truncated derivation equation salvage
- `POST /dyno/provenance/verify`: Run `BLOCK4-G18` byte-span citation verifier
- `POST /dyno/patch/minimize`: Run `BLOCK4-G5` ddmin failing-diff reducer
- `POST /dyno/verify/formal`: Run Wave-5 zero-gold formal verifiers (`N26`, `N35`, `N36`, `N38`, `N53`, `N58`)
- `POST /dyno/verify/exec-feedback`: Run pure-Rust cross-turn execution-feedback and false-completion auditor (`ExecGuard`) on a conversation history and candidate assistant turn
- `POST /dyno/verify/schema`: Run pure-Rust local JSON-Schema validation (`BLOCK9-R60`) and get bounded JSON-Pointer repair diagnostics
- `POST /dyno/verify/patch`: Run pure-Rust `SEARCH/REPLACE` patch integrity, nearest-verbatim line hints, `rustpython-parser` syntax check, and diff-scoped undefined-symbol audit (`BLOCK9-R55/R69`)
- `POST /dyno/slice/repo`: Run pure-Rust multi-file AST + whole-repo symbol skeleton slicer (`BLOCK9-R56b`)
- `POST /dyno/verify/neuro-symbolic`: Detect and deterministically solve closed-schema `ObjectPlacements` and `TeamAllocation` puzzles (`BLOCK9-R50`)
- `POST /dyno/validate-upload`, `POST /dyno/sync`, `POST /dyno/override`, `POST /dyno/crunch`, `GET /dyno/events`: Registry audit, hot-reload, overrides, and live event stream (admin-token gated when `--admin-token` is set)

## Core CLI Commands

Every inspection, lab, validation, and submission command accepts global `--json` for machine-readable stdout (logs go to stderr).

```sh
# Hardware and stack inspection
localdyno tune --upstream http://127.0.0.1:8890/v1
localdyno slots --profile balanced
localdyno bounties
localdyno agent-init

# Paired reproductions and sweeps
localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --strategy wild-a6-ortho-triad --quick
localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --submitter-github <handle>
localdyno lab stack-sweep --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --max-depth 6 --submitter-github <handle>
localdyno lab zombie-sweep --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --submitter-github <handle>
localdyno lab crunch --endpoint http://127.0.0.1:8890/v1 --max-jobs 3 --submitter-github <handle>
localdyno lab certify --upstream http://127.0.0.1:8890/v1

# Submit, scout, share, and verify CI gates
localdyno submit --dir local_runs/crunch --check-only
localdyno submit --dir local_runs/crunch --open-pr
localdyno scout --watchlist --write
localdyno share registry/receipts/wild_a6_gpqa198_inkling2.json --out card.svg
localdyno sync --hub-url https://raw.githubusercontent.com/ZReich/localdyno/main
localdyno validate --strict
localdyno build-index
localdyno build-index --check
localdyno pr-check --base origin/main
localdyno self-test
```

## Built-In Pure-Rust MCP Server (`localdyno mcp --registry .`)

Exposes **15 tools** (`localdyno_list_slots`, `localdyno_rig_and_stack`, `localdyno_validate_submission`, `localdyno_reproduce_champion`, `localdyno_zombie_sweep`, `localdyno_submit`, `localdyno_sync_hub`, `localdyno_list_bounties`, `localdyno_stack_sweep`, `localdyno_crunch_bounties`, `localdyno_scout_repos`, `localdyno_next_mission`, `localdyno_research_frontier`, `localdyno_import_repo`, `localdyno_pipeline_session`), **2 prompts** (`onboard_researcher`, `import_research_repo`), and **4 resources** (`localdyno://llms.txt`, `localdyno://hub.json`, `localdyno://schemas/strategy-v1.json`, `localdyno://schemas/receipt-v1.json`).
