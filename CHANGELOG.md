# Changelog

All notable releases of the LocalDyno proxy binary are documented here.
Strategy registry experiments and receipts live in `registry/` and follow their own paired-evidence lifecycle; proxy binary versions bump whenever native Rust stages, routing integrity, or certification contracts change.

## [0.2.4] - 2026-12-14

### Fixed
- **Upstream KV Prompt-Cache Preservation (`--chain` + `/v1/chat/completions` + `/v1/messages` + `/v1/responses`):**
  - Preserved all provider cache/reasoning usage fields (`Usage.extra`: `prompt_tokens_details.cached_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`, `prompt_cache_hit_tokens`) across OpenAI SSE/JSON, Anthropic Messages (`cache_read_input_tokens` / `cache_creation_input_tokens` on JSON and SSE `message_delta`), and OpenAI Responses (`input_tokens_details.cached_tokens` on JSON and SSE).
  - Preserved Anthropic `cache_control` breakpoints on `system` block arrays, text-block message arrays, `tool_result` turns, and `tools[]` definitions in `src/adapters.rs`, and added `ChatMessage.extra` pass-through in `src/openai.rs`.
  - Enforced strict byte-identical prefix preservation in `src/pipeline/mod.rs` (`preserve_prefix_cache`) whenever `req.tools.is_some()`, `req.messages.len() > 2`, or explicit `cache_control` is present: `Z93` never reorders `system` or historical turns, and automatic Stage-3 notes (`Z82`, `Z101`, `Z111`, `Z43b`, `Z71`, `Z17d`) never prepend `[LOCALDYNO RUNTIME CONTEXT]` into Turn 1 of multi-turn/agent sessions, preserving 100% upstream prompt cache hits on Turn 2+ while keeping all post-GPU guards (`LoopBreaker`, `ModelRescue`, `Z22b + S1_Ground`, `AgentGuard`) active.

### Added
- **Full Native Guards on All `--rig` Models + Per-Rig API Keys:** Lifted the `rig_route.is_none()` gate on `BLOCK9-R29`, `BLOCK9-R39`, and `WILD-Z106` (resolving `served_model_id` from the routed rig and preserving `x-dyno-rig`), and added repeatable `--rig-key LABEL=KEY` (plus `LOCALDYNO_RIG_KEY_<LABEL>` env fallback) in `src/upstreams.rs` and `src/main.rs` so cloud APIs (e.g. Z.AI) and local GPU rigs can share one `localdyno serve --chain` port with isolated credentials and full guards on every model.

## [0.2.3] - 2026-12-14

### Added
- Native `BLOCK9-R29` `<0.21ms` Zero-Gold Structural Swap-Chain Router + Zero-Copy `PROMPT_TEXT` Python Sandbox Offload (`src/pipeline/swap_router.rs`, `src/sandbox.rs`): detects structural swap chains (`>= 6` swap/trade/exchange/switch verbs, zero task labels, skipping code/SQL prompts), pre-binds verbatim user prompt as `PROMPT_TEXT` inside the AST-restricted Python sandbox, fires at most 1 traceback repair, and fails closed cleanly to normal upstream execution on error, timeout, or sandbox block (`X-LocalDyno-Swap-Router`, opt-in/out `X-Dyno-Swap-Router: 1|0`, `swap_router` in `POST /dyno/verify/formal`).
- Native `BLOCK9-R32` Zero-Gold Prompt-Visible Example `assert` Execution Gate + Monotone 1-Shot Traceback Repair (`src/pipeline/assert_repair.rs`): extracts ONLY visible single-line `assert ...` statements already present in the user prompt, executes candidate Python in the restricted sandbox (`1.000x` tokens when passing), fires at most 1 traceback repair on failure, and accepts the rewrite strictly when prompt asserts pass (`X-LocalDyno-Assert-Gate`, opt-in/out `X-Dyno-Assert-Gate: 1|0`, `assert_gate` in `POST /dyno/verify/formal`).
- Native `BLOCK9-R39` `<5us` Zero-Evidence Turn-2 Pushback Detector -> Opt-In Pure 1-Call `WILD-J2` Fresh-KV Blind Audit (`src/pipeline/sycophancy_guard.rs`): detects bare social-doubt Turn-2 pushback with `0%` FP on evidence-bearing user corrections and triggers a pure 1-call Fresh-KV independent re-solve when opted in (`X-Dyno-Blind-Audit: 1` or `X-Dyno-Sycophancy-Guard: 1`, `X-LocalDyno-Blind-Audit`, `sycophancy_pushback` in `POST /dyno/verify/formal`).
- Gate 18 in `localdyno lab certify` (`src/certify.rs`) and `tests/wave7_v023_public_wins.rs` verifying `BLOCK9-R29`, `BLOCK9-R32`, and `BLOCK9-R39` end-to-end.
- Canonical Hub Generator provenance & lab attribution metadata (`src/registry.rs`, `docs/index.html`): emits `provenance_tier`, `lab_ids`, `is_dual_rig`, `independent_lab_ids`, `joint_dual_rig_lab_ids`, `all_lab_ids`, `independent_lab_count`, `distinct_benchmark_cases`, and deterministic `registry_sha12`; defaults Strategy Leaderboard to Public Benchmarks, splits dual-rig models cleanly across lab dots, folds quant aliases (e.g. `GLM-5.3-Flash-EXL3-2.5bpw` -> `zai-org`), and upgrades Benchmarks tab to feature Tier-1 Public Benchmarks and live auto-generated `auto-*.svg` charts.

## [0.2.2] - 2026-12-13

### Added
- Native `BLOCK9-R8` + `Multi-IF` (`BLOCK9-R27`) Zero-Gold Raw-Prompt Constraint Guard (`src/pipeline/prompt_constraints.rs`): extracts affirmative, response-scoped formatting/length/lexical constraints across raw user turns (strictly after `A15` secret sealing and before lossy slicing, excluding structured `response_format` JSON, coding/SQL workloads, tool calls, and handle-bearing turns), runs a strict-subset-monotone Stage-1 `1.000x` Zero-FLOP surface polisher preserving valid JSON and opaque `$SEC_`/`$LD_H` handles, and fires at most ONE strict-subset-monotone witness repair turn (`X-LocalDyno-Constraint-Guard`, `X-Dyno-Constraints: 0` opt-out, `POST /dyno/verify/constraints`, and `prompt_constraints` in `POST /dyno/verify/formal` / MCP `formal_verify`).
- Gate 17 in `localdyno lab certify` (`src/certify.rs`) verifying `BLOCK9-R8` 0-FLOP polish, `cap_word_freq` span masking, `Multi-IF` multi-turn override, and live GPU constraint enforcement end-to-end.

### Fixed
- `WILD-Z106` Adaptive Science Escrow (`src/proxy.rs`) now checks both `max_tokens` and `max_completion_tokens`, preserves caller thinking disablement, and no longer escalates `reasoning_effort` to `"medium"` when Probe 1 already truncated (`finish_reason == "length"`) under a tight caller cap `< 2048`; instead it preserves the caller's cap and disables hidden thinking (`thinking = false`, `enable_thinking = false`) so escalation branches spend budget on the final answer.
- Fixed three incorrect gold answers in `eval_packs/olympiad_math_smoke.jsonl` (`math_02`: `100 -> 1`, `math_03`: `19 -> 12`, `math_04`: `66 -> 56`).

## [0.2.1] - 2026-12-13

### Fixed
- Prevented `Workload::SqlAnalytics` and `Workload::TabularAnalytics` from auto-dispatching into unrelated Python coding/fuzzer DAGs (such as `block4-g3-spec-property-fuzzer`) when `auto_profile_sql_ddl` is inactive, keeping SQL and CSV workloads on native `Z71` + `BLOCK8-N35` + `Z43b` single-call paths with zero regressions.

## [0.2.0] - 2026-12-13

### Added
- Native `BLOCK9-R6` / `BLOCK9-R14` `S1_Ground` zero-gold tool grounding inside the `Z22b` Tool Schema Firewall (`src/pipeline/tool_firewall.rs`): catches ungrounded URL hosts and fabricated scalar placeholders in `<100us`, honors user messages, prior tool outputs, system/developer hosts, schema-documented hosts, schema enums, and coding-agent code/body payloads with zero false positives, reuses the single bounded retry across DAG, buffered, and live SSE paths, and preserves clean plain-text abstention (`finish_reason: "stop"`).
- Faithful DAG execution eligibility checks (`dag_is_faithfully_executable`, `manifest_is_faithfully_executable` in `src/schema.rs`): detects research-only manifests declaring unimplemented `depends_on` edges or unreachable nodes and keeps them out of automatic proxy routing (`slot_champions`, `profile_boards`, `resolve_strategy_for_profile`, `resolve_strategy_for_workload`).
- Single-source-of-truth `NATIVE_MECHANISMS` table (`src/pipeline/mod.rs`) auto-synced into `docs/how-it-works.md` via `localdyno build-index`.
- Pure-ASCII documentation split: plain-English `README.md` with Quickstart up front, plus `docs/how-it-works.md`, `docs/benchmarks.md`, and `docs/configuration.md`, guarded by `readme_auto_blocks_stay_plain_and_docs_have_no_mojibake`.
- Wave-6 regression integration suite (`tests/wave6_shim_integrity.rs`).

### Fixed
- Live SSE `X-Dyno-Bypass: 1` now genuinely bypasses `LoopBreaker` and all stream guards so baseline A/B comparisons stay clean (`src/proxy_stream.rs`, `src/proxy.rs`).
- Live SSE `LoopBreaker` now tracks `content_emitted`: loops tripped during reasoning recover cleanly with `reasoning_effort: "low"`, `chat_template_kwargs.thinking = false`, `enable_thinking = false`, and `presence_penalty = 0.3`; loops tripped mid-content abort cleanly without splicing duplicate text onto partial output.
- `src/certify.rs` Gate 4 now parses streamed SSE `tool_calls` payloads (`get_status` with `service = "billing"`), and Gate 10 accepts `escalated_2way_agree`.
- `Z22b` retry abstentions on buffered/DAG paths now consistently set `finish_reason = "stop"`.
- Upstream payload builder (`src/openai.rs`) and `apply_loop_recovery_params` (`src/proxy_stream.rs`) now omit conflicting `reasoning_effort` whenever `chat_template_kwargs.thinking` or `enable_thinking` is `false`, fixing HTTP 400 rejections on TensorFold.
- Automatic workload routing (`src/router.rs`) no longer hijacks single-turn `Workload::ToolDispatch` (`tools[]`) requests into `fresh_kv: true` YAML DAGs (such as `wild-z96-forced-run-express`), preserving caller system prompts and `max_tokens` while running the full native tool stack (`A15 -> Z100 -> Z93 -> LoopBreaker -> ModelRescue -> Z22b+S1_Ground -> AgentGuard`).

## [0.1.0] - 2026-12-12

- Initial LocalDyno Rust proxy, 4-stage chained pipeline, 11-op declarative YAML DAG engine, 15-tool MCP server, and receipts-first strategy registry.
