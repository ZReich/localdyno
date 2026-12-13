# Changelog

All notable releases of the LocalDyno proxy binary are documented here.
Strategy registry experiments and receipts live in `registry/` and follow their own paired-evidence lifecycle; proxy binary versions bump whenever native Rust stages, routing integrity, or certification contracts change.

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
