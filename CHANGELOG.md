# Changelog

All notable releases of the LocalDyno proxy binary are documented here.
Strategy registry experiments and receipts live in `registry/` and follow their own paired-evidence lifecycle; proxy binary versions bump whenever native Rust stages, routing integrity, or certification contracts change.

## [0.6.13] - 2026-12-19

### Fixed
- **Preserve Structured Upstream SSE & HTTP Error `type`/`code` (`src/openai.rs`, `src/sse.rs`, `src/proxy_stream.rs`, `src/proxy.rs`):**
  - Live `SWE-bench-Live` runs on `Muse-Glimmer-1.5` (`muse-inference`) in stock `omp` caught that `muse-inference`'s retryable `ToolOutputError` SSE frame (`{"error": {"message": "Tool 'todo' arguments violate ...", "type": "server_error", "code": "invalid_tool_output"}}`) was previously flattened to `type: "upstream_error"` with no `code`, causing `omp` to abort sessions as non-retryable instead of auto-retrying like Direct.
  - Added typed `UpstreamApiError` carrying upstream `message`, `type`, `code`, `param`, and `status` through `call_chat_streaming_on`, `StreamTask` / `sse.rs`, `live_response`, and non-streaming `proxy.rs` error paths so downstream clients (`omp`, OpenAI SDKs) receive the exact upstream `type` (`server_error`) and `code` (`invalid_tool_output`).
  - Added a bounded 1-shot transparent retry inside `stream_passthrough_live` when `invalid_tool_output` arrives BEFORE any reasoning, content, or tool delta has been emitted to the client; whenever any delta has already streamed, immediately forwards the preserved `server_error` + `invalid_tool_output` SSE frame without duplicating reasoning.

## [0.6.12] - 2026-12-19

### Fixed
- **Stale HTTP/1.1 Keep-Alive `502 Bad Gateway` Fix (`src/openai.rs`):**
  - Live `RW-15` (`rw05`) and Zach Private TS-13 (`harken-nm__9ec3c97b`) runs against Python `uvicorn` (`muse-inference`, `vLLM`, `SGLang`, FastAPI) caught intermittent `502 Bad Gateway` failures when an agent paused `> 5s` running tests/tools while `UpstreamClient` kept idle sockets pooled for `90s` against `uvicorn`'s `5s` `--timeout-keep-alive` default.
  - Lowered `pool_idle_timeout` from `90s` to `4s` and added a single bounded pre-response transport-error retry on a dedicated zero-pooling `http_fresh` client (`pool_max_idle_per_host(0)`) whenever a pooled socket closes before any response headers/bytes arrive (`ConnectionReset`, `BrokenPipe`, `UnexpectedEof`, `IncompleteMessage`, HTTP/2 `GOAWAY`) within `5s` of request start (for both chat calls and `/v1/models` probes).
- **Mistral `reasoning_effort` Clamping Guard (`src/pipeline/thinking_cache.rs`, `src/proxy.rs`, `src/openai.rs`):**
  - `vllm --reasoning-parser mistral` (`Mistral-5-Nano` / `NemoChonk-Nano-95B-A7B-Preview`) strictly accepts `reasoning_effort` in `["low", "high", "max"]` and rejects `"medium"`/`"xhigh"`/`"minimal"`/`"none"` with HTTP 400.
  - Added `clamp_reasoning_effort_for_model` across non-bypass requests and outbound DAG/passthrough calls (`"medium"` -> `"high"`, `"xhigh"` -> `"max"`, `"minimal"|"none"|"off"` -> `"low"`), keeping `X-Dyno-Bypass: 1` strictly untouched and ensuring `--escalate-on-fail` always escalates `low -> high`.
- **`BLOCK10-T4` Length-Cutoff Continuation at `max_tokens >= 8192` (`src/pipeline/empty_tool_rescue.rs`):**
  - When an allowlisted reasoning model burns the full `>= 8192` token budget mid-thought with `finish_reason == "length"` and `0` edits / `0` tool calls (e.g. `Mistral-5-Nano` on `rw12`), `evaluate_empty_tool_rescue` now falls through to a bounded 1-shot `T4ProseNudge` continuation (preserving its reasoning trace) instead of returning `None`.

### Added
- **First-Class `Mistral-5-Nano` (`mistral`/`nemochonk`) & `Muse-Glimmer-1.5` (`muse`/`glimmer`) Support (`src/pipeline/thinking_cache.rs`, `src/pipeline/empty_tool_rescue.rs`, `src/frontier.rs`, `src/registry.rs`):**
  - Added `mistral`/`nemochonk` and `muse`/`glimmer` to the `T1` Interleaved-Thinking Cache AUTO-ON allowlist, `T16` local omitting-only `"low"` default effort allowlist (never overwriting explicit caller effort unless `--force-effort` is set), `T4`/`T8` empty-tool-cutoff rescue allowlist, and `known_model_family` / org registries (`"mistral"`, `"muse"`).
  - Verified and added end-to-end streaming tests confirming local `vLLM` SSE `delta.reasoning` is normalized to `delta.reasoning_content` for downstream clients (`omp`/`opencode`) and recorded/restored automatically by `T1`.

## [0.6.11] - 2026-12-16

### Added
- **OMP `@@:open` Deterministic Auto-Prepend & Repeated-Edit Error Escalation (`src/pipeline/omp_edit.rs`, `src/pipeline/tool_firewall.rs`, `src/pipeline/thinking_cache.rs`, `src/proxy.rs`, `src/proxy_stream.rs`):**
  - When an OMP `edit` call's `arguments.input` starts with a complete `@@:find` + `@@:rep|repn|before|after` block missing a leading `@@:open <path>`, `Z22b` checks whether the immediately preceding assistant turn successfully read or edited **exactly one** unambiguous file path (no failed/missing tool results, conflicting path aliases, multi-file batches, globs, semicolons, non-file tools, or intervening user turns) and whether prepending `@@:open <path>\n` produces a 100% valid OMP `v19.7.0` payload. If both hold (and no unrejoined duplicate `"input"` keys are present), `Z22b` deterministically prepends `@@:open <path>` in-flight (0 extra LLM calls, 0 KV impact) and records `dsl_repaired: true` in `GET /dyno/events` and `events.jsonl`.
  - When **2 immediately consecutive** assistant→tool turns both return `edit` tool errors (OMP `@@:` DSL rejection, anchor mismatch, or structured `isError: true`, guarded against unified diffs / success messages), `BLOCK10-T16` auto-escalates the next turn to `reasoning_effort="high"` (`X-LocalDyno-Effort-Throttle: escalated=high(reason=repeated_edit_failure)`).
- **Bounded 2-Turn Sticky `high` Effort on Unit Test / Typecheck Failures (`src/pipeline/thinking_cache.rs`, `src/proxy.rs`, `src/proxy_stream.rs`):**
  - Extends `BLOCK10-T16` post-edit failed-test escalation so `reasoning_effort="high"` remains sticky for up to **2 consecutive assistant turns** (`sticky_escalation_turns: 1` with `escalated=high(reason=failed_test)` on Turn N+1 to diagnose/read, and `sticky_escalation_turns: 2` with `escalated=high(reason=failed_test_sticky_2)` on Turn N+2 to write the fix).
  - Resets immediately to `"low"` if Turn N+1 produces a passing test result or a user turn intervenes, and hard-caps at 2 turns so Turn N+3 always snaps back to `"low"` (`sticky_escalation_turns: 0`). Surfaced in `GET /dyno/events` and `events.jsonl`.

## [0.6.10] - 2026-12-16

### Fixed
- **P0 — `Z22b` Non-Terminal Fallback on Non-Destructive Tool Schema Errors & OMP `todo` Phase Auto-Repair (`src/pipeline/tool_firewall.rs`, `src/proxy_stream.rs`, `src/proxy.rs`):**
  - Live `L5 / dyno_v069` validation caught a critical headless-agent abort: when `Z22b` failed closed on `todo.list[0]: missing required property 'phase'` with plain text + `finish_reason: "stop"` and zero `tool_calls`, `omp -p` immediately exited `0` at Turn 4 instead of returning a standard `toolResult(isError=true)`.
  - Added schema-driven mechanical auto-repair (`repair_omp_todo_missing_phase`) for OMP `todo`/`todo_write` calls missing required string `list[i].phase` (filling the previous item's phase or `"Implementation"` with 0 extra LLM calls).
  - Added `can_passthrough_invalid_nondestructive()`: when bounded retry still has schema violations on strictly non-destructive known local harness tools (`todo`, `read`, `grep`, `find`, `lsp`, `wait`, `status`, etc.) with valid JSON object arguments and `0` grounding violations, `Z22b` passes the call through (`finish_reason: "tool_calls"`, `passthrough_invalid_nondestructive`) after `AgentGuard` enforcement so the harness returns `toolResult(isError=true)` and the agent recovers cleanly on Turn N+1. Unknown tools, corrupted JSON, grounding/security violations, and mutating/external tools remain strictly fail-closed (`blocked_invalid`).
- **P1 — Streaming Throughput & Per-Turn Overhead Instrumentation (`Cargo.toml`, `src/openai.rs`, `src/pipeline/model_rescue.rs`, `src/proxy.rs`, `src/proxy_stream.rs`):**
  - Enabled HTTP/2 (`reqwest` `http2` feature + `http2_adaptive_window(true)`), `tcp_nodelay(true)`, and `90s` warm connection pool retention on `UpstreamClient`.
  - Replaced per-line `buf.drain(..=pos)` shifts in the upstream SSE reader with a zero-shift `read_pos` cursor compacted once per network chunk.
  - Strided `LoopBreaker`'s full-window n-gram `HashMap` and backtrack regex scans to every `64` accumulated chars on fine-grained 1-token SSE streams (~30x less per-delta CPU while preserving immediate O(delta) token-cap and char-run checks).
  - Added `proxy_overhead_ms` and `z22b_retry_count` fields to every `GET /dyno/events` entry and `events.jsonl` line so per-turn proxy overhead and hidden retries are directly measurable.

## [0.6.9] - 2026-12-16

### Added
- **Lossless OMP `edit` Duplicate-Key Reconstruction (`BLOCK14-R69b-1`, `src/pipeline/omp_edit.rs`, `src/pipeline/tool_firewall.rs`):**
  - Forensics on real `omp v19.7.0` + `GLM-5.3-Flash` sessions (`L7-dyno` Turn 47) caught that GLM occasionally emits two top-level `"input"` JSON keys (`{"input": "@@:open ...\n@@:find ...", "input": "@@:rep ..."}`), causing standard JSON parsing to silently overwrite Key #1 and discard valid edits (directly responsible for 3 of L7's 4 net-new TypeScript `TS2304` errors).
  - Inside `Z22b` *before* `serde_json::Value` collapses duplicate keys, a bounded custom Serde `MapAccess` visitor reconstructs `A + "\n" + B` strictly when the tool schema declares OMP's `@@:open` / `@@:find` / `@@:rep` contract, Key #1 ends in a dangling `@@:find`, Key #2 is a single `@@:rep|repn|before|after` continuation, neither is independently valid (preserving negative controls like `L7 T42`), and the joined payload passes strict OMP `v19.7.0` grammar validation (honoring `\`-escaped `@@:` lines, CRLF, empty deletions, and optional `*** End Patch`, while rejecting removed `@@:begin`/`@@:end`). Zero extra LLM calls and zero KV loss; overrideable via `X-Dyno-Omp-Edit-Join: 0|1` (default ON; skipped on `X-Dyno-Bypass: 1`).
- **Opt-In A/B Research Gates (`X-Dyno-Omp-Edit-Parse: 1` & `X-Dyno-Exact-Read: 1`, default OFF):**
  - `X-Dyno-Omp-Edit-Parse: 1`: enables full OMP `v19.7.0` `@@:` DSL grammar validation inside `Z22b` so malformed `edit` payloads trigger a bounded 1-shot corrective retry before reaching OMP.
  - `X-Dyno-Exact-Read: 1` (`BLOCK14-E3`): 1-shot KV-safe tip appended strictly to the newest trailing `role == "tool"` message after repeated summarized shell reads (`"lines summarized"`), directing the agent to OMP's verbatim range `read` tool.

### Fixed
- **Conservative `ShellEffect` Classifier Fixing False `escalate_on_fail` on `cd ... && grep` (`BLOCK14-E1`, `src/pipeline/shell_effect.rs`, `src/pipeline/thinking_cache.rs`):**
  - Replaced the simplistic `&&`-rejecting read-only shell check with a conservative quote-aware `ShellEffect` classifier (`ReadOnly | Verification | Mutating | Unknown`) that understands `cd <dir> && <readonly_cmd>` chains and harmless `2>/dev/null`/`2>&1` redirects while failing closed on file writes (`>`/`>>`), `sed -i`, `$(...)`, and unknown scripts.
  - Prevents read-only log inspection like `cd "full-kit" && grep -n "error TS" tsc.log` (`L5-dyno` Turn 92) from falsely triggering `escalated=high(reason=failed_test)` and risking cold KV prefixes.
- **Complete `Z22b` Tool-Firewall Retry Cache & Reasoning Telemetry (`src/proxy_stream.rs`, `src/proxy.rs`):**
  - Fixed all three `Z22b` bounded-retry sites (streaming passthrough/DAG and both non-streaming paths) to merge `retry_out.usage_extra` via `merge_usage_extra()` and add `retry_out.reasoning_tokens`, preventing under-reported `upstream_cached_tokens` after a firewall retry.

## [0.6.8] - 2026-12-16

### Added
- **Startup Cloud-Auth Guard & `--require-key` Flag (`src/upstreams.rs`, `src/main.rs`, `docs/hosted-providers.md`):**
  - `localdyno serve` now emits a loud startup warning on `stderr` whenever any attached endpoint targets a known auth-required cloud host (`api.z.ai`, `openrouter.ai`, `api.deepseek.com`, `api.openai.com`, `api.anthropic.com`, `api.together.xyz`, `api.fireworks.ai`, `api.groq.com`, `generativelanguage.googleapis.com`, `open.bigmodel.cn`) with no API key configured (preventing silent `INFO listening` followed by `HTTP 502/401` on every request).
  - Added `--require-key` (`LOCALDYNO_REQUIRE_KEY=1`) to fail fast at startup if any cloud endpoint or the primary upstream lacks an API key.
  - Documented Windows `~/.zcode/cli/config.json` Z.AI key extraction (`$cfg.provider.*.options.apiKey` in addition to `$cfg.providers`).
- **OpenRouter Provider Routing Preferences (`--provider-order`, `--provider-quantizations`, `--openrouter-provider-json`, `src/upstreams.rs`, `src/proxy.rs`, `src/main.rs`):**
  - Pin reputable FP8/BF16 or official OpenRouter hosts (e.g. `--provider-order DeepSeek,DeepInfra,Fireworks --provider-quantizations fp8,bf16`) to avoid FP4 third-party procedural-loop hosts.
  - Injected ONLY when forwarding to `openrouter.ai` (parsed host check), NEVER overwrites caller-supplied `"provider"`, and skipped on `X-Dyno-Bypass: 1`. Surfaced in `GET /dyno/pipeline` as `"openrouter_provider"`.
- **Long-Horizon `/dyno/events` Ring Buffer, `events.jsonl` Log, & Rich Upstream Usage Telemetry (`src/proxy.rs`, `src/proxy_stream.rs`, `src/openai.rs`, `src/main.rs`):**
  - Raised default `/dyno/events` ring buffer from `50` to **`512`** (configurable up to `10,000` via `--events-cap`) and added bounded append-only `<state-dir>/events.jsonl` logging (auto-enabled whenever `--state-dir` or `--events-log` is passed, rotated at `50 MiB`) so 85–110+ turn coding sessions never lose early turns or escalations.
  - Added `ts` (RFC3339), `tokens`, `effort_escalated`, `upstream_prompt_tokens`, `upstream_cached_tokens`, `upstream_completion_tokens`, `upstream_reasoning_tokens` (authoritative upstream `completion_tokens_details.reasoning_tokens` when reported), and `upstream_cache_hit` to every `GET /dyno/events` entry and `events.jsonl` line.

## [0.6.7] - 2026-12-15

### Fixed
- **Long-Context KV-Cache Protection & Strict Real-Test Failure Matching for Failed-Test Auto-Escalation (`src/pipeline/thinking_cache.rs`):**
  - Live production traces (`omp -> LocalDyno v0.6.6 -> OpenRouter deepseek-v4.1-flash-1214`, 339 reqs, 50k–92k tokens) caught that bare non-zero shell exit codes (`pnpm.cmd` / `node.cmd` `exit code 126`, `cat agent://` `EIO:`, `grep` `exit code 1`) triggered unnecessary `low -> high` flips that invalidated DeepSeek's 50k–92k KV prefix cache.
  - `tool_output_shows_test_failure()` now requires a genuine test/compiler/runtime failure signature (pytest/unittest/cargo/go plus TypeScript/Node/Vitest/Jest/esbuild signatures: `Transform failed with`, `error TS\d+`, `TS\d{4}:`, `Tests N failed`, `ELIFECYCLE`, `SyntaxError:`, `TypeError:`, `ReferenceError:`, `panicked at`, `error[E...]`) and explicitly ignores bare non-zero exit codes and shell/env glitches (`exit code 126`/`127`, `cannot execute`, `command not found`, `EIO:`, `Exit code: 0`).
  - Added a **long-context KV-protection threshold** (`> 160,000` message chars ≈ `> 40k` tokens): above 40k tokens, requires **2 consecutive** post-edit failing test/compiler turns before escalating `low -> high` (preserving immediate 1-failure escalation at `<= 40k` tokens).

### Added
- **Effort-Escalation Telemetry (`src/proxy.rs`, `src/proxy_stream.rs`):**
  - Exposed `effort_escalations_total` in `GET /dyno/status` and `effort_action` in `GET /dyno/events` entries so live audit/status tools accurately track real-work effort overrides and failed-test escalations.

## [0.6.6] - 2026-12-15

### Added
- **Zero-Gold, 100% KV-Safe Failed-Test Auto-Escalation (`--escalate-on-fail` / `--no-escalate-on-fail`, `src/pipeline/thinking_cache.rs`, `src/proxy.rs`, `src/main.rs`):**
  - Default ON whenever `--force-effort low` is active (disableable via `--no-escalate-on-fail` or per-request `X-Dyno-Effort-Throttle: force-low-strict`) and opt-in via `--escalate-on-fail` with standard `--profile fast-agent`.
  - Inspects `messages[]` before throttling a `tools[]` turn to `"low"`: if the conversation already contains at least one prior file-mutating edit (`edit`, `write`, `edit_file`, `write_file`, `apply_patch`, `str_replace_editor`, `MultiEdit`) **AND** the most recent execution `role: "tool"` output shows a clear test/build failure (`FAILED `, `AssertionError`, `Traceback (most recent call last)`, `ERRORS!`, `error[E...]`, `FAIL:`, `panic:`, non-zero exit code / `N failed`), LocalDyno escalates THAT turn to `reasoning_effort: "high"` and emits `X-LocalDyno-Effort-Throttle: escalated=high(reason=failed_test)`.
  - Never escalates on read-only turns, file reads quoting error strings (`read_file`/`grep`), or pre-edit reproduction test failures, and drops immediately back to fast `"low"` as soon as tests pass or the agent resumes file reads. Surfaced in `GET /dyno/pipeline` as `"escalate_on_fail"`.

## [0.6.5] - 2026-12-15

### Added
- **Opt-In `--force-effort <low|medium|high>` CLI Flag & `X-Dyno-Effort-Throttle: force-*` Header Override (`BLOCK10-T16`, `src/main.rs`, `src/proxy.rs`, `src/pipeline/thinking_cache.rs`):**
  - Unlocks `BLOCK10-T16` for coding-agent harnesses such as **OMP (`omp v19.6.1`)** that hard-send `"reasoning_effort": "high"` by default on every request.
  - Empirically certified in 100% sealed real `omp v19.6.1` across 3 model families (`n = 31` paired Official `SWE-bench_Verified` Django runs): **`18/31 (58.1%) -> 26/31 (83.9%)` (`+25.8 pp`, `+8/-0` ZERO regressions, McNemar `p = 0.00781`)** — `Inkling-2-Mini`: `7 -> 10/12` (`4.24x` faster, `-80%` tokens); `Z.AI GLM-5.3-Flash`: `7 -> 11/12` (`2.35x` faster, `-60%` tokens); `DeepSeek-Flash`: `4 -> 5/7` (`1.43x` faster, `-39%` tokens).
  - Default behavior (when `--force-effort` is omitted) remains 100% non-overwriting. When enabled via `localdyno serve --force-effort low` (or `LOCALDYNO_FORCE_EFFORT=low`) or per-request `X-Dyno-Effort-Throttle: force-low|force-medium|force-high`, overwrites incoming `reasoning_effort` on non-empty `tools[]` turns (`tool_choice != "none"`), emits `X-LocalDyno-Effort-Throttle: forced=<lvl>[;was=<prev>]`, and still respects `X-Dyno-Bypass: 1`, `X-Dyno-Effort-Throttle: 0` (header takes precedence over CLI), non-tool turns, and explicitly disabled thinking (`none` / `enable_thinking: false` / `thinking.type: "disabled"`). Surfaced in `GET /dyno/pipeline` as `"force_effort"`.

## [0.6.4] - 2026-12-15

### Fixed
- **P0 TensorFold CUDA `presence_penalty` HTTP 400 Recovery Crash (`src/proxy_stream.rs`, `src/proxy.rs`):**
  - Previously, `apply_loop_recovery_params()` unconditionally injected `presence_penalty: 0.3`, which TensorFold's CUDA backend rejects with HTTP `400` (`presence_penalty and frequency_penalty are not supported by backend 'cuda'`), causing loop recovery to fail silently and return an empty `finish_reason: "length"` turn that killed `opencode` coding sessions mid-task.
  - Both streaming (`run_stream_loop_recovery`) and non-streaming loop-recovery paths now detect unsupported `presence_penalty` / `frequency_penalty` HTTP 400 errors, strip those fields, immediately retry once cleanly, and cache the per-rig `penalties_unsupported` capability in `ProxyState` so subsequent recoveries never burn a 400 round-trip.
- **P0 `LoopBreaker` False-Positive Mid-Stream Aborts on Healthy `tools[]` Coding-Agent Turns (`src/pipeline/model_rescue.rs`, `src/proxy_stream.rs`, `src/proxy.rs`):**
  - On `tools[]` coding-agent turns (where `content_chars == 0` throughout reasoning), `LoopBreaker` now uses coding-agent thresholds (`12,000` reasoning chars & `30` backtrack transitions in 4k chars; `8x` reasoning n-gram/clause repeats) and includes the 2 newest `role: "tool"` outputs in prompt exclusions so healthy 1k–3k token code reading (`"Wait..."` / `"Actually..."` / `"Hmm..."` + quoted source lines) never false-aborts live `opencode` streams, while true 12k+ runaway spirals and degenerate char runs are still caught immediately.
  - Non-streaming `backtrack_spiral` suppression now also respects completed valid `tool_calls` (not only non-empty `content`) and logs loop aborts / recovery errors via `tracing::warn!`.

## [0.6.3] - 2026-12-15

### Added
- **Extend `BLOCK10-T16` Default `reasoning_effort="low"` Throttle to `GLM-5*` & `GLM-4.5*` (`src/pipeline/thinking_cache.rs`, `src/proxy.rs`):**
  - Empirically proven on Fair Unhandicapped `16k` Official `SWE-bench` (`W459b`, Z.AI `glm-5.3-flash`, `n = 26`): **`3/26 (11.5%) -> 14/26 (53.8%)` (`+42.3 pp`, `4.67x` solve rate, `+12/-1`, McNemar `p = 0.00342`), `4.4x` edits (`5 -> 22`), `4.82x` faster wall (`0.207x`), `-86.0%` fewer output tokens (`0.140x`), and `412` restored thinking turns**.
  - Basename-anchored auto-ON for `glm-5*` / `glm-4.5*` (covering `glm-5.3-flash`, `glm-5.3`, `glm-5.4`, `glm-4.5-air`, `z-ai/glm-5*`) on both local and hosted Z.AI/OpenRouter `tools[]` turns, alongside existing local `qwen*`/`inkling*` auto-ON.
  - Strictly skips `mimo*` (`W461` kill), `deepseek*`, `tool_choice: "none"`, empty `tools[]`, and any request where the caller explicitly passed `reasoning_effort`, `thinking`, `reasoning`, or `enable_thinking: false`. Coexists cleanly with `T8CapAndNudge` fallback for tight-cap callers.

## [0.6.2] - 2026-12-14

### Added
- **Zero-Extra-Call 1-Shot KV-Safe Localization Checkpoint (`BLOCK10-T10`, `src/pipeline/localization_checkpoint.rs`):**
  - Strictly model-class gated to `gemma-4*` / `gemma4*` by default (proven `+19.2 pp`, `6 -> 11/26`, `+5/-0` zero regressions, `1.15x` faster wall, `+11.0 pp` KV cache on `google/gemma-4-31b-it`; stays OFF on `DeepSeek`, `Qwen4`, and `Inkling` where holdouts showed no consistent lift; overrideable via `X-Dyno-Loc-Checkpoint: 0|1`).
  - Fires at most ONCE per conversation when `0` edits have been applied after `>= 6` overlapping read/search turns (or `>= 7` turns with `>= 5` read/search turns), appending a 2-line factual checkpoint strictly to the newest trailing `role == "tool"` output (leaving Turns `1..t-1` byte-identical for KV cache reuse) and emitting `X-LocalDyno-Loc-Checkpoint: injected`.
- **Native Mechanism Inventory (`src/pipeline/mod.rs`, `docs/index.html`):** Expanded to **39 compiled pure-Rust mechanisms**.

### Fixed
- **Combined Cap-Escalation + 1-Line Nudge (`T4+T8`) on `GLM-5.3` & `Nemotron` (`src/pipeline/empty_tool_rescue.rs`):** When `glm-5*` / `glm-4.5*` or `nemotron*` hits `max_tokens` mid-thought (`finish_reason == "length"` with `tool_calls = []`), `v0.6.2` now pairs the `6144-8192` token cap bump with the 1-line tool-call nudge (`T8CapAndNudge`, `X-LocalDyno-Empty-Rescue: t4_t8_cap_nudge_rescued`), unlocking the full `GLM-5.3` (`10/26 = 38.5%`) & `Nemotron` (`5/26 = 19.2%`) lift while preserving pure same-prompt `T8` cap escalation on `MiniMax` (`0 -> 4/26`).
- **Scope DeepSeek Thinking-Cache Auto-ON Strictly to `deepseek-reasoner` / `deepseek-r1` (`src/pipeline/thinking_cache.rs`):** Removed `deepseek-flash` / `deepseek-chat` from auto-ON thinking reinjection (removing the only live regression seen across 8 models on `W447c` `10/26 -> 6/26`), while keeping `deepseek-reasoner` / `deepseek-r1` auto-ON with full `""` HTTP-400 prevention.

## [0.6.1] - 2026-12-14

### Added
- **Default `reasoning_effort="low"` Throttle for Unmodified Multi-Turn Coding Agents (`BLOCK10-T16`, `src/pipeline/thinking_cache.rs`, `src/proxy.rs`):**
  - Empirically proven across 2 local model families on Official `SWE-bench` (`n = 58` pooled: `12/58 (20.7%) -> 29/58 (50.0%)`, `+17/-0` ZERO regressions, McNemar `p = 1.53e-5` — `Inkling-2-Mini`: `4 -> 15/26`, `+42.3 pp`, `0.694x` wall, `-40%` output tokens; `Qwen4-35B`: `8 -> 14/32`, `+18.8 pp`, `0.499x` (`2.00x` faster!) wall, `-59%` output tokens, `+3.4 pp` KV cache).
  - Automatically injects `reasoning_effort = "low"` on non-empty `tools[]` turns targeting local/self-hosted `qwen*` and `inkling*` servers ONLY when the caller omitted `reasoning_effort` (NEVER overwrites an explicit caller effort or disabled thinking, NEVER fires on empty-tool single-turn reasoning, NEVER auto-sent to hosted cloud APIs like OpenRouter/DeepSeek/Z.AI).
  - Overrideable via `X-Dyno-Effort-Throttle: 0|1|low|medium|high` and reported on `X-LocalDyno-Effort-Throttle: injected=<level>`.
- **Native Mechanism Inventory (`src/pipeline/mod.rs`, `docs/index.html`):** Expanded to **38 compiled pure-Rust mechanisms**.

### Fixed
- **NVIDIA Nemotron Interleaved-Thinking Allowlist (`src/pipeline/thinking_cache.rs`):** Added `nemotron` to `BLOCK10-T1`'s auto-ON interleaved-thinking family list so `nvidia/nemotron-3-super-120b-a12b` on OpenRouter restores `reasoning` between multi-turn tool calls alongside `BLOCK10-T4/T8`.

## [0.6.0] - 2026-12-14

### Added
- **Unified Empty-Tool-Turn & Thinking-Truncation Cap-Escalation Rescue (`BLOCK10-T4/T8`, `src/pipeline/empty_tool_rescue.rs`):**
  - Empirically proven across 3 model families on Official `SWE-bench_Lite` (`n = 78` pooled: `4/78 -> 18/78`, `4.50x` solve rate, `+16/-2`, `p = 0.00131`: Z.AI `GLM-5.3-Flash` `3 -> 10/26`, `+27.0 pp`, `p = 0.0391`, `4.5x` edits; NVIDIA `Nemotron-3-Super` `0 -> 5/26`, `+5/-0`; OpenRouter `MiniMax-M3.1-Flash` `1 -> 3/26`, `+7.4 pp` KV cache).
  - **Branch A (`T8` — Pure Same-Prompt Cap Escalation):** When a tool-calling turn stops at `finish_reason == "length"` (or within 16 tokens of `max_tokens < 8192`) with `tool_calls = []`, retries ONCE with byte-identical `messages[]` & `tools[]` (100% KV cache reuse) and bumped `max_tokens` (`6144–8192`), respecting `max_completion_tokens` when used.
  - **Branch B (`T4` — Premature 0-Edit Prose Stop):** When a coding agent stops with plain prose before any write/edit tool call (and before submit/finish), fires 1 bounded continuation nudge (`max_tokens >= 4096`), accepting strictly if valid `tool_calls[]` appear (and holding premature streaming prose only while `T4` is armed before the first write edit).
  - Model-class allowlisted (`glm-5*`, `glm-4.5*`, `minimax*`, `nemotron*`, `deepseek*`, `inkling*`, `gemma-4*`, `mimo*`; auto-OFF for `qwen*`), bounded to `<= 3` rescues per session/conversation, overrideable via `X-Dyno-Empty-Tool-Rescue: 0|1`, and reported on `X-LocalDyno-Empty-Rescue`.
- **Native Mechanism Inventory (`src/pipeline/mod.rs`, `docs/index.html`):** Expanded to **37 compiled pure-Rust mechanisms**.

### Fixed
- **OpenRouter `delta.reasoning` Streaming & Field-Aware Reinjection (`src/openai.rs`, `src/pipeline/thinking_cache.rs`):** Fixed SSE & JSON reasoning extraction when OpenRouter returns `"reasoning_content": null` alongside `"reasoning": "..."`, and re-injects cached thinking under `"reasoning"` for `openrouter.ai` upstreams so `BLOCK10-T1` and `LoopBreaker` work natively on MiniMax, Nemotron, Gemma-4, and MiMo.
- **`Z100` Lazy Handles KV-Cache Guard under `--profile fast-agent` (`src/pipeline/mod.rs`, `src/proxy.rs`):** Disabled automatic Stage-1b `Z100` handle materialization / `tools[]` mutation under `--profile fast-agent` even when `X-Dyno-Session` is passed (overrideable via `X-Dyno-Lazy-Handles: 1|0`), protecting multi-turn KV prefix cache hit rates (`+7.2 pp` on DeepSeek-1214 and `9 -> 33/61` live on Inkling-2-Mini).

## [0.5.0] - 2026-12-14

### Added
- **Stateful `tool_call_id`-Keyed Interleaved-Thinking Proxy Cache (`BLOCK10-T1`, `src/pipeline/thinking_cache.rs`):**
  - Transparently caches upstream `reasoning_content` by `(tool_call_id, fn_name+args_hash)` (plus high-entropy `tool_call_id` fallback) in a bounded in-memory LRU + TTL store (`cap = 4096`, `TTL = 30m`, `64 KiB` max entry, strictly RAM-only) on BOTH streaming SSE (recorded BEFORE `data: [DONE]` to prevent Turn `t+1` races) and non-streaming replies.
  - Automatically restores dropped `reasoning_content` on Turn `t+1` assistant `tool_calls` turns for OpenAI-compatible clients that only persist `{role, content, tool_calls}` — empirically verified on real Official `SWE-bench` multi-turn repos (`Inkling-2-Mini`: `1/16 -> 9/16`, `+8/-0`, `p = 0.00781`, `0.801x` wall, `+8.3 pp` KV cache hits, `< 0.05 ms` lookup, zero extra LLM calls).
  - **Model-class gated (`X-Dyno-Thinking-Cache: 0|1` override):** AUTO-ON for interleaved-thinking families (`inkling*`, `deepseek*`, `glm-5*`, `gemma-4*`, `mimo*`, `kimi*`, `minimax*`); AUTO-OFF for `qwen*` (whose official chat template intentionally strips prior-turn `<think>` blocks). Never runs under `X-Dyno-Bypass: 1`.
  - **DeepSeek Hybrid Escalation 400-Guard:** Synthesizes `"reasoning_content": ""` on uncached prior local assistant tool turns when escalating to DeepSeek thinking endpoints so hybrid local -> DeepSeek handoffs never fail with `HTTP 400`.
- **Native Mechanism Inventory (`src/pipeline/mod.rs`, `docs/index.html`):** Expanded to **36 compiled pure-Rust mechanisms**.

### Fixed
- **RepoSlicer Monorepo Code-Block Budget (`src/pipeline/repo_slicer.rs`):** Default `BLOCK9-R56b` budgets (`16,384` / `22,000` on `>= 80 KB` monorepos) now apply strictly to selected code blocks rather than subtracting the `~10 KB` 20-file skeleton header, keeping 15–25 targeted methods while preserving `< orig_bytes` cuts and strict caps for smaller explicit budgets.
- **Official ICLR `MuSR` Multi-Person Team Allocation + Pair Synergy (`src/pipeline/neuro_symbolic.rs`):** `TeamAllocationSpec` now accepts both single-person and multi-person role assignments (`["Ben", "Cara"]` or `"Ben and Cara"`) and scores same-task `pair_bonuses` in Mode A MCQ evaluation.
- **Streaming Retry Reasoning Sync (`src/proxy_stream.rs`):** `LoopBreaker` and `ExecGuard` streaming recovery retries now also replace `out.reasoning = rec.reasoning` so stale reasoning is never cached against retried tool calls.

## [0.4.4] - 2026-12-14

### Added
- **Prebuilt Release Bundles (`.github/workflows/release.yml`):** Automatically builds and publishes self-contained `x86_64` Linux, Apple Silicon macOS, and `x86_64` Windows release bundles (binary + `registry/` + `prompts/` + `docs/` + `SHA256SUMS.txt`) on every `v*.*.*` tag -- no Rust toolchain required.
- **Automated Repo-Sync Sweep (`.github/workflows/repo-sync.yml` + `src/publication.rs`):** Runs `validate --strict` and `build-index` automatically on pushes to `main` touching registry, pipeline, or Hub files so `docs/data/hub.json`, `CREDITS.md`, `README.md`, `docs/benchmarks.md`, `docs/how-it-works.md`, and `docs/assets/readme/auto-*.svg` stay continuously synchronized with zero drift.
- **Hosted API & Coding Plan Front Door (`docs/hosted-providers.md`, `README.md`, `docs/index.html`):** Added plain-English no-GPU onboarding for Z.AI / GLM (standard API and Coding Plan), DeepSeek API, OpenRouter, and hybrid local+cloud rigs, plain-English `--no-python-sandbox` guidance, live hosted prompt-cache preservation results, and expanded the Live Hub UI to all **10 dynamic model families**.

### Fixed
- **Non-`/v1` Hosted Upstream URL Joining (`src/openai.rs`):** `UpstreamEndpoint::chat_url()` and `models_url()` now preserve explicit versioned/OpenAI-compat prefixes (`/v1`, `/v2`, `/v4`, `/v1beta`, `/openai`, `/beta`) instead of injecting a bogus `/v1/` segment, fixing `404` errors on Z.AI Coding Plan (`https://api.z.ai/api/coding/paas/v4`), Zhipu BigModel (`/api/paas/v4`), and Google Gemini OpenAI-compat (`.../v1beta/openai`).
- **Method-Level Python `ClassDef` Slicing (`src/pipeline/repo_slicer.rs`):** `BLOCK9-R56b` now splits large Python classes (`> 40` lines or `>= 2` methods) into a compact class header plus individual `ClassName.method` blocks (and raises skeleton method listing from 12 to 32 and monorepo `>= 80 KB` default budget to `22,000` chars) so 1,000+ line classes in real Django/Astropy repos never crowd out the buggy method.
- **Official ICLR `MuSR` Closed-Schema Detector Alignment (`src/pipeline/neuro_symbolic.rs`):** Expanded `BLOCK9-R50` `detect_closed_schema_puzzle` to match real `MuSR object_placements` (`"most likely place ... look"` / `"would look to find"`) and `MuSR team_allocation` (`"allocate ... efficiently"` / structured `Role: Person, Role: Person` option lines) while maintaining `0%` false positives on `GPQA` and `MuSR murder_mysteries`.
- **Stage-2 Tool MicroAudit Budget & Header Alias (`src/proxy.rs`, `src/pipeline/mod.rs`):** Raised `apply_live_tool_micro_audit` `max_tokens` ceiling from `96` to `768` so reasoning models do not truncate inside `<think>`, and normalized `X-Dyno-Tool-Micro-Audit` (while still accepting `X-Dyno-Tool-MicroAudit`).

## [0.4.3] - 2026-12-14

### Fixed
- **Protect Multi-File Repos from `Z19` Prose Block-Slicing (`src/pipeline/mod.rs`):** Guarded `Z17d/Z19` `slice_long_prompt_verbatim` with `!repo_slice_enabled && parse_multifile_prompt(&cleaned).is_none()` so `< 16 KB` multi-file `=== FILE:` prompts that intentionally skip `BLOCK9-R56b` slicing are never mangled by `Z19` prose chunking.
- **Honor Explicit `X-Dyno-Schema-Guard: 1` Over `Z96 Forced-Slot` Preemption (`src/proxy.rs`):** When a caller explicitly sends `X-Dyno-Schema-Guard: 1` (without explicitly requesting `X-Dyno-Forced-Slot: 1`), `Z96` no longer preempts flat `json_schema` requests so `BLOCK9-R60` runs directly and emits `X-LocalDyno-Schema-Guard`.
- **Opt-In Undefined-Symbol Repair under Explicit `X-Dyno-Patch-Guard: 1` (`src/proxy.rs`):** Keeps `AdvisoryUndefinedSymbol` strictly advisory under automatic `--chain`, while allowing explicit `X-Dyno-Patch-Guard: 1` callers to trigger a 1-shot undefined-symbol repair that accepts strictly when the repaired patch validates cleanly (`repaired_undefined_symbol`, rolling back cleanly on any failure).

## [0.4.2] - 2026-12-14

### Added
- **Pure-Rust Production JSON-Schema Guard (`BLOCK9-R60`, `src/pipeline/schema_guard.rs`):**
  - Uses the official `jsonschema` crate (`default-features = false`, 100% local-only; remote `http://`/`https://` `$ref` rejected cleanly as `unsupported_schema`) with bounded schema size (`<= 64 KiB`), depth (`<= 32`), and a 64-entry SHA-256 LRU compiled-schema cache.
  - On non-streaming `response_format.json_schema` replies (when not lowered by `WILD-Z96`), validates JSON in sub-millisecond Rust, runs at most 1 surgical JSON-Pointer repair on violation, and accepts strictly if the entire repaired document validates (`X-LocalDyno-Schema-Guard: verified | repaired | flagged | invalid_schema | unsupported_schema`, `X-Dyno-Schema-Guard: 1|0`, `POST /dyno/verify/schema`).
- **Pure-Rust Real-File `SEARCH/REPLACE` Patch Integrity + Python AST Guard (`BLOCK9-R55/R69`, `src/pipeline/patch_guard.rs`):**
  - 100% pure Rust using `rustpython-parser` (zero Python subprocesses, `--no-python-sandbox` compatible): parses `SEARCH/REPLACE` blocks, rejects lazy placeholder omissions, enforces exact unique verbatim match (`count == 1`), emits nearest-verbatim line hints (never auto-applying fuzzy edits), verifies full-file Python AST syntax, and runs scope-aware diff-scoped undefined-symbol detection (`after_undef - before_undef`, advisory-only so real-world globals/wildcard imports never force bogus rewrites).
  - Live non-streaming 1-shot bounded repair (`X-LocalDyno-Patch-Guard: verified | repaired | repaired_advisory | advisory_undefined_symbol | flagged`, `X-Dyno-Patch-Guard: 1|0`, `POST /dyno/verify/patch`).
- **Opt-In Pure-Rust Multi-File AST + Whole-Repo Skeleton Slicer (`BLOCK9-R56b`, `src/pipeline/repo_slicer.rs`):**
  - 100% pure Rust (`rustpython-parser` AST spans + structural fallback): builds a compact 1-line whole-repo symbol skeleton for every file plus IDF-ranked relevant code blocks, saving 3x+ prompt tokens on multi-file repos while supporting automatic 1-shot `NEED_MORE_CONTEXT` fallback to the untouched full prompt (`X-Dyno-Repo-Slice: 1`, `X-LocalDyno-Repo-Slice: sliced | sliced_fallback_full`, `POST /dyno/slice/repo`).
- **Prompt-Visible Sample-I/O & Doctest Execution Repair (`BLOCK9-R1` + `BLOCK9-R47`, `src/sandbox.rs`, `src/pipeline/assert_repair.rs`):**
  - Extracts `>>> expr` Python doctests (validated via `rustpython-parser`) and explicit `Sample Input`/`Sample Output` pairs visibly present in the prompt, runs each sample independently in the AST-restricted `StringIO` stdin sandbox (100% locked out by `--no-python-sandbox`), and enforces strict-superset monotonicity (never accepts a repair that breaks an already-passing sample; `X-LocalDyno-Assert-Gate` & `X-LocalDyno-Assert-Repair: sample_io_verified | sample_io_repaired | sample_io_flagged`).
- **Opt-In Closed-Schema Neuro-Symbolic Structural Router (`BLOCK9-R50`, `src/pipeline/neuro_symbolic.rs`):**
  - 100% pure Rust, strictly opt-in (`X-Dyno-Neuro-Symbolic: 1`, `POST /dyno/verify/neuro-symbolic`): detects closed-schema Object-Placement (`R48`) and Team-Allocation (`R49`) puzzles (`0%` FP on GPQA/math/code), extracts structured JSON in 1 bounded low-effort call, solves deterministically in Rust, and falls back seamlessly on any parse failure or tied optimum (`X-LocalDyno-Neuro-Symbolic`).
- **Opt-In Stage-2 Full-Schema Selected-Tool Invocation MicroAudit (`BLOCK9-R6`, `src/proxy.rs`):**
  - Opt-in (`X-Dyno-Tool-Micro-Audit: 1`) post-`Z22b` semantic verifier that inspects the selected tool's complete untouched JSON schema + proposed arguments with untrusted-data framing and cleanly abstains (`X-LocalDyno-Tool-Firewall: micro_audit_abstained`) when the invocation contradicts the user's request or tool preconditions.
- **Hub UI & Native Registry (`docs/index.html`, `src/pipeline/mod.rs`):** Expanded native compiled Rust mechanism inventory to **35 mechanisms** and updated Hub `Compiled in Rust Shim` badges for `R1/R47/R48/R49/R50/R54/R55/R56b/R60/R62/R69`.

## [0.3.2] - 2026-12-14

### Fixed
- **Centralized Token-Budget Invariant & Counting Classifier (`src/dag.rs`, `src/proxy.rs`, `src/router.rs`):**
  - Answer-generating DAG nodes (`chat_call`, `detox_relay`) now treat caller's `max_tokens` as authoritative (`req.max_tokens.or(node_max)`) so legacy YAML caps like `700` never silently truncate a caller's `4096` thinking budget, while compact internal judge/verify nodes (`blind_judge`, `same_ctx_verify`) continue to honor tight caps (`node.min(caller)`).
  - Raised `BLOCK9-R29` swap-chain Python subcall cap from `2048` to `3072` (never exceeding smaller caller caps) so thinking models like `Inkling-2-Mini` do not truncate at low effort.
  - Tightened `router.rs` `OlympiadMath` classification so simple `object_counting` word puzzles ending in `\boxed{}` stay on `PlainChat` instead of triggering heavy math DAGs.
- **Option-Aware `'A'..='J'` MCQ Extraction & `BLOCK9-R62` Stage-1 Fast-Agreement Bypass (`src/proxy.rs`):**
  - Widened `escrow_extract_answer` from `'A'..='D'` to `'A'..='J'` validated strictly against the presented option letters in the prompt (also supporting `ANSWER: (X)`, `Final Answer: (X)`, `Option X`, `\boxed{X}`, and rejecting contradictory tail markers) — unlocking 10-option `MMLU-Pro` fast 2-way agreement.
  - `WILD-Z106` Stage-1 parallel votes now run at fast `low` effort (preserving disabled thinking / explicit `"minimal"` and never sending `"none"`) and escalate to `high` effort ONLY on Stage-2 disagreement (switchable via `X-Dyno-Fast-Escrow: 1|0`).
- **Expanded Zero-Regression `BLOCK9-R6` `S1_Ground` Tool Firewall (`src/pipeline/tool_firewall.rs`):**
  - Strips JSON Schema `examples`/`default` from grounding evidence so fabricated schema examples never falsely ground hallucinated arguments.
  - Catches ungrounded email addresses and ungrounded `>= 6`-digit numeric identifiers strictly on identifier-named fields (`id`, `account`, `order`, `phone`, `ticket`, `zip`, etc., excluding quantities, prices, timestamps, and coordinates).
- **Observability Alias (`src/proxy.rs`):** Emits `X-LocalDyno-Assert-Repair` alongside `X-LocalDyno-Assert-Gate` consistently across DAG and passthrough paths.

## [0.3.1] - 2026-12-14

### Improved
- **`BLOCK9-R29` Low-Effort Codegen Subcall (`src/proxy.rs`):** Caps `R29` Python-codegen subcalls at `reasoning_effort: "low"` even when the caller requested `"high"` or `"medium"` (keeping `"minimal"` or disabled thinking untouched), eliminating over-thinking fallbacks on cloud reasoning models like `glm-5.4`.
- **Streaming `LoopBreaker` Dense-Math Tuning (`src/pipeline/model_rescue.rs`):** Switched 75% reasoning-budget soft-landing estimation from `chars / 4` to `chars / 3` (matching ~2.8 chars/token dense math/boolean traces) and raised exact reasoning clause-repeat minimum length from `4` to `>= 16` chars to prevent false positives on short BBEH distractor tokens (`'discuss'`, `'- nothing'`).
- **Automatic Multi-Rig Model Discovery for Cross-Family Escalation (`src/proxy_rigs.rs`, `src/proxy.rs`):** Warms per-rig `/v1/models` in the background on `serve` startup and on first cross-family escalation when an attached `--rig label=URL` has no pinned `--secondary-model`, lighting up `BLOCK9-R41/R42/R46` cross-family consensus automatically.
- **`ExecGuard` PR-Triage Phrases & 1-Turn User-Nudge Lookback (`src/pipeline/exec_feedback.rs`, `src/proxy.rs`):** Added PR-triage completion phrases (`ready to merge/ship/deploy/land`, `safe/good to merge`, `can be merged`, `approved to merge`, `looks good to merge`, `LGTM`) and a safe 1-turn lookback when a short user merge/verification nudge immediately follows a failing `role: "tool"` turn (matching `BLOCK9-R54` SWE-bench `+206/-1`), while preserving zero false positives on unrelated new user turns.

## [0.3.0] - 2026-12-14

### Added
- **Pure-Rust Cross-Turn Execution-Feedback & False-Completion Guard (`src/pipeline/exec_feedback.rs`, `src/proxy.rs`, `src/proxy_stream.rs`):**
  - 100% `--no-python-sandbox` compatible and prompt-cache safe (`<100us` CPU): scans existing `role: "tool"` outputs within the active turn loop for unresolved compiler errors (`error[E0...]`, `TS\d{4}`, `SyntaxError`), test failures (`FAILED`, `AssertionError`, `panicked at`), runtime tracebacks, non-zero exit codes, and JSON tool errors.
  - Catches **false completion claims** (*"all tests pass"*, *"fixed the bug"*) emitted without a verifying tool call after an unresolved failure (1-shot bounded repair on JSON/buffered, honest warning notice on live SSE) and **blind repeat-failed tool calls** (exact same tool + canonicalized JSON arguments with zero intervening mutating edit; runs strictly BEFORE `Z22b` + `AgentGuard` so retried calls receive full schema/security enforcement).
  - Exposes `X-LocalDyno-Exec-Guard`, opt-in/out `X-Dyno-Exec-Guard: 1|0`, and `POST /dyno/verify/exec-feedback`.
- **Live Cross-Family Heterogeneous Escalation (`BLOCK9-R41 / R42 / R46` wired into `WILD-Z106` in `src/proxy.rs`):**
  - When a second local rig from a distinct model family (e.g., GLM + Qwen or Inkling + GLM) is attached under `max-iq` / `X-Dyno-Escrow: 1` (or explicit `X-Dyno-Cross-Family: 1`), Stage 1 runs two independent model families in parallel and stops immediately on agreement (`X-LocalDyno-Escrow: xfam_2way_agree`), escalating to a 3rd tiebreaker only on disagreement (`xfam_3way_tiebreak`).
  - Enforces a strict local-privacy boundary: never silently sends local-rig traffic to a remote `https://` hosted API unless the caller explicitly sends `X-Dyno-Cross-Family: 1`.
- **Native `BLOCK9-R44` Multi-Turn Alternating Sycophancy + Evidence Preservation (`src/pipeline/sycophancy_guard.rs`):**
  - Upgraded `build_fresh_kv_blind_audit_messages` beyond 2-turn chats to preserve ALL earlier evidence-bearing user updates while stripping prior bare zero-evidence social-doubt turns and biased assistant anchors into a clean alternating `[system, user]` Fresh-KV prompt.
- **Hub UI `Compiled in Rust Shim` Execution Clarity (`docs/index.html`):** Native compiled Rust mechanisms (`R6/R8/R14/R27/R29/R32/R39/R41/R42/R44/R46`, `Z93/Z100/Z106`, `ExecGuard`, etc.) now display clearly as `Compiled in Rust Shim` instead of `Blueprint`.

## [0.2.5] - 2026-12-14

### Fixed
- **Streaming `LoopBreaker` v2 & `GLM-5.4` Backtrack-Spiral / Soft-Landing Rescue (`src/pipeline/model_rescue.rs`, `src/proxy_stream.rs`):**
  - Fixed silent `LoopBreaker` drop in `stream_strategy_live` (`let _ = pump.await;`) so live streamed single-node strategies now run full bounded loop recovery instead of terminating silently with `finish_reason: "cancelled"` and empty content.
  - Eliminated 3/4-gram false positives on boolean syntax (`"not not not"`) and prompt-echoed phrases (`"circles are tangent to"`, `"real part of"`): requires `n in [5, 6]` with `>= 2` non-stopword tokens repeating `>= 5` times and excludes n-grams/clauses present in the user prompt.
  - Added **GLM-5.4 Backtrack-Density Breaker** (`>= 15` backtrack transitions in the last 4,000 reasoning chars with 0 content emitted) and **75% Reasoning-Budget Soft-Landing Finalizer** (for non-tool reasoning requests with `max_tokens >= 1024`), passing the compact reasoning tail and any `BLOCK4-A2` salvaged equations into a bounded low-effort finalizer before `max_tokens` blowout.
  - Bounded `run_stream_loop_recovery` (`max_tokens <= 1536`) with a secondary `LoopBreaker` (`max_reasoning_tokens = 512`) so recovery retries can never spiral.
- **Streaming `BLOCK9-R29` Swap Router & `block4-a2` 700-Token Budget Guard (`src/proxy.rs`, `src/router.rs`, `src/dag.rs`):**
  - Enabled `BLOCK9-R29` on `stream: true` requests (emitting buffered OpenAI SSE on hit, falling back cleanly on miss).
  - Excluded the research-only 700-token `block4-a2-equation-salvage` YAML manifest from automatic workload routing (native Rust Stage-4 `BLOCK4-A2` already runs on truncation without chopping caller `max_tokens`), and prevented auto-selected single-node DAGs from downgrading high-budget (`max_tokens >= 2048`) caller budgets below `1024`.

### Added
- **Hard `--no-python-sandbox` Flag (`src/main.rs`, `src/proxy.rs`, `src/dag.rs`):** Added `--no-python-sandbox` (also `LOCALDYNO_NO_PYTHON_SANDBOX=1`) on `localdyno serve` to globally lock out ALL host Python subprocess execution (`BLOCK9-R29`, `BLOCK9-R32`, `POST /dyno/verify/formal` `assert_gate` -> `403`, and DAG `op: sandbox_exec`), and exposed `python_sandbox_enabled` in `GET /dyno/pipeline`.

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
