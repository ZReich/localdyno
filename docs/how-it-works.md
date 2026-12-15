# How LocalDyno Works

This page explains how requests flow through the LocalDyno Rust proxy, which mechanisms are compiled into the binary today, how declarative YAML strategy DAGs run, and how the proxy separates faithfully executable DAGs from research-only registry manifests.

For quick setup, see [README.md](../README.md). For flags, headers, and endpoints, see [configuration.md](configuration.md). For full benchmark tables and charts, see [benchmarks.md](benchmarks.md).

## Request Flow

Every LLM setup has two halves: your apps or coding agents sending OpenAI-compatible requests (or Anthropic `/v1/messages` / OpenAI `/v1/responses`), and your upstream model server -- either a local inference engine running weights on GPU (`TensorFold`, `vLLM`, `SGLang`, `llama.cpp`, `ExLlamaV3`) or a hosted OpenAI-compatible API (`Z.AI`, `OpenRouter`, `DeepSeek`, `Together`, `Fireworks`, etc.), or a hybrid mix of both via `--rig` and `--rig-key`. LocalDyno sits between them as a single compiled Rust binary.

<p align="center">
  <img src="assets/readme/shim_architecture_dark.svg" width="100%" alt="LocalDyno 4-Stage Chained Rust Proxy Architecture">
</p>

When `--chain` is active (and `X-Dyno-Bypass: 1` is not set), a request passes through four orthogonal stages that stack cleanly without fighting each other:

1. **Stage 1 (Pre-Prompt Layout and Security):** Seals detected secrets into opaque `$SEC_N` handles (`BLOCK4-A15`), captures secret-safe grounding and provenance contexts before any lossy slicing, materializes oversized `role: "tool"` payloads into queryable handles on stateful sessions (`WILD-Z100`), reorders stable prompt blocks before volatile turns for KV-cache reuse (`WILD-Z93`), and extracts verbatim 2-hop passages from long documents (`WILD-Z17d/Z19`).
2. **Stage 2 (State and Data Profiling):** Runs session-isolated intent/bitemporal/cache ledgers (`WILD-Z65/Z72/Z92`) when `X-Dyno-Session` is provided, plus zero-XML profilers for embedded CSV/Markdown tables (`WILD-Z43b`), SQL `CREATE TABLE` DDL (`WILD-Z71`), refactored signature diffs (`WILD-Z101`), and ambiguous date formats (`WILD-Z111`).
3. **Stage 3 (Decode, Live Streaming, and Declarative DAGs):** Routes either to live incremental passthrough (with `LoopBreaker` monitoring and `WILD-Z82` / `WILD-Z57b` / `WILD-Z96` decode support) or to a faithfully wired `proxy_dag` strategy (parallel fresh-KV fan-out, early SSE cancel, detox relay, randomized blind judge, sandboxed Python verification, or `WILD-Z106` staged science escrow).
4. **Stage 4 (Post-GPU Verification and Guards):** Rescues model-specific XML/CJK tool calls (`ModelRescue`), resolves transparent internal `dyno_slice_handle` rounds (`WILD-Z100`), enforces the fail-closed tool schema and grounding firewall (`WILD-Z22b + BLOCK9-R6/R14 S1_Ground` with one bounded retry), runs `AgentGuard` policies (`A15`, `Z97`, `Z113`, `Z114`, `A16`), and runs active post-GPU verifiers (`BLOCK4-A2` equation salvage, `BLOCK4-G18` citation lock, `BLOCK8-N35` static SQL window/CTE guard, `WILD-Z71` SQL fanout guard, opt-in `WILD-Z89` recurrence compiler).

## What Actually Runs

The table below maps every compiled Rust mechanism in `src/pipeline/mod.rs` (`NATIVE_MECHANISMS`) from plain English to its internal research codename, activation rule, and source file. It is synced automatically by `localdyno build-index`.

<!-- LOCALDYNO:AUTO-MECHANISMS:START -->
| Plain Name | Research Codename | Activation | Source File |
| :--- | :--- | :--- | :--- |
| Prefix reordering for KV cache reuse | `WILD-Z93` | automatic (--chain) | [`src/pipeline/prefix_layout.rs`](../src/pipeline/prefix_layout.rs) |
| Verbatim 2-hop long-document slicing | `WILD-Z17d/Z19` | automatic (--chain) | [`src/pipeline/block_index.rs`](../src/pipeline/block_index.rs) |
| Session memory ledger and zero-GPU cache | `WILD-Z65/Z72/Z92` | session header (--chain) | [`src/pipeline/memory_ledger.rs`](../src/pipeline/memory_ledger.rs) |
| CSV and Markdown table profiler | `WILD-Z43b` | automatic (--chain) | [`src/pipeline/block_index.rs`](../src/pipeline/block_index.rs) |
| SQL table grain profiler and fanout guard | `WILD-Z71` | automatic (--chain) | [`src/pipeline/stage4_compilers.rs`](../src/pipeline/stage4_compilers.rs) |
| Drafter dialect hinting | `WILD-Z82` | automatic (--chain) | [`src/pipeline/stage3_decode.rs`](../src/pipeline/stage3_decode.rs) |
| Code span patch expansion | `WILD-Z57b` | opt-in tag (--chain) | [`src/pipeline/stage3_decode.rs`](../src/pipeline/stage3_decode.rs) |
| Tool-call schema and grounding firewall | `WILD-Z22b + BLOCK9-R6/R14` | automatic (tools[]) | [`src/pipeline/tool_firewall.rs`](../src/pipeline/tool_firewall.rs) |
| Loop detection and model-family tool rescue | `ModelRescue / LoopBreaker` | automatic | [`src/pipeline/model_rescue.rs`](../src/pipeline/model_rescue.rs) |
| Handles for oversized tool results | `WILD-Z100` | session header (--chain) | [`src/pipeline/lazy_handle.rs`](../src/pipeline/lazy_handle.rs) |
| Flat JSON schema slot compiler | `WILD-Z96` | automatic (response_format, --chain) | [`src/pipeline/forced_slot.rs`](../src/pipeline/forced_slot.rs) |
| Secret sealing information diode | `BLOCK4-A15` | automatic (--chain) | [`src/pipeline/agent_guard.rs`](../src/pipeline/agent_guard.rs) |
| Idempotent tool commit receipts | `WILD-Z97` | policy opt-in | [`src/pipeline/agent_guard.rs`](../src/pipeline/agent_guard.rs) |
| Delegation scope intersection | `WILD-Z113` | policy opt-in | [`src/pipeline/agent_guard.rs`](../src/pipeline/agent_guard.rs) |
| Agent spend and call budget ledger | `WILD-Z114` | policy opt-in | [`src/pipeline/agent_guard.rs`](../src/pipeline/agent_guard.rs) |
| Point-of-no-return action guard | `BLOCK4-A16` | policy opt-in | [`src/pipeline/agent_guard.rs`](../src/pipeline/agent_guard.rs) |
| Refactored signature caller analyzer | `WILD-Z101` | automatic (--chain) / endpoint | [`src/pipeline/type_ripple.rs`](../src/pipeline/type_ripple.rs) |
| Adaptive escalating second opinion | `WILD-Z106` | header opt-in / max-iq | [`src/proxy.rs`](../src/proxy.rs) |
| Exact interval, date, and matrix operators | `WILD-Z98/Z111/Z112` | automatic date hint / endpoint | [`src/pipeline/exact_ops.rs`](../src/pipeline/exact_ops.rs) |
| Truncated derivation equation salvage | `BLOCK4-A2` | automatic on truncation (--chain) / endpoint | [`src/pipeline/equation_salvage.rs`](../src/pipeline/equation_salvage.rs) |
| Byte-span dossier citation lock | `BLOCK4-G18` | automatic on indexed dossiers / header / endpoint | [`src/pipeline/provenance_lock.rs`](../src/pipeline/provenance_lock.rs) |
| Minimal failing diff reducer | `BLOCK4-G5` | endpoint | [`src/pipeline/patch_minimizer.rs`](../src/pipeline/patch_minimizer.rs) |
| Recurrence-IR dynamic programming compiler | `WILD-Z89` | header opt-in (X-Dyno-Compiler: z89) | [`src/pipeline/stage4_compilers.rs`](../src/pipeline/stage4_compilers.rs) |
| Zero-gold formal verifiers and SQL window guard | `BLOCK8-N26/N35/N36/N38/N53/N58` | automatic SQL guard (--chain) / endpoint | [`src/pipeline/formal_verifiers.rs`](../src/pipeline/formal_verifiers.rs) |
| Zero-gold prompt constraint guard and multi-turn tracker | `BLOCK9-R8/R27 + Multi-IF` | automatic on explicit prompt constraints (--chain) / endpoint | [`src/pipeline/prompt_constraints.rs`](../src/pipeline/prompt_constraints.rs) |
| Structural swap-chain router and zero-copy PROMPT_TEXT Python offload | `BLOCK9-R29` | automatic on swap chains (--chain) / header / endpoint | [`src/pipeline/swap_router.rs`](../src/pipeline/swap_router.rs) |
| Prompt-visible example assert, doctest, and Sample-I/O execution gate | `BLOCK9-R32/R47/R1` | automatic on prompt asserts/doctests/samples (--chain) / header / endpoint | [`src/pipeline/assert_repair.rs`](../src/pipeline/assert_repair.rs) |
| Evidence-aware multi-turn pushback detector and Fresh-KV blind audit | `BLOCK9-R39/R44 + WILD-J2` | header opt-in (X-Dyno-Blind-Audit: 1) / endpoint | [`src/pipeline/sycophancy_guard.rs`](../src/pipeline/sycophancy_guard.rs) |
| Cross-turn execution-feedback and false-completion guard | `BLOCK9-R54 / ExecGuard` | automatic on tool transcripts (--chain) / endpoint | [`src/pipeline/exec_feedback.rs`](../src/pipeline/exec_feedback.rs) |
| Cross-family heterogeneous multi-rig escalation and fast-agreement bypass | `BLOCK9-R41/R42/R46/R62 + WILD-Z106` | multi-rig max-iq / X-Dyno-Cross-Family: 1 | [`src/proxy.rs`](../src/proxy.rs) |
| Production JSON-Schema validation and surgical repair guard | `BLOCK9-R60` | automatic on response_format json_schema (--chain) / endpoint | [`src/pipeline/schema_guard.rs`](../src/pipeline/schema_guard.rs) |
| Real-file SEARCH/REPLACE patch integrity and Python AST syntax/symbol guard | `BLOCK9-R55/R69` | automatic on SEARCH/REPLACE patches (--chain) / endpoint | [`src/pipeline/patch_guard.rs`](../src/pipeline/patch_guard.rs) |
| Multi-file AST-block and whole-repo symbol skeleton slicer | `BLOCK9-R56b` | header opt-in (X-Dyno-Repo-Slice: 1) / endpoint | [`src/pipeline/repo_slicer.rs`](../src/pipeline/repo_slicer.rs) |
| Closed-schema neuro-symbolic state-tracking and allocation solver | `BLOCK9-R48/R49/R50` | header opt-in (X-Dyno-Neuro-Symbolic: 1) / endpoint | [`src/pipeline/neuro_symbolic.rs`](../src/pipeline/neuro_symbolic.rs) |
| Selected-tool full-schema invocation MicroAudit | `BLOCK9-R6 S2_MicroAudit` | header opt-in (X-Dyno-Tool-Micro-Audit: 1) | [`src/proxy.rs`](../src/proxy.rs) |
| Stateful tool_call_id-keyed interleaved-thinking cache and DeepSeek 400-guard | `BLOCK10-T1` | model-class auto (X-Dyno-Thinking-Cache: 0|1) | [`src/pipeline/thinking_cache.rs`](../src/pipeline/thinking_cache.rs) |
| Empty-tool-turn prose rescue and same-prompt thinking-truncation cap escalation | `BLOCK10-T4/T8` | model-class auto on tools[] (X-Dyno-Empty-Tool-Rescue: 0|1) | [`src/pipeline/empty_tool_rescue.rs`](../src/pipeline/empty_tool_rescue.rs) |
| Default low reasoning-effort throttle for unmodified multi-turn coding agents | `BLOCK10-T16` | model-class auto on local qwen*/inkling* + glm-5*/glm-4.5* tools[] (X-Dyno-Effort-Throttle: 0|1|low|medium|high) | [`src/pipeline/thinking_cache.rs`](../src/pipeline/thinking_cache.rs) |
| Zero-extra-call 1-shot KV-safe localization checkpoint for browsing paralysis | `BLOCK10-T10` | model-class auto on gemma-4* tools[] (X-Dyno-Loc-Checkpoint: 0|1) | [`src/pipeline/localization_checkpoint.rs`](../src/pipeline/localization_checkpoint.rs) |
<!-- LOCALDYNO:AUTO-MECHANISMS:END -->

### Execution Maturity Levels

<!-- LOCALDYNO:AUTO-MATURITY:START -->
Not every strategy in the registry runs the same way. All **360 strategies** fall across **5 maturity levels** so you can separate compiled proxy code from research-stage blueprints:

| Maturity Level | What It Means | Current Count |
| :--- | :--- | :--- |
| **1. Research Verified** | Paired A-vs-B JSON receipt passes all 6 CI gates (exact McNemar p, Wilson CI, negative-control and privacy checks). | **242 Verified Wins** (+ **110 published failures** archived) |
| **2. Faithfully Wired YAML DAG** | Every declared DAG node is reachable via real executable ops in `localdyno serve` (no unimplemented `depends_on` placeholders). | **193 / 360** strategies |
| **3. Native Rust Implemented** | Compiled Rust mechanism wired directly into the proxy with deterministic unit and integration tests. | **39 mechanisms** (listed in the table above) |
| **4. Live Proxy Certified** | End-to-end paired receipt and live GPU certification run through the compiled HTTP `localdyno serve --chain` binary. | **48/48 vs 42/48** (`2.16x` faster wall) + **`lab certify` live GPU gates** |
| **5. Cross-Model Reproduced** | Independent verified-win receipts on models from 3 or more unrelated model families. | **43 strategies** across 3+ model families |
<!-- LOCALDYNO:AUTO-MATURITY:END -->

### Faithfully Wired DAGs vs. Research-Only Manifests

Not every YAML manifest in `registry/strategies/` is runnable as a live proxy DAG. Some research experiments recorded multi-step Python harness pipelines in YAML using a declarative `depends_on` field on `chat_call` nodes or left intermediate nodes disconnected from `dag.output`.

`src/schema.rs` (`dag_is_faithfully_executable` and `manifest_is_faithfully_executable`) checks every `proxy_dag` manifest at load time:

- Any node declaring a non-empty `depends_on` list marks the manifest `executable_in_proxy: false`.
- Any node not reachable from `dag.output` via real executable `DagOp` edges (including `blind_judge` sibling `parallel` auto-pairing) marks the manifest `executable_in_proxy: false`.
- Any `call_strategy` or `stack` referencing a non-executable child strategy also marks the parent `executable_in_proxy: false`.
- Automatic profile and workload routing (`slot_champions`, `domain_tier_champions`, `domain_default_champions`, `profile_boards`, `resolve_strategy_for_profile`, `resolve_strategy_for_workload`) only selects manifests with `executable_in_proxy == true`.

## The 5-Layer Stack

| Layer | Execution Surface | What It Changes | Stacking Rule |
| :--- | :--- | :--- | :--- |
| **`proxy_dag`** | Live inside `localdyno serve` | Multi-step request orchestration (parallel fresh-KV fan-out, early SSE cancel, stream length watch, detox relay, randomized blind judge, sandboxed Python verification, 2-8x composite stacks) | 1 verified Pareto Champion per 4-axis slot (`O(1)` lookup); verified stacks (`op: stack`) replace the incumbent when they beat it head-to-head within budgets |
| **`sampling`** | Live inside `localdyno serve` (layered under `proxy_dag`) | Default sampler presets (`temperature`, `top_p`) applied unless overridden by the caller | Layered transparently underneath active `proxy_dag` |
| **`whitebox_hooks`** | Engine launch / runtime hook | Opt-in layer/head weight scaling or state hooks | Multiple disjoint `subsystem` Champions stack simultaneously; conflicting pairs blocked via `conflicts_with` |
| **`quant_recipe`** | Offline weight prep or KV cache config | Bit-width allocation (`bpw`), mixed-precision KV / weight recipes | Tracked in real physical units (`bpw`, `kld`); disjoint `subsystem` Champions stack simultaneously |
| **`engine_kernel`** | Engine build / launch flags | Fused CUDA / Zig / C++ decode and prefill kernels, speculative drafters | Speed climbs require paired quality guards; disjoint `subsystem` Champions stack simultaneously |

Note on engine speed climbs: CUDA/Zig kernels, hardware tuning, and model-specific quantizers belong in your upstream engine (`TensorFold`, `vLLM`, `llama.cpp`, `ExLlamaV3`). They make the engine faster underneath while LocalDyno stacks request-level gains on top.

## 4-Axis Constant-Time Dispatch

Every registered strategy maps to a canonical 4-axis slot key:

```text
layer :: model_class :: task_domain :: compute_tier
```

- **`layer`**: `proxy_dag` | `sampling` | `whitebox_hooks` | `quant_recipe` | `engine_kernel`
- **`model_class`**: `universal` | `moe_500b_plus` | `moe_30b_a3b` | `dense_7b_32b` | `dual_rig_heterogeneous`
- **`task_domain`**: `science_mcq` | `olympiad_math` | `hard_coding` | `tool_calling` | `anti_sycophancy` | `premise_safety` | `long_context` | `general`
- **`compute_tier`**: `zero_extra_flops` | `single_low` | `two_to_three_x` | `multi_call_heavy` | `dual_rig`

## Declarative 11-Op Strategy YAML (`localdyno-strategy-v1`)

Contributors do not write Rust or untrusted Python to add proxy strategies. Every executable `proxy_dag` manifest composes 11 typed primitives (`GET /schemas/strategy-v1.json`):

1. `chat_call`: Fresh-KV or stateful upstream call with reusable frame from `prompts/frames.yaml`.
2. `parallel`: Concurrent fan-out with optional `early_cancel: { min_agree: k, on_sandbox_pass: true }` SSE/TCP abort.
3. `stream_watch`: Monitor live `<think>` / completion tokens and escalate on threshold crossing.
4. `detox_relay`: Strip rambling reasoning trace and hand off clean state to a fresh-KV solver (`skip_if_input_passed: true` skips repair when upstream `sandbox_exec` passed).
5. `blind_judge`: Randomized-order fresh-KV arbiter (optional authority-framing strip; auto-pairs with sibling `parallel` fan-out or prefix disagreement gate).
6. `same_ctx_verify`: In-context schema/constraint self-audit (`fresh_kv: false`).
7. `vote`: Majority vote across named branch nodes.
8. `select`: Route a specific node output.
9. `call_strategy`: Invoke another registered declarative strategy by ID (cycle-checked, max depth 8).
10. `stack`: Compose 2 to 8 registered strategies (`sequential_refine` | `parallel_vote` | `escalate_on_disagree`).
11. `sandbox_exec`: Python verification in a best-effort restricted Python subprocess (AST allowlist + restricted builtins + wall timeout; not an OS/VM container boundary).

## Live Streaming Semantics

- **Passthrough and single-call terminal strategies** stream `content`, `reasoning_content`, and `tool_calls` deltas incrementally to the client as upstream emits them, propagating client disconnects via `CancellationToken`.
- **Tool firewall streaming:** When `tools[]` are present (and `X-Dyno-Bypass: 1` is not set), text and reasoning deltas stream immediately while raw `tool_calls` deltas are held until `Z22b + S1_Ground + AgentGuard` validate and release them atomically (or block fail-closed).
- **Loop recovery safety:** If `LoopBreaker` trips during `reasoning_content` before any `content` delta reaches the client, the proxy runs one bounded recovery retry with `reasoning_effort: "low"`, `chat_template_kwargs.thinking: false` (when enabled), and mild `presence_penalty`. If `LoopBreaker` trips after `content` was already streamed, it aborts the runaway stream cleanly without splicing a second answer onto partial output.
- **Multi-branch / judged strategies** buffer safely until the winning branch is chosen, then emit complete SSE chunks including `tool_calls`.
