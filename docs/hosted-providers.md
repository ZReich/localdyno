# Using LocalDyno with Hosted APIs, Coding Plans, and Coding Agents (No GPU Required)

You do **not** need a local GPU or local inference server to use LocalDyno. LocalDyno runs locally on your laptop or workstation as a single small Rust proxy between your coding agent and any OpenAI-compatible provider -- cloud APIs, coding plans, local engines, or a mix of both.

```text
Your Coding Agent / App          LocalDyno (127.0.0.1:8080)       Your Model Provider
-----------------------          --------------------------       -------------------
Claude Code ------------> /v1/messages  --------\                 +--> Z.AI / GLM (API or Coding Plan)
Codex ------------------> /v1/responses --------+---> Rust Shim --+--> DeepSeek API
Cursor / OpenCode /                             |    (pure-Rust   +--> OpenRouter (100+ open models)
OMP / Pi / Open WebUI --> /v1/chat/completions -/     guards)     +--> Local GPU (TensorFold, vLLM, etc.)
```

Your API keys stay strictly on your machine and are forwarded only to the upstream URL you configure.

## 1. Plain-English Guide to `--no-python-sandbox`

You will see `--no-python-sandbox` in every coding-agent command below. Here is what it means in plain English:

- **Why the flag exists:** By default, 3 optional LocalDyno helpers (`BLOCK9-R29` swap-chain math, `BLOCK9-R32`/`R1` checking example `assert` or `Sample Input/Output` blocks from a prompt, and `sandbox_exec` YAML recipes) run small Python snippets written by the model inside a restricted Python runner on your machine to verify the answer before returning it. Even though that runner blocks `os`, `subprocess`, networking, and file writes, it is **not** a Docker container or VM.
- **What `--no-python-sandbox` does:** It flips one global master switch guaranteeing **zero model-written Python can ever run on your computer** (you can also set `LOCALDYNO_NO_PYTHON_SANDBOX=1` and verify `"python_sandbox_enabled": false` at `GET /dyno/pipeline`).
- **What STILL runs at full strength with `--no-python-sandbox`:** Every pure-Rust guard -- `ExecGuard` (catches agents claiming tests passed after a failure), `Z22b + S1_Ground` Tool Firewall (blocks hallucinated arguments/URLs/IDs), `R60` JSON-Schema validation and repair, `R55/R69` `SEARCH/REPLACE` patch integrity and Python AST syntax checking, `R56b` multi-file repo slicing, `LoopBreaker`, `A15` secret sealing, `Z100` oversized tool-output handles, and upstream KV prompt-cache preservation.

**Rule of thumb:** Always include `--no-python-sandbox` when connecting an interactive coding agent (Claude Code, Codex, Cursor, OpenCode, OMP, Pi) that reads untrusted repositories or web pages.

## 2. Connect a Hosted API or Coding Plan

Download a prebuilt bundle from [GitHub Releases](https://github.com/ZReich/localdyno/releases) (no Rust needed) or build with `cargo build --release`, then run from the LocalDyno folder:

### Z.AI / GLM (Standard API or Coding Plan)

For the **Z.AI Coding Plan**:

```sh
./localdyno serve \
  --upstream https://api.z.ai/api/coding/paas/v4 \
  --api-key "$ZAI_API_KEY" \
  --require-key \
  --chain --no-python-sandbox --profile fast-agent --open
```

For the standard Z.AI / GLM API, use `--upstream https://api.z.ai/api/paas/v4`. LocalDyno natively preserves non-`/v1` versioned and OpenAI-compatible prefixes (`/v4`, `/v1beta/openai`, etc.) without appending a duplicate `/v1`. Passing `--require-key` (or `LOCALDYNO_REQUIRE_KEY=1`) makes `localdyno serve` fail fast at startup if a cloud key is missing instead of starting unauthenticated.

> **Windows / `~/.zcode/cli/config.json` tip:** Z.AI's CLI stores its Coding Plan key under `$cfg.provider['builtin:zai-coding-plan'].options.apiKey` (singular `provider`, nested under `options`), not only `$cfg.providers.*.apiKey`. When reading it from PowerShell startup scripts (`start-localdyno.ps1`), check `$cfg.provider.*.options.apiKey` first and fall back to `$cfg.providers.*.apiKey` and `ZAI_API_KEY`.

### DeepSeek API

```sh
./localdyno serve \
  --upstream https://api.deepseek.com/v1 \
  --api-key "$DEEPSEEK_API_KEY" \
  --chain --no-python-sandbox --profile fast-agent --open
```

### OpenRouter (Gemma-4, Llama-4, Mistral, Nemotron, MiniMax, Qwen, DeepSeek, etc.)

```sh
./localdyno serve \
  --upstream https://openrouter.ai/api/v1 \
  --api-key "$OPENROUTER_API_KEY" \
  --require-key \
  --provider-order DeepSeek,DeepInfra,Fireworks \
  --provider-quantizations fp8,bf16 \
  --chain --no-python-sandbox --profile fast-agent --open
```

Use `--provider-order`, `--provider-quantizations`, or `--openrouter-provider-json` to pin reputable FP8/BF16 or official OpenRouter hosts (avoiding low-bit FP4 hosts that loop more often). LocalDyno injects the `provider` object **only** on `openrouter.ai` requests where the caller did not already pass `"provider"`, and skips it on `X-Dyno-Bypass: 1`.

### Hybrid: Local GPU + Hosted Cloud API Behind One Port

Each `--rig` gets full LocalDyno guards and its own isolated API key (`--rig-key LABEL=KEY` or `LOCALDYNO_RIG_KEY_<LABEL>`). Keys never leak across rigs, and LocalDyno never routes local traffic to a remote `https://` rig unless you ask for that rig or model.

```sh
./localdyno serve \
  --upstream http://127.0.0.1:8890/v1 \
  --rig deepseek=https://api.deepseek.com/v1 \
  --rig-key deepseek="$DEEPSEEK_API_KEY" \
  --rig openrouter=https://openrouter.ai/api/v1 \
  --rig-key openrouter="$OPENROUTER_API_KEY" \
  --chain --no-python-sandbox --open
```

Route to a specific rig by model name automatically or explicitly with `X-Dyno-Rig: deepseek`.

## 3. Connect Your Coding Agent

Point your agent's base URL at LocalDyno (`http://127.0.0.1:8080`), or run `./localdyno agent-init` to print ready-to-paste snippets for every supported tool:

- **Claude Code (Anthropic Messages API):** set `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` (hits `/v1/messages`, preserving `cache_control` breakpoints and `cache_read_input_tokens`).
- **OpenAI Codex (Responses API):** point your OpenAI-compatible provider base URL at `http://127.0.0.1:8080/v1` (hits `/v1/responses`, preserving `prompt_cache_key` and `input_tokens_details.cached_tokens`).
- **Cursor, OpenCode, OMP, Pi, Open WebUI, Continue, Aider:** set the OpenAI-compatible Base URL to `http://127.0.0.1:8080/v1`.
- **MCP Server (optional, 15 built-in tools):**
  ```sh
  claude mcp add localdyno -- /path/to/localdyno mcp --registry /path/to/localdyno
  ```

Note on consumer subscriptions: pointing a client at LocalDyno only works with providers and coding plans that expose an OpenAI-compatible or Anthropic-compatible API endpoint with an API key.

## 4. Prompt-Cache Preservation and Trust Model

- **Prompt caches stay intact (live-verified):** On multi-turn, tool-calling, and `cache_control` sessions, LocalDyno keeps Turn 1's `[system, user_1]` + `tools[]` prefix byte-identical so provider prompt-cache discounts keep hitting, and passes through provider-reported cached token fields (`prompt_tokens_details.cached_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`, `prompt_cache_hit_tokens`).

| Hosted Provider | Endpoint Pattern | Live Protocol Check | Verified Prompt-Cache Preservation (`--chain --profile fast-agent`) |
| --- | --- | --- | --- |
| **Z.AI Coding Plan** (`glm-5.3-flash`) | `https://api.z.ai/api/coding/paas/v4` | `/v1/chat/completions`, SSE, `/v1/messages`, `/v1/responses` all `200 OK` | **99.5% bit-exact** (`6,784 / 6,816` with `tools[]` direct == `6,784 / 6,816` via LocalDyno; `99.2%` plain) |
| **DeepSeek API** (`deepseek-chat` / `deepseek-flash`) | `https://api.deepseek.com/v1` | `/v1/chat/completions`, SSE, `/v1/messages`, `/v1/responses` all `200 OK` | **97.4% bit-exact** (`7,040 / 7,229` cached tokens direct == `7,040 / 7,229` via LocalDyno, both plain and with `tools[]`) |
| **OpenRouter** (Gemma-4, Mistral, Nemotron, MiniMax, etc.) | `https://openrouter.ai/api/v1` | `/v1/chat/completions`, SSE, `/v1/messages`, `/v1/responses` all `200 OK` | **99.3% Turn-3 cache hit** (`7,168 / 7,222` cached tokens preserved through `--chain`) |
| **Google Gemini OpenAI-compat & BigModel** | `.../v1beta/openai`, `.../paas/v4` | Native non-`/v1` path preservation (`v0.4.4+`) | Prefix-preserving pass-through without duplicate `/v1` injection |

- **Automatic Interleaved-Thinking Recovery & DeepSeek Hybrid 400-Guard (`BLOCK10-T1`, `v0.5.0+`):** Many OpenAI-compatible agent clients drop `reasoning_content` (or OpenRouter `reasoning`) from assistant tool turns on Turn `t+1`. LocalDyno transparently caches `tool_call_id -> reasoning` in ephemeral RAM (model-class gated: auto-on for `Inkling`, `DeepSeek`, `GLM-5`, `Gemma-4`, `MiMo`, `Kimi`, `MiniMax`; auto-off for `Qwen3/Qwen4`; overrideable with `X-Dyno-Thinking-Cache: 0|1`) and synthesizes `""` on older uncached local turns during hybrid local -> DeepSeek thinking-mode escalation so handoffs never fail with `HTTP 400`.
- **Empty-Tool-Turn & Thinking-Truncation Rescue (`BLOCK10-T4/T8`, `v0.6.0+`):** When a hosted or local coding model stops mid-thought at `finish_reason="length"` with `tool_calls=[]` (or stops prematurely with prose before making any file edit), LocalDyno automatically rescues the turn (byte-identical cap escalation `T8` with 100% KV reuse, or 1 bounded continuation nudge `T4`, capped at 3 rescues per conversation; overrideable via `X-Dyno-Empty-Tool-Rescue: 0|1`).

- **Zero telemetry leaves your machine:** LocalDyno never phones home. Lifetime token-savings counters are stored only locally in `~/.localdyno/token_odometer.json`.
- **Stateless by default:** Requests without `X-Dyno-Session` never share memory or handles across requests.
- **Instant A/B check on your own traffic:** Send `X-Dyno-Bypass: 1` on any request to compare raw upstream output against LocalDyno side by side, or `X-Dyno-Trace: 1` to inspect exactly which guards fired.
