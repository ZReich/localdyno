<p align="center">
  <img src="docs/assets/logo.png" width="104" alt="LocalDyno logo">
</p>

# LocalDyno

**OpenAI-compatible local LLM inference in Rust -- fewer wasted tokens, fewer mistakes, no GPU required.**

LocalDyno is an open-source, single-binary Rust proxy that sits on your machine between your apps or coding agents (Claude Code, Codex, Cursor, OpenCode, OMP, Pi, Open WebUI) and **any** OpenAI-compatible LLM server -- **hosted cloud APIs and coding plans** (Z.AI / GLM, DeepSeek API, OpenRouter, Together, Fireworks, Groq), **local GPU engines** (TensorFold, vLLM, SGLang, llama.cpp/GGUF, ExLlamaV3 behind TabbyAPI), or both at once behind one port. It also ships an MCP server and a community registry for benchmarking local models (Qwen, DeepSeek, GGUF) and quantization recipes.

It speaks OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and OpenAI `/v1/responses`, preserves upstream prompt caching, catches bad tool calls and false "all tests pass" claims before they reach your app, repairs broken structured JSON and `SEARCH/REPLACE` patches in pure Rust, and publishes paired A-vs-B benchmark receipts for every claim (including failed ideas).

<p align="center">
  <strong><a href="https://zreich.github.io/localdyno/">Open Live Interactive Hub &amp; Charts</a></strong>
  &nbsp;|&nbsp;
  <strong><a href="https://github.com/ZReich/localdyno/releases">Download Prebuilt Binaries</a></strong>
  &nbsp;|&nbsp;
  <a href="docs/hosted-providers.md">Hosted API &amp; Coding Plan Guide</a>
  &nbsp;|&nbsp;
  <a href="#quickstart">Quickstart</a>
  &nbsp;|&nbsp;
  <a href="#measured-results">Measured Results</a>
  &nbsp;|&nbsp;
  <a href="#safety-and---no-python-sandbox">Safety &amp; Sandbox</a>
</p>

> **Status: early and transparent.** Every registry run so far was executed by the author across local GPUs and hosted APIs, with full per-question JSON receipts in [`registry/receipts/`](registry/receipts). Independent community reproductions are the single most valuable contribution you can make -- see [Known limits](#known-limits) and [Contributing](#contributing).

## Quickstart (Under 2 Minutes)

### Option A: Download a Prebuilt Binary (No Rust Needed)

Download the self-contained bundle for **Windows, macOS (Apple Silicon), or Linux** from [**GitHub Releases**](https://github.com/ZReich/localdyno/releases), unzip it, and open a terminal inside the extracted folder.

### Option B: Build from Source (Rust 1.88+)

```sh
git clone https://github.com/ZReich/localdyno.git
cd localdyno
cargo build --release
```

*(In the commands below, replace `./localdyno` with `./target/release/localdyno` if you built from source.)*

### Pick How You Want to Run It

| I already have... | Command to run |
| :--- | :--- |
| **A Cloud API key or Coding Plan (no GPU)** | `./localdyno serve --upstream https://api.z.ai/api/paas/v4 --api-key "$ZAI_API_KEY" --chain --no-python-sandbox --profile fast-agent --open` |
| **DeepSeek API or OpenRouter (no GPU)** | `./localdyno serve --upstream https://openrouter.ai/api/v1 --api-key "$OPENROUTER_API_KEY" --chain --no-python-sandbox --profile fast-agent --open` |
| **My own local GPU inference engine** | `./localdyno serve --upstream http://127.0.0.1:8890/v1 --chain --open` |
| **Local GPU + Cloud API behind one port** | `./localdyno serve --upstream http://127.0.0.1:8890/v1 --rig deepseek=https://api.deepseek.com/v1 --rig-key deepseek="$DEEPSEEK_API_KEY" --chain --no-python-sandbox --open` |
| **Just want to preview the Hub UI offline** | `./localdyno serve --upstream mock --chain --open` |

Adding `--open` automatically launches the **LocalDyno Hub UI** (`docs/index.html`) in your browser on `http://127.0.0.1:8080/`, or you can browse the live hosted version right now at **[https://zreich.github.io/localdyno/](https://zreich.github.io/localdyno/)**.

### Point Your App or Coding Agent at LocalDyno

```text
OpenAI-compatible apps (Cursor, OpenCode, OMP, Pi, Open WebUI):  http://127.0.0.1:8080/v1
Claude Code (Anthropic Messages API):                            http://127.0.0.1:8080   (/v1/messages)
Codex (OpenAI Responses API):                                    http://127.0.0.1:8080/v1 (/v1/responses)
```

Run `./localdyno agent-init` for copy-paste config snippets for Claude Code, Codex, Cursor, OpenCode, OMP, Pi, and more. Full provider walkthroughs (Z.AI Coding Plan, DeepSeek, OpenRouter, hybrid routing, cache preservation) are in [docs/hosted-providers.md](docs/hosted-providers.md).

## Safety and `--no-python-sandbox` (Plain English)

What does `--no-python-sandbox` do, and should you turn it on?

- **What normally happens:** Three optional LocalDyno helpers (`R29` swap-chain math, `R32`/`R1` running example `assert` or `Sample Input/Output` checks visibly present in a prompt, and `sandbox_exec` YAML recipes) run short model-written Python snippets inside a restricted Python runner on your machine to verify an answer before returning it. Even though that runner blocks `os`, `subprocess`, networking, and file writes, it is **not** a Docker container or VM.
- **What `--no-python-sandbox` does:** It flips one master switch (also via `LOCALDYNO_NO_PYTHON_SANDBOX=1`) that guarantees **zero model-written Python can ever execute on your computer**.
- **What STILL runs with `--no-python-sandbox`:** Every pure-Rust guard stays 100% active -- Tool-Call Firewall (`Z22b + S1_Ground`), `ExecGuard` false-completion catcher, `R60` JSON-Schema validation and repair, `R55/R69` `SEARCH/REPLACE` patch integrity and Python AST syntax checking (`rustpython-parser`), `R56b` multi-file repo slicer, `LoopBreaker`, `A15` secret sealing, `Z100` oversized tool handles, and prompt-cache preservation.
- **Privacy:** LocalDyno runs 100% locally, never phones home, keeps `--rig-key` credentials isolated per upstream, and stays stateless unless you pass `X-Dyno-Session`.

**Recommended for coding agents:** Always pass `--no-python-sandbox` when using Claude Code, Codex, Cursor, OpenCode, OMP, or Pi on untrusted repositories.

## What It Does

With `--chain` enabled, LocalDyno inspects each request in pure Rust and applies only the guards that match.

| Problem you hit | What LocalDyno does (compiled Rust) | How it turns on |
| :--- | :--- | :--- |
| Coding agent drops `reasoning_content` / OpenRouter `reasoning` between tool turns (or crashes with HTTP 400 on DeepSeek hybrid handoffs) | Caches `tool_call_id -> reasoning` in ephemeral RAM (canonical JSON args, session-scoped, `<0.05ms`) and transparently restores it on Turn `t+1` (model-class gated: auto-ON for Inkling, DeepSeek, GLM-5, Gemma-4, MiMo, Kimi, MiniMax, Nemotron; auto-OFF for Qwen3/4; synthesizes `""` on DeepSeek handoffs). | Automatic (`X-Dyno-Thinking-Cache: 0\|1`) |
| Unmodified local coding agent omits `reasoning_effort`, causing 2x thinking bloat or dropped edits on Qwen / Inkling | Injects `reasoning_effort="low"` on non-empty `tools[]` turns for local/self-hosted `qwen*` and `inkling*` ONLY when the caller left it unset (never overwrites explicit effort or disabled thinking; never auto-sent to cloud APIs). | Automatic on local `tools[]` (`X-Dyno-Effort-Throttle: 0\|1\|low\|medium\|high`) |
| Tool-calling model hits `finish_reason="length"` mid-thought or stops with plain prose before making any file edit | `BLOCK10-T4/T8`: byte-identical cap escalation (`6144-8192`, 100% KV reuse) on `length` cutoffs, or 1 bounded continuation nudge on premature 0-edit prose stops (`<= 3` rescues/convo). | Automatic on allowlisted `tools[]` (`X-Dyno-Empty-Tool-Rescue: 0\|1`) |
| Coding agent claims "all tests pass" after a failing test or repeats the exact same failed tool call | Scans recent `role: "tool"` outputs in pure Rust (zero Python), catches false completion claims and duplicate failed tool calls, and runs 1 targeted repair before releasing tools. | Automatic with `--chain` (`X-Dyno-Exec-Guard: 0` to opt out) |
| Model invents tool arguments, URLs, emails, or calls the wrong tool | Validates every tool call against your `tools[]` schema and conversation grounding, blocks hallucinated IDs/URLs, preserves valid refusals, and optionally runs a Stage-2 full-schema semantic MicroAudit (`X-Dyno-Tool-Micro-Audit: 1`). | Automatic whenever `tools[]` is present |
| Structured `response_format` JSON breaks a complex nested schema | Validates JSON locally in pure Rust (`jsonschema`, zero network fetches), unwraps valid JSON cleanly, and runs 1 surgical JSON-Pointer repair accepting only fully valid output. | Automatic with `--chain` on non-streaming `json_schema` |
| Coding model outputs broken `SEARCH/REPLACE` patches or Python syntax errors | Verifies exact unique verbatim lines, blocks lazy `# ... existing code ...` placeholders, checks full-file Python AST syntax in pure Rust (`rustpython-parser`, zero Python), and repairs with nearest-verbatim lines. | Automatic with `--chain` on non-streaming `SEARCH/REPLACE` replies |
| Huge multi-file repository prompts waste tokens and slow prefill | Builds a 1-line whole-repo symbol skeleton plus top AST-ranked code blocks in pure Rust, with automatic `NEED_MORE_CONTEXT` fallback to the untouched full prompt. | Opt-in header (`X-Dyno-Repo-Slice: 1`) or `POST /dyno/slice/repo` |
| A tool dumps a giant terminal log into context | Stores oversized tool results in proxy RAM and gives the model a handle to query in slices (transparently resolved by the proxy). | `--chain` + `X-Dyno-Session` header |
| Multi-turn sessions break prompt caching or blow up long documents | Keeps Turn 1->2 prefixes byte-identical on multi-turn/tool/`cache_control` sessions, reorders static blocks before volatile ones (`Z93`), and slices single long documents verbatim (`Z17d/Z19`). | Automatic with `--chain` |
| Model gets stuck in a thinking or repetition loop | Detects runaway loops mid-stream, aborts cleanly, and performs 1 bounded detoxed recovery when safe. | Automatic |
| Coding prompt includes visible `assert`, `>>>` doctests, or `Sample Input/Output` | Runs only the prompt's own visible examples in the restricted sandbox with 1 strict-superset monotone repair on failure (disabled by `--no-python-sandbox`). | Automatic with `--chain` on non-streaming code |
| Messy CSV or SQL in the prompt | Profiles table columns and DDL grain first, catches SQL `LAST_VALUE` / recursive CTE traps, and repairs before returning. | Automatic with `--chain` |
| Hard science or math questions | Runs fast Stage-1 agreement across 2 passes (or 2 different model families via `--rig`), escalating to a 3rd pass only on disagreement. | Opt-in (`X-Dyno-Escrow: 1` / `X-Dyno-Cross-Family: 1`) or `max-iq` |
| Agents that must not leak secrets or repeat destructive side effects | Seals detected secrets behind `$SEC_N` handles automatically and enforces idempotency, delegation, budget, and point-of-no-return policies. | Secret sealing automatic with `--chain`; policies via `/dyno/guard/policy` |

Full step-by-step architecture and internal research codenames are in [docs/how-it-works.md](docs/how-it-works.md).

## Pick a Profile

A profile is a **strategy-selection budget**: it chooses which multi-pass reasoning strategies LocalDyno is allowed to pick for a request based on their benchmarked token and wall-time ratios (note: it is a routing policy, not a hard cloud provider billing cap).

| Profile | Use it for | Strategy token filter | Strategy wall-time filter |
| :--- | :--- | ---: | ---: |
| `fast-agent` | Coding agents & hosted APIs where speed and cache hits matter | up to 1.15x | up to 1.25x |
| `balanced` (default) | Everyday local & hybrid use | up to 2.5x | up to 2.5x |
| `coding-agent` | Coding assistants and dev loops | up to 2.5x | up to 2.5x |
| `low-vram` | Small GPUs and tight memory | up to 1.15x | up to 1.5x |
| `max-iq` | Hard math and science where accuracy matters more than speed | uncapped | uncapped |

Token-saving stages and lightweight pure-Rust guards stay eligible in every profile.

## Check It Yourself on Your Own Traffic

- **Bypass header:** Send `X-Dyno-Bypass: 1` on any request to get the raw upstream response, then send the exact same request without it.
- **Trace header:** Send `X-Dyno-Trace: 1` to inspect per-stage telemetry. Every response also emits `X-Dyno-Strategy`, `X-LocalDyno-Workload`, and per-guard status headers.
- **Live Hub & Token Odometer:** Open `http://127.0.0.1:8080/` (or `GET /dyno/odometer`) to inspect measured tokens trimmed, calls avoided, and estimated prefix reuse.

All flags, headers, and endpoints are in [docs/configuration.md](docs/configuration.md).

## Measured Results

Every row below comes from a paired A-vs-B run: the exact same tasks sent to the exact same model with and without LocalDyno, graded per task with raw per-question JSON receipts in [`registry/receipts/`](registry/receipts). Full tables, auto-generated charts, and methodology are in [docs/benchmarks.md](docs/benchmarks.md) and interactively on the [Live Hub](https://zreich.github.io/localdyno/).

### Flagship Multi-Turn Official `SWE-bench` Results (Live Compiled-Rust `LocalDyno v0.6.1`, Zero Custom Headers)

Real multi-turn repository bug-fixing loops on Official `SWE-bench_Verified + Lite` (Django + SymPy repos, native `runtests.py` / `pytest`, real `search_code`/`read_file`/`edit_file`/`run_tests`/`git_diff`/`submit_fix` over up to 14 turns, zero gold leakage, zero client code changes, **zero extra LLM calls**):

| Live Compiled-Rust Test (`v0.6.0` / `v0.6.1`) | Hardware / Provider | Direct Stock | + LocalDyno | Paired Flips & Exact `p` | Speed, Tokens & KV Cache |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Flagship `Inkling-2-Mini` (`n = 61`, `BLOCK10-T1 + T16`)** | Local RTX PRO 6000 (`server1`) | 11.5% (7/61) | **55.7% (34/61)** | **`+27 / -0`** (**`4.86x`**, `p = 1.49e-8`, **0 regressions**) | **`1.75x` faster wall (`0.571x`)**, **`-49%` output tokens**, `2,684` thinking turns restored |
| **Dual-Hardware `Qwen4-35B` (`n = 61` + `n = 26`, `BLOCK10-T16`)** | RTX PRO 6000 + DGX Spark GB10 | 32.8% (20/61) / 38.5% (10/26) | **41.0% (25/61)** / **42.3% (11/26)** | `+9 / -4` (`1.57x` edits) & **`+1 / -0`** | **`1.69x-1.75x` faster wall**, **`-42%` to `-50%` output tokens**, **`+6.2 pp` KV** |
| **OpenRouter `MiniMax-M3.1-Flash` (`n = 26`, `v0.6.0` SSE)** | OpenRouter HTTPS (no GPU) | 0.0% (0/26) | **15.4% (4/26)** | **`+4 / -0`** (**0 regressions**, `6x` edits) | `826` `delta.reasoning` turns restored live over HTTPS |
| **3-Family `BLOCK10-T4/T8` Empty-Tool & Cap Rescue (`n = 78`)** | Z.AI `GLM-5.3`, NVIDIA `Nemotron-120B`, `MiniMax-M3.1` | 5.1% (4/78) | **23.1% (18/78)** | **`+16 / -2`** (**`4.50x`**, `p = 0.00131`) | Z.AI `GLM-5.3`: `3 -> 10/26` (`+27.0 pp`, `p = 0.039`); Nemotron: `0 -> 5/26` (`+5/-0`) |
| **Live Compiled-Rust `v0.5.0` `MuSR + GPQA-240` (`BLOCK9-R50`)** | Local RTX PRO 6000 (`Qwen4-35B`) | 62.1% (149/240) | **72.1% (173/240)** | **`+38 / -14`** (`+10.0 pp`, `p = 0.00120`) | `team_allocation`: `65.0% -> 86.7% (+21.7 pp)`; **`0 / 120` false positives** |
| **Hosted Prompt-Cache Preservation (`--chain --profile fast-agent`)** | Z.AI `/v4`, OpenRouter, DeepSeek `1214` | Direct HTTPS | Live `v0.4.4+` | **All 4 wire protocols `200 OK`** | **Z.AI `99.5%` bit-exact**, **OpenRouter `99.3%`**, **DeepSeek `97.4%` bit-exact** |

### Everyday Coding-Agent & Reliability Wins (Zero-Gold, Fast or Faster Than Raw)

These mechanisms run on real public benchmarks with zero answer keys or benchmark hints and are compiled directly into the Rust proxy (`v0.6.1`, 38 compiled pure-Rust mechanisms).

| Public Benchmark & Guard | Model Families Verified | Pooled Paired Flips | Exact McNemar `p` | Speed / Token Cost |
| :--- | :--- | :---: | :---: | :--- |
| **BFCL v3 Live (`tools[]` grounding + abstention, `BLOCK9-R6/R14`)** | **7 families** (Qwen, GLM, DeepSeek, Inkling, Google Gemma-4, Meta Llama-4, Xiaomi MiMo; `n = 2,040`) | **`+84 / -0`** *(S1 pure-Rust alone; live Rust `v0.4.2` Qwen4 `204/240` = `+31/-13`)* | **`1.03e-25`** *(0/540 positive FP)* | `1.08x` tok (`1.14x` wall w/ S2 MicroAudit) |
| **SWE-bench_Lite Real-File Patch + AST Guard (`BLOCK9-R55/R69`)** | **5 families** (`n = 720` real repo files) | **`+63 / -0`** | **`2.17e-19`** | Pure Rust `rustpython-parser` (`~0.5ms` CPU) |
| **Google IFEval-510 Prompt Constraint Guard (`BLOCK9-R8`)** | **4 families** (`n = 2,040` items) | **`+94 / -0`** | **`1.01e-28`** | `1.24x` tok (`271us` CPU) |
| **DeepMind BBEH-180 Swap-Chain Router (`BLOCK9-R29`)** | **4 families** incl. Cloud `GLM-5.4` (`n = 714` disjoint unseen) | **`+57 / -1`** *(0/595 non-swap FP)* | **`< 1e-15`** | **`0.74x-0.95x` wall (faster than raw)** |
| **ICLR MuSR Team Allocation & Object Placements (`BLOCK9-R48/R49/R50`)** | **5 families** (incl. DeepSeek-1214 & Cloud) | **`+98 / -1`** (Team) / **`+203 / -54`** (Obj) | **`1.24e-27`** / **`< 1e-20`** | **`0.47x-0.85x` wall (faster than raw)** |
| **Multi-File SWE-bench Repo Slicer (`BLOCK9-R56b`)** | **3 families** (`55 KB` to `180 KB` monorepos) | **`+10 net`** (`259 -> 269/321`) | Better + smaller | **`3.0x-3.7x` fewer prompt tokens, `1.3x-2.0x` faster** |
| **JSONSchemaBench-Prod-120 (`BLOCK9-R60`)** | **4 families** (incl. DeepSeek-1214) | **`+26 / -0`** | **`< 1e-7`** | `~1.06x` wall, local `jsonschema` |
| **EvalPlus MBPP+ 378 & LiveCodeBench-96 (`BLOCK9-R32/R1`)** | **4 families** (`n = 1,134` MBPP+, `n = 480` LCB-96) | **`+18 / -0`** (MBPP+) / **`+41 / -0`** (LCB) | **`7.6e-6`** / **`< 1e-12`** | `1.1x-1.25x` tok (disabled by `--no-python-sandbox`) |

### Hard Reasoning Benchmarks (`max-iq` Profile)

**Honest baseline note:** These multi-pass strategies compare against a fast single `low`-effort local call (not the lab's unconstrained BF16 ceiling). Part of the gain is additional test-time compute, shown in the Cost column.

| Benchmark | Model (quantized, local) | Baseline | With LocalDyno | Questions gained / lost | Cost |
| :--- | :--- | ---: | ---: | :---: | :--- |
| AIME 2024+2025, 60 problems | GLM-5.3-Flash | 36/60 | 54/60 | +19 / -1 (`p < 0.001`) | 7.2x wall, 12.8x tok |
| | Inkling-2-Mini | 50/60 | 54/60 | +4 / -0 (`p = 0.13`) | 3.3x wall, 7.0x tok |
| | DeepSeek-V4.1-Flash | 54/60 | 57/60 | +3 / -0 (`p = 0.25`) | 2.3x wall, 5.0x tok |
| GPQA-Diamond, 100 questions | GLM-5.3-Flash | 67/100 | 83/100 | +18 / -2 (`p < 0.001`) | 8.9x wall, 12.6x tok |
| | Inkling-2-Mini | 76/100 | 82/100 | +10 / -4 (`p = 0.18`) | 4.7x wall, 8.1x tok |
| GPQA-Diamond, 60 questions | Qwen4-35B-A3B | 33/60 | 43/60 | +10 / -0 (`p = 0.002`) | 5.0x wall, 7.2x tok |
| Cross-Family GPQA-198 (`R41`) | Qwen4 x Inkling-2-Mini | 152/198 *(16K Think)* | **174/198** | **+24 / -2** (`p = 1.1e-5`) | 1.22x wall vs AlwaysThink |

### What Did Not Work (Published Failures)

Failed ideas are published with the same detail as wins so nobody wastes GPU hours or API credits rediscovering traps. Full kill ledger in [docs/benchmarks.md](docs/benchmarks.md#what-did-not-work).

| Idea | Receipt-Verified Result |
| :--- | :--- |
| Always run a second "verify" pass on tool calls (`WILD-G1`) | Overrode 23 correct security refusals across 2 labs |
| Let the model write and run one unguarded solver script (`WILD-Z34a`) | `-52 pts` on GLM, `-36 pts` on Qwen |
| Have the model probe the codebase before writing a patch (`WILD-Z32a`) | `-50 pts` at `6.5x` tokens |
| Strip Turn-1 tentative user guesses (`BLOCK9-R45`) | Statistically significant regression (`+12/-29`, `p = 0.0115`) -- keep anti-sycophancy strictly on Turn-2+ pushback |

### Registry Snapshot

<!-- LOCALDYNO:AUTO-STATS:START -->
| | |
| :--- | :--- |
| Strategies on record | 360 |
| Verified wins | 242 (191 with p < 0.05) |
| Published failures | 110 |
| Split or inconclusive | 8 |
| Compiled Rust mechanisms | 39 |
| Paired test runs | 630, covering 57,563 scored questions |
| Models tested | 10 model families |
| Independent contributors | 1 |

Generated from `registry/` by `localdyno build-index` (digest `284b9342576b`). CI fails if this table drifts.
<!-- LOCALDYNO:AUTO-STATS:END -->

Not every strategy on record is a compiled runtime feature: the compiled Rust mechanisms listed in [docs/how-it-works.md](docs/how-it-works.md#what-actually-runs) run natively inside the proxy, while other registry entries are research receipts or declarative YAML DAGs (and the proxy refuses to run manifests with unimplemented `depends_on` edges).

## Use It From a Coding Agent (Built-In MCP Server)

LocalDyno ships a zero-dependency native Rust MCP server (15 tools, 2 prompts, 4 resources) so your agent can inspect your setup, run paired checks, and prepare PRs:

```sh
claude mcp add localdyno -- ./localdyno mcp --registry .
```

Every CLI subcommand also accepts `--json`. Agent instructions: [AGENTS.md](AGENTS.md).

## Known Limits

<!-- LOCALDYNO:AUTO-LIMITS:START -->
- **One contributor.** All 630 test runs came from the author's hardware. Independent reproductions on other machines, engines and models are the most useful thing you can contribute.
- **10 model families.** DeepSeek, Qwen, Z.AI, Thinking Machines Lab, Google, NVIDIA, Xiaomi MiMo, Mistral AI, MiniMax, Meta Llama. That is enough to see patterns and too few to promise results on your model.
- **Timing coverage.** 545 of 630 test runs recorded per-question wall time. Older runs recorded only pass or fail and token counts.
<!-- LOCALDYNO:AUTO-LIMITS:END -->
- **Distinguish compiled proxy vs research receipts:** Some `BLOCK9` rows were first measured in paired Python experiment scripts before being ported into compiled Rust (`v0.2.0` through `v0.4.3`). See [docs/how-it-works.md](docs/how-it-works.md#what-actually-runs) for the exact compiled-in-Rust table.
- **Custom tests are not leaderboards:** Public benchmarks and project-written stress suites are kept separate in [docs/benchmarks.md](docs/benchmarks.md).
- **The optional Python sandbox is not a security boundary:** Pass `--no-python-sandbox` (or `LOCALDYNO_NO_PYTHON_SANDBOX=1`) to globally disable all host Python execution while keeping every pure-Rust guard active.
- **Engine speed is out of scope:** CUDA/Zig kernels and weight quantization belong in your upstream engine; LocalDyno layers request-time reliability and efficiency gains on top.

## Docs

- **[Live Interactive Hub (HTML)](https://zreich.github.io/localdyno/)**: browse every strategy, chart, receipt, and model card interactively (also served locally by `localdyno serve --open`).
- **[Hosted APIs & Coding Plans](docs/hosted-providers.md)**: no-GPU setup for Z.AI, DeepSeek, OpenRouter, Claude Code, Codex, Cursor, OpenCode, OMP, and Pi.
- **[How It Works](docs/how-it-works.md)**: request pipeline, the complete compiled Rust mechanism table, and research codenames.
- **[Benchmarks](docs/benchmarks.md)**: full tables, auto-generated charts, and published failure ledger.
- **[Configuration](docs/configuration.md)**: every CLI flag, profile, HTTP header, and `/dyno/*` endpoint.
- **[Testing and Promotion](docs/testing-and-promotion.md)**, **[Security](SECURITY.md)**, **[Contributing](CONTRIBUTING.md)**, **[Credits](CREDITS.md)**.

## Contributing

The single most valuable contribution right now is an **independent reproduction** on your own GPU or hosted API -- no Rust required:

```sh
# Two-minute smoke check (writes nothing to the registry)
./localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --quick

# Full paired run, credited to you
./localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --submitter-github yourhandle --out-dir local_runs

# Validate locally, then open a PR
./localdyno submit --dir local_runs --check-only
./localdyno submit --dir local_runs --open-pr
```

Contradictory results and kills are just as welcome as wins. Open a [dispute](.github/ISSUE_TEMPLATE/dispute.yml) or see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0. Built by Zach Reichert ([@ZReich](https://github.com/ZReich), [@Drain29](https://x.com/Drain29) on X). Prior art and attribution are in [CREDITS.md](CREDITS.md).
