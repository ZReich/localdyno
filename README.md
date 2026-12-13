<p align="center">
  <img src="docs/assets/logo.png" width="104" alt="LocalDyno logo">
</p>

# LocalDyno

LocalDyno is a small Rust proxy that sits between your apps and your local LLM server. It trims wasted prompt tokens, repairs bad or hallucinated tool calls before they reach your app, and can spend extra passes on hard questions when you ask it to.

It speaks the OpenAI API on both sides, so nothing else changes. You keep your engine (TensorFold, vLLM, SGLang, llama.cpp, ExLlamaV3 behind TabbyAPI), your model weights, and your apps. You change one URL.

[Quickstart](#quickstart) | [What it does](#what-it-does) | [Profiles](#pick-a-profile) | [Measured results](#measured-results) | [Known limits](#known-limits) | [Docs](#docs)

> **Status: early.** Every measurement in this repo was run by one person on one set of machines. The proxy is tested and used daily, but nobody has independently reproduced the results yet. Read [Known limits](#known-limits) before you rely on a number.

## Quickstart

You need Rust 1.88 or newer (`rustup update stable`). There are no prebuilt binaries yet.

**1. Build it and try it with no GPU.** The built-in mock server lets you confirm the build works before you touch your real setup.

```sh
git clone https://github.com/ZReich/localdyno.git
cd localdyno
cargo build --release

./target/release/localdyno self-test
./target/release/localdyno serve --upstream mock --chain --open
```

**2. Put it in front of your real engine.** Replace the URL with wherever your engine already listens.

```sh
./target/release/localdyno serve --upstream http://127.0.0.1:8890/v1 --chain
```

**3. Point your app at LocalDyno instead of the engine.**

```
http://127.0.0.1:8080/v1
```

Test it with one request. Use a model name from `http://127.0.0.1:8080/v1/models`.

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"<served-name>","messages":[{"role":"user","content":"Say hello in one sentence."}]}'
```

That is the whole setup. Run the commands from the repository root, because the proxy reads its strategy files from `registry/` there (or pass `--registry <path>`).

LocalDyno also exposes the Anthropic Messages API at `/v1/messages` and the OpenAI Responses API at `/v1/responses` for tools like Claude Code and Codex. Run `localdyno agent-init` for ready-to-paste setup snippets for Claude Code, Codex, Cursor, OpenCode, and others.

## What it does

With `--chain` on, LocalDyno inspects each request, decides what kind of work it is (chat, tool call, long document, spreadsheet, code edit, math), and applies only the steps that fit. Each row below is compiled Rust inside the proxy.

| Problem you have | What LocalDyno does | How it turns on |
| :--- | :--- | :--- |
| Long documents blow up your prompt | Finds the passages the question needs and sends those, word for word, instead of the whole file. No summarizing. | Automatic with `--chain` |
| Multi-turn sessions keep recomputing the same context | Reorders the prompt so the stable parts come first and the engine's cache gets reused. | Automatic with `--chain` |
| The model emits a bad or hallucinated tool call | Checks every tool call against your `tools[]` schema and conversation grounding, repairs simple syntax slips, catches invented URLs and placeholders, retries once, and blocks what it cannot fix. Refusals pass through untouched. | Automatic whenever the request has `tools[]` |
| The model gets stuck repeating itself | Detects the loop mid-stream, stops it cleanly, and recovers when safe. | Automatic |
| Messy CSV or SQL in the prompt | Profiles the columns and table structure first, checks SQL window and CTE hazards, and hands the model that summary with the data. | Automatic with `--chain` |
| A tool returns a huge result | Keeps the result on the proxy and gives the model a handle it can query in slices. | Needs `--chain` and a session header |
| Hard science or math questions | Asks twice, and escalates to a third independent pass only when the first two disagree. | Opt-in header or `max-iq` profile, costs extra time |
| Agents that must not leak data or repeat side effects | Seals secrets automatically with `--chain` and enforces delegation, idempotency, point-of-no-return, and budget policies you post. | Secret sealing automatic with `--chain`; rules opt-in via policy |

The proxy's own Rust stages run in under a millisecond of CPU time on a typical request. Steps that call the model again are a different story, and the [profiles](#pick-a-profile) cap them.

There is more in the box (cluster routing across several machines, an MCP server, exact solvers, and formal verifiers on their own endpoints). [docs/how-it-works.md](docs/how-it-works.md) covers every step, the order they run in, and the internal research codename for each.

## Pick a profile

A profile is a spending limit. It decides how much extra time and how many extra tokens LocalDyno may use to improve an answer.

| Profile | Use it for | Extra tokens allowed | Extra wall time allowed |
| :--- | :--- | ---: | ---: |
| `balanced` (default) | General use | up to 2.5x | up to 2.5x |
| `fast-agent` | Tool-calling agents where latency matters | up to 1.15x | up to 1.25x |
| `coding-agent` | Coding assistants and dev loops | up to 2.5x | up to 2.5x |
| `low-vram` | Small cards and tight memory | up to 1.15x | up to 1.5x |
| `max-iq` | Hard math and science, speed is not a concern | no cap | no cap |

```sh
./target/release/localdyno serve --upstream http://127.0.0.1:8890/v1 --chain --profile fast-agent
```

The steps that save tokens are allowed in every profile. Only the multi-pass reasoning steps are held back by the caps.

## Check it yourself

Do not take the numbers on faith. Three tools let you compare on your own traffic.

- **Bypass header.** Send `X-Dyno-Bypass: 1` on any request to get the raw engine answer, then send the same request without it.
- **Trace header.** Send `X-Dyno-Trace: 1` to see what the proxy did. Every response also carries `X-Dyno-Strategy` and `X-LocalDyno-Workload` headers.
- **Token counter.** `GET /dyno/odometer` reports tokens trimmed and model calls avoided so far. Measured counts and estimates are kept in separate fields.

Per-request switches, response headers, and every `serve` flag are in [docs/configuration.md](docs/configuration.md).

## Measured results

Every row comes from a paired run: the same questions sent to the same quantized model with and without LocalDyno, scored per question. The raw per-question files are in [`registry/receipts/`](registry/receipts). Full tables, charts, and method are in [docs/benchmarks.md](docs/benchmarks.md).

**Read this first.** The baseline in the reasoning tables is the local model in a single call at low reasoning effort with a short answer format. It is not the model at its full thinking budget, and it is not the score on the lab's model card. Part of each gain is simply more compute. The table shows exactly how much.

### Public benchmarks, hard reasoning

These use the multi-pass reasoning strategies, which belong to the `max-iq` profile. They make answers better and slower.

| Benchmark | Model (quantized, local) | Baseline | With LocalDyno | Questions gained / lost | Cost |
| :--- | :--- | ---: | ---: | :---: | :--- |
| AIME 2024+2025, 60 problems | GLM-5.3-Flash | 36/60 | 54/60 | +19 / -1 (p < 0.001) | 7.2x time, 12.8x tokens |
| | Inkling-2-Mini | 50/60 | 54/60 | +4 / -0 (p = 0.13) | 3.3x time, 7.0x tokens |
| | DeepSeek-V4.1-Flash | 54/60 | 57/60 | +3 / -0 (p = 0.25) | 2.3x time, 5.0x tokens |
| GPQA-Diamond, 100 questions | GLM-5.3-Flash | 67/100 | 83/100 | +18 / -2 (p < 0.001) | 8.9x time, 12.6x tokens |
| | Inkling-2-Mini | 76/100 | 82/100 | +10 / -4 (p = 0.18) | 4.7x time, 8.1x tokens |
| GPQA-Diamond, 60 questions | Qwen4-35B-A3B | 33/60 | 43/60 | +10 / -0 (p = 0.002) | 5.0x time, 7.2x tokens |
| LiveCodeBench, 32 hard problems | GLM-5.3-Flash | 19/32 | 27/32 | +8 / -0 (p = 0.008) | 1.9x time, 1.9x tokens |

What this does and does not show:

- The gains are largest on models that start lowest. On models that already score 83% or more, the direction is positive but a 60-question set is too small to call it proven. Those rows show their p-values for that reason.
- The LiveCodeBench result reproduced at 25/32 on a second run. The same strategy on Inkling-2-Mini moved 17/32 to 18/32.
- A DeepSeek GPQA run (78/120 to 100/120) is left out of this table because some of its questions overlap with questions used while developing the strategy. It is in the full tables with that note.

### Custom tests, written for this project

These suites test failure modes that public benchmarks do not cover. They are reproducible, but we wrote them, so treat them as evidence that a mechanism works as designed and not as a leaderboard score.

| What was tested | Model | Baseline | With LocalDyno | Cost |
| :--- | :--- | ---: | ---: | :--- |
| Reordering multi-turn prompts for cache reuse, 360 turns | DeepSeek-V4.1-Flash | 360/360 | 360/360 | 0.21x tokens, 3.9x faster |
| Tool-call checking on hard nested schemas, 100 calls | GLM-5.3-Flash | 73/100 | 92/100 | 1.2x tokens, 1.3x time |
| Same test on a stronger tool caller | Qwen4-35B-A3B | 96/100 | 97/100 | 1.1x tokens |
| Handles for oversized tool results, 60 tasks | Inkling-2-Mini | 12/60 | 60/60 | 0.40x tokens, 3.7x faster |
| End to end through the compiled proxy, 48 tasks | DeepSeek-V4.1-Flash | 42/48 | 48/48 | 2.2x faster overall |

Two notes on the last row. All six gained tasks came from one opt-in feature on one of the four task groups. The other three groups scored 12/12 with and without LocalDyno, so what they show is that the proxy did not break anything, while one of them cut the prompt from 38,316 tokens to 1,872 tokens as recorded in the run's live odometer note.

### What did not work

Failed ideas are published with the same detail as wins, so nobody has to rediscover them. A few examples from the registry:

| Idea | Result |
| :--- | :--- |
| Always run a second "verify" pass on tool calls | Overrode 23 correct security refusals across two models |
| Let the model write and run one unguarded solver script | 52 points worse on GLM, 36 points worse on Qwen |
| Have the model probe the codebase before writing a patch | 50 points worse at 6.5x the tokens |
| Fuzz generated code against a second copy of the same model | No change (48/64 both ways) |

The full list is in [docs/benchmarks.md](docs/benchmarks.md#what-did-not-work).

### Registry snapshot

<!-- LOCALDYNO:AUTO-STATS:START -->
> **Live Registry Snapshot** *(auto-generated by `localdyno build-index` · registry digest `0282f2faa8af`)*
> **295 strategies** (`283` proxy-executable YAML DAGs) · **425 paired receipts** (`415` item-verified + `10` legacy = **29,705 paired comparisons** · **`133.1M` verified tokens** · `359/425` with wall timing) · **213 Verified Wins** (`168` with `p < 0.05`, remainder lossless efficiency / small-`n` positive lifts) · **77 aggregate kills** (`52` honest kills, `21` control rejections, `4` saturated) · **8 Zombie Synergy experiments** (`6` verified wins) · **29 active Champions across 40 slots** · **5 Frontier Labs** (`DeepSeek`, `Z.AI`, `Qwen`, `Thinking Machines Lab`, `incoai`).
>
> Every number below is recomputed deterministically from [`registry/receipts/`](registry/receipts) on every `localdyno build-index` and verified by CI (`localdyno build-index --check`). Unique submitters so far: `1` — independent community reproductions are our #1 priority! Spot an issue? Open a [dispute](.github/ISSUE_TEMPLATE/dispute.yml).
>
> <details><summary><b>Auto-Generated Live Registry Charts (4 Obsidian SVGs — Always Up To Date)</b></summary>
>
> <p align="center"><img src="docs/assets/readme/auto-evidence.svg" width="100%" alt="Live verdict breakdown by task domain"></p>
> <p align="center"><img src="docs/assets/readme/auto-cost-quality.svg" width="100%" alt="Accuracy delta vs measured token cost multiplier"></p>
> <p align="center"><img src="docs/assets/readme/auto-transfer.svg" width="100%" alt="Cross-lab transfer matrix across evaluated frontier labs"></p>
> <p align="center"><img src="docs/assets/readme/auto-paired-effects.svg" width="100%" alt="Paired accuracy deltas with 90% confidence intervals"></p>
>
> </details>
<!-- LOCALDYNO:AUTO-STATS:END -->

A strategy "on record" is a research result, not automatically a feature. 24 mechanisms are compiled into the proxy today, and they are the ones described in [What it does](#what-it-does). Many other registry entries were measured with experiment scripts, and the proxy filters out manifests that declare unimplemented `depends_on` edges so it never runs a placeholder in place of the experiment. [docs/how-it-works.md](docs/how-it-works.md#what-actually-runs) lists which is which.

## Use it from a coding agent

LocalDyno ships an MCP server so an agent can inspect your setup, run paired tests, and prepare contributions.

```sh
claude mcp add localdyno -- localdyno mcp --registry .
```

Other agents: run `localdyno agent-init` for the matching snippet. Every command also accepts `--json`. Agent guide: [AGENTS.md](AGENTS.md).

## Known limits

<!-- LOCALDYNO:AUTO-LIMITS:START -->
- **Single contributor so far:** All 425 receipts were run on Zach's hardware. Independent community reproductions on other rigs, engines, and models are the #1 thing this project needs.
- **5 evaluated frontier labs:** DeepSeek, Z.AI, Qwen, Thinking Machines Lab, incoai — broad enough to spot transfer patterns, still early for universal claims.
- **Custom vs. public sets:** Public benchmarks (`AIME-60`, `GPQA-Diamond`, `LiveCodeBench`) and custom stress suites are explicitly separated above; custom sets test realistic failure modes but are not community-standardized leaderboards.
- **Wall timing coverage:** `359 / 425` receipts record full per-item wall-clock timings; older legacy summaries record item pass/fail and token counts.
- **Sandbox boundary:** `sandbox_exec` uses an AST allowlist, restricted builtins, cleared environment, temp directory, and timeout; `scripts/code_sandbox_eval.py` uses a cleared environment, temp directory, and 15 s timeout without AST filtering. Neither is an OS/VM container boundary.
<!-- LOCALDYNO:AUTO-LIMITS:END -->
- **Custom tests are not leaderboards.** Public benchmarks and project-written tests are kept in separate tables for that reason.
- **Low-effort baseline.** The reasoning gains are measured against a fast single call, not against the model thinking at full budget.
- **The code sandbox is not a security boundary.** Strategies that run model-written Python use an allowlist, a cleared environment, and a timeout. That is not a container or a VM. Do not expose those strategies to untrusted users.
- **Engine speed is out of scope.** Faster kernels and better quantization belong in your engine. LocalDyno works on what is sent to the engine and what comes back.

## Docs

- [How it works](docs/how-it-works.md): the request pipeline step by step, what actually runs, and the research codename for each mechanism.
- [Benchmarks](docs/benchmarks.md): every table and chart, the test method, and the failures.
- [Configuration](docs/configuration.md): `serve` flags, profiles, request headers, response headers, endpoints, and multi-machine routing.
- [Testing and promotion](docs/testing-and-promotion.md): how a result is verified and ranked.
- [Live registry browser](https://zreich.github.io/localdyno/): the same data, interactive.
- [Security](SECURITY.md), [contributing](CONTRIBUTING.md), [credits](CREDITS.md).

## Contributing

The most valuable contribution is rerunning an existing result on your own hardware. You do not need to write Rust.

```sh
# Two-minute smoke test. Writes nothing to the registry.
localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --quick

# Full paired run, credited to you.
localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --submitter-github yourhandle --out-dir local_runs

# Check it locally, then open a pull request.
localdyno submit --dir local_runs --check-only
localdyno submit --dir local_runs --open-pr
```

Results that contradict ours are welcome. Open a [dispute](.github/ISSUE_TEMPLATE/dispute.yml) or send the run. Details are in [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0. Built by Zach Reichert ([@ZReich](https://github.com/ZReich), [@Drain29](https://x.com/Drain29) on X). Prior art and attribution are in [CREDITS.md](CREDITS.md).
