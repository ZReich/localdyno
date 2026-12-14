<p align="center">
  <img src="docs/assets/logo.png" width="104" alt="LocalDyno logo">
</p>

# LocalDyno

LocalDyno is a small Rust proxy that sits between your apps or coding agents and any OpenAI-compatible LLM upstream -- local engines (TensorFold, vLLM, SGLang, llama.cpp, ExLlamaV3 behind TabbyAPI) or hosted cloud APIs (Z.AI, OpenRouter, DeepSeek, Together, Fireworks, Groq, and others). It trims wasted prompt tokens, preserves upstream KV prompt caching, repairs bad or hallucinated tool calls before they reach your app, and can spend extra passes on hard questions when you ask it to.

It speaks the OpenAI API on both sides (plus Anthropic `/v1/messages` and OpenAI `/v1/responses`), so nothing else changes. You keep your local engine or hosted provider, your models, and your apps. You change one URL.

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

**2. Put it in front of your local engine, a hosted API, or both at once.**

Local engine (TensorFold, vLLM, SGLang, llama.cpp, TabbyAPI):

```sh
./target/release/localdyno serve --upstream http://127.0.0.1:8890/v1 --chain
```

Hosted OpenAI-compatible provider (for example Z.AI / GLM, OpenRouter, DeepSeek API, Together, Fireworks):

```sh
./target/release/localdyno serve \
  --upstream https://api.z.ai/api/paas/v4 \
  --api-key "$ZAI_API_KEY" \
  --chain
```

Local GPU rig + hosted API together behind one port (each rig gets full native guards and its own isolated key via `--rig-key LABEL=KEY` or `LOCALDYNO_RIG_KEY_<LABEL>`):

```sh
./target/release/localdyno serve \
  --upstream http://127.0.0.1:8890/v1 \
  --rig zai=https://api.z.ai/api/paas/v4 \
  --rig-key zai="$ZAI_API_KEY" \
  --chain
```

Prompt caching (`prompt_tokens_details.cached_tokens`, Anthropic `cache_control` breakpoints and `cache_read_input_tokens`, OpenAI `prompt_cache_key`, and byte-identical Turn 1->2 prefixes on multi-turn and tool-calling sessions) is preserved end-to-end across local engines and hosted providers.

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
| A coding agent claims success after a failing test or retries the exact same failed tool call | Reads recent tool outputs in pure Rust (zero Python subprocesses), catches false completion claims and identical repeat-failed tool calls, and triggers a targeted 1-shot repair before releasing tools. | Automatic with `--chain` (`X-Dyno-Exec-Guard: 0` to opt out) |
| Structured `response_format` JSON violates a complex nested schema | Validates JSON locally in pure Rust (`jsonschema`, zero network fetches) and runs 1 surgical JSON-Pointer repair accepting only fully valid output. | Automatic with `--chain` on non-streaming `json_schema` (`X-Dyno-Schema-Guard: 0` to opt out) |
| A coding model outputs broken `SEARCH/REPLACE` patches or Python syntax errors | Verifies exact unique verbatim matches, rejects lazy placeholders, checks full-file Python AST syntax in pure Rust (`rustpython-parser`, zero Python subprocesses), and repairs with nearest-verbatim lines. | Automatic with `--chain` on non-streaming `SEARCH/REPLACE` replies (`X-Dyno-Patch-Guard: 0` to opt out) |
| Huge multi-file repository prompts waste context and slow prefill | Builds a 1-line whole-repo symbol skeleton plus top AST-ranked code blocks in pure Rust, with automatic `NEED_MORE_CONTEXT` fallback to the untouched full prompt. | Opt-in header (`X-Dyno-Repo-Slice: 1`) or `POST /dyno/slice/repo` |
| Coding prompt has visible `assert`, `>>>` doctests, or `Sample Input/Output` examples | Runs only the prompt's own visible examples in the restricted sandbox and performs 1 strict-superset monotone repair on failure (disabled by `--no-python-sandbox`). | Automatic with `--chain` on non-streaming code (`X-Dyno-Assert-Gate: 0` to opt out) |
| Messy CSV or SQL in the prompt | Profiles the columns and table structure first, checks SQL window and CTE hazards, and hands the model that summary with the data. | Automatic with `--chain` |
| A tool returns a huge result | Keeps the result on the proxy and gives the model a handle it can query in slices. | Needs `--chain` and a session header |
| Hard science or math questions | Asks twice (or routes the second pass to a different model family on attached `--rig` endpoints), and escalates to a third independent pass only when the first two disagree. | Opt-in header (`X-Dyno-Escrow: 1` / `X-Dyno-Cross-Family: 1`) or `max-iq` profile, costs extra time |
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
| | |
| :--- | :--- |
| Strategies on record | 338 |
| Verified wins | 237 (188 with p < 0.05) |
| Published failures | 95 |
| Paired test runs | 543, covering 52,163 scored questions |
| Models tested | 7 model families |
| Independent contributors | 1 |

Generated from `registry/` by `localdyno build-index` (digest `c54920f1b17d`). CI fails if this table drifts.
<!-- LOCALDYNO:AUTO-STATS:END -->

A strategy "on record" is a research result, not automatically a feature. 30 mechanisms are compiled into the proxy today, and they are the ones described in [What it does](#what-it-does). Many other registry entries were measured with experiment scripts, and the proxy filters out manifests that declare unimplemented `depends_on` edges so it never runs a placeholder in place of the experiment. [docs/how-it-works.md](docs/how-it-works.md#what-actually-runs) lists which is which.

## Use it from a coding agent

LocalDyno ships an MCP server so an agent can inspect your setup, run paired tests, and prepare contributions.

```sh
claude mcp add localdyno -- localdyno mcp --registry .
```

Other agents: run `localdyno agent-init` for the matching snippet. Every command also accepts `--json`. Agent guide: [AGENTS.md](AGENTS.md).

## Known limits

<!-- LOCALDYNO:AUTO-LIMITS:START -->
- **One contributor.** All 543 test runs came from the author's hardware. Independent reproductions on other machines, engines and models are the most useful thing you can contribute.
- **7 model families.** DeepSeek, Qwen, Z.AI, Thinking Machines Lab, Google, Meta Llama, xiaomi. That is enough to see patterns and too few to promise results on your model.
- **Timing coverage.** 462 of 543 test runs recorded per-question wall time. Older runs recorded only pass or fail and token counts.
<!-- LOCALDYNO:AUTO-LIMITS:END -->
- **Custom tests are not leaderboards.** Public benchmarks and project-written tests are kept in separate tables for that reason.
- **Low-effort baseline.** The reasoning gains are measured against a fast single call, not against the model thinking at full budget.
- **The code sandbox is not a security boundary.** Optional code-offload strategies (`BLOCK9-R29` swap-chain offload, `BLOCK9-R32` prompt-assert repair, and `sandbox_exec` YAML DAGs) run model-written Python with an AST allowlist, a cleared environment, and a timeout -- not a container or VM. Interactive `tools[]` coding-agent turns do not trigger `R29`, and you can globally disable **all** host Python execution with a single server flag: `localdyno serve --no-python-sandbox` (or `LOCALDYNO_NO_PYTHON_SANDBOX=1`). Do not expose `sandbox_exec` strategies to untrusted users.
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
