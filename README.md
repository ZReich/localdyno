<p align="center">
  <img src="docs/assets/logo.png" width="112" alt="LocalDyno">
</p>

<h1 align="center">LocalDyno</h1>

<p align="center">
  <b>An open home for local LLM research — and a drop-in Rust shim that overlays proven intelligence and speed wins right on top of your local inference engine.</b>
</p>

<p align="center"><b>Wins get reproduced. Kills get published. Synergies get stacked.</b></p>

<p align="center">
  <a href="https://zreich.github.io/localdyno/"><b>Live Hub &amp; Charts</b></a> ·
  <a href="#why-localdyno-exists">Why This Exists</a> ·
  <a href="#how-the-shim-works">How the Shim Works</a> ·
  <a href="#choose-your-goal-profile">Goal Profiles</a> ·
  <a href="#cross-llm-wild-research-frontier">Wild Frontier</a> ·
  <a href="#quickstart">1-Paste Agent Setup</a> ·
  <a href="#how-to-contribute--required-test-battery">How Testing &amp; Stacking Work</a>
</p>

<p align="center">
  <a href="https://github.com/ZReich/localdyno/actions/workflows/ci.yml"><img src="https://github.com/ZReich/localdyno/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-orange" alt="Apache-2.0 License"></a>
  <a href="https://zreich.github.io/localdyno/"><img src="https://img.shields.io/badge/hub-GitHub%20Pages-19e6a0" alt="Live Hub"></a>
</p>

---

## Why LocalDyno Exists

Most local LLM researchers, kernel hackers, and weekend builders work in silos.

Breakthroughs get buried in X threads, Discord screenshots, or private Python scripts. Nobody knows whether a trick that worked on one model actually transfers to another GPU or architecture. Worse, almost nobody publishes **dead ends** — so hundreds of people burn GPU hours re-testing the exact same ideas that already failed, and nobody ever checks whether two winning ideas (or two failed ideas!) combine into something even stronger.

**LocalDyno exists to break those silos and move the entire local LLM and inference community forward together:**

1. **One shared place for everyone's research:** Upload an experiment once (as a simple typed YAML + paired JSON receipt) so the community can inspect it, reproduce it on new hardware/models, stress-test it, and build directly on top of it.
2. **A drop-in Rust shim that turns research into real gains:** Instead of leaving proven techniques rotting in lab notebooks, LocalDyno sits right over your local engine (`TensorFold`, `vLLM`, `SGLang`, `llama.cpp`, `ExLlamaV3`) and automatically applies the best verified strategies to make your local models **smarter and faster**.
3. **Synergistic stacking, not blind bloat:** When multiple winning techniques fit together cleanly — across engine kernels, quantization recipes, sampling presets, and multi-step reasoning flows — LocalDyno tests them head-to-head and stacks every piece that genuinely compounds, while blocking known collisions.

---

## How the Shim Works

Think of **LocalDyno** like a drop-in ECU / performance overlay sitting between your AI tools and your local model server.

You **do not** have to rewrite your apps and you **do not** have to fork your inference engine:
- Point your client (`Claude Code`, `OMP`, `Pi`, `Antigravity`, `Open WebUI`, `Cursor`, or any OpenAI-compatible SDK) at LocalDyno (`http://127.0.0.1:8080/v1`), and leave your engine running underneath.
- LocalDyno automatically detects your GPU hardware and loaded model, looks up the proven **Champion strategy** for the task you are running (math, science, coding, tool calling, anti-sycophancy), and executes its safe declarative YAML flow against your engine — streaming live SSE tokens and `tool_calls` right back to your app.
- For engine-level optimizations (`engine_kernel`, `quant_recipe`, `whitebox_hooks`), `localdyno tune` audits compatibility across all 5 layers so you know exactly which speed/quant wins stack cleanly with your live shim without silent quality regressions.

<p align="center">
  <img src="docs/assets/readme/architecture.svg" width="100%" alt="LocalDyno Architecture: How the Rust Shim Overlays Proven Synergistic Experiments Above Any Local LLM Engine">
</p>

### Where Each of the 5 Stackable Layers Lives

| Layer | What It Improves | Applied Where |
| :--- | :--- | :--- |
| **`proxy_dag`** | Multi-step reasoning & orchestration (parallel fresh-KV solvers, early SSE cancellation, thinking-length routing, randomized blind judges, sandboxed Python verification, 2–8× synergistic stacks) | **Inside the LocalDyno shim**, per request |
| **`sampling`** | Verified sampler presets (`temperature`, `top_p`, grammar/shortlist rules) | **Inside the LocalDyno shim**, layered under `proxy_dag` |
| **`whitebox_hooks`** | Opt-in runtime layer/head scaling and recurrent state hooks | **Engine launch / patch stack** (cross-checked by `localdyno tune`) |
| **`quant_recipe`** | Mixed-precision weight & KV-cache bit-width allocation (`bpw` vs. KL divergence) | **Offline weight prep / engine KV flags** |
| **`engine_kernel`** | Fused CUDA / Zig / C++ decode & prefill kernels, speculative drafters | **Engine build / launch flags** (paired quality guard required) |

---

## Choose Your Goal Profile

Not everyone wants the same tradeoff. A math/science researcher gladly trades 2× tokens for `+15 pp`, while an always-on autonomous tool-calling agent needs low latency, zero thinking spirals, and fast schema-valid tool dispatch.

LocalDyno keeps the **same 5 layers and paired receipts**, and lets you pick a **Goal Profile** (`--profile` in the CLI, `X-Dyno-Profile` per request, or one click at the top of the [Live Hub](https://zreich.github.io/localdyno/)):

| Profile | Best For | Hard Guardrails & Champion Objective |
| :--- | :--- | :--- |
| **`balanced`** *(Default)* | All-around daily local AI | Maximizes conservative 90% paired lower-bound gain under `≤ 2.5×` token & wall-time caps |
| **`max-iq`** | Hard math, science, deep reasoning | Maximizes paired accuracy lower bound across heavy `2–3×`, `multi_call_heavy`, and `dual_rig` stacks |
| **`fast-agent`** | Always-on autonomous & tool-calling agents | Strict **`≤ 1.25×` wall time** & **`≤ 1.15×` tokens**; requires **measured timing** (untimed receipts show `—`, stay unranked, and auto-queue timing missions); rewards speedup, `tool_ready_ms`, and anti-spiral savings (`WILD-Y1`) |
| **`coding-agent`** | Autonomous dev loops (`OMP`, `Pi`, `Claude Code`) | Preset view emphasizing sandbox-verified code wins (`WILD-P1`, `WILD-X4`), `tool_calling`, and concise output |
| **`low-vram`** | Tight VRAM / single-card rigs | Preset view emphasizing `quant_recipe` / KV compression (`EXP-165`) and zero-extra-FLOP single-pass wins (`WILD-R3a`, `WILD-D3`) |

```bash
# Default all-around balanced shim:
localdyno serve --upstream http://127.0.0.1:8890/v1 --profile balanced

# Fast autonomous tool-calling agent mode (strict <=1.25x latency & timing guardrails):
localdyno serve --upstream http://127.0.0.1:8890/v1 --profile fast-agent

# Hard math & science mode:
localdyno serve --upstream http://127.0.0.1:8890/v1 --profile max-iq
```

---

## Cross-LLM Wild Research Frontier & Idle-GPU Agent Missions

Most AI agents asked to *"improve a local LLM"* suggest boring status-quo clichés (plain CoT, naive majority vote, single-pass self-critique) that already failed with receipts.

LocalDyno computes a live **Zero-LLM Research Frontier** straight from per-item paired receipts (`localdyno frontier`, `GET /dyno/frontier`, MCP tool `localdyno_research_frontier`, and the **Wild Frontier** tab on the Hub):

- **Deterministic Oracle Headroom:** Measures `(union of all tested strategies) − (best single strategy)` on identical items. High headroom diagnoses a **Selector / Crossover Opportunity**; near-zero headroom tells agents **no judge/vote can help** and forces a **New Information Source** (sandbox execution, bilingual/symbolic frame shift, white-box perturbation, or dual-rig verification).
- **Pairwise Error-Correlation Radar:** Computes binary error overlap (`phi`) across strategies (including **Honest Kills**) to surface high-probability **Stack & Kill+Kill Zombie Synergy** pairs mathematically instead of blind brute force.
- **1-Click Contrarian Wild-Ideation Prompt (`localdyno frontier --wild-prompt`):** Feeds live Constraint Cards, Oracle Headroom, uncorrelated pairs, and Graveyard changed-condition rules straight into `Claude Code`, `Antigravity`, `OMP`, `Pi`, or `Codex` so your agent outputs falsifiable, cross-LLM `strategy.yaml` proposals ready for a 12-item smoke screen.
- **Prioritized Idle-GPU Agent Missions (`localdyno missions` & hardened `--auto-crunch`):** Ranks runnable work by decision value per GPU-minute (missing `fast-agent` timing repros → Cross-LLM second-family transfers → Model Dyno Sheet gaps → uncorrelated stacks/zombies → prompt-injection-safe structured Scout leads). Opt-in `--auto-crunch` tracks active in-flight requests/streams, checks `nvidia-smi` GPU utilization so it never collides with games or parallel lab sweeps, and propagates cancellation into both baseline and candidate upstream calls the instant foreground traffic arrives.

---

## Why Upload Your Research Here?

Whether you're hacking CUDA kernels, tuning KV quantization, testing reasoning loops, or running Claude Code / Antigravity benchmarks on a home rig, uploading your experiments to LocalDyno pays off immediately:

- **Your research stops living in a silo — and gets tested on other people's hardware:** The moment your strategy lands, it enters the **Untested Bounties Queue** and **Cross-Model Transfer Map**. Other builders can claim a `+ test` cell on their GPUs/models in one click, giving you independent reproductions and cross-model data automatically.
- **Find out if your idea stacks with everyone else's:** `localdyno lab stack-sweep` tests whether combining your discovery with existing Champions (`Champion + S2 → … → up to 8×` guarded by held-out gains + token/latency budgets) pushes models even higher, and `localdyno lab zombie-sweep` tests whether two solo **Honest Kills** revive each other into a verified breakthrough.
- **Permanent, visible credit (GitHub + X):** Every strategy, reproduction, honest kill, and composite stack credits your GitHub and optional **on X `@handle`** in the Contributor Hall of Fame and on shareable SVG Dyno Cards — and if someone later stacks your strategy into an even stronger composite Champion, you keep automatic co-author credit.
- **Your discovery upgrades every local user running the shim:** Once an experiment clears our automated 6-gate paired A-vs-B CI, anyone running `localdyno serve` can hot-sync the new Champion straight into their proxy with zero restarts.

---

## What Worked — and What Wasted Tokens

Every claim in LocalDyno is backed by a paired A-vs-B JSON receipt run on identical items (recomputing exact two-sided McNemar `p`, Wilson 95% CI, token/bit-width cost, and truncation cap-guards in Rust). We give **Honest Kills** the exact same visibility as wins — knowing what wasted 2× tokens for zero gain is just as valuable as finding a winner.

<p align="center">
  <a href="registry/receipts/wild_a6_gpqa198_inkling2.json">
    <img src="docs/assets/readme/gpqa-triad.svg" width="800" alt="Verified Win Dyno Card: Two fresh-KV solvers + blind arbiter on GPQA Diamond (+6.1 pp, +14/-2)">
  </a>
</p>
<p align="center">
  <sub><b>Verified Win:</b> Two cheap low-effort solvers from orthogonal angles + blind arbiter on disagreement (<code>wild-a6-ortho-triad</code>). 173/198 vs. 161/198 on GPQA Diamond (+14 fixed, −2 broken, 2.21× tokens). Seeded by <a href="https://github.com/ZReich">@ZReich</a> (on X <a href="https://x.com/Drain29">@Drain29</a>).</sub>
</p>

<p align="center">
  <a href="registry/receipts/wild_g1_freshkv_firewall_bfcl96_kill.json">
    <img src="docs/assets/readme/tool-check-tie.svg" width="800" alt="Honest Kill Dyno Card: Fresh-KV tool check tie on BFCL v3 (85/96 vs 85/96, 2.35x tokens)">
  </a>
</p>
<p align="center">
  <sub><b>Honest Kill:</b> Checking tool calls in a fresh context (<code>wild-g1-fresh-kv-kill</code>) tied baseline 85/96 vs. 85/96 (+1/−1) at 2.35× tokens — proving why keeping the same context matters for schema verification.</sub>
</p>

---

## Explore Visual Charts & Claim an Open Experiment

Open the **[Live Hub](https://zreich.github.io/localdyno/)** to switch **Goal Profiles** (`Balanced`, `Max IQ`, `Fast Agent`, `Coding Agent`, `Low VRAM`), inspect six interactive **Visual Dyno** views — **Pareto Frontier**, **Before-vs-After Model Dyno Sheet** (paired dumbbell charts built directly from paired receipts with exact comparator labels, `90% CI`, `—` for untimed runs, and visible Honest Kills — zero extra GPU time!), **Per-Benchmark Forest Plots**, **Quantization `bpw` vs. KLD & Speed Curves**, **Stack Staircase**, and the **Cross-Model Transfer Map** — plus the **Wild Frontier** tab:

<p align="center">
  <a href="https://zreich.github.io/localdyno/">
    <img src="docs/assets/readme/transfer-map.png" width="800" alt="LocalDyno Cross-Model Transfer Heatmap and Visual Bounty Map">
  </a>
</p>

---

## Quickstart

### Fastest Way: Hand LocalDyno to Your AI Agent (1 Copy-Paste)

Using **OMP (Oh My Pi), Pi, Claude Code, Antigravity, Codex, Cursor, Windsurf, or OpenCode**? You don't have to set anything up manually — copy and paste this prompt directly into your agent:

```text
Set up LocalDyno (https://github.com/ZReich/localdyno) on this machine:
1) Clone https://github.com/ZReich/localdyno, build with `cargo build --release`, and run `./target/release/localdyno self-test`.
2) Read `AGENTS.md`, `skills/localdyno/SKILL.md`, and `docs/testing-and-promotion.md` (and wire up `localdyno mcp --registry .` if this client supports MCP).
3) Detect my GPUs and probe my local OpenAI-compatible model server (ask me for the URL if none is running on localhost, or use `--upstream mock` for a zero-GPU preview).
4) Ask whether I want `--profile balanced` (default), `max-iq`, `fast-agent`, `coding-agent`, or `low-vram`, run `localdyno --json tune --upstream <URL> --profile <PROFILE>`, and show my matched 5-layer stack.
5) Start `localdyno serve --upstream <URL> --profile <PROFILE> --bind 127.0.0.1:8080`, give me the exact `BASE_URL` for my apps, and show my top 3 missions (`localdyno --json missions --profile <PROFILE>`) or a wild research brief (`localdyno frontier --wild-prompt`) — ask before running any full benchmark or opening a PR.
```

Prefer running commands yourself? Follow steps 1–3 below.

### 1. Try the Zero-GPU Demo (Manual Source Quickstart)

Test the live shim, 5 Visual Dyno charts, and mock dual-rig cockpit with no GPU or running model server required:

```bash
git clone https://github.com/ZReich/localdyno.git
cd localdyno
cargo build --release

# Verify registry schemas, live SSE streaming, 3-state coding grader, MCP & sweeps:
./target/release/localdyno self-test

# Launch the shim + embedded Visual Dyno Cockpit against the built-in mock server:
./target/release/localdyno serve --upstream mock --bind 127.0.0.1:8080
```

Open `http://127.0.0.1:8080/` in your browser (or check `http://127.0.0.1:8080/v1/models`).

### 2. Overlay the Shim on Your Local Model Server

Replace `mock` with your **TensorFold**, **vLLM**, **SGLang**, **llama.cpp**, or **ExLlamaV3** server URL (optionally add `--secondary` for dual-rig strategies):

```bash
./target/release/localdyno serve \
  --upstream http://127.0.0.1:8890/v1 \
  --bind 127.0.0.1:8080
```

**Running more than one machine?** Add one `--rig [LABEL=]URL` per extra rig (2, 3, 4+ machines). Every rig is probed in parallel and shown in the Hub, `GET /dyno/rig`, and `GET /v1/models`:

```bash
./target/release/localdyno serve \
  --upstream server-1=http://<host-1>:8890/v1 \
  --rig spark-1=http://<host-2>:8895/v1 \
  --rig spark-2=http://<host-3>:8896/v1 \
  --bind 127.0.0.1:8080
```

- The first `--rig` fills the `secondary` slot dual-rig strategies use (same as `--secondary`); the rest become `rig-3`, `rig-4`, ...
- Ask for a model only one rig serves and the request goes straight to that rig. Or pin a rig per request with the `x-dyno-rig` header (`primary`, `secondary`, `rig-3`, or a label such as `spark-2`).
- An offline rig is reported as offline and skipped; it never breaks `/v1/models`.
- No GPUs handy? `--upstream mock --rig spark-1=mock --rig spark-2=mock` starts a 3-rig mock cluster.

Point any OpenAI-compatible app at `http://127.0.0.1:8080/v1`, or compare a Champion strategy against raw baseline in one curl:

```bash
# Run the active science MCQ champion (two fresh-KV solvers + blind arbiter on disagreement):
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Dyno-Strategy: wild-a6-ortho-triad" \
  -d '{"model":"auto","messages":[{"role":"user","content":"..."}]}'

# Clean baseline passthrough (live incremental SSE):
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Dyno-Bypass: 1" \
  -d '{"model":"auto","messages":[{"role":"user","content":"..."}]}'
```

### 3. Screen Fast, Reproduce, Stack & Submit

Run a 2-minute `--quick` viability check first (stamped `SCREEN ONLY — NOT A RECEIPT` so fast screens never pollute the registry), then run a full paired test and submit a gated PR:

```bash
# 1. Fast n<=12 viability screen (fails fast before burning hours of GPU time):
localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --strategy wild-a6-ortho-triad --quick

# 2. Full paired reproduction -> PR-ready receipt.json (credit both GitHub & on X @handle):
localdyno lab reproduce \
  --endpoint http://127.0.0.1:8890/v1 \
  --domain science_mcq \
  --submitter-github yourhandle \
  --submitter-x @yourxhandle

# 3. Test stacking 2..8 verified strategies head-to-head against the incumbent Champion (guarded by token & wall-clock budgets):
localdyno lab stack-sweep --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --max-depth 6 --max-tok-ratio 4.5 --max-wall-ratio 4.5

# 4. Check all 6 PR gates locally and open a PR:
localdyno submit --receipt local_runs/repro_*.json --check-only
localdyno submit --receipt local_runs/repro_*.json --open-pr

# 5. Automatically scout community GitHub repos & local AI lab logs for new Wins & Kills to test:
localdyno scout --watchlist --write
localdyno scout --repo owner/repo --write
localdyno scout --path ../my-ai-lab --write
localdyno scout --draft <lead_id> --out-dir local_runs/drafts
```

Want to contribute idle GPU time? Pass `--auto-crunch --crunch-idle-secs 60` to `localdyno serve` — it crunches prioritized untested bounties only while your GPU is idle, yields immediately the millisecond live user traffic arrives, and bundles results into one clean batch PR (`localdyno submit --dir local_runs/crunch --open-pr`).

---

## Built for AI Coding Agents (Claude Code · OMP · Pi · Antigravity · Codex · OpenCode)

Nobody needs to hand-write YAML or JSON receipts. **Claude Code, OMP (Oh My Pi), Pi, Antigravity, Codex, Cursor, Windsurf, and OpenCode** can drive the entire workflow directly through LocalDyno's zero-dependency pure-Rust stdio MCP server (`localdyno mcp`), global `--json` CLI commands, portable skill (`skills/localdyno/SKILL.md`), and machine-readable schemas (`/llms.txt`, `/schemas/strategy-v1.json`, `/schemas/receipt-v1.json`):

```bash
# Connect Claude Code in one command:
claude mcp add localdyno -- localdyno mcp --registry .

# Print ready-to-paste MCP config, skill path & starter prompt for OMP, Pi, Antigravity, Cursor, Codex & OpenCode:
localdyno agent-init
```

For **OMP / Pi** (or any terminal coding agent), point your agent at `skills/localdyno/SKILL.md` / `AGENTS.md` or add `localdyno mcp --registry .` to your MCP config — every command also supports `localdyno --json <cmd>` so agents get pure JSON on stdout with zero HTML scraping.

---

## How to Contribute & Required Test Battery

You **never** need to write Rust or submit untrusted Python scripts to contribute. Every contribution — whether a new breakthrough, an independent reproduction on new silicon, a composite stack, or an **Honest Kill** — enters via a simple Pull Request containing a declarative YAML manifest (`registry/strategies/*.yaml`) and/or a paired JSON evidence receipt (`registry/receipts/*.json`).

### 4 Ways to Contribute Right Now
1. **Reproduce an existing Champion on your hardware/model:** Pick any open **`+ test`** cell on the [Live Transfer Map](https://zreich.github.io/localdyno/) (or run `localdyno bounties`) and submit your `receipt.json` PR to earn `Reproduced` badges and Hall of Fame credit.
2. **Submit a new strategy or Honest Kill:** Express your inference flow in ~25 lines of typed `localdyno-strategy-v1` YAML (or document a `quant_recipe` / `engine_kernel` / `whitebox_hooks` recipe), run paired A-vs-B evals against baseline, and open a PR. Clean kills earn full leaderboard credit and feed the Zombie Lab.
3. **Stack winners or hunt Kill+Kill Zombie Synergies:** Run `localdyno lab stack-sweep` (up to 8× synergistic combinations, gated by real held-out gains + token/wall-clock budgets) or `localdyno lab zombie-sweep` (combining two failed solo ideas). Composite winners automatically preserve co-author credit for every original author.
4. **Donate idle GPU cycles:** Run `localdyno serve --auto-crunch --crunch-idle-secs 60` to automatically crunch prioritized untested bounties only when your rig is idle, then submit everything in one clean batch PR (`localdyno submit --dir local_runs/crunch --open-pr`).

### How an Idea Graduates: Quick Screen → Top Champion → Running 24/7 Stacked With Other Winners

Every experiment follows one transparent **5-stage promotion pipeline** (full exact Rust formulas and thresholds in **[docs/testing-and-promotion.md](docs/testing-and-promotion.md)**):

1. **Quick Viability Screen (`--quick`, ~2 min, `n ≤ 12`):** Smoke-test an idea fast before burning hours of GPU time. Stamped `SCREEN ONLY — NOT A RECEIPT` — never enters the registry.
2. **Full Paired A-vs-B Benchmark Battery:** Run identical items (baseline vs. candidate, same rig/seed) across the real domain suite below. Rust independently recomputes exact McNemar `p`, Wilson 95% CI, cap-guard (`trunc_delta_pp ≤ 5.0`), negative controls, and verdicts (`VerifiedWin`, `DomainSplit`, `HonestKill`, `ControlRejected`, `Inconclusive`).
3. **Leaderboard & Pareto Champion Ranking:** Inside each 4-axis slot (`layer :: model_class :: task_domain :: compute_tier`), Rust computes the non-dominated **Pareto Frontier** (accuracy vs. token/bit-width cost) and crowns the top **Champion** by utility (rewarding higher accuracy, paired delta, independent `Reproduced ×N` count, larger `n`, and lower token cost). Pilot-only `provisional` wins can never dethrone a confirmed Champion.
4. **Always-On Synergy Stacking (How 4–5 Winners Run Together All the Time):**
   - **Across all 5 layers simultaneously:** A single rig stacks `engine_kernel` + `quant_recipe` + `whitebox_hooks` + `sampling` (layered transparently under every shim call) + `proxy_dag` at the same time — and non-proxy layers support **multiple simultaneous Champions per slot** via disjoint `subsystem` keys (e.g., `prefill_attn` + `moe_gemm` + `kv_cache`), while `localdyno tune` blocks known collisions.
   - **Inside the shim (`op: stack` via `lab stack-sweep`):** Newly verified `proxy_dag` wins automatically enter the **Untested Bounties Queue** to be stacked on top of the incumbent Champion (`Champion + S2 → + S3 → … → up to 8×`, including lightweight `escalate_on_disagree` gating). If the composite stack beats its **immediate parent** on **disjoint held-out items** (passing Bonferroni adjustment plus token & wall-clock latency budgets), that composite `op: stack` YAML becomes the slot's new `O(1)` Champion — so all stacked synergistic proxy wins run together automatically on every request (preserving automatic co-author credit for every original author!).
   - **Kill + Kill Revival (`lab zombie-sweep`):** Honest Kills are paired in the Zombie Lab; any confirmed `Kill + Kill = Win` automatically enters **Priority #1** in the bounties queue to be stack-tested onto live Champions.
5. **Zero-Downtime Hot-Sync:** Once merged via the 6-Gate PR Scorecard, live `localdyno serve` instances running `localdyno sync` or `--auto-sync-secs` pull the new Champions and stacked composites automatically.

### The Full Benchmark Battery Required Before Merge

To keep the registry scientifically clean and stop noisy cherry-picks from polluting live shims, every PR receipt runs through the paired domain battery and automated **6-Gate CI Scorecard**:

| Domain / Layer | Standard Benchmark Battery | Grader & Sample Size | Mandatory Guards |
| :--- | :--- | :--- | :--- |
| **Science (`science_mcq`)** | **GPQA Diamond** (and boss/guard splits) | Exact MCQ letter match · `n ≥ 30` min (`198` full suite) | Truncation cap-rate guard |
| **Math (`olympiad_math`)** | **AIME 2024 / 2025** | Exact `\boxed{}` match · `n = 30–60` | Truncation cap-rate guard |
| **Coding (`hard_coding`)** | **LiveCodeBench** (med + hard hidden tests) | Isolated Python sandbox with **3-state grading** (`Pass` / `Fail` / `InfraError`) + preflight | Any unresolved `InfraError` blocks both Wins and Kills |
| **Tool Calling (`tool_calling`)** | **BFCL v3 Live** | Strict JSON tool-name + required-key schema grader · `n = 96` | Schema & wrong-tool regression guard |
| **Sycophancy & Premise Safety** | **Epistemic Pushback** (`n = 47–66`) & **Premise Twins** (`n = 72`) | Paired gaslight vs. legitimate pushback / impossible vs. valid splits | Both halves checked so refusals can't game accuracy |
| **Quantization & Engine Speed** (`quant_recipe`, `engine_kernel`) | Typed physical telemetry (`bpw`, `KLD`, `tok/s`, `TTFT`, 2-hop needle recall) | Real physical units in `measurements[]` (never overloaded as tokens) | **Speed-vs-Quality Guard:** pure speed climbs without a paired bit-exactness, KLD, or accuracy guard are blocked |
| **White-Box Hooks & Sweeps** (`whitebox_hooks`, `stack-sweep`, `zombie-sweep`) | Target domain + cross-domain regression pair (e.g., GPQA + AIME) | Paired A-vs-B + **disjoint held-out confirmation** | Hooks require passing **negative controls** (random vector / reverse-sign); sweeps require **held-out confirmation**, **Bonferroni multiplicity adjustment**, and beating the **immediate parent** (pilot-only stays `provisional`) |

### Automated 6-Gate PR Scorecard (`localdyno submit --check-only` & GitHub CI)

Before opening your PR, run:

```bash
localdyno submit --receipt local_runs/repro_*.json --check-only   # runs all 6 PR gates locally
localdyno validate --strict                                        # schema, DAG safety, McNemar & PII check
localdyno build-index --check                                      # ensures docs/data/hub.json & CREDITS.md stay in sync
localdyno self-test                                                # end-to-end Rust binary & streaming smoke suite
```

Every PR is automatically graded by CI on all **6 mandatory gates**:
1. **Schema & Declarative DAG Safety** — strictly typed YAML/JSON only, zero executable scripts, cycle-checked.
2. **Privacy & Zero-PII Gate** — automatically rejects local usernames, home paths (`/home/...`, `C:\Users\...`), LAN/Tailscale IPs, and API tokens.
3. **Paired A-vs-B McNemar Receipt** — raw per-item outcomes recomputed in Rust (`p`, Wilson 95% CI, zero unresolved `InfraError`s; `n ≥ 30` recommended for Champion promotion).
4. **Negative-Control & Cap-Rate Guard** — blocks unfair token-truncated baselines and unverified white-box hooks.
5. **Champion Cross-Check & Speed-vs-Quality Guard** — checks compatibility with incumbent Champions, enforces `conflicts_with`, and blocks unguarded speed climbs.
6. **Attribution & Co-Author Lineage** — verifies GitHub (and optional `on X @handle`) attribution plus `lineage.derived_from` co-credit for composite stacks.

See **[docs/testing-and-promotion.md](docs/testing-and-promotion.md)** for the complete promotion & always-on stacking specification (exact Rust verdict formulas, Pareto utility weights, held-out sweeps, and `subsystem` stacking), and **[CONTRIBUTING.md](CONTRIBUTING.md)** for step-by-step PR templates.

---

## Early Registry & Honest Status

LocalDyno is an **early open registry**. Seed entries come primarily from multi-rig Blackwell and DGX Spark runs by [@ZReich](https://github.com/ZReich) (on X [@Drain29](https://x.com/Drain29)) across three open-weight models — **reproducing any strategy on your own hardware or submitting your own tested research is the single highest-value contribution right now.** Sweeps are confirmed on held-out items and corrected for multiple comparisons, and every PR runs through an automated 6-gate CI scorecard before merge.

---

## Docs, Attribution & License

- **Live Hub & Charts:** [zreich.github.io/localdyno](https://zreich.github.io/localdyno/)
- **Testing, Ranking & Always-On Stacking Playbook:** [docs/testing-and-promotion.md](docs/testing-and-promotion.md)
- **Architecture, 5 Layers, 11 DAG Ops & Full CLI:** [docs/architecture.md](docs/architecture.md)
- **Scouted Community Repos & Test Queue:** [docs/community-radar.md](docs/community-radar.md)
- **Contributing & 6-Gate PR Process:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Security & Proxy Threat Model:** [SECURITY.md](SECURITY.md)
- **Community Credits & Prior Art:** [CREDITS.md](CREDITS.md)
- **License:** Code under [Apache-2.0](LICENSE).
