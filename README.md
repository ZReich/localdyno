<p align="center">
  <img src="docs/assets/logo.png" width="112" alt="LocalDyno">
</p>

<h1 align="center">LocalDyno</h1>

<p align="center">
  Run tested inference strategies in front of your local LLM server, then share paired results showing what helped, what failed, and what it cost.
</p>

<p align="center"><b>Wins get reproduced. Kills get published.</b></p>

<p align="center">
  <a href="https://zreich.github.io/localdyno/"><b>Live Hub &amp; Charts</b></a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/community-radar.md">Community Test Queue</a> ·
  <a href="CONTRIBUTING.md">Submit a Receipt</a> ·
  <a href="docs/architecture.md">Architecture &amp; CLI</a>
</p>

<p align="center">
  <a href="https://github.com/ZReich/localdyno/actions/workflows/ci.yml"><img src="https://github.com/ZReich/localdyno/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-orange" alt="Apache-2.0 License"></a>
  <a href="https://zreich.github.io/localdyno/"><img src="https://img.shields.io/badge/hub-GitHub%20Pages-19e6a0" alt="Live Hub"></a>
</p>

---

## Where the Shim Sits

Point your app or AI coding agent's OpenAI base URL at **LocalDyno** instead of talking directly to your model server. LocalDyno does a constant-time lookup for the current verified strategy for your model, task, and compute budget, runs its typed YAML flow against your engine, and streams tokens back with live SSE.

```mermaid
flowchart LR
  A["Your apps & coding agents<br/>Claude Code · Antigravity · Open WebUI · curl"] -->|"/v1/chat/completions"| S
  subgraph S["LocalDyno shim · one Rust binary"]
    direction TB
    L["1 · Constant-time champion lookup<br/>layer × model class × task × budget"]
    D["2 · Strategy runner<br/>typed YAML (10 safe ops, no scripts)<br/>live SSE streaming + tool_calls"]
    L --> D
  end
  S -->|"HTTP / SSE"| E["Your local model server<br/>TensorFold · vLLM · SGLang · llama.cpp · ExLlamaV3"]
  B["Engine & weight recipes<br/>engine_kernel · quant_recipe · whitebox_hooks"] -.->|"cross-checked launch plan<br/>via localdyno tune"| E
  H[("Open strategy registry<br/>paired receipts · champions · kills")] -.->|"verified champions"| L
  LAB["Auto-Lab CLI / MCP<br/>reproduce · stack-sweep · zombie-sweep"] -.->|"gated PRs"| H
  LAB --> E
```

### Where Each of the 5 Layers Lives

| Layer | What It Changes | Applied Where |
| :--- | :--- | :--- |
| **`proxy_dag`** | Multi-step request orchestration (parallel fresh-KV fan-out, early cancel, length routing, blind judge, 2–4× stacks) | Inside the LocalDyno shim, per request |
| **`sampling`** | Sampler presets (`temperature`, `top_p`, grammar/shortlist rules) | Inside the LocalDyno shim, layered under `proxy_dag` |
| **`whitebox_hooks`** | Opt-in runtime layer/head weight hooks | Engine launch / patch stack (audited by `localdyno tune`) |
| **`quant_recipe`** | Weight and KV-cache bit-width allocation (`bpw` vs. KL divergence) | Offline weight prep / engine KV flags |
| **`engine_kernel`** | Fused CUDA / Zig / C++ decode & prefill kernels, speculative drafters | Engine build / launch flags (paired quality guard required) |

---

## Quickstart

### 1. Zero-GPU Demo (Source Quickstart)

Try the live proxy, 5 Visual Dyno chart views, and mock dual-rig cockpit with no GPU or running model server required:

```bash
git clone https://github.com/ZReich/localdyno.git
cd localdyno
cargo build --release

# Verify registry schemas, live SSE streaming, 3-state coding grader, MCP & sweeps:
./target/release/localdyno self-test

# Launch the proxy + embedded Visual Dyno Cockpit against the built-in mock server:
./target/release/localdyno serve --upstream mock --bind 127.0.0.1:8080
```

Open `http://127.0.0.1:8080/` in your browser (or hit `http://127.0.0.1:8080/v1/models`).

### 2. Connect Your Real Local Model Server

Replace `mock` with your **TensorFold**, **vLLM**, **SGLang**, **llama.cpp**, or **ExLlamaV3** server URL (optionally pass `--secondary` for dual-rig strategies):

```bash
./target/release/localdyno serve \
  --upstream http://127.0.0.1:8890/v1 \
  --bind 127.0.0.1:8080
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`, or compare a verified strategy head-to-head against raw baseline in one curl:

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

---

## What Worked — and What Wasted Tokens

Every claim in LocalDyno links to a paired A-vs-B JSON receipt evaluated on identical items (exact two-sided McNemar `p`, Wilson 95% CI, token/bit-width cost, and truncation cap-guard). We publish **Honest Kills** right beside wins so nobody burns GPU hours re-testing dead ends — and so two ideas that failed alone can be tested together for unexpected synergies.

<p align="center">
  <a href="registry/receipts/wild_a6_gpqa198_inkling2.json">
    <img src="docs/assets/readme/gpqa-triad.svg" width="760" alt="Verified Win Dyno Card: Two fresh-KV solvers + blind arbiter on GPQA Diamond (+6.1 pp, +14/-2)">
  </a>
</p>
<p align="center">
  <sub><b>Verified Win:</b> Two cheap low-effort solvers from orthogonal angles + blind arbiter on disagreement (<code>wild-a6-ortho-triad</code>). 173/198 vs. 161/198 on GPQA Diamond (+14 fixed, −2 broken, 2.21× tokens). Seeded by <a href="https://github.com/ZReich">@ZReich</a> (<a href="https://x.com/Drain29">@Drain29</a>).</sub>
</p>

<p align="center">
  <a href="registry/receipts/wild_g1_freshkv_firewall_bfcl96_kill.json">
    <img src="docs/assets/readme/tool-check-tie.svg" width="760" alt="Honest Kill Dyno Card: Fresh-KV tool check tie on BFCL v3 (85/96 vs 85/96, 2.35x tokens)">
  </a>
</p>
<p align="center">
  <sub><b>Honest Kill:</b> Checking tool calls in a fresh context (<code>wild-g1-fresh-kv-kill</code>) tied baseline 85/96 vs. 85/96 (+1/−1) at 2.35× tokens — proving why keeping the same context matters for schema verification.</sub>
</p>

---

## Where Another Run Teaches the Community Something

Open the **[Live Hub](https://zreich.github.io/localdyno/)** for five interactive chart views (**Pareto Frontier**, **Per-Benchmark Forest Plots + Diverging Flip Bars**, **Quantization `bpw` vs. KLD & Speed Curves**, **Stack Staircase**, and the **Cross-Model Transfer Map**). Click any empty **`+ test`** cell to copy the exact reproduction command for your hardware:

<p align="center">
  <a href="https://zreich.github.io/localdyno/">
    <img src="docs/assets/readme/transfer-map.png" width="760" alt="LocalDyno Cross-Model Transfer Heatmap and Visual Bounty Map">
  </a>
</p>

---

## Verify Something in 20 Minutes

Start with a 2-minute `--quick` viability screen (never pollutes the registry), then run a full paired reproduction or sweep and submit a gated PR:

```bash
# 1. Fast n<=4 viability screen (stamped SCREEN ONLY — NOT A RECEIPT):
localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --strategy wild-a6-ortho-triad --quick

# 2. Full paired reproduction -> PR-ready receipt.json (credit both GitHub & optional X handle):
localdyno lab reproduce \
  --endpoint http://127.0.0.1:8890/v1 \
  --domain science_mcq \
  --submitter-github yourhandle \
  --submitter-x @yourxhandle

# 3. Stack 2..4 verified strategies head-to-head against the incumbent Champion (held-out confirmation):
localdyno lab stack-sweep --endpoint http://127.0.0.1:8890/v1 --domain science_mcq --max-depth 3

# 4. Validate all 6 PR gates locally and open a PR:
localdyno submit --receipt local_runs/repro_*.json --check-only
localdyno submit --receipt local_runs/repro_*.json --open-pr
```

Want to contribute idle GPU time? Pass `--auto-crunch --crunch-idle-secs 60` to `localdyno serve` — it crunches prioritized untested bounties only while idle, yields immediately when live user traffic arrives, and bundles results into one batch PR (`localdyno submit --dir local_runs/crunch --open-pr`).

---

## Built for AI Coding Agents (Claude Code · Antigravity · Codex · OpenCode)

You don't need to hand-write YAML or JSON receipts. LocalDyno ships a zero-dependency pure-Rust stdio MCP server (`localdyno mcp`), global `--json` output across CLI commands, and machine-readable schemas (`/llms.txt`, `/schemas/strategy-v1.json`, `/schemas/receipt-v1.json`):

```bash
# Connect Claude Code in one command:
claude mcp add localdyno -- localdyno mcp --registry .

# Or print Antigravity / Cursor / Windsurf mcp_config.json + starter prompt:
localdyno agent-init
```

See [AGENTS.md](AGENTS.md) and [skills/localdyno/SKILL.md](skills/localdyno/SKILL.md) for the full agent playbook.

---

## Early Registry & Honest Status

LocalDyno is an **early open registry**. Seed entries come primarily from multi-rig Blackwell and DGX Spark runs by [@ZReich](https://github.com/ZReich) ([@Drain29](https://x.com/Drain29)) across three open-weight models — **reproducing any strategy on your own hardware or model is the single highest-value contribution right now.** Sweeps are confirmed on held-out items and corrected for multiple comparisons, and every PR runs through an automated 6-gate CI scorecard before merge.

---

## Docs, Attribution & License

- **Live Hub & Charts:** [zreich.github.io/localdyno](https://zreich.github.io/localdyno/)
- **Architecture, 5 Layers, 10 DAG Ops & Full CLI:** [docs/architecture.md](docs/architecture.md)
- **Scouted Community Repos & Test Queue:** [docs/community-radar.md](docs/community-radar.md)
- **Contributing & 6-Gate PR Process:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Security & Proxy Threat Model:** [SECURITY.md](SECURITY.md)
- **Community Credits & Prior Art:** [CREDITS.md](CREDITS.md)
- **License:** Code under [Apache-2.0](LICENSE).
