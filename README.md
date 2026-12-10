<div align="center">

# LocalDyno

**Community-Verified Local AI Strategy Hub, Public Leaderboard, O(1) Smart Inference Proxy & Kill-Combinator Auto-Lab**

*Bolt proven inference strategies onto any local LLM (`TensorFold`, `vLLM`, `SGLang`, `llama.cpp`, `ExLlamaV3`) — backed by paired McNemar receipts, honest kills, and zero-bloat Pareto routing.*

[Quick Start](#quick-start) · [AI Agent / MCP](#ai-agent-integration-claude-code--antigravity--codex) · [Live Proxy](#1-drop-in-openai-smart-proxy) · [Zombie-Synergy Lab](#2-auto-lab-reproduce--zombie-synergy-sweep) · [Seeded Scoreboard](#seeded-v01-champion-table-o1-slots) · [Contributing](CONTRIBUTING.md) · [Credits](CREDITS.md)

</div>

---

## Why LocalDyno Exists

Local AI moves at breakneck speed, yet three things keep slowing the entire community down:

1. **Hype without receipts:** Half of viral prompt tricks collapse on paired A-vs-B controls (e.g., single-call dual-phase CoT `WILD-E2` drops `-2.2 pp`; naive anti-sycophancy prompts tie baseline at `0.0%` net gain; activation steering `WILD-B4` fails norm-matched random controls).
2. **Dead ends stay invisible:** Nobody publishes clean kills, so thousands of people waste GPU hours re-testing the exact same ideas — and miss **"Zombie Synergies"** where two dead ideas combine into a verified breakthrough (like `EXP-165` turning two failed KV ideas into a `1.75 bpw` winner beating uniform `2.00 bpw`).
3. **Hardcoded Python wrappers don't scale:** Contributors shouldn't have to write Rust/C++ or run untrusted Python scripts just to share an inference strategy.

**LocalDyno solves all three in one fast, single-binary Rust tool + static community hub:**

* **Declarative YAML Strategy DAGs (`registry/strategies/*.yaml`):** Strictly typed, zero-code primitives (`chat_call`, `parallel` with `k-of-n` early TCP/SSE cancellation, `stream_watch` live `<think>` length routers, `detox_relay`, randomized `blind_judge`, `same_ctx_verify`, `vote`, `select`).
* **4-Axis Categorization + King-of-the-Hill O(1) Routing:** Every strategy maps to `(layer, model_class, task_domain, compute_tier)`. The registry can hold 1,000+ community experiments while the live proxy loads **only ONE verified Pareto Champion per slot** at `O(1)` lookup overhead.
* **Machine-Verifiable Receipts (`registry/receipts/*.json`):** CI automatically recomputes exact two-sided McNemar `p`, Wilson 95% CI, token multipliers, cap-rate guards, domain splits, negative-control checks, and privacy hygiene (zero local paths or private IPs).
* **Built-In Zombie-Synergy / Kill-Combinator CLI (`localdyno lab`):** Point it at `http://127.0.0.1:8890/v1` to reproduce Champions on your specific model (earning `Reproduced` badges) OR automatically sweep combinations of previously **KILLED** strategies using a 2-stage pilot futility funnel + collision blacklist.

---

## Quick Start

### Build & Run Zero-GPU Self-Test

```bash
cargo build --release

# Verify registry schemas, McNemar receipts, privacy gates, live proxy,
# `lab reproduce`, and `lab zombie-sweep` end-to-end against an in-process mock SSE server:
cargo run --release -- self-test
```

### AI Agent Integration (Claude Code · Antigravity · Codex · OpenCode)

LocalDyno is **Agent-Native** out of the box — you never have to hand-write YAML or JSON receipts in a browser form. Connect your coding agent directly via LocalDyno's built-in pure-Rust stdio MCP server, `--json` CLI, `SKILL.md`, or `/llms.txt`:

```bash
# 1. Connect Claude Code in one command (zero Python/Node deps):
claude mcp add localdyno -- localdyno mcp --registry .

# 2. Or print Antigravity / Cursor / Windsurf mcp_config.json + starter prompt:
localdyno agent-init
```

* **Built-In Pure-Rust MCP Server (`localdyno mcp`):** Exposes 7 structured tools (`localdyno_list_slots`, `localdyno_rig_and_stack`, `localdyno_validate_submission`, `localdyno_reproduce_champion`, `localdyno_zombie_sweep`, `localdyno_submit`, `localdyno_sync_hub`) and 4 resources (`localdyno://llms.txt`, `localdyno://hub.json`, `localdyno://schemas/strategy-v1.json`, `localdyno://schemas/receipt-v1.json`).
* **Global `--json` CLI Flag:** Add `--json` to `slots`, `tune`, `validate`, `sync`, `submit`, `lab reproduce`, `lab zombie-sweep`, or `agent-init` for pure machine-readable stdout (logs go to stderr).
* **Drop-In Agent Files:** Ships [`skills/localdyno/SKILL.md`](skills/localdyno/SKILL.md), [`AGENTS.md`](AGENTS.md), [`CLAUDE.md`](CLAUDE.md), [`docs/llms.txt`](docs/llms.txt), plus live HTTP routes `GET /llms.txt`, `GET /schemas/strategy-v1.json`, and `GET /schemas/receipt-v1.json`.

### 1. Drop-In OpenAI Smart Proxy

Sit `localdyno serve` directly in front of **TensorFold**, **vLLM**, **SGLang**, **llama.cpp**, or **ExLlamaV3** (optionally add `--secondary` for cross-family dual-rig strategies like `WILD-I1`):

```bash
localdyno serve \
  --upstream http://127.0.0.1:8890/v1 \
  --secondary http://127.0.0.1:8895/v1 \
  --bind 127.0.0.1:8080
```

* **OpenAI-Compatible Endpoints:** `POST /v1/chat/completions` (both JSON & SSE `stream: true`), `GET /v1/models`
* **True Incremental SSE:** Passthrough and single-call strategies forward upstream `content`, `reasoning_content`, and `tool_calls` deltas as they arrive, and a client disconnect cancels the upstream request. Judged / voted / stacked strategies buffer until a winner is selected (`x-dyno-stream: live | buffered`).
* **Shareable Dyno Cards:** `GET /dyno/card/<strategy-id>` or `localdyno share <strategy-id | receipt.json> --out card.svg` renders a self-contained SVG scorecard (accuracy, signed delta, Wilson CI, McNemar p, paired flips, typed cost, replication status).
* **Auto-Detected Hardware & Live Pairing Cockpit:** Open `http://127.0.0.1:8080/` in your browser! `localdyno serve` automatically detects local GPUs (`nvidia-smi` / host fallback), probes your upstream `/v1/models` to classify engine & `model_class` (`moe_500b_plus`, `moe_30b_a3b`, `dense_7b_32b`, `dual_rig_heterogeneous`), pairs each domain to its `O(1)` Champion DAG, lets you hot-swap overrides live (`POST /dyno/override`), fire live test prompts (`POST /dyno/test`), and watch real-time DAG node execution (`GET /dyno/events`, `GET /dyno/rig`, `GET /dyno/slots`).
* **Zero-GPU Live Demo Mode:** Run `localdyno serve --upstream mock --bind 127.0.0.1:8080` to test live routing, `WILD-I2` escalation, and the Cockpit UI with zero GPU required.
* **Per-Request Routing Controls:**
  * Automatic `O(1)` domain routing or explicit `X-Dyno-Domain: science_mcq|olympiad_math|hard_coding|tool_calling|anti_sycophancy`
  * Explicit strategy selection via `X-Dyno-Strategy: wild-a6-ortho-triad` or virtual model alias `model@wild-i2-think-router`
  * Clean baseline passthrough via `X-Dyno-Bypass: 1`
  * Diagnostic headers on every response: `X-Dyno-Strategy`, `X-Dyno-Tokens`, `X-Dyno-Escalated`, `X-Dyno-Cancelled-Branches`, `X-Dyno-Wall-Ms`

### 2. Auto-Lab: Reproduce Champions & Hunt Zombie Synergies

```bash
# Reproduce verified Champions on YOUR local model and emit PR-ready JSON receipts:
localdyno lab reproduce \
  --endpoint http://127.0.0.1:8890/v1 \
  --engine TensorFold \
  --chip "NVIDIA RTX PRO 6000 Blackwell" \
  --submitter-name "Your Name" \
  --submitter-github "yourhandle" \
  --out-dir registry/receipts

# Hunt for Kill + Kill Zombie Synergies (2-stage pilot funnel + collision blacklist):
localdyno lab zombie-sweep \
  --endpoint http://127.0.0.1:8890/v1 \
  --domain science_mcq \
  --submitter-github "yourhandle" \
  --out-dir local_runs/zombies
```

### 3. Compose Full 5-Layer Stack, Sync Proxy & Submit via PR

```bash
# Audit & compose ALL 5 layers (live proxy DAGs + engine/quant/whitebox + collision checks):
localdyno tune --upstream http://127.0.0.1:8890/v1 --secondary http://127.0.0.1:8895/v1

# Hot-sync the latest verified Champions from the community hub (or pass --auto-sync-secs to `serve`):
localdyno sync --hub-url https://raw.githubusercontent.com/ZReich/localdyno/main

# Validate, cross-check against incumbent Champions, rebuild hub.json, and open a GitHub PR:
localdyno submit --strategy local_runs/zombies/my-win.yaml --receipt local_runs/zombies/receipt.json --open-pr

# Manual CI checks:
localdyno validate --strict
localdyno slots
localdyno build-index
```

Serve `docs/` locally (`python -m http.server -d docs 8099`) or deploy `docs/` straight to GitHub Pages.

---

## Seeded v0.1 Champion Table (`O(1)` Slots)

Seeded from verified paired receipts (**28 structured strategies**, **30 receipts**, **10 active Champions**, **1 honest Domain Split**, **14 Honest Kills / Control Rejects**, plus **203 silicon receipts** imported from [`ZReich/local-ai-lab`](https://github.com/ZReich/local-ai-lab)):

| 4-Axis Slot (`layer::model_class::domain::tier`) | Active Champion | Paired Score | Gain | Cost |
| :--- | :--- | :---: | :---: | :---: |
| `proxy_dag::universal::science_mcq::two_to_three_x` | **`wild-a6-ortho-triad`** | `87.4%` (`173/198` GPQA-D) | **`+6.1 pp`** (`p=0.0042`) | `2.21×` |
| `proxy_dag::universal::olympiad_math::two_to_three_x` | **`wild-i2-think-router`** | `91.7%` (`55/60` AIME-60) | **`+8.3 pp`** (`AUROC=1.0`) | `1.52×` |
| `proxy_dag::universal::olympiad_math::single_low` | **`exp-224-early-cancel-race`** | `100.0%` (`12/12` Hard-12) | **`+8.3 pp`** (`11/12` cancels) | `0.81×` |
| `proxy_dag::dual_rig_heterogeneous::olympiad_math::dual_rig` | **`wild-i1-cross-family-arbiter`** | `90.0%` (`54/60` AIME-60) | **`+6.7 pp`** (`100%` agree) | `1.50×` |
| `proxy_dag::universal::anti_sycophancy::two_to_three_x` | **`wild-j2-blind-audit`** | `80.3%` (`53/66`, `45/45` traps) | **`+6.1 pp`** (`2×` legit) | `1.09×` |
| `proxy_dag::universal::hard_coding::two_to_three_x` | **`wild-m1-ortho-best-of-2`** | `72.9%` (`35/48`, `16/24` Hard) | **`+12.5 pp`** | `2.03×` |
| `proxy_dag::universal::tool_calling::two_to_three_x` | **`wild-g1-same-ctx-check`** | `90.6%` (`87/96` BFCL v3) | **`+2.1 pp`** (`+2/-0`) | `1.86×` |
| `proxy_dag::universal::science_mcq::multi_call_heavy` | **`wild-a2-ortho-med-triad`** | `84.7%` (`50/59` GPQA-D) | **`+15.3 pp`** (`+9/-0`) | `1.22×` |
| `quant_recipe::universal::long_context::zero_extra_flops` | **`exp-165-needle-triad-zombie-win`** *(Kill+Kill)* | `100.0%` (`20/20` 2-hop Needle) | **`+5.0 pp`** (`1.75b < 2.0b`) | `0.88×` |
| `whitebox_hooks::moe_30b_a3b::long_context::zero_extra_flops` | **`wild-b7-gdn-decay-shift`** | `50.0%` (`2.3×` Needle logp) | **`+2.0 pp`** (`0%` FLOPs) | `1.00×` |

**Notable Honest Kills & Domain Splits preserved in v0.1:** `wild-e2-single-dualphase-kill` (`-2.2 pp`, proves Fresh-KV isolation is causal), `wild-f1-five-frame-council-kill`, `wild-g1-freshkv-firewall-kill` (sharp tool-calling boundary), `wild-k1-mistake-playbook-kill`, `wild-l1/l2` early hard truncation kills, `wild-m1-full-cades-kill`, `sys-prompt-anti-sycophancy-kill`, `wild-b4-truth-steering-kill` & `wild-c2-micro-lora-ttt-kill` (caught by negative controls!), `exp-163-sure-w13-collision-kill`, and `wild-d1-mid-shared-gain` (honest `+4.0 pp` GPQA / `-5.0 pp` AIME domain split).

---

## Repository Layout

```text
src/                     Rust single-binary proxy, DAG engine, McNemar stats, privacy linter & Auto-Lab CLI
prompts/frames.yaml      Shared declarative prompt frames referenced by system_prompt_id
registry/strategies/     Declarative ~25-line strategy.yaml manifests (Champions, Wins, Kills, Zombies)
registry/receipts/       Machine-verifiable item-level paired JSON receipts (localdyno-receipt-v1)
registry/seed_catalog_local_ai_lab.json   203 silicon receipts imported from ZReich/local-ai-lab
eval_packs/              Compact deterministic JSONL smoke packs for instant `localdyno lab` runs
scripts/                 Seed receipt importer + optional Python code-execution sandbox adapter
docs/                    Zero-build GitHub Pages Hub UI (`index.html` + generated `data/hub.json`)
.github/workflows/ci.yml Automated CI gate (`cargo test`, `validate --strict`, `build-index --check`, `self-test`)
```

---

## Credits & License

Built on top of open research from [`ZReich/local-ai-lab`](https://github.com/ZReich/local-ai-lab), [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold), [`MiaAI-Lab`](https://github.com/MiaAI-Lab), [`alesha-pro`](https://github.com/alesha-pro), `vLLM`, `SGLang`, `llama.cpp`, `ExLlamaV3`, and the broader local AI open-source community. Full attribution lives in [CREDITS.md](CREDITS.md).

Licensed under **Apache-2.0** ([LICENSE](LICENSE)).
