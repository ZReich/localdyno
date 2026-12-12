<div align="center">
  <img src="docs/assets/logo.png" width="104" alt="LocalDyno" />
  <h1>LocalDyno</h1>
  <p>
    <strong>Open-Source Local AI Inference Shim, 4-Stage Chained Pipeline &amp; Receipts-First Strategy Registry</strong>
  </p>
  <p>
    Drop one fast Rust binary in front of TensorFold, vLLM, SGLang, llama.cpp, or ExLlamaV3.<br/>
    <b>Zero app rewrites · Zero engine forks · Zero weight changes.</b>
  </p>

  <p>
    <a href="https://zreich.github.io/localdyno/"><img src="https://img.shields.io/badge/LIVE%20INTERACTIVE%20HUB-Open%20Cockpit-10B981?style=for-the-badge&logo=vercel&logoColor=white" alt="Open Live Hub UI"></a>
    <a href="https://github.com/ZReich/localdyno/actions"><img src="https://img.shields.io/github/actions/workflow/status/ZReich/localdyno/ci.yml?branch=main&style=for-the-badge&label=CI%20%2B%206%20GATES&color=111827" alt="LocalDyno CI"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-1F2937?style=for-the-badge" alt="Apache-2.0"></a>
  </p>

  <p>
    <a href="https://zreich.github.io/localdyno/"><b>Live Hub UI</b></a> ·
    <a href="#the-4-stage-rust-shim">4-Stage Shim</a> ·
    <a href="#live-compiled-shim-certification-receipt-191">Live Silicon Proof</a> ·
    <a href="#execution-maturity-model">Maturity Levels</a> ·
    <a href="#benchmarks-by-provenance-tier">Benchmarks</a> ·
    <a href="#hand-it-to-your-agent-15-tool-mcp">Agent &amp; MCP</a> ·
    <a href="#56-honest-kills--zombie-synergies">Honest Kills</a> ·
    <a href="#run-it">Quickstart</a> ·
    <a href="#contribute">Contribute</a>
  </p>
</div>

---

> **Registry Snapshot — December 12, 2026**
> **141 strategies** (129 proxy-executable YAML DAGs) · **207 paired receipts** (`197` item-verified covering `12,471` raw items + `10` legacy summaries covering `668` items = **`13,139` paired comparisons · `106.0M` verified tokens**) · **80 Verified Wins** · **56 aggregate kills** (`40` honest kills, `14` negative-control rejections, `2` saturated) · **8 Zombie Synergy experiments** (`6` verified wins, `1` inconclusive, `1` kill) · **25 active Champions across 36 slots** · **4 Frontier Labs** (`Z.AI`, `Alibaba`, `Thinking Machines`, `DeepSeek`).
>
> Every headline number below traces to a JSON receipt in [`registry/receipts/`](registry/receipts). CI recomputes exact two-sided McNemar `p` and Wilson 95% intervals directly from raw item outcomes (`149/207` receipts also carry full per-item wall-clock timings). Spot a discrepancy? Open a [dispute](.github/ISSUE_TEMPLATE/dispute.yml).

---

## The 4-Stage Rust Shim

Every local AI setup has two halves: your apps/agents sending OpenAI requests, and your local engine running weights on GPU. **LocalDyno** sits cleanly between them as a single compiled Rust binary (`~0.2ms` CPU overhead).

<p align="center">
  <img src="docs/assets/readme/shim_architecture_dark.svg" width="100%" alt="LocalDyno 4-Stage Chained Rust Shim Architecture">
</p>

Point your app or coding agent at **`http://127.0.0.1:8080/v1`** instead of your raw engine port.

- **Zero-XML Real-Traffic Routing (`--chain`):** A `<0.5ms` workload + served-model-family router classifies live traffic (`plain_chat`, `tool_dispatch`, `tabular`, `sql`, `long_doc`, `source_edit`, `dp`, `mcq`, `math`), preserves multi-turn `role: "tool"` / agent conversation history automatically, and activates only orthogonal primitives proven on that workload.
- **Native Rust Engines Built Straight Into the Proxy:**
  - **Stage 1 (Pre-Prompt Layout):** `WILD-Z93` Smith's-Rule KV prefix stabilization + `WILD-Z17d/Z19` verbatim 2-hop block indexing (cuts 10KB–120KB prompt input without lossy summarization).
  - **Stage 2 (State & Data Profiling):** Session-isolated `WILD-Z65` Intent Git + `WILD-Z72` Bitemporal Ledger + `WILD-Z92` `0ms` Phantom Dependency Cache + `WILD-Z43b` RFC-4180 CSV/Markdown X-Ray + `WILD-Z71` SQL `CREATE TABLE` DDL grain profiler.
  - **Stage 3 (Decode & Strategy DAGs):** `WILD-Z82` Drafter Dialect + `WILD-Z57b` Carbon-Paper AST span edits + 11 safe declarative YAML DAG ops (`parallel`, `blind_judge`, `vote`, `stream_watch`, `detox_relay`, `sandbox_exec`, etc.) with live SSE streaming (`x-dyno-stream: live`) and exact `extra` field passthrough (`chat_template_kwargs`, `response_format`, `stop`, `top_k`).
  - **Stage 4 (Post-GPU Verification & Compilers):** `WILD-Z22b` fail-closed OpenAI `tools[]` JSON Schema Firewall (mechanical repairs + refusal preservation + 1-shot bounded retry + fail-closed `blocked_invalid` strip) + opt-in `WILD-Z89` Asymptote Exchange (`X-Dyno-Compiler: z89`) lowering JSON Recurrence-IR to exact `O(N log N)` / `O(N log^2 N)` Python kernels + `WILD-Z71` SQLite fanout guard.
- **Multi-Rig Cluster Ready (`--rig`):** Connect 1 to `N` local rigs (`server1`, `spark-1`, `spark-2`, ...). Requests automatically route by model name or explicit `X-Dyno-Rig: <label>`.
- **Instant A/B Proof:** Send `X-Dyno-Bypass: 1` on any request to compare raw stock output directly against the shimmed response.
- **Lifetime Token Odometer (`/dyno/odometer`):** Persists locally in `~/.localdyno/token_odometer.json`, cleanly separating **measured counters** (`prompt_tokens_trimmed`, `avoided_upstream_calls`, `expanded_output_bytes`) from **estimated cache reuse** (`estimated_prefix_tokens_reused`).

---

## Live Compiled Shim Certification (`Receipt #191`)

Before publishing new runtime mechanisms, we certify the compiled Rust binary end-to-end over real HTTP against a live GPU engine — **Stock Model (`X-Dyno-Bypass: 1`) vs. Compiled `localdyno serve --chain`** on identical tasks.

<p align="center">
  <img src="docs/assets/readme/chart5_live_chained_shim.svg" width="100%" alt="Live 48-Task Full-Stack Chained Shim Certification on DeepSeek-V4.1-Flash">
</p>

| Suite (12 paired tasks each) | Trigger Mode | Stock Accuracy | Shimmed Accuracy | Real GPU Wall Time | Token Impact & Honest Note |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **S1 · `Z22b` Tool Schema Firewall** | Zero-XML (`tools[]`) | 12/12 | **12/12** | `11.5s → 9.5s` | 4/4 security refusals preserved, zero schema drift |
| **S2 · `Z43b` Dirty CSV + `Z71` SQL DDL** | Zero-XML (auto-detect) | 12/12 | **12/12** | `16.3s → 22.7s` | Zero regressions; `+6.4s` wall traded for injected schema/DDL telemetry |
| **S3 · `Z17d/Z19` 2-Hop LongDoc** | Zero-XML (auto-detect) | 12/12 | **12/12** | `3.8s → 3.4s` | **`20.47×` fewer prompt tokens** (`38.2K → 1.9K`) via ~300µs verbatim slice |
| **S4 · `Z89` Asymptote Exchange DP** | Opt-in (`X-Dyno-Compiler: z89`) | 6/12 (50%) | **12/12 (100%)** | **`55.8s → 4.8s`** (`11.6×`) | **`+50.0pp` (`+6/−0`), `20.04×` fewer gen tokens** across all 4 DP families |
| **Total (`n = 48`, `DeepSeek-V4.1-Flash`)** | Live HTTP Proxy | 42/48 (87.5%) | **48/48 (100.0%)** | **`87.3s → 40.5s` (`2.16×`)** | **`+12.5pp` (`+6/−0`, `p = 0.031`) · `3.09×` fewer prompt tok · `2.14×` fewer gen tok** |

> **Honest Scope Disclosure:** Suites `S1–S3` ran with zero custom headers on saturated `12/12` stock tasks (proving zero regressions and `20.47×` prompt compression on `S3`, with `+6.4s` wall overhead on `S2`). All `+6/−0` accuracy gains and the primary wall speedup came from the opt-in `S4` (`X-Dyno-Compiler: z89`) arm. Receipt: [`localdyno_chain_v1_live48_deepseek_v41_flash.json`](registry/receipts/localdyno_chain_v1_live48_deepseek_v41_flash.json).

---

## Execution Maturity Model

Not every verified research strategy in the registry has the same runtime status. We separate all **141 strategies** cleanly across **5 maturity levels** so you always know what runs natively in Rust today vs. what is still a research-stage blueprint:

| Maturity Level | What It Means | Count / Examples |
| :--- | :--- | :--- |
| **1 · Research Verified** | Paired A-vs-B JSON receipt passes all 6 CI gates (exact McNemar `p`, Wilson CI, negative-control & privacy checks). | **80 Verified Wins** (+ **56 aggregate kills** archived) |
| **2 · YAML DAG Executable** | Runs directly inside `localdyno serve` via 11 safe declarative YAML ops — no untrusted scripts. | **129 / 141** strategies (`proxy_dag` & `sampling`) |
| **3 · Native Rust Implemented** | Compiled `<1ms` Rust engine wired into `--chain` with deterministic unit/integration tests. | `Z93`, `Z17d/Z19`, `Z43b`, `Z71`, `Z65`, `Z72`, `Z92`, `Z82`, `Z57b`, `Z22b`, `Z89` |
| **4 · Live Proxy Certified** | End-to-end paired receipt collected through the compiled HTTP `localdyno serve --chain` binary against live silicon. | **Receipt #191** (`48/48` vs `42/48`, `2.16×` faster wall) |
| **5 · Cross-Model Reproduced** | Independent paired receipts on models from **3 or 4 unrelated frontier labs**. | **`Z41`** (4 labs), **`Z45`** (3 labs), **`Z17d` / `Z19` / `OMEGA` / `Z16b` / `Z28a` / `Z29b` / `Z18c`** (3–4 labs) |

*Note on Engine Speed Climbs:* CUDA/Zig kernels, `sm_120`/`sm_121` tuning, and model-specific quantizers belong in your upstream engine (`TensorFold`, `vLLM`, `llama.cpp`, `ExLlamaV3`) — they make the engine faster underneath while LocalDyno stacks universal inference gains on top.

---

## How to Read the Numbers

| Arm | What It Is | What It Is Not |
| :--- | :--- | :--- |
| **Official lab card** *(hatched)* | Published lab score: full BF16 precision, 32K–64K thinking budgets, often multi-draw. Reference ceiling only. | Not measured locally; different protocol and hardware. |
| **Local fast baseline** *(gray)* | Same model as run locally: quantized (`EXL3`, `FP8`, `NVFP4`), single call, `low` reasoning effort (concise `wild-y1` format on math/science). | Not the model's unconstrained BF16 ceiling. |
| **LocalDyno shim** *(emerald/blue)* | Exact same quantized weights + `low`-effort calls, orchestrated by declarative YAML DAGs or native Rust stages. | Not free on reasoning tasks — exact token and wall multipliers are shown in every row. |

---

## Benchmarks by Provenance Tier

We keep **public benchmarks**, **custom real-model stress suites**, **live proxy certifications**, and **systems benchmarks** strictly separated.

### Tier 1 — Public Benchmarks (`AIME-60`, `GPQA-Diamond`, `LiveCodeBench`)

#### 1A · Olympiad Math: Full AIME-60 (2024 + 2025) Across 4 Labs

<p align="center">
  <img src="docs/assets/readme/chart1_aime60_math.png" width="100%" alt="AIME-60 across frontier labs: official lab card vs local fast baseline vs LocalDyno strategies">
</p>

| Model (quant, hardware) | Local Fast Baseline | `WILD-OMEGA` (3-Frame Triad) | `WILD-Z29b` (Adaptive High-Omega Champion) |
| :--- | ---: | :--- | :--- |
| **Z.AI `GLM-5.3-Flash`** (`EXL3-4bpw`, 2× RTX PRO 6000) | 60.0% (36/60) | **80.0%** (48/60), `+15/−3`, `p=0.0075`, `3.0×` wall | **90.0%** (54/60), `+19/−1`, `p=0.00004`, `7.2×` wall |
| **Alibaba `Qwen4-35B-A3B`** (`FP8`, DGX Spark) | 61.7% (37/60) | **76.7%** (46/60), `+9/−0`, `p=0.0039`, `2.0×` wall | pending community repro |
| **Thinking Machines `Inkling-2-Mini`** (`NVFP4`, RTX PRO 6000) | 83.3% (50/60) | 86.7% (52/60), `+3/−1`, `p=0.63`, `1.65×` wall | **90.0%** (54/60), `+4/−0`, `p=0.125`, `3.3×` wall |
| **DeepSeek `DeepSeek-V4.1-Flash`** (`EXL3`, 2× RTX PRO 6000) | 90.0% (54/60) | 91.7% (55/60), `+2/−1`, `1.53×` wall | **95.0%** (57/60), `+3/−0`, `2.27×` wall |

*Honest note:* On high-baseline models (`Inkling` 83.3%, `DeepSeek` 90.0%), `+4/−0` and `+3/−0` over `n = 60` move cleanly in the positive direction with zero regressions but do not clear `p < 0.05` on a single 60-item draw.

Receipts: [`z29b glm`](registry/receipts/wild_z29b_adaptive_high_omega_duel_aime60_glm53.json) · [`z29b deepseek`](registry/receipts/repro_wild_z29b_aime60_deepseek_v41_flash.json) · [`z29b inkling`](registry/receipts/repro_wild_z29b_aime60_inkling2_mini.json) · [`omega glm`](registry/receipts/repro_wild_omega_aime60_wave65_glm53.json) · [`omega qwen`](registry/receipts/repro_wild_omega_aime60_qwen4_35b.json) · [`omega deepseek`](registry/receipts/repro_wild_omega_aime60_deepseek_v41_flash.json) · [`omega inkling`](registry/receipts/repro_wild_omega_aime60_inkling2_mini.json)

#### 1B · Graduate Science: GPQA-Diamond Across 4 Labs

<p align="center">
  <img src="docs/assets/readme/chart2_gpqa_intelligence.png" width="100%" alt="Unseen GPQA-Diamond across frontier labs: official lab card vs local baseline vs LocalDyno strategies">
</p>

| Model (items) | Local Fast Baseline | Lightweight Strategy | Top Champion Strategy |
| :--- | ---: | :--- | :--- |
| **`GLM-5.3-Flash`** (`n = 100`) | 67.0% *(verbose stock: 54.0%)* | `Z16b`: **78.0%** (`+16/−5`, `p=0.027`, `1.4×` wall) | `Z28a`: **83.0%** (`+18/−2`, `p=0.0004`, `8.9×` wall) |
| **`Qwen4-35B-A3B`** (`n = 60`) | 55.0% (33/60) | `Z16b`: **68.3%** (`+10/−2`, `p=0.039`, `1.6×` wall) | `Z28a`: **71.7%** (`+10/−0`, `p=0.002`, `5.0×` wall) |
| **`Inkling-2-Mini`** (`n = 100`) | 76.0% | `Z16b`: 80.0% (`+9/−5`, `p=0.42`, `1.7×` wall) | `Z28a`: 82.0% (`+10/−4`, `p=0.18`, `4.7×` wall) |
| **`DeepSeek-V4.1-Flash`** (`n = 120`) | 65.0% (78/120) | — | **`Z106` Science Escrow**: **83.3%** (`100/120`, `+22/−0`, `p=4.8e-7`, `3.34×` wall, `5.27×` tok)* |

*\*Disclosure on `Z106`:* Escalates from a concise probe to a 3-way heavy vote only on length/parse uncertainty (`+22/−0` on `n = 120`). Because part of the 120-item pool overlaps earlier `Z94` development items, treat `Z106` as a strong `max-iq` candidate awaiting fresh unseen prospective confirmation.

Receipts: [`z106 deepseek`](registry/receipts/wild_z106_science_escrow_gpqa120_deepseek_v41_flash.json) · [`z28a glm`](registry/receipts/wild_z28a_adaptive_high_duel_gpqa100_glm53.json) · [`z16b glm`](registry/receipts/repro_wild_z16b_gpqa100_wave66_glm53.json) · [`z28a qwen`](registry/receipts/repro_wild_z28a_gpqa60_qwen4_35b.json) · [`z28a inkling`](registry/receipts/repro_wild_z28a_gpqa100_inkling2_mini.json)

#### 1C · Public Competitive Coding (`LiveCodeBench`)

- **LiveCodeBench Hard-32 (`WILD-Z18c`):** `GLM-5.3-Flash` `59.4% → 84.4%` (`+8/−0`, `p = 0.0078`, `1.85×` wall; repro `78.1%`, `+6/−0`). On `Inkling-2-Mini` (26.4B), the same stack reaches `56.2%` (`+1/−0`) — showing that orchestration unlocks latent reasoning already in the weights, while hard algorithmic coding still benefits heavily from larger models.
- **Zero-Test LiveCodeBench-60 (`WILD-Z38b`):** `GLM-5.3-Flash` `46.7% → 60.0%` (`+10/−2`, `p = 0.039`, `3.3×` wall).

---

### Tier 2 — Custom Real-Model Stress Suites (Long Context, Monorepos, Agents, Dirty Data)

Apart from `AIME`, `GPQA`, and `LiveCodeBench`, the suites below are reproducible stress benchmarks created for this project and paired against strong default baselines.

<p align="center">
  <img src="docs/assets/readme/chart3_triple_lab_longctx_120k.png" width="100%" alt="Long-context retrieval across frontier labs at 12K and 120K tokens">
</p>

<p align="center">
  <img src="docs/assets/readme/chart4_localdyno_fullstack_impact.png" width="100%" alt="Paired before and after results on coding, formal verification, blind audit, dirty data and monorepo tasks">
</p>

| Strategy & Stress Suite | Labs Tested | Baseline → Shimmed | Paired Flips | Wall / Token Cost |
| :--- | :--- | :--- | :--- | :--- |
| **`WILD-Z41`** · 2-hop relational join over messy prose (`n=30`) | **4 Labs** (GLM, Inkling, Qwen, DeepSeek) | GLM `3.3%→96.7%` · Inkling `0%→100%` · Qwen `83.3%→100%` · DeepSeek `63.3%→100%` | `+28/−0`, `+30/−0`, `+5/−0`, `+11/−0` | **`1.35×–1.95×` faster** |
| **`WILD-Z45`** · 149-file monorepo dynamic dispatch (`n=36`) | **3 Labs** (GLM, Inkling, DeepSeek) | Static AST `25.0%` → **`100.0%`** on all 3 labs | **`+27/−0`** on all 3 labs (`p=1.5e-8`) | **`1.1×–1.8×` faster**, 0 extra LLM calls |
| **`WILD-Z17d` / `Z19`** · 12K–120K doc retrieval on 32K models | **3 Labs** (GLM, Qwen, Inkling) | 120K: `0%→68.8%` (Qwen), `0%→81.2%` (Inkling), `100%` (GLM); 2-hop Inkling `30%→90%` | `+13/−0` to `+25/−1` | **`2.5×–2.8×` faster** (12K) |
| **`WILD-Z100`** · Lazy Materialization of huge tool outputs (`n=60`) | `Inkling-2-Mini` | `20.0%` (12/60) → **`100.0%` (60/60)** | **`+48/−0`** | **`3.70×` faster** · `0.40×` tokens |
| **`WILD-Z97`** · Commit Receipt idempotent retries (`n=60`) | `Inkling-2-Mini` | `25.0%` (15/60) → **`91.7%` (55/60)** (`0` dup side effects) | **`+45/−5`** | **`2.63×` faster** · `0.49×` tokens |
| **`WILD-Z101`** · Type-Ripple signature propagation (`n=48`) | `DeepSeek-V4.1-Flash` | `97.9%` (47/48) → **`100.0%` (48/48)** | `+1/−0` (lossless efficiency win) | **`1.49×` faster** · `0.37×` tokens |
| **`WILD-Z113` / `Z114`** · Delegation Intersection & Budget Ledger | `Inkling` (`n=60`) / `DeepSeek` (`n=80`) | `100%→100%` (`60/60` & `80/80`) | Lossless invariant enforcement | **`2.8×–3.1×` faster** · `0.26×–0.34×` tok |
| **`WILD-Z43c`** · Dirty multi-table CSV analytics (`n=48`) | `GLM-5.3-Flash` | `2.1%` → **`85.4%`** | `+40/−0` (`p=1.8e-12`) | `2.8×` slower |
| **`WILD-Z39`** · Blind cross-doc contradiction (`n=40`) | `GLM-5.3-Flash` | `52.5%` → **`95.0%`** | `+18/−1` (`p=0.00008`) | **`4.76×` faster** · `0.17×` tokens |
| **`WILD-Z35b`** · Open-SAT formal verification (`n=60`) | `GLM-5.3-Flash` | CoT `88.3%` → **`98.3%`** | `+6/−0` (`p=0.031`) | `3.1×` slower |

Receipts: [`z41 all 4`](registry/receipts/repro_wild_z41_2hop_relational_messy30_deepseek_v41_flash.json) · [`z45 deepseek`](registry/receipts/repro_wild_z45_runtime_trace36_deepseek_v41_flash.json) · [`z100`](registry/receipts/wild_z100_lazy60_inkling2_mini.json) · [`z97`](registry/receipts/wild_z97_commit60_inkling2_mini.json) · [`z101`](registry/receipts/wild_z101_typeripple48_deepseek_v41_flash.json) · [`z113`](registry/receipts/wild_z113_deleg60_inkling2_mini.json) · [`z114`](registry/receipts/wild_z114_budget80_deepseek_v41_flash.json) · [`z43c`](registry/receipts/wild_z43c_xray_dual48_glm53.json) · [`z39`](registry/receipts/wild_z39_blind_contradiction40_glm53.json)

### Tier 4 — Systems & Prefix Thermodynamics

- **`WILD-Z93` Prefix Thermodynamics (`n = 360`, `DeepSeek-V4.1-Flash`):** Reordering immutable vs. volatile prompt blocks by Smith's Rule (`p / Δ`) kept accuracy at **`360/360` (100%)** while cutting total tokens to **`0.21×`** and running **`3.85×` faster wall time** (`0.26×`). Wired natively into Stage 1 of `--chain`. Receipt: [`wild_z93_prefix_thermodynamics360_deepseek_v41_flash.json`](registry/receipts/wild_z93_prefix_thermodynamics360_deepseek_v41_flash.json).

---

## What It Costs (The Clean Compute Split)

| Strategy Class | Typical Gain | Wall Time vs. Baseline | Goal Profile Gate |
| :--- | :--- | ---: | :--- |
| **Think More** (`OMEGA`, `Z29b`, `Z16b`, `Z28a`, `Z106`, `Z18c`) | `+4` to `+30 pts` | `1.4×` to `8.9×` slower | Unlocked by `balanced` (mid) & `max-iq` (heavy) |
| **Read Less / Verify Mechanically** (`Z93`, `Z17d/Z19`, `Z39`, `Z41`, `Z45`, `Z89`, `Z100`, `Z113`, `Z114`) | `+12` to `+100 pts` *(or lossless)* | **`1.4×` to `11.6×` FASTER** | Always eligible — including `fast-agent` (`≤1.25×` wall cap) |

---

## 56 Honest Kills & Zombie Synergies

Dead ends are published with the **exact same visibility and contributor credit** as wins so the community stops re-burning GPU hours on traps:

| Killed Idea | Receipt-Verified Outcome |
| :--- | :--- |
| Unsolicited LLM probing before a SWE patch | `−50 pts` at `6.5×` tokens |
| One-shot unguarded Python constraint solver | `−52 pts` on GLM, `−36 pts` on Qwen |
| Always-verify pass on security tool DAGs | Overrode `23` correct security refusals across 2 labs |
| Generic multi-branch pooling (`Z91`) | Degraded strong branches (`honest_kill`) |
| Unconditional prompt inversion (`Z94`) | Failed without decorrelation (`honest_kill`) |
| Semantic wrapper over fresh tool schemas (`Z103`) | Unnecessary overhead (`honest_kill`) |
| Complex test-order scheduler (`Z104`) / global shadow-price scheduler (`Z115`) | Capped at `1.04×` Amdahl / beat by simple queue dispatch |
| Blind one-pass document REPL on long context | `−35 pts` (`+0/−14`) |

**Zombie Synergies (`8` experiments → `6` Verified Wins, `1` inconclusive, `1` kill):** Kills are not the end of an idea. Six pairs of killed or weak solo mechanisms flipped into verified wins once composed — and `localdyno lab zombie-sweep` hunts for new pairs automatically.

---

## Hand It to Your Agent (15-Tool MCP)

LocalDyno is built **Agent-First** for **Claude Code, OMP (Oh My Pi), Pi, Antigravity, Codex, Cursor, Windsurf, and OpenCode**. It ships with [`docs/llms.txt`](docs/llms.txt), an installable skill ([`skills/localdyno/SKILL.md`](skills/localdyno/SKILL.md)), global `--json` CLI output, and a **15-tool zero-dependency Rust MCP server**:

```bash
localdyno mcp --registry .
```

| Capability | MCP Tool / Command | What Your Agent Can Drive Automatically |
| :--- | :--- | :--- |
| **Import Past Research** | `localdyno_import_repo` | Scans your folder or GitHub repo on first connect, deduplicates against Champions, and sorts work into Universal Strategies, Honest Kills, and Upstream Engine Speed Climbs. |
| **4-Stage Pipeline Primitives** | `localdyno_pipeline_session` | Calls deterministic Rust `Z93`, `Z65`, `Z72`, `Z92`, `Z57b`, `Z89`, `Z71` engines directly over MCP. |
| **Auto-Tune Multi-Rig Stack** | `localdyno_rig_and_stack` | Inspects 1 to `N` connected rigs (`--rig`), auto-detects hardware/models, and builds a conflict-free 5-layer stack. |
| **Reproduce & Bounty Crunch** | `localdyno_reproduce_champion` · `localdyno_crunch_bounties` | Runs paired A-vs-B verifications or overnight idle bounty crunches (`--hours`, `--until-empty`, `--resume`) with live-traffic yield. |
| **Hunt Synergies & Research** | `localdyno_zombie_sweep` · `localdyno_stack_sweep` · `localdyno_research_frontier` | Sweeps Kill+Kill pairs, tests multi-strategy stacks, or pulls contrarian research prompts. |
| **6-Gate Audit & PR Submit** | `localdyno_validate_submission` · `localdyno_submit` | Checks schemas, exact McNemar `p`, privacy, and Champion collisions, then opens a clean PR. |

---

## Run It

### 1 · Open the Interactive Hub UI (`docs/index.html`)

1. **Instant in your browser (zero install):** Open **[https://zreich.github.io/localdyno/](https://zreich.github.io/localdyno/)** — automatically rebuilt on every push.
2. **Local Live Cockpit (GPU telemetry, Run Shim console, Lifetime Token Odometer):** Pass `--open` to `localdyno serve` below, or visit **`http://127.0.0.1:8080`**.
3. **Static local preview without compiling Rust:** `python -m http.server 8080 --directory docs` → **`http://127.0.0.1:8080`**.

### 2 · Build & Run the Zero-GPU Demo (2 Minutes)

```bash
git clone https://github.com/ZReich/localdyno.git
cd localdyno
cargo build --release

# Run all 6 self-test gates (schemas, streaming, coding grader, MCP, sweeps, 4-stage pipeline):
./target/release/localdyno self-test

# Start the chained shim against the built-in mock server and open the Hub UI:
./target/release/localdyno serve --upstream mock --chain --bind 127.0.0.1:8080 --open
```

### 3 · Wire Over Your Local Engine(s)

```bash
./target/release/localdyno serve \
  --upstream http://127.0.0.1:8890/v1 \
  --rig spark1=http://127.0.0.1:8895/v1 \
  --chain \
  --profile balanced \
  --bind 127.0.0.1:8080 \
  --open
```

Point any OpenAI-compatible app at **`http://127.0.0.1:8080/v1`**.
- **Goal Profiles:** `balanced` *(default)* · `max-iq` · `fast-agent` · `coding-agent` · `low-vram`
- **Live Headers:** `X-Dyno-Bypass: 1` (raw stock A/B), `X-Dyno-Chain: 1|0`, `X-Dyno-Compiler: z89` (opt-in DP kernel lowering), `X-Dyno-Session: <id>` (opt-in stateful Stage-2 ledger; strictly stateless when omitted), `X-Dyno-Rig: <label>`, `X-Dyno-Trace: 1`
- **Response Diagnostics:** `X-Dyno-Strategy`, `X-LocalDyno-Workload`, `X-LocalDyno-Tool-Firewall`, `X-LocalDyno-Pipeline`, `X-LocalDyno-Z89-Fallback`, `X-Dyno-Stream` (`live` | `buffered`)

---

## Contribute

You never need to write Rust. Every contribution is a pull request containing a ~25-line YAML strategy and/or a paired JSON receipt.

```bash
# 1. Two-minute viability screen (never mutates the registry):
localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --strategy wild-omega-en-ja-py --quick

# 2. Full paired run with your GitHub + X attribution:
localdyno lab reproduce \
  --endpoint http://127.0.0.1:8890/v1 \
  --strategy wild-omega-en-ja-py \
  --submitter-github yourhandle \
  --submitter-x @yourxhandle

# 3. Verify all 6 CI gates locally and open a PR:
localdyno submit --receipt local_runs/repro_*.json --check-only
localdyno submit --receipt local_runs/repro_*.json --open-pr
```

Full rules, ranking math, and stacking criteria: [CONTRIBUTING.md](CONTRIBUTING.md) · [docs/testing-and-promotion.md](docs/testing-and-promotion.md) · [AGENTS.md](AGENTS.md).

---

## Known Limits

- **Single contributor so far:** All 207 receipts were run on Zach's hardware. Independent community reproductions on other rigs, engines, and models are the #1 thing this project needs.
- **Four evaluated labs:** Z.AI, Alibaba, Thinking Machines, and DeepSeek — broad enough to spot transfer patterns, still early for universal claims.
- **Custom vs. public sets:** Public benchmarks (`AIME-60`, `GPQA-Diamond`, `LiveCodeBench`) and custom stress suites are explicitly separated above; custom sets test realistic failure modes but are not community-standardized leaderboards.
- **Wall timing coverage:** `149 / 207` receipts record full per-item wall-clock timings; older legacy summaries record item pass/fail and token counts.
- **Sandbox boundary:** `sandbox_exec` uses an AST allowlist, restricted builtins, cleared environment, temp directory, and timeout; `scripts/code_sandbox_eval.py` uses a cleared environment, temp directory, and 15 s timeout without AST filtering. Neither is an OS/VM container boundary.

---

## Credits

Built by Zach Reichert ([@ZReich](https://github.com/ZReich), on X [@Drain29](https://x.com/Drain29)). Community attribution & prior art: [CREDITS.md](CREDITS.md). Licensed under **Apache-2.0**.

If you have a rig, a wild idea, or a receipt that breaks one of ours: **[github.com/ZReich/localdyno](https://github.com/ZReich/localdyno)** · **[Live Hub](https://zreich.github.io/localdyno/)**
