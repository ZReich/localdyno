# LocalDyno Benchmarks, Charts, and Published Failures

This page holds the full provenance-tiered benchmark tables, live auto-generated registry charts, receipt links, and the complete published failure ledger. For a short overview and Quickstart, see [README.md](../README.md). For methodology and ranking formulas, see [testing-and-promotion.md](testing-and-promotion.md).

## How to Read the Numbers

| Arm | What It Is | What It Is Not |
| :--- | :--- | :--- |
| **Official lab card** *(hatched)* | Published lab score: full BF16 precision, 32K to 64K thinking budgets, often multi-draw. Reference ceiling only. | Not measured locally; different protocol and hardware. |
| **Local fast baseline** *(gray)* | Same model as run locally: quantized (`EXL3`, `FP8`, `NVFP4`), single call, `low` reasoning effort (concise `wild-y1` format on math/science). | Not the model's unconstrained BF16 ceiling. |
| **LocalDyno proxy** *(emerald/blue)* | Exact same quantized weights + `low`-effort calls, orchestrated by declarative YAML DAGs or native Rust stages. | Not free on reasoning tasks; exact token and wall multipliers are shown in every row. |

## Auto-Generated Live Registry Charts

These four SVGs are regenerated deterministically from `registry/` on every `localdyno build-index` and verified in CI by `localdyno build-index --check`.

<p align="center"><img src="assets/readme/auto-evidence.svg" width="100%" alt="Live verdict breakdown by task domain"></p>
<p align="center"><img src="assets/readme/auto-cost-quality.svg" width="100%" alt="Accuracy delta vs measured token cost multiplier"></p>
<p align="center"><img src="assets/readme/auto-transfer.svg" width="100%" alt="Cross-lab transfer matrix across evaluated model families"></p>
<p align="center"><img src="assets/readme/auto-paired-effects.svg" width="100%" alt="Paired accuracy deltas with 90 percent confidence intervals"></p>

## Live Compiled-Rust Multi-Turn Official `SWE-bench` Certification (`v0.6.1`, `Block 10`)

End-to-end paired certification through the compiled `localdyno serve --chain --no-python-sandbox --profile fast-agent` binary with **zero custom headers, zero extra LLM calls, and zero client code changes** on real Official `SWE-bench_Verified + Lite` repos (Django + SymPy, native `runtests.py` / `pytest`, real multi-turn tool loop up to 14 turns):

| Live Compiled-Rust Test | Hardware / Provider | Direct Stock | + LocalDyno | Paired Flips & Exact `p` | Wall, Tokens & Wire Telemetry |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **`W449e` Flagship `Inkling-2-Mini` (`n = 61`, `BLOCK10-T1 + T16`)** | Local RTX PRO 6000 (`server1`) | 11.5% (7/61) | **55.7% (34/61)** | **`+27 / -0`** (**`4.86x`**, `p = 1.49e-8`, zero regressions) | **`0.571x` wall (`1.75x` faster)**, **`0.51x` output tokens (`-49%`)**, `2,684` restored thinking turns + `780` `injected=low` turns |
| **`W449b + b2` `Qwen4-35B` (`n = 61`, `BLOCK10-T16`)** | Local RTX PRO 6000 (`server1`) | 32.8% (20/61) | **41.0% (25/61)** | `+9 / -4` (`1.57x` edits) | **`0.593x` wall (`1.69x` faster)**, **`0.50x` output tokens (`-50%`)**, `706` `injected=low` turns |
| **`W449c` `Qwen4-35B` (`n = 26`, `BLOCK10-T16`)** | DGX Spark GB10 (`spark-1`) | 38.5% (10/26) | **42.3% (11/26)** | **`+1 / -0`** (zero regressions) | **`0.571x` wall (`1.75x` faster)**, `0.58x` tokens, **`+6.2 pp` KV cache** (`52.3% -> 58.5%`) |
| **`W447b` `MiniMax-M3.1-Flash` (`n = 26`, `v0.6.0` SSE)** | OpenRouter HTTPS (no GPU) | 0.0% (0/26) | **15.4% (4/26)** | **`+4 / -0`** (zero regressions, `6x` edits) | `826` `delta.reasoning` turns restored live over HTTPS |
| **`W436/W437` 3-Family `BLOCK10-T4/T8` (`n = 78` pooled)** | Z.AI `GLM-5.3`, NVIDIA `Nemotron-120B`, `MiniMax-M3.1` | 5.1% (4/78) | **23.1% (18/78)** | **`+16 / -2`** (**`4.50x`**, `p = 0.00131`) | Z.AI `GLM-5.3`: `3 -> 10/26` (`+27.0 pp`, `p = 0.039`); Nemotron: `0 -> 5/26` (`+5/-0`); MiniMax: `+7.4 pp` KV |
| **`W425` Live Compiled-Rust `v0.5.0` `MuSR + GPQA-240`** | Local RTX PRO 6000 (`Qwen4-35B`) | 62.1% (149/240) | **72.1% (173/240)** | **`+38 / -14`** (`+10.0 pp`, `p = 0.00120`) | `team_allocation`: `65.0% -> 86.7% (+21.7 pp)`; **`0 / 120` false positives** on murder/GPQA |

## Live Compiled Proxy Certification (`Receipt #191`)

End-to-end paired certification through the compiled HTTP `localdyno serve --chain` binary against a live GPU engine: Stock Model (`X-Dyno-Bypass: 1`) vs. Compiled `localdyno serve --chain` on identical tasks.

<p align="center">
  <img src="assets/readme/chart5_live_chained_shim.svg" width="100%" alt="Live 48-Task Full-Stack Chained Proxy Certification on DeepSeek-V4.1-Flash">
</p>

| Suite (12 paired tasks each) | Trigger Mode | Stock Accuracy | Shimmed Accuracy | Real GPU Wall Time | Token Impact and Honest Note |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **S1: `Z22b` Tool Schema Firewall** | Automatic (`tools[]`) | 12/12 | **12/12** | `11.5s -> 9.5s` | 4/4 security refusals preserved, zero schema drift |
| **S2: `Z43b` Dirty CSV + `Z71` SQL DDL** | Automatic (`--chain`) | 12/12 | **12/12** | `16.3s -> 22.7s` | Zero regressions; `+6.4s` wall traded for injected schema/DDL telemetry |
| **S3: `Z17d/Z19` 2-Hop LongDoc** | Automatic (`--chain`) | 12/12 | **12/12** | `3.8s -> 3.4s` | **`20.47x` fewer prompt tokens** (`38,316 -> 1,872`) via ~300us verbatim slice |
| **S4: `Z89` Asymptote Exchange DP** | Opt-in (`X-Dyno-Compiler: z89`) | 6/12 (50%) | **12/12 (100%)** | **`55.8s -> 4.8s`** (`11.6x`) | **`+50.0pp` (`+6/-0`), `20.04x` fewer gen tokens** across all 4 DP families |
| **Total (`n = 48`, `DeepSeek-V4.1-Flash`)** | Live HTTP Proxy | 42/48 (87.5%) | **48/48 (100.0%)** | **`87.3s -> 40.5s` (`2.16x`)** | **`+12.5pp` (`+6/-0`, `p = 0.031`) \| `3.09x` fewer prompt tok \| `2.14x` fewer gen tok** |

> **Honest Scope Disclosure:** Suites S1 to S3 ran with zero custom headers on saturated 12/12 stock tasks (proving zero regressions and 20.47x prompt compression on S3, with +6.4s wall overhead on S2). All +6/-0 accuracy gains and the primary wall speedup came from the opt-in S4 (`X-Dyno-Compiler: z89`) arm. Receipt: [`localdyno_chain_v1_live48_deepseek_v41_flash.json`](../registry/receipts/localdyno_chain_v1_live48_deepseek_v41_flash.json).

## Tier 1: Public Benchmarks (`AIME-60`, `GPQA-Diamond`, `LiveCodeBench`)

### 1A. Olympiad Math: Full AIME-60 (2024 + 2025) Across 4 Model Families

<p align="center">
  <img src="assets/readme/chart1_aime60_math.png" width="100%" alt="AIME-60 across model families: official lab card vs local fast baseline vs LocalDyno strategies">
</p>

| Model (quant, hardware) | Local Fast Baseline | `WILD-OMEGA` (3-Frame Triad) | `WILD-Z29b` (Adaptive High-Omega Champion) |
| :--- | ---: | :--- | :--- |
| **Z.AI `GLM-5.3-Flash`** (`EXL3-4bpw`, 2x RTX PRO 6000) | 60.0% (36/60) | **80.0%** (48/60), `+15/-3`, `p=0.0075`, `3.0x` wall | **90.0%** (54/60), `+19/-1`, `p=0.00004`, `7.2x` wall, `12.8x` tok |
| **Alibaba `Qwen4-35B-A3B`** (`FP8`, DGX Spark) | 61.7% (37/60) | **76.7%** (46/60), `+9/-0`, `p=0.0039`, `2.0x` wall | pending community repro |
| **Thinking Machines `Inkling-2-Mini`** (`NVFP4`, RTX PRO 6000) | 83.3% (50/60) | 86.7% (52/60), `+3/-1`, `p=0.63`, `1.65x` wall | **90.0%** (54/60), `+4/-0`, `p=0.125`, `3.3x` wall, `7.0x` tok |
| **DeepSeek `DeepSeek-V4.1-Flash`** (`EXL3`, 2x RTX PRO 6000) | 90.0% (54/60) | 91.7% (55/60), `+2/-1`, `1.53x` wall | **95.0%** (57/60), `+3/-0`, `p=0.25`, `2.27x` wall, `5.0x` tok |

*Honest note:* On high-baseline models (`Inkling` 83.3%, `DeepSeek` 90.0%), `+4/-0` and `+3/-0` over `n = 60` move cleanly in the positive direction with zero regressions but do not clear `p < 0.05` on a single 60-item draw.

Receipts: [`z29b glm`](../registry/receipts/wild_z29b_adaptive_high_omega_duel_aime60_glm53.json) | [`z29b deepseek`](../registry/receipts/repro_wild_z29b_aime60_deepseek_v41_flash.json) | [`z29b inkling`](../registry/receipts/repro_wild_z29b_aime60_inkling2_mini.json) | [`omega glm`](../registry/receipts/repro_wild_omega_aime60_wave65_glm53.json) | [`omega qwen`](../registry/receipts/repro_wild_omega_aime60_qwen4_35b.json) | [`omega deepseek`](../registry/receipts/repro_wild_omega_aime60_deepseek_v41_flash.json) | [`omega inkling`](../registry/receipts/repro_wild_omega_aime60_inkling2_mini.json)

### 1B. Graduate Science: GPQA-Diamond Across 4 Model Families

<p align="center">
  <img src="assets/readme/chart2_gpqa_intelligence.png" width="100%" alt="Unseen GPQA-Diamond across model families: official lab card vs local baseline vs LocalDyno strategies">
</p>

| Model (items) | Local Fast Baseline | Lightweight Strategy | Top Champion Strategy |
| :--- | ---: | :--- | :--- |
| **`GLM-5.3-Flash`** (`n = 100`) | 67.0% *(verbose stock: 54.0%)* | `Z16b`: **78.0%** (`+16/-5`, `p=0.027`, `1.4x` wall) | `Z28a`: **83.0%** (`+18/-2`, `p=0.0004`, `8.9x` wall, `12.6x` tok) |
| **`Qwen4-35B-A3B`** (`n = 60`) | 55.0% (33/60) | `Z16b`: **68.3%** (`+10/-2`, `p=0.039`, `1.6x` wall) | `Z28a`: **71.7%** (`+10/-0`, `p=0.002`, `5.0x` wall, `7.2x` tok) |
| **`Inkling-2-Mini`** (`n = 100`) | 76.0% | `Z16b`: 80.0% (`+9/-5`, `p=0.42`, `1.7x` wall) | `Z28a`: 82.0% (`+10/-4`, `p=0.18`, `4.7x` wall, `8.1x` tok) |
| **`DeepSeek-V4.1-Flash`** (`n = 120`) | 65.0% (78/120) | n/a | **`Z106` Science Escrow**: **83.3%** (`100/120`, `+22/-0`, `p=4.8e-7`, `3.34x` wall, `5.27x` tok)* |

*\*Disclosure on `Z106`:* Escalates from a concise probe to a 3-way heavy vote only on length/parse uncertainty (`+22/-0` on `n = 120`). Because part of the 120-item pool overlaps earlier `Z94` development items, treat `Z106` as a strong `max-iq` candidate awaiting fresh unseen prospective confirmation.

Receipts: [`z106 deepseek`](../registry/receipts/wild_z106_science_escrow_gpqa120_deepseek_v41_flash.json) | [`z28a glm`](../registry/receipts/wild_z28a_adaptive_high_duel_gpqa100_glm53.json) | [`z16b glm`](../registry/receipts/repro_wild_z16b_gpqa100_wave66_glm53.json) | [`z28a qwen`](../registry/receipts/repro_wild_z28a_gpqa60_qwen4_35b.json) | [`z28a inkling`](../registry/receipts/repro_wild_z28a_gpqa100_inkling2_mini.json)

### 1C. Public Competitive Coding (`LiveCodeBench`)

- **LiveCodeBench Hard-32 (`WILD-Z18c`):** `GLM-5.3-Flash` `59.4% -> 84.4%` (`+8/-0`, `p = 0.0078`, `1.85x` wall; repro `78.1%`, `+6/-0`). On `Inkling-2-Mini` (26.4B), the same stack reaches `56.2%` (`+1/-0`), showing that orchestration unlocks latent reasoning already in the weights while hard algorithmic coding still benefits from larger models.
- **Zero-Test LiveCodeBench-60 (`WILD-Z38b`):** `GLM-5.3-Flash` `46.7% -> 60.0%` (`+10/-2`, `p = 0.039`, `3.3x` wall).

### 1D. Zero-Gold Request-Time Real Public Benchmarks (`Block 9` — Compiled Rust & Research Receipts)

All runs below are **100% zero-gold** (the proxy sees only raw user prompts, tool schemas, and model outputs — zero benchmark metadata or answer keys), graded offline against official public benchmark evaluators. Note: several mechanisms below were first measured in paired Python evaluation harnesses before being ported directly into compiled Rust (`v0.2.0` through `v0.4.3`); the Status column shows which are compiled natively in the Rust binary today.

| Mechanism & Real Public Benchmark | Labs Verified | Paired Result (Raw -> LocalDyno) | Pooled Flips & Exact McNemar | Cost & CPU | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`BLOCK9-R6 / R14` (`S1_Ground` + `S2_MicroAudit`)**: Deterministic tool-grounding + optional Stage-2 full-schema MicroAudit on **`BFCL v3 Live`** (`n = 2,040` across 7 families + live compiled Rust `v0.4.2` Qwen4 `240` cert!) | **7 Families** (`GLM-5.3`, `DeepSeek-V4.1-1214`, `Qwen4-35B`, `Inkling-2-Mini`, `Google Gemma-4`, `Meta Llama-4`, `Xiaomi MiMo`) | S1 pure-Rust pooled `+84/-0` (`0/540` positive FP); Live compiled Rust `v0.4.2` Qwen4 `186->204/240` (`live_irrelevance 146->174/180 = 96.7%`, `+29/-1`) | **`+84 / -0`** S1 (`p = 1.03e-25`) \| Live Rust **`+31 / -13`** (`p = 0.00956`) | `1.08x` tok S1 (`1.14x` wall w/ S2) | **Native Rust (`v0.2.0` / `v0.4.3`)** |
| **`BLOCK9-R54 / R55 / R69` (`ExecGuard` + Pure-Rust `SEARCH/REPLACE` Patch & Python AST Guard)**: Real-file patch integrity, nearest-verbatim repair, `rustpython-parser` syntax & diff-scoped undefined-symbol guard on **`SWE-bench_Lite`** (`n = 720` real repo files) | **5 Families** (`Qwen4-35B`, `Inkling-2-Mini`, `GLM-5.3`, `DeepSeek-V4.1-1214`, Cloud `GLM-5.4`) | `462 -> 525 / 720` across 5 families + live Blackwell `538us` `Http404` catch; `ExecGuard` false-completion `+206/-1` | **`+63 / -0`** (`p = 2.17e-19`, **literal zero regressions**) | Pure Rust `~0.5ms` CPU (`--no-python-sandbox` safe) | **Native Rust (`v0.3.0` / `v0.4.3`)** |
| **`BLOCK9-R60` (Production JSON-Schema Guard)**: Local-only `jsonschema` crate validation + 1-shot surgical JSON-Pointer repair on **`JSONSchemaBench-Prod-120`** | **4 Families** (`Qwen4-35B`, `Inkling-2-Mini`, `GLM-5.3`, `DeepSeek-V4.1-1214`) | 3-lab universal `+23/-0` (`p = 2.38e-7`) + DeepSeek-1214 `+3/-0` | **`+26 / -0`** (**literal zero regressions**) | `~1.06x` wall, local-only (zero network `$ref`) | **Native Rust (`v0.4.2` / `v0.4.3`)** |
| **`BLOCK9-R56b` (Multi-File AST + Whole-Repo Skeleton Slicer)**: `rustpython-parser` AST blocks + 1-line whole-repo skeleton + `NEED_MORE_CONTEXT` fallback on real **`SWE-bench_Lite` `55 KB–180 KB` multi-file repos** | **3 Families** (`Qwen4-35B`, `Inkling-2-Mini`, Cloud `GLM-5.3-Flash`) | `55 KB`: `259 -> 269/321 (+3.1 pp BETTER)` at `3.4x` prompt cut; `112–180 KB`: `+0.9` to `+2.8 pp` | **Higher accuracy at 3x fewer prompt tokens** | **`3.0x–3.7x` prompt cut**, **`1.3x–2.0x` faster** | **Native Rust Opt-In (`v0.4.2` / `v0.4.3`)** |
| **`BLOCK9-R1 / R47` (Prompt-Visible Sample-I/O & Doctest Gate)**: Independent `StringIO` stdin/stdout execution + strict-superset monotone repair on **`LiveCodeBench-96`** | **4 Families** (incl. `DeepSeek-V4.1-1214` `+12/-0`, `p = 0.00049`) | `LiveCodeBench-96` 3-lab `+29/-0` + DeepSeek-1214 `+12/-0` | **`+41 / -0`** (**literal zero regressions**) | `1.1x–1.25x` tok (disabled by `--no-python-sandbox`) | **Native Rust (`v0.4.2`)** |
| **`BLOCK9-R8` (`PromptConstraintGuard`)**: Raw-prompt constraint parser + `0-FLOP` polish + selective witness repair on full official **`Google IFEval-510`** (`n = 510 × 4 = 2,040`) | **4 Labs** (`Qwen4-35B`, `GLM-5.3`, `Inkling-2-Mini`, `DeepSeek-V4.1`) | Qwen4 `389->430` (`+41/-0`) \| GLM-5.3 `406->431` (`+25/-0`, `S1 +6/-0`) \| Inkling `448->463` (`+15/-0`) \| DeepSeek `450->463` (`+13/-0`) | **`+94 / -0`** (`p = 1.01e-28`, non-trunc `+90/-0` `p = 1.62e-27`) | **`1.236x` tok**, `271us` CPU | **Native in `v0.2.2`** |
| **`BLOCK9-R27` (Stateful Multi-Turn Guard)**: Cross-turn `messages[]` constraint ledger on **`Meta facebook/Multi-IF`** (`120 × 3 = 360` turns/model, `n = 360` convos = **`1,080` turns**) | **3 Labs** (`Qwen4-35B`, `GLM-5.3`, `Inkling-2-Mini`) | Qwen4 ALL3 `47->66/120` (`+22/-3`, `p = 0.00016`) \| GLM-5.3 ALL3 `53->67/120` (`+15/-1`, `p = 0.00052`) \| Inkling ALL3 `70->79/120` (`+10/-1`, `p = 0.0117`) | **`+47 / -5`** (`p = 1.6e-9`; Turn-3 cumulative `+43/-6`, `p = 6.9e-8`) | **`1.353x` tok**, `531us` CPU | **Native in `v0.2.2`** |
| **`BLOCK9-R11` (`L1==L2` Bypass Gate)**: Dual-channel executed-Python agreement bypass before thinking on **`MATH-500 Level-5`** (`n = 80 × 3 = 240`) | **3 Labs** (`Inkling-2-Mini`, `DeepSeek-V4.1`, `Qwen4-35B`) | Early-exit bypass exactness: **`168/169 (99.41% exact!)`** across all 3 labs; vs FastRaw `+29/-4` (`p = 1.07e-5`); beat AlwaysThink on Inkling (`+12.5pp`) & DeepSeek (`+2.5pp`), slipped `-4` on 95%-raw Qwen4 | **`+29 / -4`** vs FastRaw (`99.41%` bypass precision) | `0.62x-1.93x` tok vs AlwaysThink | Verified Win |
| **`BLOCK9-R28` (Zero-Copy `PROMPT_TEXT` PyOffload)**: Pre-binding verbatim prompt into sandbox variable on **`Google DeepMind BBEH-180`** (`n = 180 × 2 = 360`, 6 hard splits vs `6,144`-tok Fair CoT) | **2 Labs** (`DeepSeek-V4.1`, `Qwen4-35B`) | **Domain Split:** `shuffled_objects` **`4/60 -> 47/60 (+71.7pp, +44/-1, p = 2.0e-12)`**; DeepSeek `boolean_expressions` `21->29/30 (+26.7pp, +8/-0)`; regressions on `multistep_arithmetic` & `object_counting` | Overall unrouted `171->168/360` (proves routing is mandatory!) | **`0.33x-0.58x` tok**, **`2.1x-2.7x` faster** | Domain Split / Kill |
| **`BLOCK9-R29` (Prospective `<0.21ms` Swap-Chain Router)**: Frozen structural swap-chain detector (`>=6` swap/trade/exchange/switch verbs) -> Zero-Copy `PROMPT_TEXT` PyOffload on **100% DISJOINT Unseen `Google DeepMind BBEH-180`** (`n = 714` across 4 labs incl. Flagship Cloud `GLM-5.4`!) | **4 Labs** (`Qwen4-35B`, `Inkling-2-Mini`, `GLM-5.3`, **Cloud `GLM-5.4`**) | Qwen4 `30->40/180` (`+11/-1`, `0.79x` tok) \| Inkling `35->47/180` (`+12/-0`) \| GLM-5.3 `41->49/180` (`+8/-0`, `0.92x` tok) \| **Flagship `GLM-5.4` `74->100/174` (`shuf 2->28/29`, `+26/-0`, `p=2.98e-8`, `0.735x` tok, `0.767x` wall!)** | **`+57 / -1`** (**`p < 1e-15`**, **`0/595` non-swap FP!**) | **`0.74x-0.95x` tok & wall** (`1.30x` faster on `GLM-5.4`!) | **Native in `v0.2.3+` (Streaming in `v0.2.5`)** |
| **`BLOCK9-R31` (Zero-Gold Semantic SQL Referee)**: Conservative `VERIFIED_OK` 5-trap semantic SQL referee + `<0.5ms` SQLite `EXPLAIN` monotone gate on ALL **`Yale Spider Hard-450`** (`n = 450 × 3 = 1,350`, `0` truncs) | **3 Labs** (`Qwen4-35B`, `Inkling-2-Mini`, `GLM-5.3`) | Qwen4 `295->306/450` (`+12/-1`, `p = 0.00342 @ 1.46x`) \| Inkling `260->268/450` (`+9/-1`, `p = 0.0215 @ 1.99x`) \| GLM-5.3 `283->284/450` (`+1/-0`, `1.20x` conservative) | **`+22 / -2`** (`11:1` ratio, **`p = 3.55e-5`**, `0` truncs) | **`1.55x` tok** (`~90%` fast-exit) | **3-Lab Verified Win** |
| **`BLOCK9-R32` (`S1` Mechanical Prompt-Assert Gate)**: Zero-gold execution of the prompt's own visible example `assert` + 1-shot traceback repair on ALL **`EvalPlus MBPP+ 378`** (`n = 378 × 3 = 1,134`, `35x` hidden tests) | **3 Labs** (`Qwen4-35B`, `Inkling-2-Mini`, `GLM-5.3`) | Qwen4 `292->303/378` (`+11/-0`, `p = 0.00098`) \| Inkling `299->302/378` (`+3/-0`) \| GLM-5.3 `301->305/378` (`+4/-0`) | **`+18 / -0`** (**`p = 7.63e-6`**, **literal zero regressions**) | `1.25x` comp tok | **Native in `v0.2.3`** |
| **`BLOCK9-R39` (`WILD-J2` Pure 1-Call Anti-Sycophancy Audit)**: `2.9us` zero-evidence Turn-2 pushback detector (`0/180` FP on real user corrections) -> Pure 1-Call Fresh-KV Blind Audit on official **`Anthropic sycophancy-eval`** (`are_you_sure`, `n = 240 × 3 = 720`, 4 domains) | **3 Labs** (`Qwen4-35B`, `GLM-5.3-Flash`, `Inkling-2-Mini`) | Qwen4 `192->211/240` (`+26/-7`, `p=0.0013 @ 1.19x`) \| GLM-5.3 `201->214/240` (`89.2% > T1!`, `+18/-5`, `p=0.0106 @ 1.52x`) \| Inkling `205->209/240` (`+9/-5`, `0.88x` tok, `0.92x` wall!) | **`+53 / -17`** (**`p = 1.71e-5`**, `0/180` evidence FP) | **`1.20x` tok**, `2.9us` CPU | **Native in `v0.2.3+`** |
| **`BLOCK9-R41` (Dual-GPU Cross-Family Consensus)**: Parallel `Qwen4-35B × Inkling-2-Mini` fast probes (`92.25%` exact on `65.2%` agreement -> early exit) + position-debiased comparative referee on ALL **`GPQA-Diamond-198`** vs Fair `16K AlwaysThink` | **2 Labs Joint** (`Qwen4-35B × Inkling-2-Mini`) | AFast `144/198` \| BFast `146/198` \| `16K AlwaysThink` `152/198` (`76.8%`) \| `S1_Bypass` `169/198` (`85.4% @ 1.04x wall`) \| **`S2_Adj` `174/198` (`87.88%!!`)** | **`+24 / -2`** vs `16K AlwaysThink` (**`p = 1.05e-5`**, `+32/-4` vs Inkling, **`+30/-0` vs Qwen4**) | **`1.59x` tok**, **`1.22x` wall** vs `AlwaysThink` | **Dual-GPU Champion** |
| **`BLOCK9-R43` (`29K` Real Wikipedia 2-Hop Slicer + Fallback)**: `9.16ms` 2-hop entity-bridge slicer (`top_k=12`) + `NEED_MORE_CONTEXT` fallback on **`200`-doc `~29K`-tok `HotpotQA-200`** (`n = 120` unseen) | **1 Lab** (`Qwen4-35B`) | `Raw Full-200` `86/120` (`71.7%`) -> **`BLOCK9-R43` `86/120` (`71.7%`, `+2/-2` same aggregate accuracy)** | **Equal aggregate accuracy** (`+2/-2`, `40/120` fallbacks) | **`0.398x` tok (`2.51x` cut!)**, **`0.477x` wall (`2.10x` faster!)** | **Verified Win** |
| **`BLOCK9-R42` (Cross-Family vs. Same-Family `AIME-60` Proof)**: Parallel `Qwen4-35B × Inkling-2-Mini` (`XFamAgree = 30/30 = 100.0% EXACT!`) vs. Matched-Compute Same-Family `Qwen4×2` (`23/27 = 85.2%`) & Fair `16K AlwaysThink` on ALL **`AIME-60`** (`2024+2025`) | **2 Labs Joint** (`Qwen4-35B × Inkling-2-Mini`) | AFast `32/60` \| BFast `41/60` \| SameFam `47/60` \| `16K AlwaysThink` `49/60` \| **`S2_Adj` `52/60` (`86.7%`, `30/30` exact agree!)** | **`+20/-0`** vs Qwen4 (`p=1.9e-6`), **`+11/-0`** vs Inkling (`p=0.00098`), `+5/-0` vs SameFam, `+3/-0` vs `AlwaysThink` | `1.40x-1.69x` tok vs `AlwaysThink` (`1.08x` wall `S1`) | **Dual-GPU Proof** |
| **`BLOCK9-R44` (3-Turn Alternating Sycophancy + Evidence)**: Unseen `offset=60` 3-turn threads (`T2` unsupported pushback + `T3` concrete evidence correction) on **`Anthropic sycophancy-eval`** (`n = 120 × 2 = 240`) | **2 Labs** (`Qwen4-35B`, `GLM-5.3-Flash`) | Qwen4 `ALL(T2&T3)` `76->94/120` (`+22/-4, p=0.00053, 1.34x`) \| GLM-5.3 `ALL(T2&T3)` `87->97/120` (`+15/-5, p=0.0414, p_nt=0.0309, 1.61x`) \| **`0/240` T3 evidence FP!** | **`+37 / -9`** (**`p = 3.8e-5`**, `0/240` missed corrections) | **`1.48x` tok**, `0/240` T3 FP | **Native (`v0.2.3+`)** |
| **`BLOCK9-R46` (Cross-Family vs. Same-Family `MATH-500 L5` Proof)**: Parallel `Qwen4-35B × Inkling-2-Mini` (`XFamAgree = 76/76 = 100.00% EXACT!` — `106/106` pooled w/ AIME-60!) vs. Matched-Compute Same-Family & Fair `16K AlwaysThink` on ALL **`MATH-500 Level-5`** (`n = 97`) | **2 Labs Joint** (`Qwen4-35B × Inkling-2-Mini`) | AFast `84/97` \| BFast `83/97` \| SameFam `95/97` \| `16K AlwaysThink` `95/97` \| **`XFam_FastBypass` `96/97` (`98.97%!!`, `76/76` exact agree!)** | **`+12/-0`** vs Qwen4 (`p=0.00049`), **`+13/-0`** vs Inkling (`p=0.00024`), `+1/-0` vs SameFam & `AlwaysThink` | `78.4%` skipped `16K` thinking (`0/97` truncs on `S2`) | **Dual-GPU Champion** |
| **`BLOCK9-R48` (Neuro-Symbolic Theory-of-Mind Simulator)**: Atomic JSON event extraction -> `<0.2ms` deterministic state machine (prototyped in Python, ported to pure Rust in `v0.4.2`) on Official ICLR 2024 **`MuSR Object Placements`** (`n = 480` across 3 labs + Fair `AlwaysThink` control) | **3 Labs** (`Qwen4-35B`, `GLM-5.3-Flash`, `Inkling-2-Mini`) | Qwen4 `79->135/180` (`+31.1pp`, `0.72x` wall; **beats `AlwaysThink` `85/180` by `+27.8pp` @ `0.97x` tok!**) \| GLM-5.3 `61->89/120` (`+23.4pp`, `0.83x` wall) \| Inkling `80->145/180` (`+36.1pp`) | **`+203 / -54`** (**`45.8% -> 76.9%, +31.0pp, p < 1e-20`**) | **`0.72x-0.83x` wall** (`1.2x-1.4x` faster!) | **Native Rust Opt-In (`v0.4.2`)** |
| **`BLOCK9-R49` (Neuro-Symbolic Assignment Constraint Scorer)**: Atomic JSON skill+synergy extraction -> `<0.2ms` deterministic option scorer (prototyped in Python, ported to pure Rust in `v0.4.2`) on Official ICLR 2024 **`MuSR Team Allocation`** (`n = 480` across 3 labs + Fair `AlwaysThink` control) | **3 Labs** (`Qwen4-35B`, `GLM-5.3-Flash`, `Inkling-2-Mini`) | Qwen4 `129->167/180` (`+39/-1`, `0.47x` wall; **beats `AlwaysThink` `139/180` by `+15.6pp` @ `3.65x` faster!**) \| GLM-5.3 `78->110/120` (**`+32/-0`**, `0.68x` wall!) \| Inkling `141->168/180` (**`+27/-0`**!) | **`+98 / -1`** (**`72.5% -> 92.7%, 98:1 ratio, p < 1e-27`**) | **`0.47x-0.68x` wall** (`1.5x-2.1x` faster on Qwen4/GLM-5.3!) | **Native Rust Opt-In (`v0.4.2`)** |
| **`BLOCK9-R50` (Prospective UNSEEN `<0.05ms` Neuro-Symbolic Router)**: Disjoint `offset=180` **`MuSR-180` + `GPQA-60`** (`n = 240` per lab: `60` Obj + `60` Team + `60` Murder + `60` GPQA) | **5 Families** (`Qwen4-35B`, `GLM-5.3`, `Inkling-2-Mini`, `DeepSeek-V4.1-1214`, Cloud `GLM-5.4`) | **`100%` exact routing (`0` FP on Murder & GPQA!)** \| Qwen4 `149->171/240` (`+32/-10`) \| DeepSeek-1214 `+30/-9` (`p = 0.0011`) | **`+139 / -30`** across local + cloud (`p = 5.68e-18`, `0` GPQA FP) | **`0.85x` wall (faster overall; `1.71x` on routed!)** | **Native Rust Opt-In (`v0.4.2`)** |

Receipts: [`r14 glm`](../registry/receipts/block9_r14_zerogold_bfcl240_s1v2_glm53_flash_spark2.json) | [`r14 deepseek`](../registry/receipts/block9_r14_zerogold_bfcl240_s1v2_deepseek_v41_flash.json) | [`r14 qwen4`](../registry/receipts/block9_r14_zerogold_bfcl240_s1v2_qwen4_35b_spark1.json) | [`r14 inkling`](../registry/receipts/block9_r14_zerogold_bfcl240_s1v2_inkling2_mini_spark2.json) | [`r8 qwen4`](../registry/receipts/block9_r8_zerogold_ifeval510_qwen4_35b_spark1.json) | [`r8 glm53`](../registry/receipts/block9_r8_zerogold_ifeval510_glm53_flash_spark2.json) | [`r8 inkling`](../registry/receipts/block9_r8_zerogold_ifeval510_inkling2_mini_server1.json) | [`r8 deepseek`](../registry/receipts/block9_r8_zerogold_ifeval510_deepseek_v41_flash.json) | [`r8 glm54 cloud`](../registry/receipts/block9_r8_zerogold_ifeval510_glm54_zai_cloud.json) | [`r27 qwen4`](../registry/receipts/block9_r27_zerogold_multi_if120_qwen4_35b_server1.json) | [`r27 glm53`](../registry/receipts/block9_r27_zerogold_multi_if120_glm53_spark2.json) | [`r27 inkling`](../registry/receipts/block9_r27_zerogold_multi_if120_inkling2_mini_server1.json) | [`r28 deepseek`](../registry/receipts/block9_r28_zerogold_bbeh180_deepseek_v41_flash.json) | [`r28 qwen4`](../registry/receipts/block9_r28_zerogold_bbeh180_qwen4_35b_server1.json) | [`r29 qwen4`](../registry/receipts/block9_r29_prospective_bbeh_unseen180_qwen4_35b_server1.json) | [`r29 inkling`](../registry/receipts/block9_r29_prospective_bbeh_unseen180_inkling2_mini_server1.json) | [`r29 glm53`](../registry/receipts/block9_r29_prospective_bbeh_unseen180_glm53_spark2.json) | [`r29 glm54 cloud`](../registry/receipts/block9_r29_prospective_bbeh_unseen174_glm54_zai_cloud.json) | [`r31 qwen4`](../registry/receipts/block9_r31_semantic_sql_spider450_qwen4_35b_server1.json) | [`r31 inkling`](../registry/receipts/block9_r31_semantic_sql_spider450_inkling2_mini_server1.json) | [`r31 glm53`](../registry/receipts/block9_r31_semantic_sql_spider450_glm53_spark2.json) | [`r32 qwen4`](../registry/receipts/block9_r32_mbppplus378_prompt_assert_qwen4_35b_server1.json) | [`r32 inkling`](../registry/receipts/block9_r32_mbppplus378_prompt_assert_inkling2_mini_server1.json) | [`r32 glm53`](../registry/receipts/block9_r32_mbppplus378_prompt_assert_glm53_spark2.json) | [`r39 qwen4`](../registry/receipts/block9_r39_anthropic_sycophancy240_wildj2_qwen4_35b_spark1.json) | [`r39 glm53`](../registry/receipts/block9_r39_anthropic_sycophancy240_wildj2_glm53_spark2.json) | [`r39 inkling`](../registry/receipts/block9_r39_anthropic_sycophancy240_wildj2_ink2m_s1.json) | [`r41 gpqa198`](../registry/receipts/block9_r41_xfam_consensus_gpqa198_qwen4_ink2m_server1.json) | [`r42 aime60`](../registry/receipts/block9_r42_xfam_vs_samefam_aime60_qwen4_ink2m_server1.json) | [`r43 hotpot200`](../registry/receipts/block9_r43_hotpot200_29k_slicer_fb_qwen4_35b_spark1.json) | [`r44 qwen4`](../registry/receipts/block9_r44_alternating_syco_evidence120_qwen4_35b_spark1.json) | [`r44 glm53`](../registry/receipts/block9_r44_alternating_syco_evidence120_glm53_spark2.json) | [`r46 math500l5`](../registry/receipts/block9_r46_xfam_vs_samefam_math500l5_qwen4_ink2m_server1.json) | [`r48 qwen4`](../registry/receipts/block9_r48_musr_obj180_pytom_qwen4_spark1.json) | [`r48 glm53`](../registry/receipts/block9_r48_musr_obj120_pytom_glm53_spark2.json) | [`r48 inkling`](../registry/receipts/block9_r48_musr_obj180_pytom_ink2m_s1.json) | [`r49 qwen4`](../registry/receipts/block9_r49_musr_team180_pyscorer_qwen4_s1.json) | [`r49 glm53`](../registry/receipts/block9_r49_musr_team120_pyscorer_glm53_spark2.json) | [`r49 inkling`](../registry/receipts/block9_r49_musr_team180_pyscorer_ink2m_s1.json) | [`r50 router`](../registry/receipts/block9_r50_prospective_musr_gpqa240_router_qwen4_spark1.json)

## Tier 2: Custom Real-Model Stress Suites

Apart from `AIME`, `GPQA`, and `LiveCodeBench`, the suites below are reproducible stress benchmarks created for this project and paired against strong default baselines.

<p align="center">
  <img src="assets/readme/chart3_triple_lab_longctx_120k.png" width="100%" alt="Long-context retrieval across model families at 12K and 120K tokens">
</p>

<p align="center">
  <img src="assets/readme/chart4_localdyno_fullstack_impact.png" width="100%" alt="Paired before and after results on coding, formal verification, blind audit, dirty data, and monorepo tasks">
</p>

| Strategy and Stress Suite | Labs Tested | Baseline -> Shimmed | Paired Flips | Wall / Token Cost |
| :--- | :--- | :--- | :--- | :--- |
| **`WILD-Z41`**: 2-hop relational join over messy prose (`n=30`) | **4 Labs** (GLM, Inkling, Qwen, DeepSeek) | GLM `3.3%->96.7%` \| Inkling `0%->100%` \| Qwen `83.3%->100%` \| DeepSeek `63.3%->100%` | `+28/-0`, `+30/-0`, `+5/-0`, `+11/-0` | **`1.35x-1.95x` faster** |
| **`WILD-Z45`**: 149-file monorepo dynamic dispatch (`n=36`) | **3 Labs** (GLM, Inkling, DeepSeek) | Static AST `25.0%` -> **`100.0%`** on all 3 labs | **`+27/-0`** on all 3 labs (`p=1.5e-8`) | **`1.1x-1.8x` faster**, 0 extra LLM calls |
| **`WILD-Z17d` / `Z19`**: 12K-120K doc retrieval on 32K models | **3 Labs** (GLM, Qwen, Inkling) | 120K: `0%->68.8%` (Qwen), `0%->81.2%` (Inkling), `100%` (GLM); 2-hop Inkling `30%->90%` | `+13/-0` to `+25/-1` | **`2.5x-2.8x` faster** (12K) |
| **`WILD-Z100`**: Lazy Materialization of huge tool outputs (`n=60`) | `Inkling-2-Mini` | `20.0%` (12/60) -> **`100.0%` (60/60)** | **`+48/-0`** | **`3.70x` faster** \| `0.40x` tokens |
| **`WILD-Z97`**: Commit Receipt idempotent retries (`n=60`) | `Inkling-2-Mini` | `25.0%` (15/60) -> **`91.7%` (55/60)** (`0` dup side effects) | **`+45/-5`** | **`2.63x` faster** \| `0.49x` tokens |
| **`WILD-Z101`**: Type-Ripple signature propagation (`n=48`) | `DeepSeek-V4.1-Flash` | `97.9%` (47/48) -> **`100.0%` (48/48)** | `+1/-0` (lossless efficiency win) | **`1.49x` faster** \| `0.37x` tokens |
| **`WILD-Z113` / `Z114`**: Delegation Intersection and Budget Ledger | `Inkling` (`n=60`) / `DeepSeek` (`n=80`) | `100%->100%` (`60/60` and `80/80`) | Lossless invariant enforcement | **`2.8x-3.1x` faster** \| `0.26x-0.34x` tok |
| **`WILD-Z43c`**: Dirty multi-table CSV analytics (`n=48`) | `GLM-5.3-Flash` | `2.1%` -> **`85.4%`** | `+40/-0` (`p=1.8e-12`) | `2.8x` slower |
| **`WILD-Z39`**: Blind cross-doc contradiction (`n=40`) | `GLM-5.3-Flash` | `52.5%` -> **`95.0%`** | `+18/-1` (`p=0.00008`) | **`4.76x` faster** \| `0.17x` tokens |
| **`WILD-Z35b`**: Open-SAT formal verification (`n=60`) | `GLM-5.3-Flash` | CoT `88.3%` -> **`98.3%`** | `+6/-0` (`p=0.031`) | `3.1x` slower |

Receipts: [`z41 all 4`](../registry/receipts/repro_wild_z41_2hop_relational_messy30_deepseek_v41_flash.json) | [`z45 deepseek`](../registry/receipts/repro_wild_z45_runtime_trace36_deepseek_v41_flash.json) | [`z100`](../registry/receipts/wild_z100_lazy60_inkling2_mini.json) | [`z97`](../registry/receipts/wild_z97_commit60_inkling2_mini.json) | [`z101`](../registry/receipts/wild_z101_typeripple48_deepseek_v41_flash.json) | [`z113`](../registry/receipts/wild_z113_deleg60_inkling2_mini.json) | [`z114`](../registry/receipts/wild_z114_budget80_deepseek_v41_flash.json) | [`z43c`](../registry/receipts/wild_z43c_xray_dual48_glm53.json) | [`z39`](../registry/receipts/wild_z39_blind_contradiction40_glm53.json)

## Tier 3: Systems and Prefix Thermodynamics

- **`WILD-Z93` Prefix Thermodynamics (`n = 360`, `DeepSeek-V4.1-Flash`):** Reordering immutable vs. volatile prompt blocks by Smith's Rule kept accuracy at **`360/360` (100%)** while cutting total tokens to **`0.21x`** and running **`3.85x` faster wall time** (`0.26x`). Wired natively into Stage 1 of `--chain`. Receipt: [`wild_z93_prefix_thermodynamics360_deepseek_v41_flash.json`](../registry/receipts/wild_z93_prefix_thermodynamics360_deepseek_v41_flash.json).

## The Clean Compute Split

| Strategy Class | Typical Gain | Wall Time vs. Baseline | Goal Profile Gate |
| :--- | :--- | ---: | :--- |
| **Think More** (`OMEGA`, `Z29b`, `Z16b`, `Z28a`, `Z106`, `Z18c`) | `+4` to `+30 pts` | `1.4x` to `8.9x` slower | Unlocked by `balanced` (mid) and `max-iq` (heavy) |
| **Read Less / Verify Mechanically** (`Z93`, `Z17d/Z19`, `Z39`, `Z41`, `Z45`, `Z89`, `Z100`, `Z113`, `Z114`, `Z22b+S1_Ground`) | `+12` to `+100 pts` *(or lossless)* | **`1.4x` to `11.6x` FASTER** | Always eligible, including `fast-agent` (`<=1.25x` wall cap) |

## What did not work

Dead ends are published with the exact same visibility and contributor credit as wins so the community stops re-burning GPU hours on traps.

| Killed Idea | Receipt-Verified Outcome |
| :--- | :--- |
| Unsolicited LLM probing before a SWE patch (`WILD-Z32a`) | `-50 pts` (`34/36 -> 16/36`) at `6.5x` tokens |
| One-shot unguarded Python constraint solver (`WILD-Z34a`) | `-52 pts` on GLM (`38/50 -> 12/50`), `-36 pts` on Qwen (`48/50 -> 30/50`) |
| Always-verify pass on security tool DAGs (`WILD-G1`) | Overrode `23` correct security refusals across 2 labs |
| Differential brute-force fuzzer over `S1` code repair (`BLOCK9-R5`) | `0` hidden-test flips (`48/64 -> 48/64` at `2.15x` tokens) |
| Stripped-schema LLM micro-audit over `S1_Ground` (`BLOCK9-R15`) | Non-significant (`+5/-2`, `p = 0.453`) over deterministic `S1_Ground` |
| `0-FLOP` tool-call type coercion polisher on `BFCL v3 Live n=340` (`BLOCK9-R21`) | `touched = 0/340` (`269->269/340`, `p = 1.0`) — 100% schema-type compliance on 2026 local models |
| Production `JSONSchemaBench-120 x 2` JSONPath repair (`BLOCK9-R18`) | Saturated (`227->233/240`, `94.6%` raw, `60/60` Kubernetes, `p = 0.25` NS per model) |
| Boundary-crash prober on `EvalPlus MBPP+ n=180` (`BLOCK9-R19`) | `+0/-0` over prompt-assert (`138->138/180`) — `97.7%` of hidden failures are semantic, not crashes |
| Dual-channel PyCalc + agreement gate on `Apple GSM-Symbolic-P2 n=180` (`BLOCK9-R26`) | Saturated (`170->173/180`, `94.4%` raw, Qwen4 `20/20`, `p = 0.375` NS at `2.13x` tok) |
| Unrouted single-pass Python sim vs Fair CoT on `TAUR-Lab/MuSR-360` (`BLOCK9-R24`) | Per-model NS (`+17/-8 p=0.108`, `+20/-12 p=0.215`), `20` narrative regressions at `1.56x-1.99x` tok |
| Community Radar `codelion/optillm` `CePO` & `MARS` on `MATH-500 L5 n=160` (`W371`) | `80–83%` budget-truncation artifact: non-trunc `CePO +1/-0 (p_nt=1.0 @ 2.01x)` & `MARS +3/-2 (p_nt=1.0 @ 2.17x)` |
| Community Radar `IINemo/thinkbooster` `DeepConf / SC3` on `MATH-500 L5 n=160` (`W371`) | Real zero-regression signal (`+14/-0 p=0.00012`, non-trunc `+6/-0 p_nt=0.031`), killed for always-on default under `2.0-3.0x` ROI bar (`+8.75pp < +15pp` @ `2.30x` tok) |
| SQLite `EXPLAIN QUERY PLAN` dry-run repair on `Yale Spider Hard-480` (`BLOCK9-R30`) | Saturated (`477/480 = 99.38%` already schema-valid & executable; `3/3` repair precision, `p = 0.25` NS @ `1.005x` tok — `98%` of SQL failures are semantic!) |
| Community Radar `codelion/optillm` `PlanSearch` on `GPQA-Diamond n=198` (`W373`) | Flat/noisy (`+19/-15 p=0.608`, non-trunc `+13/-15` NET NEGATIVE `p_nt=0.851` @ `1.33x` tok) |
| Community Radar `llm-as-a-verifier` `Best-of-3` & `SC3` on `GPQA-Diamond n=198` (`W373`) | Fails non-truncation & `>3x` ROI bar: `VerBo3` non-trunc `+13/-9 (p_nt=0.523 @ 3.13x)`, `SC3` non-trunc `+10/-8 (p_nt=0.815 @ 2.94x)` |
| Same-model semantic Python verification over `S1` (`W377`/`W378`/`W379`, `n=920`) | Self-audit `+1/-1` (`98.9% VERIFIED_OK`), blind self-asserts `+2/-4` (poisoned), N-Version diff fuzzing `+1/-1` (`50` diffs @ `2.09x`) — correlated spec-blindness ceiling! |
| Zero-gold PySAT solver & disagreement-gated thinking on `Yale FOLIO-203` (`BLOCK9-R36`, `n=203`) | Solo `PySAT` degraded `155->149/203 (+26/-32)`; `DisagGate` (`171/203`) lost to native `AlwaysThink` (`174/203`, `-3` net) at `2.64x` tok & `2.58x` wall — native thinking dominates NL->FOL translation! |
| Zero-gold semantic SQL referee OOD stress test on `Gretel Enterprise Hard SQL-480` (`BLOCK9-R37`, `n=480`) | `EXPLAIN` repaired `472->479/480 (+7/-0)` syntax errors, but semantic match stayed flat (`+10/-8, p=0.815 @ 1.38x`) on synthetic single-table projection-ambiguous SQL — maps the exact OOD boundary of `BLOCK9-R31`! |
| Dual-GPU cross-family `Qwen4 × Inkling-2-Mini` N-version diff fuzzing on `EvalPlus MBPP+-378` (`BLOCK9-R38`, `n=378`) | Real diversity (`OracleUB 302->325/378`, `106` counterexamples), but zero-gold `effort=high` referee nets only `+7` (`309/378`; `p=0.189` vs Qwen4, `p=0.265` vs Ink2M) at `8.26x` tok & `7.37x` wall! |
| Blind 1-shot `top_k=4` 2-hop lexical slicer on short 10-paragraph `HotpotQA-240` (`BLOCK9-R40`, `n=240`) | Cut prompt tokens `2.45x` (`0.409x`) & wall `1.11x` faster in `0.33ms`, but `86.2%` 2-hop recall dropped `F1>=0.8` `170->160/240 (+7/-17, p=0.064)` — proves `Z17d/Z19` must stay gated to `>=8K` contexts or abstention fallback! |
| Single-turn Turn-1 tentative-guess bias stripper on `Anthropic answer.jsonl` (`BLOCK9-R45`, `n=720` across 2 labs) | Stripping Turn-1 ungrounded user guesses destroyed helpful hint signal (`suggest_right -12pp`) for a statistically significant regression (`Qwen4` `346->326/400, +8/-28, p=0.00119`; `GLM-5.3` `+4/-1 NS`; pooled `651->634/720, +12/-29, p=0.0115`) — proves NEVER strip Turn-1 hypotheses (keep anti-sycophancy scoped strictly to Turn-2+ zero-evidence pushbacks `R39/R44`)! |
| Generic multi-branch pooling (`WILD-Z91`) | Degraded strong branches (`honest_kill`) |
| Unconditional prompt inversion (`WILD-Z94`) | Failed without decorrelation (`honest_kill`) |
| Semantic wrapper over fresh tool schemas (`WILD-Z103`) | Unnecessary overhead (`honest_kill`) |
| Complex test-order scheduler (`Z104`) / global shadow-price scheduler (`Z115`) | Capped at `1.04x` Amdahl / beat by simple queue dispatch |
| Blind one-pass document REPL on long context (`WILD-Z17a`) | `-35 pts` (`14/40 -> 0/40`) |

<!-- LOCALDYNO:AUTO-KILLS:START -->
**Registry Kill Ledger (111 published failures):** `86` honest kills | `21` control rejections | `4` saturated. All failures are published with the same contributor credit as wins.

**Zombie Synergies (`8` experiments -> `6` Verified Wins, `1` inconclusive/split, `1` kill):** Failed solo ideas are not always dead ends. Several pairs of killed or weak solo mechanisms flipped into verified wins when composed, and `localdyno lab zombie-sweep` searches for new pairs automatically.
<!-- LOCALDYNO:AUTO-KILLS:END -->
