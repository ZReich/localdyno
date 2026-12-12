<p align="center">
  <img src="docs/assets/logo.png" width="112" alt="LocalDyno">
</p>

<h1 align="center">LocalDyno</h1>

<p align="center">
  <b>A drop-in OpenAI-compatible Rust shim that sits between your apps and your local LLM engine — running verified inference-time strategies and synergies over your existing weights to make local models smarter, backed by a receipts-first public registry.</b>
</p>

<p align="center"><b>Drop it over your engine. Wins get reproduced. Kills get published. Researchers get credit.</b></p>

<p align="center">
  <b><a href="https://zreich.github.io/localdyno/">&#x1F680; Open the Live Interactive Hub UI</a></b>
  &nbsp;·&nbsp;
  <a href="docs/index.html"><code>docs/index.html</code></a> (served live at <code>http://127.0.0.1:8080</code> when running <code>localdyno serve --open</code>)
</p>

<p align="center">
  <a href="https://zreich.github.io/localdyno/"><b>Live Hub</b></a> ·
  <a href="#the-shim-is-the-big-deal">The shim</a> ·
  <a href="#hand-it-to-your-agent">Hand it to your agent</a> ·
  <a href="#why-this-exists">Why</a> ·
  <a href="#how-to-read-these-numbers">How to read the numbers</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#what-it-costs">What it costs</a> ·
  <a href="#44-honest-kills">Honest Kills</a> ·
  <a href="#run-it">Run it</a> ·
  <a href="#contribute">Contribute</a>
</p>

---

**Registry as of December 11, 2026:** 99 strategies · 155 paired receipts covering 9,549 item-level comparisons · 50 Verified Wins · 44 Honest Kills · 6 Zombie Synergies (two failed ideas that win together) · 21 active Champions across 32 slots · 6 strategies tested on models from three different labs.

Every number on this page comes from a JSON receipt in [`registry/receipts/`](registry/receipts) with per-item outcomes for both arms. CI recomputes the exact two-sided McNemar p-value from those raw items. If a number here does not match its receipt, that is a bug. Please open a [dispute](.github/ISSUE_TEMPLATE/dispute.yml).

## The shim is the big deal

Every local AI setup has two pieces: an app that sends the request and an engine that runs the model. The **LocalDyno Rust shim** sits cleanly in the middle.

```
Your apps (coding agents, IDEs, chat UIs — any OpenAI-compatible client)
        │   http://127.0.0.1:8080/v1
        ▼
LocalDyno shim (Rust)
   1. Classifies request by domain, model class, and your profile (fast-agent / balanced / max-iq / coding-agent / low-vram)
   2. Selects the verified Champion YAML strategy (including stacked synergies & Zombie Synergies)
   3. Runs it over your engine via 11 native Rust primitives (parallel solvers, blind judges, block-grep, sandbox, 50ms trace)
        │
        ▼
Your local engine (TensorFold, vLLM, SGLang, llama.cpp, ExLlamaV3)
```

Point your app at the shim instead of the engine. **Zero app rewrites, zero engine forks, zero weight changes.**

- **What it does to every request:** A stock setup gives your model one fast pass and hopes. The shim runs a proven play over the top of your engine — one request in, one smarter answer out.
- **It pulls the synergies together automatically:** Winning strategies compose over your engine with no wiring. That includes **6 Zombie Synergies** (pairs of killed ideas that became verified wins once combined), while keeping the **44 Honest Kills** out of your prompt loop so you stop wasting tokens on traps.
- **Your local model improves over time:** Good inference tricks usually die in X threads and private scripts. Whenever any researcher proves a better Champion with paired receipts that pass CI, running shims can hot-sync the upgrade with **no restart**.
- **Instant side-by-side proof:** Try the zero-GPU demo in two minutes, or send `X-Dyno-Bypass: 1` on any live request to compare raw stock output directly against the shimmed answer.

## Hand it to your agent

You do not have to configure this or run benchmarks by hand. LocalDyno ships with [`docs/llms.txt`](docs/llms.txt), an agent skill ([`skills/localdyno/SKILL.md`](skills/localdyno/SKILL.md)), `localdyno agent-init`, and a **13-tool native MCP server** (`localdyno mcp --registry .`) with zero external dependencies.

Hand this repo to your coding agent — **Google Neon** is a great fit for this, or any MCP/CLI agent you use — and let it drive:

- **Explain & install:** Have your agent read `docs/llms.txt`, explain how the shim fits your rig, and wire `localdyno serve` in front of your local engine.
- **Re-verify on your own models:** Point it at `localdyno lab reproduce` (or `localdyno missions`) to independently test the active Champions against whatever model you run.
- **Hunt Zombie Synergies automatically:** Have it run `localdyno lab zombie-sweep` and `localdyno lab stack-sweep` across the 44 Honest Kills to find pairs that flip into verified wins on your hardware.
- **Run original research:** Pull contrarian research prompts straight from `localdyno frontier --wild-prompt`, test new inference-time ideas head-to-head, validate all 6 CI gates, and open a PR with `localdyno submit --open-pr`.

## Why this exists

Good inference-time ideas are scattered across X threads, Discord screenshots, and private scripts. Most get tested on one model, on one rig, by one person. Nobody finds out whether the trick transfers to another lab's model. Dead ends almost never get published, so people burn GPU hours re-testing ideas that already failed.

LocalDyno is my attempt to give the open-source local AI community one shared place to settle these questions:

1. **Every idea is tested head-to-head.** Same items, baseline arm vs. candidate arm, item by item. The receipt stores each item's outcome, tokens, and wall time.
2. **Kills are published next to wins.** 44 of them so far. A clean negative result saves everyone else the GPU time, and it earns the same contributor credit as a win.
3. **Researchers get public credit.** Every strategy, reproduction, and kill carries the author's GitHub and X handle. If someone stacks your strategy into a stronger one, you keep co-author credit through the lineage.
4. **The real target is universal primitives.** A trick that works on one model is a curiosity. A trick that works on models from three unrelated labs is telling us something about inference itself. Six strategies have now been run on all three labs we test: Z.ai `GLM-5.3-Flash`, Alibaba `Qwen4-35B-A3B`, and Thinking Machines `Inkling-2-Mini`.

One thing I want to be upfront about: **all 155 receipts so far were run by me, on my hardware.** That is exactly the silo problem this project is meant to fix. The most useful thing you can do is try to break these results on your own rig.

## How to read these numbers

The charts compare three different things. They are not measured the same way, and the differences matter.

| Bar | What it is | What it is not |
| :--- | :--- | :--- |
| **Official lab card** (hatched) | The score the lab publishes for the model: full BF16 precision, large thinking budgets (32K to 64K tokens), often multiple draws. Shown as a reference ceiling. | Not something I measured. Not the same protocol, item subset, or hardware as the local runs. |
| **Local fast baseline** (gray) | The same model as people actually run it at home: quantized (`EXL3-4bpw`, `FP8`, or `NVFP4`), one call, `low` reasoning effort. | Not the model's full capability. Quantization and a small thinking budget cost real accuracy. |
| **LocalDyno shim** (blue, green) | The same quantized weights and the same `low`-effort calls, orchestrated by a declarative strategy: parallel solvers in different frames, blind judges, sandboxed code execution, block retrieval. No weights are modified. | Not free. Most reasoning strategies spend more tokens and wall time than the baseline. See [What it costs](#what-it-costs). |

Three more things to know before reading the charts:

- **The math and science baseline is a concise-prompt arm.** On AIME and GPQA, the paired baseline is the `wild-y1` arm (single call, concise answer format, `low` effort), which is how I run these models day to day. Fully untouched verbose output scores lower on `GLM-5.3-Flash`: 58.3% on AIME-60 and 54.0% on GPQA-100 (shown separately in gray on Chart 2).
- **Deltas are paired.** "+19/−1" means the strategy fixed 19 items the baseline missed and broke 1 it had right, on the identical item set. The p-value is exact two-sided McNemar on those discordant pairs.
- **Official card numbers are references, not comparisons.** The hatched bars use a different protocol. The fair claim is "this closes part of the gap between a fast local setup and the published card." It is not "this beats the lab."

## Benchmarks

### 1. Olympiad math: full AIME-60 (2024 + 2025), three labs

<p align="center">
  <img src="docs/assets/readme/chart1_aime60_math.png" width="100%" alt="AIME-60 across three labs: official lab card vs local fast baseline vs LocalDyno strategies">
</p>

| Model (quant, hardware) | Official card (reference) | Local fast baseline | `WILD-OMEGA` (three-frame triad) | `WILD-Z29b` (top Champion) |
| :--- | ---: | ---: | :--- | :--- |
| **Z.ai `GLM-5.3-Flash`** (320B / 18B active, `EXL3-4bpw`, 2× RTX PRO 6000) | ~93.3% | 60.0% (36/60) | **80.0%** (48/60), +15/−3, p = 0.0075, 3.0× wall | **90.0%** (54/60), +19/−1, p = 0.00004, 7.2× wall |
| **Alibaba `Qwen4-35B-A3B`** (35B / 3B active, `FP8`, DGX Spark) | ~85%+ (estimate, see note) | 61.7% (37/60) | **76.7%** (46/60), +9/−0, p = 0.0039, 2.0× wall | not yet run |
| **Thinking Machines `Inkling-2-Mini`** (26.4B / 3.4B active, `NVFP4`, RTX PRO 6000) | ~99.3% (multi-seed, max thinking) | 83.3% (50/60) | 86.7% (52/60), +3/−1, p = 0.63, 1.65× wall | **90.0%** (54/60), +4/−0, p = 0.125, 3.3× wall |

What holds up:

- **`GLM-5.3-Flash` goes from 36/60 to 54/60 with no weight changes.** On the AIME-2024 half it scores 28/30 (93.3%), level with the ~93.3% figure on the official card. On AIME-2025 it scores 26/30. Across the full 60 it is still 3.3 points under the card.
- **`WILD-OMEGA` transfers.** It produced a gain on all three labs, with zero regressions on Qwen. Across four more GLM reproductions it landed between 76.7% and 83.3%.
- **The Inkling gains are real but small and not statistically significant on their own.** Its baseline is already 83.3%, so there is less room. +4/−0 on 60 items gives p = 0.125. More items or more seeds are needed.
- **The Qwen card figure is a rough reference, not an official AIME-60 number.** Treat that hatched bar as approximate.

Receipts: [`wild_z29b…glm53`](registry/receipts/wild_z29b_adaptive_high_omega_duel_aime60_glm53.json) · [`repro_wild_omega…wave65_glm53`](registry/receipts/repro_wild_omega_aime60_wave65_glm53.json) · [`repro_wild_omega…qwen4_35b`](registry/receipts/repro_wild_omega_aime60_qwen4_35b.json) · [`repro_wild_omega…inkling2_mini`](registry/receipts/repro_wild_omega_aime60_inkling2_mini.json) · [`repro_wild_z29b…inkling2_mini`](registry/receipts/repro_wild_z29b_aime60_inkling2_mini.json)

### 2. Graduate science: unseen GPQA-Diamond items, three labs

<p align="center">
  <img src="docs/assets/readme/chart2_gpqa_intelligence.png" width="100%" alt="Unseen GPQA-Diamond across three labs: official lab card vs local baseline vs LocalDyno strategies">
</p>

| Model (items) | Official card (reference) | Local fast baseline (`wild-y1`) | `WILD-Z16b` | `WILD-Z28a` |
| :--- | ---: | ---: | :--- | :--- |
| **`GLM-5.3-Flash`** (n = 100) | 88.3 to 91.2% | 67.0% (verbose stock: 54.0%) | **78.0%**, +16/−5, p = 0.027, 1.4× wall | **83.0%**, +18/−2, p = 0.0004, 8.9× wall. Second run: 79.0%, +15/−3, p = 0.0075 |
| **`Qwen4-35B-A3B`** (n = 60) | 86.9% | 55.0% (33/60) | **68.3%**, +10/−2, p = 0.039, 1.6× wall | **71.7%**, +10/−0, p = 0.002, 5.0× wall |
| **`Inkling-2-Mini`** (n = 100) | 86.7% | 76.0% | 80.0%, +9/−5, p = 0.42, 1.7× wall | 82.0%, +10/−4, p = 0.18, 4.7× wall |

What holds up:

- **Both strategies gain on all three labs.** The gains are statistically significant on GLM and Qwen. On Inkling they point the same direction but do not clear significance at n = 100.
- **None of the three reaches its official card.** GLM gets within about 5 to 8 points, Inkling within about 5, Qwen within about 15.
- **The 54% → 83% GLM headline needs care.** 54.0% is untouched verbose output from a separate run. The paired, same-run comparison is 67% → 83% against the concise baseline. Both are in the receipts. The paired one is the number to trust.
- **Qwen was scored on 60 items, the others on 100.** A 60-item set has wider error bars.

Receipts: [`wild_z28a…glm53`](registry/receipts/wild_z28a_adaptive_high_duel_gpqa100_glm53.json) · [`repro_wild_z16b…wave66_glm53`](registry/receipts/repro_wild_z16b_gpqa100_wave66_glm53.json) · [`repro_wild_z28a…qwen4_35b`](registry/receipts/repro_wild_z28a_gpqa60_qwen4_35b.json) · [`repro_wild_z16b…qwen4_35b`](registry/receipts/repro_wild_z16b_unseen_gpqa60_qwen4_35b.json) · [`repro_wild_z28a…inkling2_mini`](registry/receipts/repro_wild_z28a_gpqa100_inkling2_mini.json) · [`repro_wild_z16b…inkling2_mini`](registry/receipts/repro_wild_z16b_gpqa100_inkling2_mini.json)

### 3. Long context: 120K-token documents on 32K-context models

<p align="center">
  <img src="docs/assets/readme/chart3_triple_lab_longctx_120k.png" width="100%" alt="Long-context retrieval across three labs at 12K and 120K tokens">
</p>

**`WILD-Z17d` (lossless block-grep retrieval).** The model never sees the whole document. The shim pulls the verbatim blocks that matter and hands over only those.

| Model | 12K ledger, raw → shim (n = 40) | 120K stress set, raw → shim (n = 16) |
| :--- | :--- | :--- |
| `GLM-5.3-Flash` | 42.5% → **92.5%**, +23/−3, p = 0.00009, 2.8× faster | **100%** (16/16) |
| `Qwen4-35B-A3B` (32K window) | 20.0% → **80.0%**, +25/−1, p < 0.000001, 2.5× faster | 0% → **68.8%** (11/16) |
| `Inkling-2-Mini` (32K window) | 82.5% → 82.5%, no change | 0% → **81.2%** (13/16), +13/−0, p = 0.00024 |

**`WILD-Z19` (2-hop recursive retrieval, hidden aliases, 120K docs, n = 30).** The baseline here is `WILD-Z17d` with a single hop, not the raw model.

| Model | 1-hop → 2-hop | Paired result |
| :--- | :--- | :--- |
| `GLM-5.3-Flash` | 66.7% → 80.0% | +7/−3, p = 0.34 |
| `Qwen4-35B-A3B` | 56.7% → **86.7%** | +10/−1, p = 0.012 |
| `Inkling-2-Mini` | 30.0% → **90.0%** | +18/−0, p = 0.0000076 |

What holds up:

- **The 0% baselines at 120K are by construction.** A 120K-token document does not fit in a 32K window, so the raw model cannot answer at all. The finding is that a 32K model can work on a document almost four times its window and still get most answers right.
- **On short documents the win depends on the model.** GLM and Qwen struggle with the 12K ledger and gain 50 to 60 points. Inkling already handles 12K fine and gains nothing there.
- **The 120K stress set is 16 items.** The effect is large and one-directional, but it is a small set.
- **The 2-hop gain on GLM is not significant.** It is significant on Qwen and very strong on Inkling.

Receipts: [`wild_z17d…ledger40_glm53`](registry/receipts/wild_z17d_block_grep_ledger40_glm53.json) · [`repro_wild_z17d_ledger40_qwen4_35b`](registry/receipts/repro_wild_z17d_ledger40_qwen4_35b.json) · [`repro_wild_z17d_120k_inkling2_mini`](registry/receipts/repro_wild_z17d_120k_inkling2_mini.json) · [`wild_z19…glm53`](registry/receipts/wild_z19_2hop_hidden_alias_120k_glm53.json) · [`repro_wild_z19…qwen4_35b`](registry/receipts/repro_wild_z19_2hop_hidden_alias_120k_qwen4_35b.json) · [`repro_wild_z19…inkling2_mini`](registry/receipts/repro_wild_z19_2hop_120k_inkling2_mini.json)

### 4. Coding, formal logic, blind audits, dirty data, monorepos

<p align="center">
  <img src="docs/assets/readme/chart4_localdyno_fullstack_impact.png" width="100%" alt="Paired before and after results on coding, formal verification, blind audit, dirty data and monorepo tasks">
</p>

Results are on `GLM-5.3-Flash` unless a second lab is named. Apart from LiveCodeBench, these are task sets I built for this project, not public benchmarks. The baselines are a reasonable default approach to each task, named in the table.

| Task (strategy) | n | Baseline | With shim | Paired result | Speed vs. baseline |
| :--- | ---: | :--- | ---: | :--- | :--- |
| 149-file monorepo, dynamic dispatch (`WILD-Z45`, 50 ms runtime trace) | 36 | Static AST slice: 25.0% | **100%** on GLM and Inkling | +27/−0, p = 1.5e-8 on both labs | 1.6× to 1.8× faster, zero extra LLM calls |
| 2-hop relational join over messy prose (`WILD-Z41`) | 30 | Full document in prompt: 3.3% GLM, 0% Inkling | **96.7%** GLM, **100%** Inkling | +28/−0, p = 7.5e-9 · +30/−0, p = 1.9e-9 | 1.95× and 1.46× faster |
| Messy-prose blind audit (`WILD-Z40`) | 30 | Full document: 6.7% | **96.7%** | +27/−0, p = 1.5e-8 | 1.94× faster |
| Dirty multi-table CSV analytics (`WILD-Z43c`) | 48 | `head -n 5` then code: 2.1% | **85.4%** | +40/−0, p = 1.8e-12 | 2.8× slower |
| Blind cross-document contradiction (`WILD-Z39`) | 40 | Full document: 52.5% | **95.0%** | +18/−1, p = 0.00008 | 4.76× faster, 0.17× tokens |
| LiveCodeBench Hard-32 (`WILD-Z18c`) | 32 | Code race: 59.4% | **84.4%** | +8/−0, p = 0.0078. Second run: 78.1%, +6/−0 | 1.85× slower |
| Zero-test coding, LiveCodeBench-60 (`WILD-Z38b`) | 60 | Solo, no public tests: 46.7% | **60.0%** | +10/−2, p = 0.039 | 3.3× slower |
| Open-SAT formal verification (`WILD-Z35b`) | 60 | Chain-of-thought: 88.3% | **98.3%** | +6/−0, p = 0.031 | 3.1× slower |

Notes on the chart:

- **Monorepo row.** The paired receipt compares against the static-AST slicer at 25.0%. Standard BM25 top-5 RAG scored 0/36 (0.0%) on the same repos.
- **Formal verification row.** The paired receipt compares against plain chain-of-thought at 88.3% → 98.3% (59/60). A single-compiler approach scored 56.7% and is published as an Honest Kill.
- **Dirty data row.** A zero-LLM-call X-ray pre-flight alone (`WILD-Z43b`) reaches 60.4%. A two-turn LLM probe of the same data reached 14.6%.

Receipts: [`z45 glm`](registry/receipts/wild_z45_runtime_trace36_glm53.json) · [`z45 inkling`](registry/receipts/repro_wild_z45_runtime_trace36_inkling2_mini.json) · [`z41 glm`](registry/receipts/wild_z41_2hop_relational_messy30_glm53.json) · [`z41 inkling`](registry/receipts/repro_wild_z41_2hop_relational_messy30_inkling2_mini.json) · [`z40`](registry/receipts/wild_z40_map_extract_messy30_glm53.json) · [`z43c`](registry/receipts/wild_z43c_xray_dual48_glm53.json) · [`z39`](registry/receipts/wild_z39_blind_contradiction40_glm53.json) · [`z18c glm`](registry/receipts/wild_z18c_full_oracle_stack_hard32_glm53.json) · [`z38b`](registry/receipts/wild_z38b_zerotest_nasa_tmr_lcb60_glm53.json) · [`z35b`](registry/receipts/wild_z35b_nasa_dual_compiler_csp60_glm53.json)

## Small model vs. big model: where size still matters

Running the same strategies on a 26.4B model and a 320B model gave the most interesting result in the registry so far.

| Benchmark | `Inkling-2-Mini` (26.4B, about 20 GiB) | `GLM-5.3-Flash` (320B) |
| :--- | ---: | ---: |
| AIME-60, `WILD-Z29b` | **90.0%** (54/60) | **90.0%** (54/60) |
| Unseen GPQA-100, `WILD-Z28a` | 82.0% | 83.0% |
| LiveCodeBench Hard-32, `WILD-Z18c` | 56.2% (18/32) | **84.4%** (27/32) |

With the right inference-time strategy, the small model ties the big one on olympiad math and lands one point behind on graduate science. On hard competitive coding it is not close. The 320B model wins by 28 points, and the coding strategy that added 25 points to GLM added one item to Inkling.

My read: orchestration can recover reasoning that the model already has but does not reliably reach in a single fast pass. It cannot add capability that is not in the weights. Hard coding appears to need the bigger model. That is a hypothesis from three models. I would like to see it tested on more.

## What it costs

Inference-time gains are bought with inference-time compute. The cost is in every receipt.

| Strategy | Gain | Wall time vs. baseline | Tokens vs. baseline |
| :--- | :--- | ---: | ---: |
| `WILD-OMEGA` (math triad) | +3 to +20 pts | 1.65× to 3.2× | 3.3× to 4.9× |
| `WILD-Z29b` (math, top Champion) | +7 to +30 pts | 3.3× to 7.2× | 7.0× to 12.8× |
| `WILD-Z16b` (science) | +4 to +13 pts | 1.4× to 1.7× | 2.0× to 3.0× |
| `WILD-Z28a` (science, top Champion) | +6 to +17 pts | 4.7× to 8.9× | 7.2× to 12.6× |
| `WILD-Z17d`, `Z39`, `Z40`, `Z41`, `Z45` (retrieval and slicing) | +42 to +100 pts | **1.5× to 4.8× faster** | 0.17× to 2.2× |

The split is clean. Strategies that make the model **think more** (math, science, hard coding) cost more time. That is the same trade the official cards make with their 32K to 64K thinking budgets, spent on parallel low-effort calls instead of one long one. Strategies that make the model **read less** (long documents, messy prose, monorepos) are both more accurate and faster, because the model stops wading through text it does not need.

Goal profiles enforce the trade for you. `fast-agent` caps strategies at 1.25× wall time. `max-iq` allows the heavy stacks.

## 44 Honest Kills

These ideas sounded good and failed with receipts. They are published with the same visibility as the wins.

| Idea | Result |
| :--- | :--- |
| Unsolicited LLM probing before a SWE patch | −50 pts at 6.5× tokens |
| One-shot unguarded Python constraint solver | −52 pts on GLM, −36 pts on Qwen |
| Blind one-pass document REPL on long context | −35 pts, +0/−14 |
| Always-verify pass on security tool DAGs | Overrode 23 correct security refusals across two labs |
| Blind anti-sycophancy stripping | −15 pts |
| Devil's Advocate on unanimous GPQA answers | 0 flips across 57 items |
| Fresh-context tool-call check | Exact tie (85/96 vs. 85/96) at 2.35× tokens |
| Hard token truncation on math | −3 to −5 pts |

Kills are not the end of an idea. Six pairs of killed strategies turned into verified wins when combined. The registry calls these Zombie Synergies and hunts for them automatically.

## The six triple-lab strategies

These six have receipts on all three labs. "Significant" means p < 0.05 on that lab's paired run.

| # | Strategy | Domain | Z.ai GLM-5.3 | Alibaba Qwen4-35B | TM Inkling-2-Mini |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `WILD-Z17d` block-grep retrieval | Long context | Significant | Significant | Significant at 120K, flat at 12K |
| 2 | `WILD-Z19` 2-hop retrieval | Long context | Positive, not significant | Significant | Significant |
| 3 | `WILD-OMEGA` three-frame triad | Math | Significant | Significant | Positive, not significant |
| 4 | `WILD-Z16b` | Science | Significant | Significant | Positive, not significant |
| 5 | `WILD-Z28a` | Science | Significant | Significant | Positive, not significant |
| 6 | `WILD-Z18c` oracle coding stack | Coding | Significant | +2/−0, different difficulty tier | +1/−0 |

Every one moved the same direction on every lab, with zero regressions in the coding row. Not every cell is individually significant yet. Filling in this table with more models and more items is the main thing the project needs.

## How it works

LocalDyno sits between your apps and your local model server. You do not rewrite your apps and you do not fork your engine.

```
Your app (any OpenAI-compatible client)
        │   http://127.0.0.1:8080/v1
        ▼
LocalDyno shim (Rust)
   picks the Champion strategy for the task, runs its declarative YAML flow
        │
        ▼
Your engine (TensorFold, vLLM, SGLang, llama.cpp, ExLlamaV3)
```

- **Strategies are about 25 lines of typed YAML.** They are built from 11 safe primitives such as `parallel`, `blind_judge`, `vote`, `stream_watch`, and `sandbox_exec`. No executable scripts enter the registry. Both run model-written Python locally, with different guards. `sandbox_exec` uses an AST allowlist, restricted builtins, a cleared environment, a throwaway temp working directory, and a wall-clock timeout. The `hard_coding` grader (`scripts/code_sandbox_eval.py`) uses a cleared environment, a throwaway temp working directory, and a 15 s timeout, with ordinary Python builtins and no AST filter. Neither is an OS/VM container boundary, so only run them on a machine where that is acceptable.
- **Every claim needs a paired receipt.** Baseline and candidate run on identical items. The receipt stores each item's outcome, token count, and wall time.
- **CI recomputes the statistics.** Six automated gates check the schema, strip private paths and IPs, recompute exact McNemar p and Wilson 95% intervals from the raw items, enforce negative controls, check for collisions with active Champions, and verify attribution.
- **Winners become Champions for their slot.** A slot is layer × model class × task domain × compute tier. Running shims can hot-sync new Champions with no restart.

## Run it

### Open the Interactive Hub UI (`docs/index.html`)

Pick whichever is fastest for you:

1. **Instant in your browser (zero install):** Open **[https://zreich.github.io/localdyno/](https://zreich.github.io/localdyno/)** — live GitHub Pages build synced automatically on every push.
2. **Local live cockpit (connects to your GPU, Run Shim console & Lifetime Token Odometer):** Pass `--open` to `localdyno serve` below, or visit **`http://127.0.0.1:8080`** once the proxy is running. `localdyno serve` serves [`docs/index.html`](docs/index.html) directly at `/`.
3. **Local static preview without building Rust:** Run `python -m http.server 8080 --directory docs` and open **`http://127.0.0.1:8080`**. *(Opening `docs/index.html` directly via `file://` is blocked by browser CORS when loading `data/hub.json`.)*

### Start the LocalDyno Shim (no GPU needed for the demo)

```bash
git clone https://github.com/ZReich/localdyno.git
cd localdyno
cargo build --release

# Check registry schemas, streaming, the coding grader, MCP, and sweeps:
./target/release/localdyno self-test

# Start the shim against the built-in mock server and open the Hub UI in your browser:
./target/release/localdyno serve --upstream mock --bind 127.0.0.1:8080 --open
```

Then point it at your own model server and pick a profile:

```bash
./target/release/localdyno serve \
  --upstream http://127.0.0.1:8890/v1 \
  --profile balanced \
  --bind 127.0.0.1:8080 \
  --open
```

Open **`http://127.0.0.1:8080`** for the Hub UI and point any OpenAI-compatible app at **`http://127.0.0.1:8080/v1`**. Profiles are `balanced` (default), `max-iq`, `fast-agent`, `coding-agent`, and `low-vram`. Send the header `X-Dyno-Bypass: 1` to get a clean baseline passthrough for your own A/B checks.

## Contribute

You never need to write Rust. Every contribution is a pull request with YAML and a JSON receipt.

**1. Reproduce a result on your hardware.** This is the most valuable contribution right now.

```bash
# Two-minute viability screen. Never writes to the registry.
localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --strategy wild-omega-en-ja-py --quick

# Full paired run that produces a PR-ready receipt with your credit on it:
localdyno lab reproduce \
  --endpoint http://127.0.0.1:8890/v1 \
  --strategy wild-omega-en-ja-py \
  --submitter-github yourhandle \
  --submitter-x @yourxhandle
```

**2. Import an existing research repo (and how Speed Climbs fit).** If you already have a folder or GitHub repo of past experiments, connect your AI coding agent (Claude Code, OMP, Pi, Antigravity, Codex, OpenCode) to `localdyno mcp --registry .` — on first connect it automatically offers to explore your repo via `localdyno_import_repo` and sort your past work into 3 buckets:
- **Universal inference & sampling strategies** → deduplicated against our Champions, translated into declarative 25-line `strategy.yaml` flows, quick-screened, and paired A/B tested on your GPU.
- **Honest Kills / dead ends** → archived with paired receipts so nobody repeats failed runs and to feed our Kill+Kill Zombie-Synergy lab.
- **Engine kernels & GPU speed climbs** (CUDA/Zig patches, `sm_120`/`sm_121` tuning, model-specific quantizers) → kept out of the universal proxy and flagged for upstream engine PRs (TensorFold, vLLM, llama.cpp, ExLlamaV3). Speed climbs make your engine faster underneath; LocalDyno makes every model smarter on top.

**3. Submit your own strategy, or your own kill.** Write the flow in `registry/strategies/<your-slug>.yaml`, run the paired battery, and open a PR. A clean kill earns the same credit as a win.

**4. Check the gates locally and open the PR.**

```bash
localdyno submit --receipt local_runs/repro_*.json --check-only
localdyno submit --receipt local_runs/repro_*.json --open-pr
```

**5. Dispute a result.** If you cannot reproduce a number, open a dispute issue with your receipt. A failed reproduction is a contribution.

Details are in [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/testing-and-promotion.md](docs/testing-and-promotion.md).

## Known limits

- **One contributor so far.** Every receipt was run by me. Nothing here has been independently reproduced yet.
- **Three models, three labs.** "Universal" is the goal, not a finished claim. Six strategies moving the same direction on three labs is a start.
- **Small sets.** Most runs are 30 to 100 items. Several Inkling results point the right way without clearing significance.
- **Run-to-run variance is real.** The same concise baseline on GLM GPQA-100 scored between 67% and 78% across separate runs. Trust the paired same-run deltas over any cross-run comparison.
- **Official card figures are cited, not measured.** They use different protocols. They are on the charts for scale.
- **Several task sets are custom.** The blind-audit, dirty-data, monorepo, and formal-verification sets were built for this project.

## Credits

Built by Zach Reichert ([@ZReich](https://github.com/ZReich), on X [@Drain29](https://x.com/Drain29)). Contributor credits are in [CREDITS.md](CREDITS.md). Apache-2.0.

If you have a rig, an idea, or a result you think is wrong, come test it: **https://github.com/ZReich/localdyno**
