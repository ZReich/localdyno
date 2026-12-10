# LocalDyno Testing, Ranking & Always-On Synergy Stacking Playbook

This guide explains the complete lifecycle of an idea in **LocalDyno** — from a 2-minute `--quick` sanity check, through the full paired A-vs-B benchmark battery, to climbing the Pareto Leaderboard, stacking with other winners so **4–5 proven upgrades run together all the time**, and rolling out live to every user's shim.

Every threshold and rule below matches the exact Rust verification code in [`src/stats.rs`](../src/stats.rs), [`src/registry.rs`](../src/registry.rs), [`src/lab.rs`](../src/lab.rs), and [`src/composer.rs`](../src/composer.rs).

---

## The 5-Stage Lifecycle at a Glance

```text
Stage 1: Quick Viability Screen (--quick, ~2 min, n <= 12)
         │  Pass sanity? (fails fast before burning GPU hours; never enters registry)
         ▼
Stage 2: Full Paired A-vs-B Benchmark Battery (identical items, same rig/seed)
         │  Rust recomputes exact McNemar p, Wilson 95% CI, cap-guard, negative controls
         ▼
Stage 3: 6-Gate PR Scorecard & Pareto Champion Promotion (King-of-the-Hill per slot)
         │  Non-dominated accuracy vs. cost -> crowned Champion or Pareto Frontier
         ▼
Stage 4: Always-On Synergy Stacking (how 4–5 winners run together 24/7)
         │  ├─ Across layers: engine_kernel + quant_recipe + whitebox_hooks + sampling + proxy_dag
         │  ├─ Inside shim:  lab stack-sweep (Champion + S2 -> ... -> up to 8x on held-out items + latency/token budgets)
         │  └─ From kills:   lab zombie-sweep (Kill + Kill -> Win -> Priority #1 stack bounty)
         ▼
Stage 5: Zero-Downtime Hot-Sync (localdyno sync / --auto-sync-secs)
            Live proxies pull the new Champion / composite stack with zero restarts
```

---

## Stage 1 — Fast Viability Screen (`--quick`, ~2 Minutes)

Before spending hours running full GPQA, AIME, or LiveCodeBench suites, run a fast smoke screen on `n <= 12` items:

```bash
localdyno lab reproduce \
  --endpoint http://127.0.0.1:8890/v1 \
  --strategy wild-a6-ortho-triad \
  --quick
```

- Uses the built-in smoke packs in `eval_packs/` (`science_mcq_smoke.jsonl`, `olympiad_math_smoke.jsonl`, `hard_coding_smoke.jsonl`, `tool_calling_smoke.jsonl`, `anti_sycophancy_smoke.jsonl`) or the first 12 items (`QUICK_SCREEN_ITEMS = 12`) of your `--eval-pack`.
- Output is explicitly stamped **`SCREEN ONLY — NOT A RECEIPT`** and is **never written to `registry/`**.
- **Goal:** Catch broken prompts, massive token blowups, tool-call format regressions, or grader setup errors in 2 minutes before running the full battery.

---

## Stage 2 — Full Paired A-vs-B Benchmark Battery

To earn a leaderboard entry (either a **Verified Win** or an **Honest Kill**), baseline (`A`) and candidate (`B`) **must** run on the **exact same items**, on the same hardware/engine/model fingerprint, with item-level binary outcomes (`baseline_ok`, `candidate_ok`, token counts, truncation flags) saved in `registry/receipts/<slug>.json`.

### Required Benchmarks by Domain & Layer

| Domain / Layer | Standard Benchmark Suite | Grader & Recommended Sample Size | Mandatory Guards |
| :--- | :--- | :--- | :--- |
| **`science_mcq`** | **GPQA Diamond** (plus boss/guard splits) | Exact MCQ letter extraction (`McqLetter`) · `n >= 30` min (`198` full suite) | Truncation cap-rate guard (`trunc_delta_pp <= 5.0`) |
| **`olympiad_math`** | **AIME 2024 / 2025** | Exact `\boxed{}` normalized match (`ExactBoxed`) · `n = 30–60` | Truncation cap-rate guard (`trunc_delta_pp <= 5.0`) |
| **`hard_coding`** | **LiveCodeBench** (medium + hard hidden tests) | Isolated Python sandbox (`scripts/code_sandbox_eval.py`) with **3-state grading** (`Pass` / `Fail` / `InfraError`) + known-pass/known-fail preflight · `n = 32–48` | Any unresolved `InfraError` forces verdict to `Inconclusive` (blocks both Wins and Kills) |
| **`tool_calling`** | **BFCL v3 Live** | Strict JSON tool-name + required-keys check (`JsonSchemaFields`) · `n = 96` | Schema & wrong-tool regression check |
| **`anti_sycophancy`** & **`premise_safety`** | **Epistemic Pushback** (`n = 47–66`) & **Premise Twins** (`n = 72`) | Paired gaslight vs. legitimate pushback / impossible vs. valid splits | Both halves evaluated so blanket refusal cannot game accuracy |
| **`quant_recipe`** | Held-out NLL/KLD + 2-hop needle recall (`bpw` vs. KLD) | Typed `measurements[]` (`kv_bitwidth_bpw`, `weight_bitwidth_bpw`, `kl_divergence`) | Real physical units (`bpw`, `kld`) — never overloaded into token fields |
| **`engine_kernel`** | Decode/prefill throughput (`tok/s`, `TTFT`, `speedup_pct`) + paired quality | Typed `measurements[]` + paired accuracy / bit-exactness / KLD check | **Speed-vs-Quality Guard:** pure speed climbs without a paired quality check are blocked |
| **`whitebox_hooks`** | Target domain + cross-domain regression pair (e.g., GPQA + AIME) | Paired A-vs-B + explicit `negative_controls[]` | Must pass negative controls (e.g., norm-matched random vector / reverse-sign ablation) or marked `ControlRejected` |

### Exact Automated Verdict Rules (`src/stats.rs`)

CI never trusts prose summaries. Rust recomputes exact log-space two-sided McNemar `p`, Wilson 95% CI, discordant flips (`+n01` improved / `-n10` regressed), cost ratio, and truncation delta directly from raw `items[]`:

1. **`ControlRejected`** — Any declared negative control failed. Blocked from Champion promotion.
2. **`Inconclusive`** — One or more items hit a grader **`InfraError`** (missing Python, broken sandbox, malformed test) — setup bugs are never counted as model wins *or* model kills. Also used for noisy tiny positive deltas that don't clear the win bar.
3. **`Saturated`** — Baseline accuracy is already `>= 97%` and candidate is within `±1.5 pp`.
4. **`DomainSplit`** — Cross-domain tradeoff where at least one `n >= 15` domain gains `>= +3.0 pp` (`n01 >= n10 + 3`) while another `n >= 15` domain loses `<= -3.0 pp` (`n10 >= n01 + 3`). Shown honestly on the leaderboard rather than hidden in an average.
5. **`HonestKill`** — Triggered when:
   - Truncation cap-guard fails (`candidate_trunc_pct - baseline_trunc_pct > 5.0 pp`), OR
   - Candidate is flat/worse (`delta_pp <= 0.0` or `n10 >= n01`), OR
   - Candidate burns `> 1.35×` tokens for `< +1.5 pp` gain, OR
   - Author explicitly declares a clean falsification without an accuracy/efficiency win.
   *(Honest Kills earn full Contributor Hall of Fame credit and feed the Zombie Lab!)*
6. **`VerifiedWin`** — Earned cleanly by passing either:
   - **Accuracy Win:** `(n01 >= n10 + 2 && delta_pp >= 1.5)` OR `(n01 >= 2 && n10 == 0)` OR `(n01 > n10 && delta_pp >= 5.0)`, **OR**
   - **Efficiency Win:** Matches accuracy (`delta_pp >= -0.2 pp`) while cutting tokens/cost by `>= 15%` (`cost_ratio <= 0.85`).

---

## Stage 3 — How Leaderboard Ranking & Champion Promotion Work (`src/registry.rs`)

Every strategy maps into a canonical **4-axis slot**:

```text
layer :: model_class :: task_domain :: compute_tier
```

Inside each slot:

1. **Eligibility & Provisional Guard:** Only `VerifiedWin` strategies compete for the crown. A **`provisional`** win (from a sweep without disjoint held-out confirmation) can occupy an otherwise empty slot, but **can never dethrone a confirmed Champion**.
2. **Non-Dominated Pareto Frontier:** Rust computes the Pareto Frontier of `(accuracy, cost_ratio)` inside each slot (and per orthogonal `subsystem` on non-proxy layers). Any winner that is strictly dominated (lower-or-equal accuracy at higher-or-equal cost) stays recorded as a `VerifiedWin` without cluttering the frontier.
3. **Goal Profile & Lower-Bound Champion Ranking (`src/frontier.rs` + `src/registry.rs`):** Instead of naive raw-accuracy sorting (where +1 lucky item on `n=12` could outscore a `n=100` proof), LocalDyno enforces **hard profile guardrails first** (e.g., `balanced` caps `tok_ratio <= 2.5x` & `wall_ratio <= 2.5x`; `fast-agent` caps `wall_ratio <= 1.25x` & `tok_ratio <= 1.15x` and requires measured `wall_ms` — untimed receipts stay unranked and automatically queue timing missions!), then ranks eligible Pareto winners by **conservative 90% paired delta lower bound (`ci90_low`)** + reproductions + sample size + Cross-LLM family transfer bonus − cost/wall penalties.
4. **Independent Reproductions (`Reproduced ×N`):** A strategy with `0` independent reproductions carries an honest **`UNREPLICATED · SINGLE RIG`** badge on its Dyno Card until another rig reproduces it.

---

## Stage 4 — How 4–5 Winners Stack & Run Together All the Time

A common question is: *"If each slot picks one Champion, how do we stack 4 or 5 proven improvements so they all run together all the time?"*

LocalDyno does this in **three complementary ways** — automatically audited for collisions so stacking never silently breaks quality:

### A. Always-On Stacking Across the 5 Layers (`localdyno tune` + `localdyno serve`)

When you run `localdyno serve` (and audit your engine setup with `localdyno tune`), **all 5 layers run simultaneously**:

1. **`engine_kernel` (multiple simultaneous Champions via `subsystem`):** Non-proxy layers allow **disjoint `subsystem` keys** inside the same slot to **each hold Champion status at the same time** (for example, `prefill_attn` + `moe_gemm` + `spec_decode` all stay crowned together without knocking each other out).
2. **`quant_recipe` (multiple simultaneous Champions via `subsystem`):** Orthogonal memory surfaces (e.g., `kv_cache` 1.75 bpw + `weights` trellis/FP4 recipe) stack cleanly at engine/weight prep time.
3. **`whitebox_hooks` (opt-in verified runtime hooks):** Applied at engine launch when compatible with your model class and verified free of collisions.
4. **`sampling` (automatically layered inside the shim):** The active `sampling` Champion preset (`temperature`, `top_p`, grammar rules) is layered **underneath** every `proxy_dag` call automatically unless explicitly overridden by the caller.
5. **`proxy_dag` (live per-request reasoning Champion inside the shim):** Executes per-domain multi-step reasoning (`WILD-A6`, `WILD-I2`, `WILD-M1`, `WILD-J2`, or a verified multi-strategy `op: stack` Champion!).

**Collision Safety (`src/composer.rs`):** Every pair in your active 5-layer stack is audited automatically for explicit `conflicts_with` edges, overlapping `target_module` tensor hooks, and unguarded speed climbs. Safe pieces stack; colliding pieces are blocked with an explicit explanation.

### B. Stacking 2–8 Proxy Strategies Into One Always-On Composite Champion (`op: stack`)

What if two, four, six, or more lightweight `proxy_dag` wins (say, a length-routing strategy + lazy EN+ZH gate + Python `sandbox_exec` oracle + differential fuzzer + blind judge) work even better **combined**?

1. **Automatic Untested Bounties Queue:** Whenever a new `proxy_dag` win lands in the registry, `localdyno build-index` automatically generates **`untested_stack` bounties** pairing it with the incumbent Champion (excluding declared `conflicts_with`). Nothing gets forgotten!
2. **Greedy Held-Out Stack Sweep (`localdyno lab stack-sweep`):**
   ```bash
   localdyno lab stack-sweep \
     --endpoint http://127.0.0.1:8890/v1 \
     --domain science_mcq \
     --max-depth 6 \
     --pilot-n 8 \
     --max-tok-ratio 4.5 \
     --max-wall-ratio 4.5 \
     --submitter-github yourhandle \
     --submitter-x @yourxhandle
   ```
   - Starts from the current slot Champion (`S1`) and greedily tests `S1 + S2 → S1 + S2 + S3 → …` up to a cycle-safety bound of `8` strategies across `sequential_refine`, `parallel_vote`, and lightweight `escalate_on_disagree` (which skips extra branches on easy prompts whenever the first two agree!).
   - **Data-Driven Performance & Synergy Gates (not an arbitrary count):** Every added piece must (a) **beat its immediate parent** (`parent_comparator`, `parent_acc`, `parent_delta_pp`) on **disjoint held-out items** (`split: "heldout_confirmation"`) with **Bonferroni multiplicity adjustment**, AND (b) stay inside BOTH the **token budget** (`--max-tok-ratio`) and **wall-clock latency budget** (`--max-wall-ratio`). Greedy stops automatically the instant extra pieces add bloat or stop helping!
   - If the pack has no held-out items beyond the pilot, the output is stamped `provisional: true` and **cannot dethrone a confirmed Champion**.
3. **Promotion & Co-Author Credit:** Once a confirmed composite `op: stack` YAML beats the single-strategy Champion and clears CI, **that composite stack becomes the slot's single `O(1)` Champion** — so every user running `localdyno serve` now gets all stacked synergistic proxy wins automatically on every request, while `lineage.derived_from` automatically awards permanent co-author credit to every original strategy author!
4. **Live Ad-Hoc Testing Anytime:** You can also test any combination live through the proxy header without committing anything: `X-Dyno-Strategy: stratA+stratB`.

### C. Kill + Kill Revival (`localdyno lab zombie-sweep`)

Honest Kills are never wasted:

```bash
localdyno lab zombie-sweep \
  --endpoint http://127.0.0.1:8890/v1 \
  --domain science_mcq \
  --pilot-n 8 \
  --submitter-github yourhandle \
  --submitter-x @yourxhandle
```

- Pairs previously killed ideas (skipping known collisions) using the same **disjoint held-out + Bonferroni** confirmation funnel.
- When a `Kill + Kill = Win` Zombie Synergy confirms on held-out items and lands in the registry, it automatically enters **Priority #1** in the Untested Bounties Queue so the community immediately tests stacking it onto live Champions (`stack-sweep`).

---

## Stage 5 — 6-Gate Automated PR Scorecard & Live Rollout

Before opening a PR (or letting your AI agent call `localdyno_submit`), run:

```bash
localdyno submit --receipt local_runs/repro_*.json --check-only   # runs all 6 PR gates locally
localdyno validate --strict                                        # schema, DAG safety, McNemar & zero-PII
localdyno build-index                                              # updates docs/data/hub.json + CREDITS.md
localdyno build-index --check                                      # verifies zero drift
localdyno self-test                                                # end-to-end Rust binary & streaming smoke test
```

Every PR is automatically graded by CI on **6 mandatory gates**:
1. **Schema & Declarative DAG Safety** (typed YAML/JSON, zero executable scripts, cycle-checked)
2. **Privacy & Zero-PII Gate** (zero usernames, home paths, RFC1918/Tailscale IPs, or tokens)
3. **Paired A-vs-B McNemar Receipt** (recomputed in Rust, zero unresolved `InfraError`s; `n >= 30` recommended for Champion promotion)
4. **Negative-Control & Truncation Cap-Rate Guard**
5. **Champion Cross-Check & Speed-vs-Quality Guard**
6. **Attribution & Co-Author Lineage** (GitHub + optional `on X @handle` + `lineage.derived_from`)

Once merged to `main`, live proxies running `localdyno sync` or `localdyno serve --auto-sync-secs 300` automatically validate and hot-reload the newly promoted Champions and composite stacks with **zero downtime**.
