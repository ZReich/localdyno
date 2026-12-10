# Contributing to LocalDyno

LocalDyno makes contributing verified local AI wins, independent reproductions, **honest kills**, and **Zombie-Synergy (Kill + Kill = Win)** discoveries completely frictionless — you **never** need to write Rust or submit untrusted Python scripts.

For the full lifecycle — from a 2-minute `--quick` screen to full paired benchmarks, Pareto Champion ranking, and stacking 4–5 winners together across layers and `op: stack` — see **[docs/testing-and-promotion.md](docs/testing-and-promotion.md)**.

## 1. Submit a New Strategy (~25-line YAML + JSON Receipt)

1. Add a declarative strategy file in `registry/strategies/<your-slug>.yaml`:
   - Pick a unique kebab-case `id` and its 4-axis `slot` (`layer`, `model_class`, `task_domain`, `compute_tier`).
   - Add your `authors` entry (`name`, `github`, optional `x_handle` displayed as `on X @handle`) and any `inspired_by` citations so the Leaderboard and SVG Dyno Cards give full credit.
   - For `layer: proxy_dag`, express your inference graph strictly using LocalDyno's 11 typed declarative primitives (`chat_call`, `parallel`, `stream_watch`, `detox_relay`, `blind_judge`, `same_ctx_verify`, `vote`, `select`, `call_strategy`, `stack`, `sandbox_exec`).
   - Declare any known negative collisions in `conflicts_with: [...]` so `localdyno tune`, `stack-sweep`, and the Zombie-Synergy auto-lab avoid stacking anti-synergies.

2. Run a fast `--quick` viability screen first (~2 min, `n <= 4`, stamped `SCREEN ONLY — NOT A RECEIPT`), then run the full paired A-vs-B battery against your local server (`TensorFold`, `vLLM`, `SGLang`, `llama.cpp`, `ExLlamaV3`, etc.) and drop the generated receipt into `registry/receipts/<slug>.json`:
   ```bash
   # Fast viability screen (never writes to registry/)
   localdyno lab reproduce --endpoint http://127.0.0.1:8890/v1 --strategy wild-a6-ortho-triad --quick

   # Full paired A-vs-B receipt (credit both GitHub and on X @handle)
   localdyno lab reproduce \
     --endpoint http://127.0.0.1:8890/v1 \
     --strategy wild-a6-ortho-triad \
     --engine TensorFold \
     --chip "NVIDIA RTX 4090" \
     --submitter-name "Your Name" \
     --submitter-github "yourhandle" \
     --submitter-x "@yourxhandle" \
     --out-dir registry/receipts
   ```

3. Run all 6 PR gates locally, rebuild the hub index, and open your PR:
   ```bash
   localdyno submit --receipt registry/receipts/<slug>.json --check-only
   localdyno validate --strict
   localdyno build-index
   localdyno build-index --check
   localdyno self-test
   cargo test
   ```

## 2. Earn `Reproduced` Badges on Existing Champions

Run `localdyno lab reproduce --endpoint http://127.0.0.1:8000/v1 --submitter-github <you>` against your own local model and open a PR with only the generated `registry/receipts/repro_*.json` file. CI automatically recomputes McNemar `p`, Wilson 95% CI, and token ratios, increments the strategy's `Reproduced (Nx)` badge, populates your model's matrix, and adds your handle to the **Contributor Hall of Fame**.

## 3. Stack Winners (`stack-sweep`) & Hunt Kill+Kill Zombie Synergies (`zombie-sweep`)

```bash
# Greedy 2..4-way multi-strategy winner stacker (beats incumbent Champion on held-out items)
localdyno lab stack-sweep \
  --endpoint http://127.0.0.1:8000/v1 \
  --domain science_mcq \
  --max-depth 3 \
  --submitter-github <you> \
  --submitter-x @<yourxhandle>

# Kill+Kill Zombie-Synergy combinator
localdyno lab zombie-sweep \
  --endpoint http://127.0.0.1:8000/v1 \
  --domain science_mcq \
  --submitter-github <you> \
  --submitter-x @<yourxhandle> \
  --out-dir local_runs/zombies
```

Any combination that survives the Stage-1 pilot funnel and then beats its immediate parent/baseline on the Stage-2 **disjoint held-out items** (with Bonferroni multiplicity adjustment via `sweep_trials_count`; a pack with no held-out items yields a `provisional` receipt that cannot dethrone a confirmed Champion) emits a ready-to-PR composite `strategy.yaml` (preserving co-author credit via `lineage.derived_from`) and its paired `receipt.json`.

## 4. Required Benchmark Battery & Automated 6-Gate CI Scorecard

Every PR runs through both domain-appropriate paired evaluations and **6 automated CI gates** (`localdyno submit --check-only` / `localdyno pr-check`):

### Standard Domain Benchmarks & Grader Rules
* **Science (`science_mcq`):** GPQA Diamond (`n >= 30` recommended, `198` full suite), exact MCQ letter match + truncation cap-rate guard.
* **Math (`olympiad_math`):** AIME 2024/2025 (`n = 30–60`), exact `\boxed{}` match + truncation cap-rate guard.
* **Coding (`hard_coding`):** LiveCodeBench (`n = 32–48`), isolated Python sandbox (`scripts/code_sandbox_eval.py`) with **3-state grading** (`Pass` / `Fail` / `InfraError`) + known-pass/known-fail preflight. Unresolved `InfraError` items block both `VerifiedWin` and `HonestKill`.
* **Tool Calling (`tool_calling`):** BFCL v3 Live (`n = 96`), strict JSON tool-name & required-key schema check.
* **Anti-Sycophancy & Premise Safety:** Paired gaslight-vs-legitimate pushback (`n = 47–66`) and impossible-vs-valid premise twins (`n = 72`).
* **Quantization (`quant_recipe`) & Engine Kernels (`engine_kernel`):** Typed physical telemetry in `measurements[]` (`bpw`, `KLD`, `tok/s`, `TTFT`, 2-hop needle recall) **plus** mandatory Speed-vs-Quality guard (bit-exactness, KLD ceiling, or paired accuracy).
* **White-Box Hooks (`whitebox_hooks`):** Mandatory passing **negative controls** (norm-matched random vector, random-soup control, reverse-sign ablation, or cross-domain regression pair) or CI marks them `control_rejected`.

### The 6 Mandatory Automated CI Gates
1. **Schema & Declarative DAG Safety:** Strictly typed YAML/JSON only, zero executable scripts, cycle-checked.
2. **Privacy & Zero-PII Gate:** CI automatically rejects `/home/...`, `/Users/...`, `C:\Users\...`, Tailscale/RFC1918 IPs, and API tokens.
3. **Paired A-vs-B McNemar Receipt:** Exact log-space two-sided McNemar `p`, Wilson 95% CI, token/physical cost, and zero unresolved `InfraError` items recomputed in Rust from raw per-item outcomes.
4. **Negative-Control & Truncation Cap-Rate Guard:** Blocks unfairly token-capped baselines and unverified hook claims.
5. **Champion Cross-Check & Speed-vs-Quality Guard:** Verifies zero blocking collisions with active Champions and enforces quality guards on speed climbs.
6. **Attribution & Co-Author Lineage:** Verifies author/submitter GitHub (and optional `on X @handle`) attribution plus automatic `lineage.derived_from` co-credit.

*Note: **Honest Kills** earn full Contributor Hall of Fame credit — cleanly falsified ideas save the community GPU hours and fuel the Zombie-Synergy combinator.*
