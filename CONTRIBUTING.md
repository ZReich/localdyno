# Contributing to LocalDyno

LocalDyno makes contributing verified local AI wins, independent reproductions, **honest kills**, and **Zombie-Synergy (Kill + Kill = Win)** discoveries completely frictionless — you **never** need to write Rust or submit untrusted Python scripts.

## 1. Submit a New Strategy (~25-line YAML + JSON Receipt)

1. Add a declarative strategy file in `registry/strategies/<your-slug>.yaml`:
   - Pick a unique kebab-case `id` and its 4-axis `slot` (`layer`, `model_class`, `task_domain`, `compute_tier`).
   - Add your `authors` entry (`name`, `github`, optional `x_handle`) and any `inspired_by` citations so the Leaderboard gives full credit.
   - For `layer: proxy_dag`, express your inference graph strictly using LocalDyno's typed declarative primitives (`chat_call`, `parallel`, `stream_watch`, `detox_relay`, `blind_judge`, `same_ctx_verify`, `vote`, `select`).
   - Declare any known negative collisions in `conflicts_with: [...]` so the Zombie-Synergy auto-lab avoids stacking anti-synergies.

2. Run paired A-vs-B evaluation against your local server (`TensorFold`, `vLLM`, `SGLang`, `llama.cpp`, `ExLlamaV3`, etc.) and drop the generated receipt into `registry/receipts/<slug>.json`:
   ```bash
   localdyno lab reproduce \
     --endpoint http://127.0.0.1:8890/v1 \
     --strategy wild-a6-ortho-triad \
     --engine TensorFold \
     --chip "NVIDIA RTX 4090" \
     --submitter-name "Your Name" \
     --submitter-github "yourhandle" \
     --out-dir registry/receipts
   ```

3. Validate locally & rebuild the hub index before opening your PR:
   ```bash
   localdyno validate --strict
   localdyno build-index
   localdyno self-test
   ```

## 2. Earn `Reproduced` Badges on Existing Champions

Run `localdyno lab reproduce --endpoint http://127.0.0.1:8000/v1 --submitter-github <you>` against your own local model and open a PR with only the generated `registry/receipts/repro_*.json` file. CI automatically recomputes McNemar `p`, Wilson 95% CI, and token ratios, increments the strategy's `Reproduced (Nx)` badge, populates your model's matrix, and adds your handle to the **Contributor Hall of Fame**.

## 3. Hunt Kill + Kill Zombie Synergies

```bash
localdyno lab zombie-sweep \
  --endpoint http://127.0.0.1:8000/v1 \
  --domain science_mcq \
  --submitter-github <you> \
  --out-dir local_runs/zombies
```

Any combination that survives the Stage-1 pilot funnel and then beats the baseline on the Stage-2 **disjoint held-out items** (the receipt carries only those items plus `sweep_trials_count`; a pack with no held-out items yields a `provisional` receipt that cannot dethrone a confirmed Champion) emits a ready-to-PR composite `strategy.yaml` (with `lineage.is_zombie_synergy: true`) and its paired `receipt.json`.

## 4. Non-Negotiable Scientific & Privacy Gates (Enforced Automatically in CI)

* **Item-level paired A-vs-B:** CI recomputes exact two-sided McNemar `p`, Wilson 95% CI, token multiplier, and truncation cap guard from raw items — prose summaries are never trusted blindly.
* **Honest kills earn full credit:** Cleanly falsified ideas (`Honest Kill` / `Control Rejected`) earn leaderboard credit and fuel the Zombie-Synergy combinator.
* **Negative controls:** `whitebox_hooks` / steering / test-time-training receipts must include passing negative controls (e.g., norm-matched random vector, random-soup control, reverse-sign ablation) or CI marks them `control_rejected`.
* **Zero private paths or LAN IPs:** CI rejects `/home/...`, `/Users/...`, `C:\Users\...`, Tailscale/RFC1918 IPs, and API tokens automatically.
