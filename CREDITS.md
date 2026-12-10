# Credits & Community Attribution

**LocalDyno** exists to give every local AI researcher, systems hacker, and weekend tinkerer visible credit — whether they discover a new Pareto Champion, reproduce someone else's result on new silicon, uncover a Kill+Kill Zombie Synergy, or publish an honest negative result that saves the community weeks of dead-end work.

## Core Seed Research & Open-Source Foundations

| Project / Contribution | Author / Org | Handle / Link | License | How LocalDyno Uses or Builds on It |
| :--- | :--- | :--- | :--- | :--- |
| **Local AI Lab (203 Silicon Receipts & Wild-AI Overnight Lab)** | Zach Reichert | [`ZReich/local-ai-lab`](https://github.com/ZReich/local-ai-lab) (on X [`@Drain29`](https://x.com/Drain29)) | Apache-2.0 | Seed registry (`EXP-001..231`, `PR-6088`, `WILD-A1..M3`, `WILD-B1..D1`), Honest Instrument Panel UI conventions, privacy/schema CI gates, and Zombie-Synergy (`Kill+Kill=Win`) methodology. |
| **TensorFold** | Ash Hart & contributors | [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (on X [`@ashxhart`](https://x.com/ashxhart)) | Open-source | Primary local Blackwell/Spark serving engine used in the seed receipts and `tf-receipt-v1` tamper-evident verification culture. |
| **MiaAI-Lab** | Mia's AI Lab | [`MiaAI-Lab`](https://github.com/MiaAI-Lab) (on X [`@MiaAI_lab`](https://x.com/MiaAI_lab)) | Open-source | `exl3-fast-quant`, DGX Spark & Blackwell serving recipes, and benchmark methodology reflected in seeded lab entries. |
| **Strata & `llm.asm`** | Alexey Fateev | [`alesha-pro`](https://github.com/alesha-pro) (on X [`@superalesha`](https://x.com/superalesha)) | Open-source | Inspiration for SAM speculative drafters, CUDA Green Context watchdogs, and Mind-Git selective rollback in the seeded silicon catalog. |
| **vLLM, SGLang, llama.cpp, ExLlamaV3** | Community maintainers | `vllm-project/vllm`, `sgl-project/sglang`, `ggml-org/llama.cpp`, `turboderp-org/exllamav3` | Apache-2.0 / MIT | Engine-agnostic OpenAI-compatible local inference targets supported by the LocalDyno proxy and Auto-Lab runner. |
| **Thinking Machines Lab & Qwen** | Open-Weight Labs | `thinkingmachines/Inkling-2-*`, `Qwen/Qwen4-35B-A3B` | Apache-2.0 | Open weights evaluated across the seeded multi-rig receipts (`594B Inkling-2-Small` and `35B Qwen4-35B-A3B`). |
| **DeepConf, Self-Consistency, Chain-of-Draft, DoLa, LASER, SLOT** | Academic & Open-Source Community | See per-strategy `inspired_by` metadata in `registry/strategies/*.yaml` and `CREDITS.md` in `ZReich/local-ai-lab` | Academic / MIT / CC-BY | Prior-art baselines and inspiration cited explicitly on each strategy card and YAML manifest. |

## Contributor Attribution Policy

1. Every `registry/strategies/*.yaml` and `registry/receipts/*.json` file carries structured `authors` / `submitter` metadata (`name`, `github`, optional `x_handle`, `role`) plus `inspired_by` citations.
2. `localdyno build-index` automatically aggregates **Strategy Authors**, **Independent Reproducers**, **Honest Kill Submitters**, **Zombie-Synergy Discoverers**, and **Active Champion Holders** onto the front-page Contributor Hall of Fame.
3. If a link, handle, paper citation, or license is missing or inaccurate, open an issue or PR and we will fix it immediately.
