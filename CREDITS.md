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
| **DeepConf, Self-Consistency, Chain-of-Draft, DoLa, LASER, SLOT** | Academic & Open-Source Community | See per-strategy `inspired_by` metadata in `registry/strategies/*.yaml` and `CREDITS.md` in `ZReich/local-ai-lab` | Academic / MIT / CC-BY | Prior-art baselines and inspiration cited explicitly on each strategy card and YAML manifest. |

## Evaluated Open-Weight Models & Labs (Auto-Generated)

Because the community tests across dozens of open-weight models and labs, LocalDyno does **not** maintain this list by hand — `localdyno build-index` generates it straight from `registry/receipts/*.json` (grouping by org with automatic HuggingFace links and capping long model lists cleanly) and CI checks it for drift on every PR:

<!-- AUTO-MODELS-START -->
| Open-Weight Lab / Org | Models Evaluated | Receipts | Paired Items | Engines |
| :--- | :--- | :---: | :---: | :--- |
| **DeepSeek** ([`deepseek-ai`](https://huggingface.co/deepseek-ai)) | `deepseek-ai/DeepSeek-V4.1-Flash`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, `deepseek-ai/deepseek-v4.1-flash-1214`, `deepseek-flash`, `deepseek-flash-1214`, `deepseek/deepseek-v4.1-flash-1214` | 208 | 14,817 | DeepSeek API, DeepSeek-API, DeepSeek-Direct-HTTPS, LocalDyno-2Rig-Court (TensorFold + vLLM-V1), LocalDyno-3Rig-Replay, LocalDyno-3Rig-Swarm (TensorFold+DFlash2 + TensorFold + vLLM-V1), LocalDyno-v0.5.0-Rust+DeepSeek-API, LocalDyno-v0.6.0-Rust+DeepSeek-HTTPS, LocalDyno-v0.6.2-Rust+DeepSeek-HTTPS, LocalDyno-v0.6.2-Rust+DeepSeekAPI, LocalDyno-v0.6.4-Rust+opencode-v1.18.18+DeepSeek-API, LocalDyno-v0.6.5-Rust+omp-v19.6.1+OpenRouter, LocalDyno-v0.6.6+v069-DistillProxy+omp-v19.6.1+OpenRouter, LocalDyno-v0.6.6-Rust+omp-v19.6.1+OpenRouter, SGLang+DeepSeek-API, TensorFold, TensorFold+vLLM-V1, vLLM, vLLM V1, vLLM+LocalDyno-Chain-6e502be, vLLM-V1 |
| [**Qwen**](https://huggingface.co/qwen) | `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`, `Qwen4-35B`, `qwen/Qwen4-35B-A3B`, `qwen/Qwen4-35B-A3B-FP8` | 170 | 17,668 | LocalDyno v0.3.1 (Rust Dual-GPU Z106) -> TensorFold, LocalDyno v0.3.1 (Rust) -> TensorFold, LocalDyno v0.4.2 -> SGLang, LocalDyno v0.4.4 -> SGLang, LocalDyno-2Rig-Court (TensorFold + vLLM-V1), LocalDyno-3Rig-Replay, LocalDyno-3Rig-Swarm (TensorFold+DFlash2 + TensorFold + vLLM-V1), LocalDyno-Rust-v0.5.0+TensorFold, LocalDyno-v0.5.0-Rust+SGLang, LocalDyno-v0.6.1-Rust+TensorFold, LocalDyno-v0.6.2-Rust+TensorFold, LocalDyno-v0.6.4-Rust+opencode-v1.18.18+TensorFold, LocalDyno-v0.6.5-Rust+omp-v19.6.1+TensorFold, LocalDyno-v0.6.6+v067-NudgeProxy+opencode-v1.18.18+TensorFold-warmfix, PyTorch, SGLang, SGLang+DeepSeek-API, SGLang+TensorFold, TensorFold, TensorFold + LocalDyno v0.3.1, TensorFold Native, TensorFold+vLLM-V1, llama.cpp / SGLang |
| **Z.AI** ([`zai-org`](https://huggingface.co/zai-org)) | `GLM-5.3-Flash-EXL3-2.5bpw`, `GLM-5.4`, `zai-org/GLM-5.3-Flash` | 133 | 11,855 | LocalDyno-v0.6.1-Rust+Z.AI, LocalDyno-v0.6.2-Rust+Z.AI, LocalDyno-v0.6.2-Rust+ZAI-Coding-HTTPS, LocalDyno-v0.6.3-Rust+opencode-v1.18.18+ZAI-Coding, LocalDyno-v0.6.4-Rust+omp-v19.6.1+ZAI-Coding, LocalDyno-v0.6.4-Rust+opencode-v1.18.18+ZAI-Coding, LocalDyno-v0.6.6-Rust+omp-v19.6.1+ZAI, TensorFold, Z.AI Cloud API, Z.AI-Coding-Plan |
| **Thinking Machines Lab** ([`thinkingmachines`](https://huggingface.co/thinkingmachines)) | `thinkingmachines/Inkling-2-Mini`, `thinkingmachines/Inkling-2-Small-594B`, `thinkingmachines/femto-mini-1.0 (Inkling-2-Mini 6.2GB ternary quant` | 124 | 11,898 | LocalDyno v0.3.1 (Rust Dual-GPU Z106) -> TensorFold, LocalDyno v0.3.1 (Rust) -> TensorFold, LocalDyno v0.4.2 -> SGLang, LocalDyno-3Rig-Replay, LocalDyno-3Rig-Swarm (TensorFold+DFlash2 + TensorFold + vLLM-V1), LocalDyno-v0.5.0-Rust+TensorFold, LocalDyno-v0.6.1-Rust+TensorFold, LocalDyno-v0.6.2-Rust+TensorFold, LocalDyno-v0.6.2-Rust+femtosense-llama.cpp-CUDA, LocalDyno-v0.6.3-Rust+opencode-v1.18.18+TensorFold, LocalDyno-v0.6.4-Rust+omp-v19.6.1+TensorFold, LocalDyno-v0.6.4-Rust+opencode-v1.18.18+TensorFold, LocalDyno-v0.6.5-Rust+omp-v19.6.1+TensorFold, LocalDyno-v0.6.6+v068-AuditProxy+omp-v19.6.1, LocalDyno-v0.6.6-Rust+omp-v19.6.1+TensorFold-sm120, SGLang, SGLang+TensorFold, TensorFold, TensorFold Native, TensorFold-v3.5-DFlash2 |
| [**Google**](https://huggingface.co/google) | `google/gemma-4-31b-it` | 8 | 894 | LocalDyno-v0.6.2-Rust+OpenRouter, OpenRouter, OpenRouter API |
| [**NVIDIA**](https://huggingface.co/nvidia) | `nvidia/nemotron-3-super-120b-a12b` | 7 | 584 | LocalDyno-v0.6.1-Rust+OpenRouter, LocalDyno-v0.6.2-Rust+OpenRouter, OpenRouter, OpenRouter API |
| **Xiaomi MiMo** ([`xiaomi`](https://huggingface.co/xiaomi)) | `xiaomi/mimo-v2.6-flash` | 5 | 532 | LocalDyno-v0.6.2-Rust+OpenRouter, OpenRouter, OpenRouter API |
| **Mistral AI** ([`mistralai`](https://huggingface.co/mistralai)) | `mistralai/mistral-small-2603` | 4 | 720 | OpenRouter API |
| **MiniMax** ([`minimaxai`](https://huggingface.co/minimaxai)) | `minimaxai/minimax-m3.1-flash` | 4 | 104 | LocalDyno-v0.6.0-Rust+OpenRouter, LocalDyno-v0.6.2-Rust+OpenRouter, OpenRouter |
| **Meta Llama** ([`meta-llama`](https://huggingface.co/meta-llama)) | `meta-llama/llama-4-maverick` | 3 | 600 | OpenRouter API |

<sub>Auto-generated from `registry/receipts/*.json` by `localdyno build-index` (10 orgs · 23 models · 666 receipts · 59,672 paired items). Full machine-readable catalog: [`docs/data/hub.json`](docs/data/hub.json).</sub>
<!-- AUTO-MODELS-END -->

## Contributor Attribution Policy

1. Every `registry/strategies/*.yaml` and `registry/receipts/*.json` file carries structured `authors` / `submitter` metadata (`name`, `github`, optional `x_handle`, `role`) plus `inspired_by` citations.
2. `localdyno build-index` automatically aggregates **Strategy Authors**, **Independent Reproducers**, **Honest Kill Submitters**, **Zombie-Synergy Discoverers**, and **Active Champion Holders** onto the front-page Contributor Hall of Fame.
3. If a link, handle, paper citation, or license is missing or inaccurate, open an issue or PR and we will fix it immediately.
