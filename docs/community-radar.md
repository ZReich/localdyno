# Community Repo Scout & Open Test Queue

**Last scouted:** 2026-12-10  
**Goal:** Bring the best public ideas from across the local AI community into one apples-to-apples testing ground — crediting every builder with their GitHub repo, license, and X `@handle`, testing ideas head-to-head and for synergies against LocalDyno Champions, and sharing honest Dyno Cards back with the community.

> **Attribution & Honesty Contract:** Every license and mechanism below was verified directly from public repo pages / `LICENSE` files on 2026-12-10. If a link, license, or handle is outdated, open an issue or PR and we will fix it immediately.

---

## Top 10 Community Ideas Queued for Head-to-Head & Synergy Testing

### A. Proxy & Sampling Layer (Testable Today Through `localdyno` — Zero Engine Fork)

| # | Technique & Source Repo | Builder | License | Matchup & Synergy Hypothesis | Quick Viability Screen (`n=4–8`) |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **A1** | **Grammar-Constrained Tool Drafts** — [`guidance-ai/llguidance`](https://github.com/guidance-ai/llguidance) | Microsoft Guidance | MIT | **vs. `WILD-G1`** (same-context schema audit, `1.86×` tok). Test whether ~50µs/tok Earley CFG masks replace the second verify hop on schema-valid tool calls (`~1.0×` tok), keeping `same_ctx_verify` strictly as a semantic fallback. | 8 BFCL tool prompts: PASS if schema-valid `≥ 7/8` at lower tokens than `WILD-G1` and 0 wrong-tool regressions. |
| **A2** | **OpenAI-Server Block-Diffusion Drafter** — [`z-lab/dflash`](https://github.com/z-lab/dflash) | Z Lab / Inco | MIT | **vs. `WILD-I2` & `EXP-224`**. Test `dflash generate openai --base-url` lossless verify speedups under `WILD-I2` length-routing and verify whether faster branches affect `EXP-224` 2-of-3 early cancellation savings. | 6 greedy AIME items: PASS if token IDs are 100% identical to no-drafter baseline AND median tok/s `≥ +15%`. |
| **A3** | **SuffixDrafter v5 + Lazy JSON/Diff Shadow** — [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata) | Alexey Fateev (`@superalesha`) | MIT | **vs. `WILD-M1`** (coding best-of-2, `2.03×` tok). Hypothesis: exact prompt-copy/diff shadow skips the 2-way swarm on mechanical edits while keeping `WILD-M1` for hard algorithmic coding. Negative control on GPQA science. | 4 code-edit + 4 GPQA items: PASS if edit wall time `≤ 0.6×` `WILD-M1` with identical extracted code and no science drop. |
| **A4** | **Basalt Hybrid `--suffix-draft 3`** — [`aktor-lab/Qwen4-Basalt-NVFP4`](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4) | Lasse (`@lasse_ai`) & Niklas Lenz (`@niklaslenz_ai`) | MIT* | **vs. `WILD-I2` & `EXP-224`** on Qwen4-35B. Test excluding suffix-accepted tokens from `WILD-I2`'s 5,000-token thinking watch threshold. | 4 copy-paste code + 4 AIME items: PASS if copy-paste `≥ +8%` tok/s, 0 greedy token diffs, and no AIME drop. |

*\*Note: `aktor-lab/Qwen4-Basalt-NVFP4` (redirect from `Maxrio9/Qwen4-Basalt-NVFP4`) ships an MIT `LICENSE` file; its `NOTICE` prose also mentions Apache-2.0. Its `NOTICE` notes upstream `RadixArk/Qwen4-35B-A3B-Dflash2` omits a license tag.*

### B. Quantization, White-Box Hooks & Engine Kernels

| # | Technique & Source Repo | Builder | License | Matchup & Synergy Hypothesis | Quick Viability Screen (`n=4–8`) |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **B1** | **FITQ Trellis / EXL3 Weight Quant + Fast-Quant** — [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq), [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3), [`MiaAI-Lab/exl3-fast-quant`](https://github.com/MiaAI-Lab/exl3-fast-quant) | `@Morrowmake`, `turboderp`, `@MiaAI_lab` | Apache-2.0 / MIT | **Stack under `EXP-165`** (1.75 bpw KV). Orthogonal memory surfaces (weights vs. KV cache); verify `WILD-D1` scaling stays in BF16/dequant space rather than colliding with weight codebooks. | 4 NLL windows + 4 2-hop needles on Qwen4-35B: PASS if weight KL `≤` EXL3 baseline and needle `≥` uniform 2.00b KV. |
| **B2** | **Lossless NVFP4 FFN Scale & BF16 Embed Pack** — [`Maharajahu/ByteHinge`](https://github.com/Maharajahu/ByteHinge) | Maharajahu (`@ToolBraidComp` / `@dandumt23`) | Apache-2.0 | **Stack under `EXP-165` / `k8v8`**. Zero-loss VRAM savings on FFN scales + embeddings free headroom for longer KV contexts without touching KV numerics. | Restore 8 FFN banks vs. SHA (8/8 exact) + one 8K greedy decode (0 token diffs). |
| **B3** | **HybridQuant `KV4 + S6 + Error Feedback`** — [`skytinstone/hybridquant`](https://github.com/skytinstone/hybridquant) | Minseok Shin | MIT | **Kill+Kill / Synergy candidate with `EXP-165` & `WILD-B7`**. `EXP-165` partitions attention heads; HybridQuant adds error feedback to GDN/Mamba-2 recurrent state (avoiding 4-bit state collapse). | 8 GSM8K + 4 NIAH on Qwen GDN: PASS if EF S6 stays within `≤ 1/8` of BF16 and NIAH `4/4`, while reproducing S4-no-EF drop. |
| **B4** | **Any-Rate Per-Expert Gate-Mass Precision** — [`hoonki2002/Any-Rate`](https://github.com/hoonki2002/Any-Rate) | Hoonki Lee | MIT | **vs. `WILD-D1`** (mid-layer shared-expert scaling: GPQA `+4 pp`, AIME `-5 pp`). Test whether routing extra bits to high-gate-mass routed experts keeps the science gain *without* `WILD-D1`'s AIME drop. | 4 GPQA + 4 AIME: PASS if math does not drop vs. uniform 4-bit while science `≥` uniform. |
| **B5** | **Strict `k8v8` FP8 KV ("Never 4-Bit KV")** — [`SSHdotCodes/qwen4-35b-a3b-pro6000`](https://github.com/SSHdotCodes/qwen4-35b-a3b-pro6000) | `SSHdotCodes` | Apache-2.0 | **Direct falsification test vs. `EXP-165`** (1.75 bpw KV). Measure whether `EXP-165` matches `k8v8` on 32K–128K multi-hop needles or serves strictly as a VRAM-constrained fallback. | 8 needles @ 32K–128K: PASS `k8v8` = `8/8`; flag `EXP-165` tradeoff if needle lags `k8v8` by `≥ 2/8`. |
| **B6** | **Kalibrated Loop `TF_DS_DEPTH=2` (Gate 0 Bit-Exact)** — [`GaelicThunder/Kalibrated-Loop-DeepSeek-V4.1-2x-DGX-Spark`](https://github.com/GaelicThunder/Kalibrated-Loop-DeepSeek-V4.1-2x-DGX-Spark) | `GaelicThunder` | Apache-2.0 | **vs. `WILD-D1` & `WILD-M1`**. Extra recurrent depth improves coding NLL while GPQA stays flat — test cleanly on coding without stacking blindly onto `WILD-D1`'s mid-depth MLP path. | Gate 0 (`TF_DS_LOOP_ZERO=1`) 4/4 bit-exact SHA + 4 LiveCodeBench-hard items without drafter accept collapse (`> 5 pp`). |

---

## Full Verified Community Ecosystem Inventory

Also tracked and credited in [CREDITS.md](../CREDITS.md):

- **Inference Engines:** [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`@ashxhart` / `@tensorfold_dev`, Apache-2.0), [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT), [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (Apache-2.0), [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (Apache-2.0), [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (MIT)
- **Kernels, Serving & Research Repos:** [`MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold`](https://github.com/MiaAI-Lab/Inkling-2-Mini-DGX-Spark-TensorFold) (`@MiaAI_lab`, Apache-2.0), [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) & [`alesha-pro/vllm-cross-model-kv`](https://github.com/alesha-pro/vllm-cross-model-kv) (`@superalesha`, MIT / Apache-2.0), [`dangxingyu/megakernel-zoo`](https://github.com/dangxingyu/megakernel-zoo) (`@xingyudang`, Apache-2.0), [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) (`@SonglinYang4`, MIT), [`RightNow-AI/inkling-b300-kernels`](https://github.com/RightNow-AI/inkling-b300-kernels) (`@Akashi203`, Apache-2.0, archived 2026-12-07), [`michael-stajer/dgx-spark-autoresearch`](https://github.com/michael-stajer/dgx-spark-autoresearch) (`@michaelstajer`, upstream license unresolved as of 2026-12-10).

Want to claim one of these matchups on your rig? Run `localdyno lab reproduce --quick` for a 2-minute viability screen, then submit a full paired receipt via PR!
