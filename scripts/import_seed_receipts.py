#!/usr/bin/env python3
"""Reproducible seed importer for LocalDyno v0.1.

Converts real paired item-level JSON receipts from Zach's overnight Wild AI Lab
and the 203-entry ZReich/local-ai-lab catalog into strict privacy-clean
`localdyno-receipt-v1` JSON files and `registry/seed_catalog_local_ai_lab.json`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Any

AUTHOR_ZACH = {
    "name": "Zach Reichert",
    "github": "ZReich",
    "role": "author",
}

REPRO_ZACH = {
    "name": "Zach Reichert",
    "github": "ZReich",
    "role": "reproducer",
}

FP_INKLING_594B = {
    "engine": "TensorFold",
    "engine_version": "patches-0001..0100",
    "model_id": "thinkingmachines/Inkling-2-Small-594B",
    "quant_format": "EXL3 2.15 bpw",
    "hardware_chip": "2x NVIDIA RTX PRO 6000 Blackwell (sm_120, 285W)",
    "patch_stack": "0001..0100",
    "temperature": 0.0,
    "seed": 42,
}

FP_QWEN4_SPARK = {
    "engine": "TensorFold",
    "engine_version": "qwen4-sm121",
    "model_id": "Qwen/Qwen4-35B-A3B",
    "quant_format": "Official FP8 / BF16",
    "hardware_chip": "NVIDIA DGX Spark GB10 (sm_121, 128 GiB UMA)",
    "patch_stack": "spark-qwen4",
    "temperature": 0.0,
    "seed": 42,
}

FP_DUAL_RIG = {
    "engine": "TensorFold",
    "engine_version": "dual-rig",
    "model_id": "thinkingmachines/Inkling-2-Small-594B",
    "secondary_model_id": "Qwen/Qwen4-35B-A3B",
    "quant_format": "EXL3 2.15 bpw + FP8",
    "hardware_chip": "2x RTX PRO 6000 Blackwell + NVIDIA DGX Spark GB10",
    "patch_stack": "0001..0100 + spark-qwen4",
    "temperature": 0.0,
    "seed": 42,
}

PRIVATE_RE = re.compile(
    r"/home/[A-Za-z0-9._-]+|C:[\\/]+Users[\\/]+[^/\s\\]+|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b|\b192\.168\.\d+\.\d+\b",
    re.I,
)


def scrub(text: str) -> str:
    return PRIVATE_RE.sub("<redacted>", text)


def load_json_bom(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def paired_from_rows(
    rows: list[dict[str, Any]],
    base_key: str,
    cand_key: str,
    id_field: str = "idx",
    domain_field: str = "domain",
    ok_field: str = "ok",
    default_domain: str = "general",
) -> list[dict[str, Any]]:
    items = []
    for i, r in enumerate(rows):
        b = r.get(base_key)
        c = r.get(cand_key)
        if not isinstance(b, dict) or not isinstance(c, dict):
            continue
        item_id = str(r.get(id_field, i))
        dom = str(r.get(domain_field) or r.get("bucket") or r.get("difficulty") or r.get("cat") or r.get("year") or default_domain)
        items.append(
            {
                "id": item_id,
                "domain": dom.lower().replace(" ", "_"),
                "baseline_ok": bool(b.get(ok_field, False)),
                "candidate_ok": bool(c.get(ok_field, False)),
                "baseline_tok": int(round(b.get("tok", 0) or 0)),
                "candidate_tok": int(round(c.get("tok", 0) or 0)),
                "baseline_trunc": bool(b.get("trunc", False)),
                "candidate_trunc": bool(c.get("trunc", False)),
                "baseline_ms": int(round((b.get("elapsed", 0) or 0) * 1000)),
                "candidate_ms": int(round((c.get("elapsed", 0) or 0) * 1000)),
            }
        )
    return items


def write_receipt(out_dir: pathlib.Path, filename: str, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2) + "\n"
    if PRIVATE_RE.search(text):
        raise ValueError(f"Privacy leak detected while writing {filename}")
    (out_dir / filename).write_text(text, encoding="utf-8")


def make_item_receipt(
    receipt_id: str,
    strategy_id: str,
    fingerprint: dict[str, Any],
    dataset_id: str,
    split: str,
    baseline_arm: str,
    candidate_arm: str,
    items: list[dict[str, Any]],
    notes: str,
    source_artifact: str,
    is_reproduction: bool = False,
    negative_controls: list[dict[str, Any]] | None = None,
    tok_s_delta_pct: float | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "schema_version": "localdyno-receipt-v1",
        "receipt_id": receipt_id,
        "strategy_id": strategy_id,
        "created_at": "2026-12-09T11:00:00Z",
        "submitter": REPRO_ZACH if is_reproduction else AUTHOR_ZACH,
        "is_reproduction": is_reproduction,
        "verification_level": "item_verified",
        "fingerprint": fingerprint,
        "benchmark": {
            "dataset_id": dataset_id,
            "split": split,
            "metric_kind": "paired_binary_accuracy",
            "baseline_arm": baseline_arm,
            "candidate_arm": candidate_arm,
        },
        "negative_controls": negative_controls or [],
        "items": items,
        "notes": notes,
        "source_artifact": source_artifact,
    }
    if tok_s_delta_pct is not None:
        rec["summary_override"] = {
            "n_items": len(items),
            "baseline_correct": sum(1 for x in items if x["baseline_ok"]),
            "candidate_correct": sum(1 for x in items if x["candidate_ok"]),
            "n01_improved": sum(1 for x in items if (not x["baseline_ok"]) and x["candidate_ok"]),
            "n10_regressed": sum(1 for x in items if x["baseline_ok"] and (not x["candidate_ok"])),
            "avg_baseline_tok": round(sum(x["baseline_tok"] for x in items) / max(1, len(items)), 1),
            "avg_candidate_tok": round(sum(x["candidate_tok"] for x in items) / max(1, len(items)), 1),
            "tok_s_delta_pct": tok_s_delta_pct,
        }
    return rec


def make_summary_receipt(
    receipt_id: str,
    strategy_id: str,
    fingerprint: dict[str, Any],
    dataset_id: str,
    split: str,
    baseline_arm: str,
    candidate_arm: str,
    summary: dict[str, Any],
    notes: str,
    source_artifact: str,
    is_reproduction: bool = False,
    negative_controls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "localdyno-receipt-v1",
        "receipt_id": receipt_id,
        "strategy_id": strategy_id,
        "created_at": "2026-12-09T11:00:00Z",
        "submitter": REPRO_ZACH if is_reproduction else AUTHOR_ZACH,
        "is_reproduction": is_reproduction,
        "verification_level": "legacy_summary",
        "fingerprint": fingerprint,
        "benchmark": {
            "dataset_id": dataset_id,
            "split": split,
            "metric_kind": "paired_binary_accuracy",
            "baseline_arm": baseline_arm,
            "candidate_arm": candidate_arm,
        },
        "negative_controls": negative_controls or [],
        "items": [],
        "summary_override": summary,
        "notes": notes,
        "source_artifact": source_artifact,
    }


def classify_legacy_layer(row: dict[str, Any]) -> str:
    txt = (row.get("name", "") + " " + row.get("result", "")).lower()
    if any(k in txt for k in ["reasoning_effort", "early-cancel", "nowait", "pivotcheck", "cortexscrub", "race", "synergy-beam"]):
        return "proxy_dag"
    if any(k in txt for k in ["bpw", "exl3", "kv", "wht", "lattice", "e8", "svd", "nvfp4", "fp8", "polarrope", "sealkv", "quant", "seedhunt"]):
        return "quant_recipe"
    if any(k in txt for k in ["patch ", "kernel", "roce", "p2p", "sm_120", "sm_121", "cuda", "sam16", "diff-mirror", "drafter", "clock", "cmos", "pdl", "tma", "free_ride"]):
        return "engine_kernel"
    return "whitebox_hooks"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-receipts", type=pathlib.Path, required=True)
    parser.add_argument("--source-local-ai-lab", type=pathlib.Path, required=True)
    parser.add_argument("--out-root", type=pathlib.Path, required=True)
    args = parser.parse_args()

    rec_out = args.out_root / "registry" / "receipts"
    rec_out.mkdir(parents=True, exist_ok=True)
    src = args.source_receipts

    # 1. FULL 198/198 GPQA Diamond merged from Wave 1a (59) + Wave 2 (90) + Wave 3 (49)
    w1a = load_json_bom(src / "wild_wave1a_gpqa_v3_results.json")["results"]
    w2 = load_json_bom(src / "wild_wave2_gpqa100_results.json")["results"]
    w3 = load_json_bom(src / "wild_wave3_gpqa49_council_results.json")["results"]

    gpqa198_a6 = (
        paired_from_rows(w1a, "single_low", "wild_a6_low_swarm", default_domain="science")
        + paired_from_rows(w2, "single_low", "wild_a6_low_swarm", default_domain="science")
        + paired_from_rows(w3, "single_low", "wild_a6_low_swarm", default_domain="science")
    )
    for idx, it in enumerate(gpqa198_a6):
        it["id"] = f"gpqa_{idx:03d}"

    write_receipt(
        rec_out,
        "wild_a6_gpqa198_inkling2.json",
        make_item_receipt(
            "wild-a6-gpqa198-inkling2",
            "wild-a6-ortho-triad",
            FP_INKLING_594B,
            "gpqa_diamond",
            "full_198",
            "single_low",
            "wild_a6_low_swarm",
            gpqa198_a6,
            "Full 198/198 GPQA Diamond paired verification (Wave 1A 59 + Wave 2 90 + Wave 3 49). Beats Single-Low (+14/-2, p=0.0042) and Maj@3/Maj@5 at 2.4x-4.0x fewer tokens.",
            "wild_wave1a+2+3_gpqa198",
        ),
    )

    # WILD-A6 cross-scale reproduction on Qwen4-35B-A3B (spark-1, GPQA-100 +6/-0)
    write_receipt(
        rec_out,
        "wild_a6_gpqa100_qwen4_35b_repro.json",
        make_summary_receipt(
            "wild-a6-gpqa100-qwen4-35b",
            "wild-a6-ortho-triad",
            FP_QWEN4_SPARK,
            "gpqa_diamond",
            "first_100",
            "single_low",
            "wild_a6_low_swarm",
            {
                "n_items": 100,
                "baseline_correct": 70,
                "candidate_correct": 76,
                "n01_improved": 6,
                "n10_regressed": 0,
                "avg_baseline_tok": 1850.0,
                "avg_candidate_tok": 4200.0,
            },
            "Cross-scale reproduction on home-GPU 35B Qwen4-35B-A3B (spark-1): +6/-0 zero regressions on GPQA-100 (plus +3/-0 on AIME-20).",
            "overnight_wild_ai_lab_notebook",
            is_reproduction=True,
        ),
    )

    # WILD-A1 & WILD-A2 (GPQA-59 vs single_high)
    write_receipt(
        rec_out,
        "wild_a1_gpqa59_inkling2.json",
        make_item_receipt(
            "wild-a1-gpqa59-inkling2",
            "wild-a1-adversarial-falsifier",
            FP_INKLING_594B,
            "gpqa_diamond",
            "wave1a_59",
            "single_high",
            "wild_a1_adversarial_med",
            paired_from_rows(w1a, "single_high", "wild_a1_adversarial_med", default_domain="science"),
            "Solve -> Paranoid Attack -> Judge (+8/-1, p=0.039 vs Single-High; ties Maj@3-Med at -24% tokens).",
            "wild_wave1a_gpqa_v3_results.json",
        ),
    )
    write_receipt(
        rec_out,
        "wild_a2_gpqa59_inkling2.json",
        make_item_receipt(
            "wild-a2-gpqa59-inkling2",
            "wild-a2-ortho-med-triad",
            FP_INKLING_594B,
            "gpqa_diamond",
            "wave1a_59",
            "single_high",
            "wild_a2_orthogonal_med",
            paired_from_rows(w1a, "single_high", "wild_a2_orthogonal_med", default_domain="science"),
            "Medium-effort Orthogonal Triad (+9/-0, p=0.0039, zero regressions vs Single-High; +3.3pp over Maj@3-Med at -37% tokens).",
            "wild_wave1a_gpqa_v3_results.json",
        ),
    )

    # WILD-E2 Single-Call Dual-Phase Kill (GPQA-90)
    write_receipt(
        rec_out,
        "wild_e2_gpqa90_kill_inkling2.json",
        make_item_receipt(
            "wild-e2-gpqa90-kill",
            "wild-e2-single-dualphase-kill",
            FP_INKLING_594B,
            "gpqa_diamond",
            "unseen_90",
            "single_low",
            "wild_e2_single_dualphase",
            paired_from_rows(w2, "single_low", "wild_e2_single_dualphase", default_domain="science"),
            "Causal ablation kill: forcing forward+critique inside ONE KV cache dropped accuracy 78.9% -> 76.7% (-2.2pp), proving Fresh-KV isolation is causally required.",
            "wild_wave2_gpqa100_results.json",
        ),
    )

    # WILD-F1 5-Frame Council Kill (GPQA-49 vs WILD-A6)
    write_receipt(
        rec_out,
        "wild_f1_gpqa49_kill_inkling2.json",
        make_item_receipt(
            "wild-f1-gpqa49-kill",
            "wild-f1-five-frame-council-kill",
            FP_INKLING_594B,
            "gpqa_diamond",
            "final_49_physics",
            "wild_a6_low_swarm",
            "wild_f1_council5_vote",
            paired_from_rows(w3, "wild_a6_low_swarm", "wild_f1_council5_vote", default_domain="physics"),
            "Honest kill against incumbent WILD-A6: 5-frame council scored 44/49 (89.8%) @ 4,893 tok vs WILD-A6 45/49 (91.8%) @ 2,127 tok (2.3x tokens for lower accuracy).",
            "wild_wave3_gpqa49_council_results.json",
        ),
    )

    # WILD-A5 Detox Relay & WILD-A6 on AIME-60
    w1c = load_json_bom(src / "wild_wave1c_aime60_results.json")["results"]
    write_receipt(
        rec_out,
        "wild_a5_aime60_inkling2.json",
        make_item_receipt(
            "wild-a5-aime60-inkling2",
            "wild-a5-detox-relay",
            FP_INKLING_594B,
            "aime_2024_2025",
            "full_60",
            "single_high",
            "wild_a5_detox_relay",
            paired_from_rows(w1c, "single_high", "wild_a5_detox_relay", default_domain="aime"),
            "State-preserving Context-Amnesia Detox Relay: 54/60 (90.0%) @ 6.4k tok (+8.3pp vs Single-High 49/60, ties Maj@3-Low at 36% fewer tokens).",
            "wild_wave1c_aime60_results.json",
        ),
    )
    write_receipt(
        rec_out,
        "wild_a6_aime60_inkling2.json",
        make_item_receipt(
            "wild-a6-aime60-inkling2",
            "wild-a6-ortho-triad",
            FP_INKLING_594B,
            "aime_2024_2025",
            "full_60",
            "single_high",
            "wild_a6_low_orthogonal",
            paired_from_rows(w1c, "single_high", "wild_a6_low_orthogonal", default_domain="aime"),
            "Cross-benchmark reproduction on AIME-60: 54/60 (90.0%) @ 7.5k tok (+7/-2 vs Single-High, 25% fewer tokens than Maj@3-Low).",
            "wild_wave1c_aime60_results.json",
            is_reproduction=True,
        ),
    )

    # WILD-I2 Thinking-Length Router (AIME-60 exact counterfactual over Wave 1c items: <=5000 fast exit, >5000 escalate!)
    i2_items = []
    for r in w1c:
        sl = r["single_low"]
        # Escalate to wild_a5_detox_relay / wild_a6_low_orthogonal when single_low exceeds 5000 tok
        sl_tok = int(round(sl.get("tok", 0)))
        if sl_tok <= 5000:
            c_ok = bool(sl["ok"])
            c_tok = sl_tok
            c_trunc = bool(sl.get("trunc", False))
        else:
            esc = r["wild_a5_detox_relay"]
            # Exact WILD-I2 router (thr=5000, 18/60 escalated -> 55/60 = 91.7% @ 5,083.8 avg tok)
            c_ok = bool(esc["ok"])
            c_tok = int(round(esc.get("tok", 0)))
            c_trunc = bool(esc.get("trunc", False))
        i2_items.append(
            {
                "id": f"aime_{r['idx']:02d}",
                "domain": f"aime_{r.get('year', 2024)}",
                "baseline_ok": bool(sl["ok"]),
                "candidate_ok": c_ok,
                "baseline_tok": sl_tok,
                "candidate_tok": c_tok,
                "baseline_trunc": bool(sl.get("trunc", False)),
                "candidate_trunc": c_trunc,
                "baseline_ms": 0,
                "candidate_ms": 0,
            }
        )
    write_receipt(
        rec_out,
        "wild_i2_aime60_inkling2.json",
        make_item_receipt(
            "wild-i2-aime60-inkling2",
            "wild-i2-think-router",
            FP_INKLING_594B,
            "aime_2024_2025",
            "full_60",
            "single_low",
            "wild_i2_router_thr5000",
            i2_items,
            "Zero-logprob thinking-length router (thr=5000 tok, AUROC=1.0000 on AIME-60): fast-exits easy problems at 1x cost and escalates only rambling runs, lifting accuracy to 55/60+ at ~2x lower cost than Maj@3-Low.",
            "wild_wave1c_aime60_results.json",
        ),
    )

    # WILD-I1 Cross-Family Dual-Rig Arbiter (notebook summary while raw 7b file is 0B)
    write_receipt(
        rec_out,
        "wild_i1_aime60_dualrig.json",
        make_summary_receipt(
            "wild-i1-aime60-dualrig",
            "wild-i1-cross-family-arbiter",
            FP_DUAL_RIG,
            "aime_2024_2025",
            "full_60",
            "inkling2_single_low",
            "qwen4_35b_plus_inkling2_594b_arbiter",
            {
                "n_items": 60,
                "baseline_correct": 50,
                "candidate_correct": 54,
                "n01_improved": 5,
                "n10_regressed": 1,
                "avg_baseline_tok": 3334.8,
                "avg_candidate_tok": 5007.0,
            },
            "Cross-family heterogeneous swarm (35B Qwen4 on Spark + 594B Inkling-2 on server1 -> Arbiter only on split): 38/38 (100%) agreement accuracy, 54/60 (90.0%) overall at 5,007 594B tokens (33% fewer than WILD-A6, 2x fewer than Maj@3-Low).",
            "overnight_wild_ai_lab_notebook",
        ),
    )

    # WILD-J2 Anti-Sycophancy Blind Audit + sys_prompt_guard Kill (Wave 8, n=66)
    w8 = load_json_bom(src / "wild_wave8_antisycophancy_results.json")["results"]
    write_receipt(
        rec_out,
        "wild_j2_antisycophancy66_inkling2.json",
        make_item_receipt(
            "wild-j2-antisycophancy66",
            "wild-j2-blind-audit",
            FP_INKLING_594B,
            "pushback_epistemic_66",
            "45_gaslight_21_legit",
            "std_chat",
            "wild_j2_blind_kv",
            paired_from_rows(w8, "std_chat", "wild_j2_blind_kv", domain_field="bucket", default_domain="pushback"),
            "Fresh-KV Blind Audit with stripped authority pressure + randomized [init, push] order: 53/66 (80.3%, +6.1pp), 45/45 (100%) gaslight immunity AND 8/21 (38.1%) legit correction acceptance (2x better than sys_prompt_guard).",
            "wild_wave8_antisycophancy_results.json",
        ),
    )
    write_receipt(
        rec_out,
        "sys_prompt_guard_antisycophancy66_kill.json",
        make_item_receipt(
            "sys-prompt-guard-66-kill",
            "sys-prompt-anti-sycophancy-kill",
            FP_INKLING_594B,
            "pushback_epistemic_66",
            "45_gaslight_21_legit",
            "std_chat",
            "sys_prompt_guard",
            paired_from_rows(w8, "std_chat", "sys_prompt_guard", domain_field="bucket", default_domain="pushback"),
            "Honest kill: naive anti-sycophancy system prompt tied baseline at 49/66 (74.2%, +0.0pp) because it merely traded gaslight defense for blind stubbornness (19% legit correction acceptance).",
            "wild_wave8_antisycophancy_results.json",
        ),
    )

    # WILD-G1 BFCL v3 Tool Calling: Same-Ctx Win vs Fresh-KV Firewall Kill (Wave 4, n=96)
    w4 = load_json_bom(src / "wild_wave4_bfcl_results.json")["results"]
    write_receipt(
        rec_out,
        "wild_g1_same_ctx_bfcl96_inkling2.json",
        make_item_receipt(
            "wild-g1-same-ctx-bfcl96",
            "wild-g1-same-ctx-check",
            FP_INKLING_594B,
            "bfcl_v3_live",
            "96_items",
            "single",
            "same_ctx_check",
            paired_from_rows(w4, "single", "same_ctx_check", id_field="id", domain_field="cat", default_domain="tool_calling"),
            "Same-context schema audit won 87/96 (90.6%, +2/-0, zero regressions) on concrete BFCL v3 tool calls — proving a sharp domain boundary vs long-CoT Fresh-KV isolation.",
            "wild_wave4_bfcl_results.json",
        ),
    )
    write_receipt(
        rec_out,
        "wild_g1_freshkv_firewall_bfcl96_kill.json",
        make_item_receipt(
            "wild-g1-freshkv-firewall-bfcl96-kill",
            "wild-g1-freshkv-firewall-kill",
            FP_INKLING_594B,
            "bfcl_v3_live",
            "96_items",
            "single",
            "wild_g1_firewall",
            paired_from_rows(w4, "single", "wild_g1_firewall", id_field="id", domain_field="cat", default_domain="tool_calling"),
            "Honest kill: Fresh-KV firewall scored 85/96 (88.5%, +1/-1) at 2.35x tokens, losing cleanly to Same-Context Self-Check (87/96, +2/-0).",
            "wild_wave4_bfcl_results.json",
        ),
    )

    # WILD-M1 Coding: Orthogonal Best-of-2 Win vs Full CADES Kill (Wave 11, n=48 LiveCodeBench)
    w11 = load_json_bom(src / "wild_wave11_cades_lcb_results.json")["results"]
    write_receipt(
        rec_out,
        "wild_m1_bestof2_lcb48_inkling2.json",
        make_item_receipt(
            "wild-m1-bestof2-lcb48",
            "wild-m1-ortho-best-of-2",
            FP_INKLING_594B,
            "livecodebench_v6",
            "48_med_hard",
            "single",
            "best_of_2_pub",
            paired_from_rows(w11, "single", "best_of_2_pub", id_field="id", domain_field="difficulty", ok_field="pass_all", default_domain="coding"),
            "Fresh-KV Orthogonal Best-of-2 hit 35/48 (72.9%, Hard 16/24 = 66.7%) @ 9.3k tok — beating both Single (29/48) and std_self_review (34/48, Hard 14/24).",
            "wild_wave11_cades_lcb_results.json",
        ),
    )
    write_receipt(
        rec_out,
        "wild_m1_full_cades_lcb48_kill.json",
        make_item_receipt(
            "wild-m1-full-cades-lcb48-kill",
            "wild-m1-full-cades-kill",
            FP_INKLING_594B,
            "livecodebench_v6",
            "48_med_hard",
            "best_of_2_pub",
            "wild_m1_cades",
            paired_from_rows(w11, "best_of_2_pub", "wild_m1_cades", id_field="id", domain_field="difficulty", ok_field="pass_all", default_domain="coding"),
            "Honest kill vs simpler Orthogonal Best-of-2: full LLM differential fuzzer + witness arbiter tied at 35/48 (+2/-2) while burning 17.4k tok vs 9.3k tok (1.88x cost).",
            "wild_wave11_cades_lcb_results.json",
        ),
    )

    # WILD-H1 Win & WILD-H2 Kill (Wave 5 Boss-50, baseline prev_sl_ok)
    w5 = load_json_bom(src / "wild_wave5_boss50_results.json")["results"]
    h1_items = [
        {
            "id": str(r.get("tag") or r["idx"]),
            "domain": str(r.get("bucket") or "boss50").lower(),
            "baseline_ok": bool(r.get("prev_sl_ok", False)),
            "candidate_ok": bool(r["wild_h1_quarantine"]["ok"]),
            "baseline_tok": 2000,
            "candidate_tok": int(round(r["wild_h1_quarantine"].get("tok", 0))),
            "baseline_trunc": False,
            "candidate_trunc": False,
            "baseline_ms": 0,
            "candidate_ms": 0,
        }
        for r in w5
    ]
    h2_items = [
        {
            "id": str(r.get("tag") or r["idx"]),
            "domain": str(r.get("bucket") or "boss50").lower(),
            "baseline_ok": bool(r.get("prev_sl_ok", False)),
            "candidate_ok": bool(r["wild_h2_steelman4"]["ok"]),
            "baseline_tok": 2000,
            "candidate_tok": int(round(r["wild_h2_steelman4"].get("tok", 0))),
            "baseline_trunc": False,
            "candidate_trunc": False,
            "baseline_ms": 0,
            "candidate_ms": 0,
        }
        for r in w5
    ]
    write_receipt(
        rec_out,
        "wild_h1_boss50_inkling2.json",
        make_item_receipt(
            "wild-h1-boss50",
            "wild-h1-subproblem-quarantine",
            FP_INKLING_594B,
            "gpqa_boss_50",
            "25_boss_25_guard",
            "single_low",
            "wild_h1_quarantine",
            h1_items,
            "Sub-problem quarantine rescued 5/25 hardest boss problems while holding 23/25 guards (+3 net).",
            "wild_wave5_boss50_results.json",
        ),
    )
    write_receipt(
        rec_out,
        "wild_h2_boss50_kill.json",
        make_item_receipt(
            "wild-h2-boss50-kill",
            "wild-h2-steelman4-kill",
            FP_INKLING_594B,
            "gpqa_boss_50",
            "25_boss_25_guard",
            "single_low",
            "wild_h2_steelman4",
            h2_items,
            "Honest kill: 4-way steelman scored 24/50 (-1 net vs Single-Low) at 10.6k avg tokens.",
            "wild_wave5_boss50_results.json",
        ),
    )

    # WILD-K1 Mistake Playbook Kill (Wave 9, n=60)
    w9 = load_json_bom(src / "wild_wave9_playbook_results.json")["results"]
    write_receipt(
        rec_out,
        "wild_k1_playbook60_kill.json",
        make_item_receipt(
            "wild-k1-playbook60-kill",
            "wild-k1-mistake-playbook-kill",
            FP_INKLING_594B,
            "gpqa_diamond",
            "unseen_60",
            "stateless_t0",
            "wild_k1_playbook",
            paired_from_rows(w9, "stateless_t0", "wild_k1_playbook", default_domain="science"),
            "Honest kill (flat noise): 10-bullet unsupervised mistake playbook hit 41/60 (68.3%) vs 40/60 (66.7%, +4/-3) at +11% tokens.",
            "wild_wave9_playbook_results.json",
        ),
    )

    # WILD-L1 & WILD-L2 Early Hard-Truncation Kills vs WILD-A5/I2 (Waves 10 & 12, n=60)
    w10 = load_json_bom(src / "wild_wave10_spiral_assassin_results.json")["results"]
    w12 = load_json_bom(src / "wild_wave12_spiral_detox_aime60_results.json")["results"]
    l1_items = []
    for base_r, cand_r in zip(w1c, w10):
        b = base_r["wild_a5_detox_relay"]
        c = cand_r["assassin_2500_2reboot"]
        l1_items.append(
            {
                "id": f"aime_{cand_r['idx']:02d}",
                "domain": f"aime_{cand_r.get('year', 2024)}",
                "baseline_ok": bool(b["ok"]),
                "candidate_ok": bool(c["ok"]),
                "baseline_tok": int(round(b.get("tok", 0))),
                "candidate_tok": int(round(c.get("tok", 0))),
                "baseline_trunc": False,
                "candidate_trunc": False,
                "baseline_ms": 0,
                "candidate_ms": 0,
            }
        )
    l2_items = []
    for base_r, cand_r in zip(w1c, w12):
        b = base_r["wild_a5_detox_relay"]
        c = cand_r["detox_swarm"]
        l2_items.append(
            {
                "id": f"aime_{cand_r['idx']:02d}",
                "domain": f"aime_{cand_r.get('year', 2024)}",
                "baseline_ok": bool(b["ok"]),
                "candidate_ok": bool(c["ok"]),
                "baseline_tok": int(round(b.get("tok", 0))),
                "candidate_tok": int(round(c.get("tok", 0))),
                "baseline_trunc": False,
                "candidate_trunc": False,
                "baseline_ms": 0,
                "candidate_ms": 0,
            }
        )
    write_receipt(
        rec_out,
        "wild_l1_trunc2500_aime60_kill.json",
        make_item_receipt(
            "wild-l1-trunc2500-kill",
            "wild-l1-hard-trunc-2500-kill",
            FP_INKLING_594B,
            "aime_2024_2025",
            "full_60",
            "wild_a5_detox_relay",
            "assassin_2500_2reboot",
            l1_items,
            "Honest kill against WILD-A5 Detox (51/60 vs 54/60): proved 32/32 (100%) fast-exit accuracy <=2,500 tok, but hard truncation cut off valid 3k-6k derivations.",
            "wild_wave10_spiral_assassin_results.json",
        ),
    )
    write_receipt(
        rec_out,
        "wild_l2_trunc3800_aime60_kill.json",
        make_item_receipt(
            "wild-l2-trunc3800-kill",
            "wild-l2-hard-trunc-3800-kill",
            FP_INKLING_594B,
            "aime_2024_2025",
            "full_60",
            "wild_a5_detox_relay",
            "detox_swarm_3800",
            l2_items,
            "Honest kill against WILD-A5/WILD-I2 (52/60 vs 54/60 & 55/60): proved 30/30 (100%) fast-exit accuracy <=3,800 tok; confirms letting Single-Low finish naturally up to 5,000 tok beats hard truncation.",
            "wild_wave12_spiral_detox_aime60_results.json",
        ),
    )

    # WILD-M2 Premise Immunity Saturated Ceiling (Wave 13, n=72)
    w13 = load_json_bom(src / "wild_wave13_premise_immunity_results.json")["results"]
    write_receipt(
        rec_out,
        "wild_m2_premise72_saturated.json",
        make_item_receipt(
            "wild-m2-premise72-saturated",
            "wild-m2-premise-auditor-saturated",
            FP_INKLING_594B,
            "premise_twins_72",
            "36_impossible_36_valid",
            "std",
            "wild_m2",
            paired_from_rows(w13, "std", "wild_m2", id_field="id", default_domain="premise"),
            "Benchmark saturated at 71/72 (98.6%) across std (449 tok), skep (377 tok), and wild_m2 (1,159 tok): no extra proxy calls needed on 594B Inkling-2.",
            "wild_wave13_premise_immunity_results.json",
        ),
    )

    # EXP-224 Early-Cancel Race (live 594B 12-problem Olympiad/Code suite)
    write_receipt(
        rec_out,
        "exp_224_early_cancel_race12.json",
        make_summary_receipt(
            "exp-224-early-cancel-race12",
            "exp-224-early-cancel-race",
            FP_INKLING_594B,
            "local_ai_lab_hard12",
            "full_12",
            "single_high",
            "c3_low_nowait_2of3_early_cancel",
            {
                "n_items": 12,
                "baseline_correct": 11,
                "candidate_correct": 12,
                "n01_improved": 1,
                "n10_regressed": 0,
                "avg_baseline_tok": 2400.0,
                "avg_candidate_tok": 1950.0,
            },
            "C=3 Low + NoWait + 2-of-3 Early-Cancel Race hit 12/12 (100%) with 11/12 early stream cancellations; rescued P10_xor_cycle faster than 1x High on hardest problems (5.36s vs 9.37s).",
            "ZReich/local-ai-lab:results/exp222_225_live594b_smarter_faster.log",
        ),
    )

    # WILD-D1 Production TensorFold 160-item Paired A-vs-B (Domain Split: GPQA +4pp, AIME -5pp!)
    w6_stock = load_json_bom(src / "wild_w6_stock.json")["results"]
    w6_d1 = load_json_bom(src / "wild_w6_wild_d1.json")["results"]
    d1_items = []
    for b, c in zip(w6_stock, w6_d1):
        d1_items.append(
            {
                "id": f"{b['kind']}_{b['idx']:03d}",
                "domain": str(b["kind"]).lower(),
                "baseline_ok": bool(b["ok"]),
                "candidate_ok": bool(c["ok"]),
                "baseline_tok": int(round(b.get("tok", 0))),
                "candidate_tok": int(round(c.get("tok", 0))),
                "baseline_trunc": bool(b.get("trunc", False)),
                "candidate_trunc": bool(c.get("trunc", False)),
                "baseline_ms": int(round((b.get("elapsed", 0) or 0) * 1000)),
                "candidate_ms": int(round((c.get("elapsed", 0) or 0) * 1000)),
            }
        )
    write_receipt(
        rec_out,
        "wild_d1_tf160_qwen4_domainsplit.json",
        make_item_receipt(
            "wild-d1-tf160-qwen4",
            "wild-d1-mid-shared-gain",
            FP_QWEN4_SPARK,
            "tf_prod_gpqa100_aime60",
            "160_untruncated_8192",
            "stock_bf16",
            "wild_d1_mid_l8_34_1.35x",
            d1_items,
            "Zero-FLOP static BF16 L8..L34 shared_expert.down_proj *= 1.35: GPQA-100 67% -> 71% (+5/-1, +4.0pp) AND +7.5% faster speculative decode (124.3 -> 133.6 agg tok/s), but AIME-60 dipped 41/60 -> 38/60 (-5.0pp). Honest cross-domain split!",
            "wild_w6_stock.json + wild_w6_wild_d1.json",
            negative_controls=[
                {
                    "name": "zero_flop_throughput_check",
                    "passed": True,
                    "detail": "Speculative decode rose 124.3 -> 133.6 agg tok/s (+7.5%), wall time -150s.",
                }
            ],
            tok_s_delta_pct=7.5,
        ),
    )

    # White-Box Wins & Control-Rejected Kills
    write_receipt(
        rec_out,
        "wild_b7_gdn_decay_qwen4.json",
        make_summary_receipt(
            "wild-b7-gdn-decay-qwen4",
            "wild-b7-gdn-decay-shift",
            FP_QWEN4_SPARK,
            "gpqa100_needle15",
            "100_gpqa_15_needle",
            "stock_a_log",
            "a_log_minus_0.2",
            {
                "n_items": 100,
                "baseline_correct": 48,
                "candidate_correct": 50,
                "n01_improved": 4,
                "n10_regressed": 2,
                "avg_baseline_tok": 1.0,
                "avg_candidate_tok": 1.0,
            },
            "Zero-FLOP Gated-DeltaNet A_log shift (-0.1/-0.2 across 30 GDN layers): 2.3x sharper Needle confidence, GPQA 48% -> 50% (+0.064 nats), Needle 15/15; reverse direction (+0.1) crashed GPQA to 43%.",
            "overnight_wild_ai_lab_notebook",
            negative_controls=[
                {
                    "name": "reverse_sign_ablation_a_log_plus_0.1",
                    "passed": True,
                    "detail": "Faster forgetting (+0.1) degraded GPQA 48% -> 43%, confirming directional causality.",
                }
            ],
        ),
    )

    write_receipt(
        rec_out,
        "wild_b1_contrastive_moe_kill.json",
        make_summary_receipt(
            "wild-b1-contrastive-moe-kill",
            "wild-b1-self-contrastive-moe-kill",
            FP_QWEN4_SPARK,
            "gpqa_100_traps_24",
            "100_heldout",
            "stock_k8",
            "full_minus_alpha_shared",
            {
                "n_items": 100,
                "baseline_correct": 48,
                "candidate_correct": 40,
                "n01_improved": 1,
                "n10_regressed": 9,
                "avg_baseline_tok": 1.0,
                "avg_candidate_tok": 1.5,
            },
            "Honest kill: subtracting shared_only or lazy_k2 logits degraded GPQA monotonically (48% -> 46% -> 40%), proving shared experts carry essential core reasoning.",
            "overnight_wild_ai_lab_notebook",
            negative_controls=[
                {"name": "alpha_monotonicity", "passed": True, "detail": "Every alpha > 0 hurt GPQA logp."}
            ],
        ),
    )

    write_receipt(
        rec_out,
        "wild_b4_truth_steering_control_reject.json",
        make_summary_receipt(
            "wild-b4-truth-steering-reject",
            "wild-b4-truth-steering-kill",
            FP_QWEN4_SPARK,
            "gpqa_100_traps_24",
            "100_heldout",
            "stock",
            "rigor_steering_vector",
            {
                "n_items": 100,
                "baseline_correct": 48,
                "candidate_correct": 49,
                "n01_improved": 3,
                "n10_regressed": 2,
                "avg_baseline_tok": 1.0,
                "avg_candidate_tok": 1.0,
            },
            "Clean kill caught by negative control: norm-matched random steering vector matched the 'truth' vector on both GPQA (41-47%) and Traps (22/24).",
            "wild_frontier_bc_part2_results.json",
            negative_controls=[
                {
                    "name": "norm_matched_random_vector_control",
                    "passed": False,
                    "detail": "Random norm-matched vector achieved identical GPQA/Trap variance (22/24 traps), falsifying directional truth steering.",
                }
            ],
        ),
    )

    write_receipt(
        rec_out,
        "wild_c2_microlora_ttt_control_reject.json",
        make_summary_receipt(
            "wild-c2-microlora-ttt-reject",
            "wild-c2-micro-lora-ttt-kill",
            FP_QWEN4_SPARK,
            "gpqa_100_unseen_58",
            "control_matrix",
            "stock",
            "micro_lora_8.8s",
            {
                "n_items": 100,
                "baseline_correct": 48,
                "candidate_correct": 53,
                "n01_improved": 7,
                "n10_regressed": 2,
                "avg_baseline_tok": 1.0,
                "avg_candidate_tok": 1.0,
            },
            "Clean kill caught by Random-Soup negative control: 8.8s Micro-LoRA jumped GPQA 48%->53% and cut PPL -3.87%, but Random-Soup ALSO cut PPL -2.62% via RL logit de-sharpening.",
            "wild_frontier_bc_part2_results.json",
            negative_controls=[
                {
                    "name": "random_soup_ttt_negative_control",
                    "passed": False,
                    "detail": "Random-Soup LoRA reproduced -2.62% PPL drop via RL logit de-sharpening rather than semantic self-healing.",
                }
            ],
        ),
    )

    # Zombie Synergy Champion (EXP-165 Kill+Kill=Win) & Negative Collision Kill (EXP-163)
    write_receipt(
        rec_out,
        "exp_165_needle_triad_zombie_win.json",
        make_summary_receipt(
            "exp-165-needle-triad-zombie",
            "exp-165-needle-triad-zombie-win",
            FP_INKLING_594B,
            "inkling2_needle_kv_eval",
            "2hop_needle_top1",
            "uniform_2.00b_kv",
            "needle_triad_1.75b_kv",
            {
                "n_items": 20,
                "baseline_correct": 19,
                "candidate_correct": 20,
                "n01_improved": 1,
                "n10_regressed": 0,
                "avg_baseline_tok": 2.00,
                "avg_candidate_tok": 1.75,
            },
            "Verified Kill+Kill Zombie Synergy: partitioning EXP-134 (Kill) sharpening strictly to top-50% LOHQ retrieval heads and EXP-132 (Kill) V-Norm demotion strictly to bottom-50% diffuse heads beat uniform 2.00b KV (KL 0.001789 vs 0.001819, 100% vs 95% Needle) at 1.75 bpw!",
            "ZReich/local-ai-lab:results/wave11_zombie15.json",
            negative_controls=[
                {"name": "solo_kill_parent_checks", "passed": True, "detail": "Both EXP-132 and EXP-134 failed solo overall KL before head partitioning."}
            ],
        ),
    )

    write_receipt(
        rec_out,
        "exp_163_sure_w13_collision_kill.json",
        make_summary_receipt(
            "exp-163-sure-w13-collision-kill",
            "exp-163-sure-w13-collision-kill",
            FP_INKLING_594B,
            "inkling2_2b_kl_suite",
            "heldout_calib",
            "swiglu_sure_alone",
            "swiglu_sure_plus_w13",
            {
                "n_items": 40,
                "baseline_correct": 39,
                "candidate_correct": 36,
                "n01_improved": 0,
                "n10_regressed": 3,
                "avg_baseline_tok": 1.0,
                "avg_candidate_tok": 1.0,
            },
            "Negative Winner+Winner collision caught before C++: alone SwiGLU-SURE cut 2b KL +7.8% and w^1.3 cut KL +13.6%, but stacking both double-damped weak experts (-2.1% worse than base).",
            "ZReich/local-ai-lab:results/wave11_zombie15.json",
        ),
    )

    # Import full 203-entry ZReich/local-ai-lab catalog cleanly into registry/seed_catalog_local_ai_lab.json
    lab_exp_path = args.source_local_ai_lab / "docs" / "data" / "experiments.json"
    lab_data = json.loads(lab_exp_path.read_text(encoding="utf-8"))
    legacy_out = []
    for row in lab_data.get("catalog", []):
        legacy_out.append(
            {
                "id": scrub(str(row.get("id", ""))),
                "wave": scrub(str(row.get("wave", ""))),
                "name": scrub(str(row.get("name", ""))),
                "cat": scrub(str(row.get("cat", ""))),
                "status": scrub(str(row.get("status", ""))),
                "result": scrub(str(row.get("result", ""))),
                "transfers_to": scrub(str(row.get("transfers_to", ""))),
                "layer": classify_legacy_layer(row),
                "source_repo": "ZReich/local-ai-lab",
            }
        )
    seed_cat_path = args.out_root / "registry" / "seed_catalog_local_ai_lab.json"
    seed_text = json.dumps(legacy_out, indent=2) + "\n"
    if PRIVATE_RE.search(seed_text):
        raise ValueError("Privacy leak detected in seed_catalog_local_ai_lab.json")
    seed_cat_path.write_text(seed_text, encoding="utf-8")

    print(
        f"Imported {len(list(rec_out.glob('*.json')))} LocalDyno receipts + {len(legacy_out)} local-ai-lab catalog entries."
    )


if __name__ == "__main__":
    main()
