//! Auto-Lab sweep rigor against the zero-GPU mock upstream: held-out confirmation, provisional
//! receipts, parent comparators, sweep multiplicity, and the coding-grader preflight.

use localdyno::evals::preflight_coding_grader;
use localdyno::lab::{run_reproduce, run_stack_sweep, run_zombie_sweep, LabConfig};
use localdyno::mock_server::start_mock_openai_server;
use localdyno::registry::{validate_and_load, LoadedRegistry};
use localdyno::schema::{Receipt, TaskDomain, Verdict};
use localdyno::stats::compute_receipt_stats;
use std::fs;
use std::path::{Path, PathBuf};

/// Single-call strategy the mock answers wrongly on `sci_01` and `sci_02` (50% on the smoke pack).
const WEAK_PARENT: &str = "wild-k1-mistake-playbook-kill";
/// A strategy the mock answers correctly on all four smoke items (kept in the partner pool).
const STRONG_PARTNER: &str = "wild-a6-ortho-triad";

fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn registry() -> LoadedRegistry {
    let (loaded, report) = validate_and_load(repo_root()).unwrap();
    assert!(report.is_ok(), "{:?}", report.errors);
    loaded
}

async fn lab_config(tag: &str) -> LabConfig {
    let mock = start_mock_openai_server("Mock-Local-35B").await.unwrap();
    LabConfig {
        endpoint: format!("http://{mock}/v1"),
        model: Some("Mock-Local-35B".into()),
        secondary_endpoint: None,
        secondary_model: None,
        api_key: None,
        secondary_api_key: None,
        engine_name: "MockSSE".into(),
        hardware_chip: "CPU-Test".into(),
        quant_format: "FP16-Mock".into(),
        submitter_name: "Test Bot".into(),
        submitter_github: "localdyno-bot".into(),
        submitter_x: None,
        max_tokens: localdyno::lab::DEFAULT_LAB_MAX_TOKENS,
        out_dir: std::env::temp_dir().join(format!("localdyno_lab_{tag}_{}", std::process::id())),
    }
}

fn read_receipt(path: &PathBuf) -> Receipt {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn item_ids(receipt: &Receipt) -> Vec<&str> {
    receipt.items.iter().map(|i| i.id.as_str()).collect()
}

/// The real registry's science Champion is perfect on the mock, so nothing can ever beat it.
/// Crown the weak single-call strategy instead and keep a strong same-domain partner in the pool
/// (the universal wrappers such as the blind audit stay eligible too).
fn registry_with_weak_science_champion() -> LoadedRegistry {
    let mut reg = registry();
    for s in &mut reg.hub.strategies {
        if s.slot.task_domain != TaskDomain::ScienceMcq {
            continue;
        }
        s.is_champion = s.id == WEAK_PARENT;
        s.verdict = if s.id == WEAK_PARENT || s.id == STRONG_PARTNER {
            Verdict::VerifiedWin
        } else {
            Verdict::HonestKill
        };
    }
    reg
}

#[tokio::test]
async fn stack_sweep_confirms_on_heldout_items_against_its_parent() {
    let reg = registry_with_weak_science_champion();
    let cfg = lab_config("stack_heldout").await;
    // pilot = [sci_01]; held-out = [sci_02, sci_03, sci_04]
    let rep = run_stack_sweep(&reg, &cfg, &TaskDomain::ScienceMcq, None, 3, 1, 50.0)
        .await
        .unwrap();

    assert_eq!(rep.incumbent_id, WEAK_PARENT);
    assert_eq!((rep.pilot_n, rep.confirmation_n, rep.provisional), (1, 3, false));
    assert_eq!(rep.discoveries.len(), 1, "{rep:?}");
    assert_eq!(rep.best_stack.len(), 2, "{rep:?}");
    assert_eq!(rep.best_stack[0], WEAK_PARENT);

    let d = &rep.discoveries[0];
    assert_eq!(d.parent_id, WEAK_PARENT);
    assert!((d.parent_acc - 2.0 / 3.0).abs() < 1e-9, "parent got sci_03 + sci_04 only: {d:?}");
    assert!((d.candidate_acc - 1.0).abs() < 1e-9, "{d:?}");
    assert!((d.delta_vs_parent_pp - 100.0 / 3.0).abs() < 1e-6);
    assert!((rep.incumbent_acc - d.parent_acc).abs() < 1e-9, "report accuracies use the held-out slice");
    assert!(!d.provisional);

    let receipt = read_receipt(&d.receipt_path);
    assert_eq!(item_ids(&receipt), ["sci_02", "sci_03", "sci_04"], "pilot item must not be reused");
    assert_eq!(receipt.benchmark.split, "heldout_confirmation");
    assert!(!receipt.provisional);
    assert_eq!(receipt.sweep_trials_count, Some(d.sweep_trials_count));
    assert!(d.sweep_trials_count >= 2, "both stack modes were pilot-screened");
    assert_eq!(receipt.parent_comparator.as_deref(), Some(WEAK_PARENT));
    assert!((receipt.parent_acc.unwrap() - 2.0 / 3.0).abs() < 1e-9);
    assert!((receipt.parent_delta_pp.unwrap() - 100.0 / 3.0).abs() < 1e-6);
    assert!(receipt.parent_tok_ratio.unwrap() > 1.0, "a 2-way stack costs more tokens than S1");

    let stats = compute_receipt_stats(&receipt, None);
    assert_eq!(stats.n_items, 3);
    let adj = stats.multiplicity_adjusted_p.expect("sweep receipts carry an adjusted p");
    assert!(adj >= stats.mcnemar_p && adj <= 1.0);
    let _ = fs::remove_dir_all(&cfg.out_dir);
}

#[tokio::test]
async fn stack_sweep_without_heldout_items_is_provisional() {
    let reg = registry_with_weak_science_champion();
    let cfg = lab_config("stack_provisional").await;
    // The pilot swallows the whole 4-item pack: nothing is left to confirm on.
    let rep = run_stack_sweep(&reg, &cfg, &TaskDomain::ScienceMcq, None, 2, 4, 50.0)
        .await
        .unwrap();
    assert!(rep.provisional);
    assert_eq!(rep.discoveries.len(), 1, "{rep:?}");
    let receipt = read_receipt(&rep.discoveries[0].receipt_path);
    assert!(receipt.provisional && rep.discoveries[0].provisional);
    assert_eq!(receipt.benchmark.split, "pilot_provisional");
    assert_eq!(receipt.items.len(), 4);
    assert!(compute_receipt_stats(&receipt, None).provisional);
    let _ = fs::remove_dir_all(&cfg.out_dir);
}

#[tokio::test]
async fn zombie_sweep_marks_pilot_only_wins_provisional() {
    let reg = registry();
    let cfg = lab_config("zombie_provisional").await;
    let rep = run_zombie_sweep(&reg, &cfg, &TaskDomain::ScienceMcq, None, false, 4, 8, 4.0)
        .await
        .unwrap();
    assert!(!rep.discoveries.is_empty(), "{rep:?}");
    for d in &rep.discoveries {
        let receipt = read_receipt(&d.receipt_path);
        assert!(d.provisional && receipt.provisional);
        assert_eq!(receipt.benchmark.split, "pilot_provisional");
        assert_eq!(receipt.sweep_trials_count, Some(rep.combos_considered));
        assert_eq!(d.multiplicity_adjusted_p, Some((d.mcnemar_p * rep.combos_considered as f64).min(1.0)));
    }
    let _ = fs::remove_dir_all(&cfg.out_dir);
}

/// With a working Python the coding pack grades for real; without one the run must refuse to start
/// rather than record every item as a model failure.
#[tokio::test]
async fn coding_evals_never_score_a_broken_grader_as_model_failures() {
    let reg = registry();
    let cfg = lab_config("coding").await;
    let run = run_reproduce(
        &reg,
        &cfg,
        Some("wild-m1-ortho-best-of-2"),
        Some(&TaskDomain::HardCoding),
        None,
    )
    .await;
    match preflight_coding_grader(repo_root()) {
        Ok(()) => {
            let outcomes = run.unwrap();
            let receipt = read_receipt(&outcomes[0].receipt_path);
            assert_eq!(receipt.items.len(), 2);
            assert!(receipt.items.iter().all(|i| !i.infra_error && i.baseline_ok && i.candidate_ok));
            assert_eq!(compute_receipt_stats(&receipt, None).infra_error_count, 0);
        }
        Err(_) => {
            let err = run.expect_err("a broken grader must abort the run").to_string();
            assert!(err.contains("preflight"), "{err}");
        }
    }
    let _ = fs::remove_dir_all(&cfg.out_dir);
}
