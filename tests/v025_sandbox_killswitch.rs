//! Isolated process-level verification for the authoritative `--no-python-sandbox` /
//! `LOCALDYNO_NO_PYTHON_SANDBOX=1` kill-switch across `src/sandbox.rs` and `src/evals.rs`
//! (runs in its own integration test binary so mutating the process-wide `AtomicBool` never
//! races with parallel tests that exercise the enabled sandbox).

use localdyno::evals::{grade_item_outcome, preflight_coding_grader, EvalItem, GradeOutcome, GraderKind};
use localdyno::openai::ChatMessage;
use localdyno::sandbox::{
    is_python_sandbox_disabled, run_python_sandbox, set_python_sandbox_disabled,
};
use localdyno::schema::SandboxMode;
use std::path::Path;
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn authoritative_sandbox_killswitch_blocks_sandbox_grader_and_preflight() {
    set_python_sandbox_disabled(true);
    assert!(is_python_sandbox_disabled());

    // 1. Direct Python sandbox launch is refused without spawning any interpreter
    let sb = run_python_sandbox(
        "print(1 + 1)".into(),
        None,
        SandboxMode::StdoutVerify,
        2_000,
        CancellationToken::new(),
    )
    .await;
    assert!(!sb.passed);
    assert_eq!(
        sb.blocked_reason.as_deref(),
        Some("python_sandbox_disabled_by_server")
    );

    // 2. Hard-coding preflight refuses to spawn Python (prevents `/dyno/crunch` & `--auto-crunch` bypass)
    let pf = preflight_coding_grader(Path::new("."));
    assert!(pf.is_err());
    let msg = pf.unwrap_err().to_string();
    assert!(
        msg.contains("python_sandbox_disabled_by_server"),
        "unexpected preflight error: {msg}"
    );

    // 3. Direct `CodeSandbox` item grading returns `InfraError` (never a bogus model `Fail`)
    let item = EvalItem {
        id: "ks-1".into(),
        domain: "hard_coding".into(),
        messages: vec![ChatMessage::text("user", "Write add(a, b)")],
        grader: GraderKind::CodeSandbox,
        gold: String::new(),
        required_keys: Vec::new(),
        test_code: Some("assert add(2, 3) == 5".into()),
    };
    let grade = grade_item_outcome(
        Path::new("."),
        &item,
        "```python\ndef add(a, b):\n    return a + b\n```",
    );
    assert_eq!(
        grade,
        GradeOutcome::InfraError("python_sandbox_disabled_by_server".into())
    );

    set_python_sandbox_disabled(false);
}
