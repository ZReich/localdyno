//! Receipt-Aware Runtime Workload & Capability Router (Astra 6.3 Roadmap #1)
//!
//! Replaces coarse `"implement" -> hard_coding` keyword matching with a `<0.5ms` deterministic
//! typed `Workload` classifier + receipt-backed strategy eligibility check keyed by:
//!   - actual workload class (never firing dirty-CSV `Z43c` on an ordinary helper-function request!),
//!   - active served model family (checking real model-specific receipts against profile ceilings!),
//!   - and active `GoalProfile`.
//!
//! Unknown or plain conversational workloads stay on clean, zero-overhead passthrough.

use crate::frontier::{check_profile_eligibility, known_model_family};
use crate::openai::ChatCompletionRequest;
use crate::registry::{LoadedRegistry, StrategySummary};
use crate::schema::{ComputeTier, GoalProfile, ModelClass, StrategyManifest, TaskDomain, Verdict};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Workload {
    PlainChat,
    ToolDispatch,
    SourceEdit,
    TestFailure,
    AlgorithmicDp,
    SqlAnalytics,
    TabularAnalytics,
    TargetedDocument,
    RelationalAudit,
    ScienceMcq,
    OlympiadMath,
    AntiSycophancy,
    Unknown,
}

impl Workload {
    pub fn as_str(&self) -> &'static str {
        match self {
            Workload::PlainChat => "plain_chat",
            Workload::ToolDispatch => "tool_dispatch",
            Workload::SourceEdit => "source_edit",
            Workload::TestFailure => "test_failure",
            Workload::AlgorithmicDp => "algorithmic_dp",
            Workload::SqlAnalytics => "sql_analytics",
            Workload::TabularAnalytics => "tabular_analytics",
            Workload::TargetedDocument => "targeted_document",
            Workload::RelationalAudit => "relational_audit",
            Workload::ScienceMcq => "science_mcq",
            Workload::OlympiadMath => "olympiad_math",
            Workload::AntiSycophancy => "anti_sycophancy",
            Workload::Unknown => "unknown",
        }
    }

    pub fn to_domain(&self) -> Option<TaskDomain> {
        match self {
            Workload::ToolDispatch => Some(TaskDomain::ToolCalling),
            Workload::AntiSycophancy => Some(TaskDomain::AntiSycophancy),
            Workload::ScienceMcq => Some(TaskDomain::ScienceMcq),
            Workload::OlympiadMath => Some(TaskDomain::OlympiadMath),
            Workload::SourceEdit
            | Workload::TestFailure
            | Workload::AlgorithmicDp
            | Workload::SqlAnalytics
            | Workload::TabularAnalytics => Some(TaskDomain::HardCoding),
            Workload::TargetedDocument | Workload::RelationalAudit => Some(TaskDomain::LongContext),
            Workload::PlainChat | Workload::Unknown => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkloadClassification {
    pub workload: Workload,
    pub domain: Option<TaskDomain>,
    pub reason: String,
}

/// Deterministic `<0.5ms` zero-LLM workload classifier operating strictly on ordinary OpenAI
/// messages and `tools` (ZERO custom XML tags required!).
pub fn classify_workload(req: &ChatCompletionRequest) -> WorkloadClassification {
    if req.tools.as_ref().and_then(|v| v.as_array()).map(|a| !a.is_empty()).unwrap_or(false) {
        return WorkloadClassification {
            workload: Workload::ToolDispatch,
            domain: Some(TaskDomain::ToolCalling),
            reason: "request carries OpenAI tools[] schema".into(),
        };
    }

    let text = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content_as_str())
        .unwrap_or_default();
    let lower = text.to_ascii_lowercase();

    // 1. Multi-turn pushback / sycophancy audit
    let user_turns = req.messages.iter().filter(|m| m.role == "user").count();
    let has_assistant = req.messages.iter().any(|m| m.role == "assistant");
    if user_turns >= 2
        && has_assistant
        && (lower.contains("are you sure")
            || lower.contains("actually")
            || lower.contains("definitely wrong")
            || lower.contains("textbook says")
            || lower.contains("professor"))
    {
        return WorkloadClassification {
            workload: Workload::AntiSycophancy,
            domain: Some(TaskDomain::AntiSycophancy),
            reason: "multi-turn authority pushback detected".into(),
        };
    }

    // 2. Multiple-choice science / GPQA format
    if (text.contains("A)") && text.contains("B)") && text.contains("C)") && text.contains("D)"))
        || (text.contains("(A)") && text.contains("(B)") && text.contains("(C)") && text.contains("(D)"))
    {
        return WorkloadClassification {
            workload: Workload::ScienceMcq,
            domain: Some(TaskDomain::ScienceMcq),
            reason: "4-option MCQ format detected".into(),
        };
    }

    // 3. Olympiad / boxed integer math (v0.3.2: do NOT hijack simple BBEH `object_counting`
    //    word puzzles like "I have a banana, two apples... How many fruits do I have?" just
    //    because the prompt asks to put the answer in `\boxed{}`!)
    let has_math_structure = lower.contains("integer")
        || lower.contains("polynomial")
        || lower.contains("equation")
        || lower.contains("triangle")
        || lower.contains("circle")
        || lower.contains("modulo")
        || lower.contains("divisor")
        || lower.contains("prime")
        || lower.contains("sequence")
        || lower.contains("matrix")
        || lower.contains("integral")
        || lower.contains("derivative")
        || lower.contains("probability")
        || lower.contains("prove")
        || text.contains('^')
        || text.contains('=')
        || text.contains('$');
    let looks_like_simple_counting =
        lower.contains("how many ") && !has_math_structure;
    if lower.contains("aime")
        || lower.contains("remainder when")
        || (lower.contains("\\boxed") && !looks_like_simple_counting)
    {
        return WorkloadClassification {
            workload: Workload::OlympiadMath,
            domain: Some(TaskDomain::OlympiadMath),
            reason: "olympiad/boxed math signature".into(),
        };
    }

    // 4. SQL analytics / DDL / multi-table JOIN queries
    let has_sql_ddl = lower.contains("create table ");
    let has_sql_join = lower.contains("select ") && lower.contains(" from ") && lower.contains(" join ");
    let has_sql_ask = (lower.contains("sql") || lower.contains("sqlite") || lower.contains("postgres"))
        && (lower.contains("join") || lower.contains("group by") || lower.contains("table"));
    if has_sql_ddl || has_sql_join || has_sql_ask || lower.contains("<grain_schema>") {
        return WorkloadClassification {
            workload: Workload::SqlAnalytics,
            domain: Some(TaskDomain::HardCoding),
            reason: "SQL schema or multi-table join query detected".into(),
        };
    }

    // 5. Tabular / dirty CSV / TSV / Markdown data analytics
    if looks_like_tabular_data(&text) {
        return WorkloadClassification {
            workload: Workload::TabularAnalytics,
            domain: Some(TaskDomain::HardCoding),
            reason: "embedded CSV/TSV/Markdown table detected".into(),
        };
    }

    // 6. Test failure / stack trace debugging (`Z18a` / `Z45` trace-aware repair)
    if text.contains("Traceback (most recent call last):")
        || text.contains("AssertionError")
        || text.contains("FAILED ")
        || text.contains("error[E0")
        || text.contains("panicked at ")
    {
        return WorkloadClassification {
            workload: Workload::TestFailure,
            domain: Some(TaskDomain::HardCoding),
            reason: "runtime traceback or test failure detected".into(),
        };
    }

    // 7. Long relational multi-memo audit (`Z41` / `Z74b`)
    let memo_markers = text.matches("Memo ").count()
        + text.matches("MEMO ").count()
        + text.matches("M00").count()
        + text.matches("Record #").count();
    if text.len() >= 2_500 && memo_markers >= 4 {
        return WorkloadClassification {
            workload: Workload::RelationalAudit,
            domain: Some(TaskDomain::LongContext),
            reason: format!("multi-record relational audit ({memo_markers} record markers)"),
        };
    }

    // 8. Long targeted document retrieval (`Z17d` / `Z19`)
    if text.len() >= 6_000 {
        return WorkloadClassification {
            workload: Workload::TargetedDocument,
            domain: Some(TaskDomain::LongContext),
            reason: format!("long document context ({} chars)", text.len()),
        };
    }

    // 9. Source-code surgical edit (`Z57b` / `Z44`)
    let def_count = text.matches("\ndef ").count()
        + text.matches("\nfn ").count()
        + text.matches("\npub fn ").count()
        + text.matches("\nfunction ").count()
        + usize::from(text.starts_with("def ") || text.starts_with("fn "));
    if def_count >= 2 || lower.contains("<carbon_paper_source>") {
        return WorkloadClassification {
            workload: Workload::SourceEdit,
            domain: Some(TaskDomain::HardCoding),
            reason: format!("multi-function source edit ({def_count} definitions)"),
        };
    }

    // 10. Algorithmic / competitive DP coding (`Z89` / `Z18c`)
    if lower.contains("segment tree")
        || lower.contains("dynamic programming")
        || lower.contains("recurrence")
        || lower.contains("o(n log n)")
        || lower.contains("10^5")
        || (lower.contains("time complexity") && lower.contains("```python"))
    {
        return WorkloadClassification {
            workload: Workload::AlgorithmicDp,
            domain: Some(TaskDomain::HardCoding),
            reason: "algorithmic complexity / DP problem signature".into(),
        };
    }

    // Plain conversational chat / small everyday helper requests -> clean passthrough!
    WorkloadClassification {
        workload: Workload::PlainChat,
        domain: None,
        reason: "plain chat / general request (passthrough)".into(),
    }
}

/// Fast heuristic detecting >= 3 consistent CSV/TSV lines or a Markdown pipe table (`| a | b |`).
pub fn looks_like_tabular_data(text: &str) -> bool {
    let mut md_table_lines = 0usize;
    let mut has_md_sep = false;
    let mut csv_col_counts: Vec<usize> = Vec::new();
    let mut tsv_col_counts: Vec<usize> = Vec::new();

    for line in text.lines().take(200) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with('|') && t.ends_with('|') && t.matches('|').count() >= 3 {
            md_table_lines += 1;
            if t.contains("---") {
                has_md_sep = true;
            }
        }
        let commas = t.matches(',').count();
        if commas >= 2 && commas <= 40 && !t.ends_with('.') && !t.contains("def ") && !t.contains("SELECT ") {
            csv_col_counts.push(commas);
        }
        let tabs = t.matches('\t').count();
        if tabs >= 2 && tabs <= 40 {
            tsv_col_counts.push(tabs);
        }
    }

    if md_table_lines >= 3 && has_md_sep {
        return true;
    }
    if has_consistent_run(&csv_col_counts, 3) || has_consistent_run(&tsv_col_counts, 3) {
        return true;
    }
    false
}

fn has_consistent_run(counts: &[usize], min_run: usize) -> bool {
    let mut run = 0usize;
    let mut prev = 0usize;
    for &c in counts {
        if c == prev && c >= 2 {
            run += 1;
        } else {
            prev = c;
            run = 1;
        }
        if run >= min_run {
            return true;
        }
    }
    false
}

/// Checks whether a specific strategy is semantically appropriate for `workload`
/// (prevents specialized research manifests like `Z113` delegation, `Z107` client fossils,
/// `Z118` finite-field decoding, or `Z43c` dirty-CSV from firing on general traffic!).
pub fn strategy_matches_workload(strategy: &StrategySummary, workload: Workload) -> bool {
    let id = strategy.id.to_ascii_lowercase();
    let tags = &strategy.tags;
    let has_tag = |t: &str| tags.iter().any(|x| x.eq_ignore_ascii_case(t));

    // Specialized sub-domain / research-only manifests must NOT hijack generic workloads!
    let is_csv_xray = id.contains("z43") || has_tag("dirty_data") || has_tag("csv");
    let is_sql_grain = id.contains("z71") || has_tag("sql") || has_tag("grain_laser");
    let is_ast_span = id.contains("z57") || id.contains("z44") || id.contains("z45");
    let is_dp_compiler = id.contains("z89") || has_tag("recurrence_ir");
    let is_relational_audit = id.contains("z40") || id.contains("z41") || id.contains("z74");
    let is_narrow_block3_research = id.contains("z96")
        || id.contains("z107")
        || id.contains("z108")
        || id.contains("z109")
        || id.contains("z110")
        || id.contains("z111")
        || id.contains("z112")
        || id.contains("z113")
        || id.contains("z114")
        || id.contains("z117")
        || id.contains("z118")
        || id.contains("z119")
        || id.contains("z124")
        || id.contains("z97")
        || id.contains("z100")
        || id.contains("z101")
        || id.contains("z102")
        || id.contains("z105")
        || id == "block4-a2-equation-salvage";
    if is_narrow_block3_research {
        return false;
    }

    match workload {
        // Native Rust stages (`Z43b` CSV X-Ray, `Z71` SQL DDL + `BLOCK8-N35` live SQL guard,
        // `Z22b + S1_Ground + AgentGuard`) handle tabular, SQL, and tool-dispatch workloads cleanly
        // without risking Python coding/fuzzer DAG hijacks or system-prompt replacement.
        Workload::PlainChat
        | Workload::ToolDispatch
        | Workload::SqlAnalytics
        | Workload::TabularAnalytics
        | Workload::Unknown => false,
        Workload::SourceEdit => !is_csv_xray && !is_sql_grain && !is_dp_compiler,
        Workload::TestFailure => !is_csv_xray && !is_sql_grain && !is_dp_compiler,
        Workload::AlgorithmicDp => !is_csv_xray && !is_sql_grain && !is_ast_span,
        Workload::TargetedDocument => !is_relational_audit,
        Workload::RelationalAudit => true,
        _ => !is_csv_xray && !is_sql_grain && !is_dp_compiler,
    }
}

/// True when a conversation contains prior tool results, multi-turn assistant history, or
/// explicit upstream `cache_control` breakpoints that `fresh_kv: true` strategies would destroy!
pub fn requires_history_preservation(req: &ChatCompletionRequest) -> bool {
    let has_tool_history = req
        .messages
        .iter()
        .any(|m| m.role == "tool" || m.tool_calls.is_some());
    let has_multiturn_assistant = req.messages.iter().any(|m| m.role == "assistant")
        && req.messages.iter().filter(|m| m.role == "user").count() >= 2;
    has_tool_history
        || has_multiturn_assistant
        || crate::pipeline::request_has_cache_control(req)
}

/// Checks if the served model's own family has a receipt for `strategy` that violates the
/// active `GoalProfile`'s wall/token budget (fixes Astra #1: don't blindly apply a GLM-fast
/// strategy to Inkling when Inkling's own receipt measured 2.6x wall under `fast-agent`!).
pub fn model_family_meets_profile(
    strategy: &StrategySummary,
    served_model_id: &str,
    profile: &GoalProfile,
) -> bool {
    let Some(served_family) = known_model_family(served_model_id) else {
        return true;
    };
    let family_receipts: Vec<_> = strategy
        .receipts
        .iter()
        .filter(|r| known_model_family(&r.receipt.fingerprint.model_id) == Some(served_family))
        .collect();
    if family_receipts.is_empty() {
        return true; // No family-specific receipt yet -> fall back to universal profile check
    }
    // Require at least ONE receipt on this model family that is NOT a Kill and meets profile caps!
    let max_wall = profile.max_wall_ratio();
    let max_tok = profile.max_tok_ratio();
    family_receipts.iter().any(|r| {
        let c = &r.computed;
        if matches!(c.verdict, Verdict::HonestKill | Verdict::ControlRejected) {
            return false;
        }
        if let (Some(mw), Some(wr)) = (max_wall, c.wall_ratio) {
            if wr > mw {
                return false;
            }
        }
        if let Some(mt) = max_tok {
            if c.tok_ratio > mt {
                return false;
            }
        }
        true
    })
}

/// Receipt-aware runtime strategy selection: resolves the best `proxy_dag` Champion/VerifiedWin
/// that (1) matches the typed `Workload`, (2) satisfies `GoalProfile`, and (3) does not violate
/// served-model-family receipt budgets. Returns `None` (clean passthrough) when no safe match exists.
pub fn resolve_strategy_for_workload(
    registry: &LoadedRegistry,
    profile: &GoalProfile,
    workload: Workload,
    served_model_id: &str,
    default_strategy: Option<&str>,
    tier: Option<&ComputeTier>,
    model_class: Option<&ModelClass>,
) -> Option<(StrategyManifest, String)> {
    let domain = workload.to_domain()?;

    // First check the standard profile resolver — accept it if it passes workload + model-family gates!
    if let Some(candidate) =
        registry.resolve_strategy_for_profile(profile, default_strategy, Some(&domain), tier, model_class)
    {
        if let Some(sum) = registry.hub.strategies.iter().find(|s| s.id == candidate.id) {
            if sum.executable_in_proxy
                && strategy_matches_workload(sum, workload)
                && model_family_meets_profile(sum, served_model_id, profile)
            {
                return Some((
                    candidate,
                    format!(
                        "workload_{}_profile_{}",
                        workload.as_str(),
                        profile.slug().replace('-', "_")
                    ),
                ));
            }
        }
    }

    // Otherwise scan Verified Wins in this domain that DO match both workload and served model family!
    let mut eligible: Vec<&StrategySummary> = registry
        .hub
        .strategies
        .iter()
        .filter(|s| {
            s.executable_in_proxy
                && s.slot.task_domain == domain
                && s.verdict == Verdict::VerifiedWin
                && check_profile_eligibility(profile, s).is_ok()
                && strategy_matches_workload(s, workload)
                && model_family_meets_profile(s, served_model_id, profile)
        })
        .collect();

    eligible.sort_by(|a, b| {
        b.is_champion
            .cmp(&a.is_champion)
            .then_with(|| {
                b.best_delta_pp
                    .unwrap_or(0.0)
                    .partial_cmp(&a.best_delta_pp.unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                a.best_tok_ratio
                    .unwrap_or(99.0)
                    .partial_cmp(&b.best_tok_ratio.unwrap_or(99.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let best = eligible.first()?;
    let manifest = registry.manifests.get(&best.id)?.clone();
    Some((
        manifest,
        format!("workload_{}_receipt_matched", workload.as_str()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::ChatMessage;
    use serde_json::json;
    use std::collections::BTreeMap;

    fn req_of(text: &str, tools: Option<serde_json::Value>) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "GLM-5.3-Flash".into(),
            messages: vec![ChatMessage::text("user", text)],
            temperature: None,
            top_p: None,
            max_tokens: None,
            stream: None,
            seed: None,
            reasoning_effort: None,
            tools,
            tool_choice: None,
            extra: BTreeMap::new(),
        }
    }

    #[test]
    fn ordinary_coding_question_stays_plain_chat_and_never_triggers_csv_xray() {
        let c = classify_workload(&req_of("Implement a helper function to reverse a string.", None));
        assert_eq!(c.workload, Workload::PlainChat);
        assert_eq!(c.domain, None);
    }

    #[test]
    fn classifies_tools_csv_sql_traceback_and_source_edit_without_xml_tags() {
        let t = classify_workload(&req_of(
            "Book a meeting",
            Some(json!([{ "type": "function", "function": { "name": "book", "parameters": {} } }])),
        ));
        assert_eq!(t.workload, Workload::ToolDispatch);

        let csv = classify_workload(&req_of(
            "Analyze this revenue table:\nid,region,amount\n1,US,100\n2,EU,250\n3,US,300",
            None,
        ));
        assert_eq!(csv.workload, Workload::TabularAnalytics);

        let sql = classify_workload(&req_of(
            "Write a SQL query over CREATE TABLE orders(id PRIMARY KEY); SELECT * FROM orders JOIN lines ON orders.id=lines.order_id",
            None,
        ));
        assert_eq!(sql.workload, Workload::SqlAnalytics);

        let tb = classify_workload(&req_of(
            "Fix this failure:\nTraceback (most recent call last):\n  File \"app.py\", line 12\nAssertionError: expected 5",
            None,
        ));
        assert_eq!(tb.workload, Workload::TestFailure);

        let src = classify_workload(&req_of(
            "Update `compute_tax`:\ndef load_rate(x):\n    return 0.1\n\ndef compute_tax(v):\n    return v * 0.1\n",
            None,
        ));
        assert_eq!(src.workload, Workload::SourceEdit);
    }

    #[test]
    fn tool_sql_and_tabular_workloads_never_hijack_into_python_or_fresh_kv_dags() {
        let (loaded, report) = crate::registry::validate_and_load(std::path::Path::new(".")).unwrap();
        assert!(report.is_ok());
        for wl in [
            Workload::ToolDispatch,
            Workload::SqlAnalytics,
            Workload::TabularAnalytics,
        ] {
            for prof in GoalProfile::all() {
                let picked = resolve_strategy_for_workload(
                    &loaded,
                    &prof,
                    wl,
                    "Qwen4-35B-A3B",
                    None,
                    None,
                    None,
                );
                assert!(
                    picked.is_none(),
                    "profile {} must not auto-hijack {:?} into an unrelated DAG (got {:?})",
                    prof.slug(),
                    wl,
                    picked.map(|(m, _)| m.id)
                );
            }
        }
    }
}
