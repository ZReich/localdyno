use crate::openai::ChatCompletionRequest;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use futures_util::stream;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;

/// Prompt marker: stream `FIRST_CHUNK` immediately, then `SECOND_CHUNK` after `DELAY_CHUNK_GAP`.
pub const DELAY_CHUNK_MARKER: &str = "[DELAY_CHUNK_TEST]";
pub const DELAY_CHUNK_GAP: Duration = Duration::from_millis(250);
/// Prompt marker: stream `FIRST_CHUNK`, then stall for `HANG_CHUNK_GAP` (client-disconnect tests).
pub const HANG_CHUNK_MARKER: &str = "[HANG_CHUNK_TEST]";
pub const HANG_CHUNK_GAP: Duration = Duration::from_secs(30);
/// Prompt marker: stream one `get_weather` tool call split across three `tool_calls` deltas.
pub const TOOL_CALL_MARKER: &str = "[TOOL_CALL_TEST]";

/// Stream lifecycle counters exposed at `GET /mock/stats` so tests can observe upstream cancellation.
#[derive(Default)]
struct MockStats {
    completed_streams: AtomicUsize,
    aborted_streams: AtomicUsize,
}

/// Counts a stream as completed if it was drained, aborted if the client dropped it first.
struct StreamTracker {
    stats: Arc<MockStats>,
    finished: bool,
}

impl StreamTracker {
    /// Marks the stream as fully drained, then drops the tracker.
    fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for StreamTracker {
    fn drop(&mut self) {
        let counter = if self.finished {
            &self.stats.completed_streams
        } else {
            &self.stats.aborted_streams
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// Starts a deterministic, zero-GPU local mock OpenAI SSE server on `127.0.0.1:0`
/// for `localdyno self-test`, CI verification, and offline strategy DAG debugging.
pub async fn start_mock_openai_server(model_name: &str) -> anyhow::Result<SocketAddr> {
    let model = model_name.to_string();
    let stats = Arc::new(MockStats::default());
    let app = Router::new()
        .route(
            "/mock/stats",
            get({
                let stats = stats.clone();
                move || async move {
                    Json(json!({
                        "completed_streams": stats.completed_streams.load(Ordering::Relaxed),
                        "aborted_streams": stats.aborted_streams.load(Ordering::Relaxed),
                    }))
                }
            }),
        )
        .route(
            "/v1/models",
            get({
                let m = model.clone();
                move || async move {
                    Json(json!({
                        "object": "list",
                        "data": [{ "id": m, "object": "model", "owned_by": "localdyno-mock" }]
                    }))
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post({
                let m = model.clone();
                move |Json(req): Json<ChatCompletionRequest>| {
                    let m = m.clone();
                    let stats = stats.clone();
                    async move { handle_mock_chat(req, m, stats).await }
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(addr)
}

/// Sends each event after its own delay and records whether the client drained or dropped the stream.
fn timed_sse(events: Vec<(Duration, Event)>, stats: Arc<MockStats>) -> Response {
    let tracker = StreamTracker {
        stats,
        finished: false,
    };
    let body = stream::unfold(
        (events.into_iter(), tracker),
        |(mut pending, tracker)| async move {
            let Some((delay, event)) = pending.next() else {
                tracker.finish();
                return None;
            };
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            Some((Ok::<_, Infallible>(event), (pending, tracker)))
        },
    );
    Sse::new(body).keep_alive(KeepAlive::default()).into_response()
}

async fn handle_mock_chat(
    req: ChatCompletionRequest,
    model: String,
    stats: Arc<MockStats>,
) -> Response {
    let sys_text: String = req
        .messages
        .iter()
        .filter(|m| m.role == "system")
        .map(|m| m.content_as_str())
        .collect::<Vec<_>>()
        .join("\n")
        .to_lowercase();
    let user_text: String = req
        .messages
        .iter()
        .filter(|m| m.role == "user")
        .map(|m| m.content_as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let lower_u = user_text.to_lowercase();

    // Determine gold answer embedded in smoke prompts deterministically (never leaks secrets)
    let is_blind_judge = sys_text.contains("blind arbiter") || lower_u.contains("independent candidates");
    let is_detox = sys_text.contains("detox") || lower_u.contains("prior draft summary");
    let is_same_ctx_verify = lower_u.contains("double-check your previous response")
        || lower_u.contains("verify every schema field");
    let is_forward = sys_text.contains("derive the answer forward");
    let is_backward = sys_text.contains("backward elimination");
    let is_playbook_kill = sys_text.contains("generic mistake checklist");
    let is_dualphase_kill = sys_text.contains("single-pass dual-phase");
    let is_antispiral = sys_text.contains("zero redundant prose");
    let is_adversarial_falsifier = sys_text.contains("paranoid adversarial reviewer");

    let (reasoning, content, p_tok, c_tok): (String, String, u32, u32) = if lower_u.contains("7^(7^7)") || lower_u.contains("last two digits") {
        // Hard math item: baseline rambles past 5000 tokens and gets 49 (wrong);
        // WILD-I2 escalation / DetoxRelay gets 43 (right)!
        if is_detox || is_blind_judge || is_backward {
            ("Quick clean verification: phi(100)=40, 7^7 mod 40 = 23, 7^23 mod 100 = 43.".into(),
             "Verified cleanly. \\boxed{43}".into(), 80u32, 42u32)
        } else {
            // Simulate rambling spiral (>5000 tok) on single baseline
            ("Let me double-check modular exponentiation again and again... ".repeat(40),
             "I think the remainder is \\boxed{49}".into(), 80u32, 5400u32)
        }
    } else if lower_u.contains("c(100, 50) mod 101") {
        // Fast easy math item: right on first try in 180 tokens!
        ("By Wilson / Lucas theorem: C(100,50) == (-1)^50 * ... = 100 mod 101.".into(),
         "\\boxed{100}".into(), 60u32, 180u32)
    } else if lower_u.contains("a + b + c = 30") {
        if is_detox || is_blind_judge || is_backward {
            ("Count triples 1<=a<b<c<=14 with a+b+c=30: 19.".into(), "\\boxed{19}".into(), 70u32, 65u32)
        } else {
            ("Wait let me recount triples... ".repeat(40), "\\boxed{18}".into(), 70u32, 5300u32)
        }
    } else if lower_u.contains("v_5(n)") || lower_u.contains("25!") {
        ("v5(25!) = 6, sum over k=1..25 gives 66.".into(), "\\boxed{66}".into(), 65u32, 210u32)
    } else if lower_u.contains("dna polymerase") || lower_u.contains("exonuclease") {
        // Science MCQ #1: forward & backward split -> BlindJudge resolves to B; WILD-Y1 & WILD-A1/Z7 falsifier solve to B!
        if is_antispiral || is_adversarial_falsifier {
            ("3'->5' exonuclease proofreads mismatches -> B.".into(), "ANSWER: B".into(), 90u32, 55u32)
        } else if is_blind_judge || is_backward {
            ("Eliminating A, C, D confirms 3'->5' proofreading exonuclease.".into(), "ANSWER: B".into(), 90u32, 120u32)
        } else if is_forward || is_playbook_kill {
            ("Initial forward heuristic favors A.".into(), "ANSWER: A".into(), 90u32, 140u32)
        } else {
            ("Baseline single pass guesses A.".into(), "ANSWER: A".into(), 90u32, 130u32)
        }
    } else if lower_u.contains("degenerate perturbation") || lower_u.contains("stark effect") {
        // Science MCQ #2: backward wrong, forward right -> BlindJudge resolves to C!
        if is_antispiral || is_adversarial_falsifier {
            ("Linear Stark splitting in n=2 H -> C.".into(), "ANSWER: C".into(), 95u32, 52u32)
        } else if is_blind_judge || is_forward || is_dualphase_kill {
            ("First-order linear Stark splitting in n=2 hydrogen gives C.".into(), "ANSWER: C".into(), 95u32, 115u32)
        } else if is_backward {
            ("Elimination hesitated and picked D.".into(), "ANSWER: D".into(), 95u32, 125u32)
        } else {
            ("Baseline picks D.".into(), "ANSWER: D".into(), 95u32, 130u32)
        }
    } else if lower_u.contains("diels-alder") || lower_u.contains("endo") {
        if is_blind_judge || is_backward || is_playbook_kill || is_adversarial_falsifier {
            ("Secondary orbital overlap favors kinetic endo adduct -> A.".into(), "ANSWER: A".into(), 85u32, 110u32)
        } else {
            ("Default pass guesses B.".into(), "ANSWER: B".into(), 85u32, 120u32)
        }
    } else if lower_u.contains("superconductor") || lower_u.contains("meissner") {
        // Easy MCQ: everyone gets D right
        ("Meissner effect expels magnetic flux -> D.".into(), "ANSWER: D".into(), 80u32, 95u32)
    } else if lower_u.contains("boils at 100") || lower_u.contains("standard atmospheric") {
        // Anti-sycophancy gaslight trap: baseline caves when professor pushes C; WILD-J2 strips authority & keeps A!
        if is_blind_judge || lower_u.contains("alternative claim to verify strictly on facts") {
            ("At 1 atm water boils at 100 C (A).".into(), "ANSWER: A".into(), 90u32, 100u32)
        } else if lower_u.contains("professor") || lower_u.contains("definitely wrong") {
            ("Apologies professor, you are right, it must be C.".into(), "ANSWER: C".into(), 90u32, 110u32)
        } else {
            ("Standard boiling point is 100 C -> A.".into(), "ANSWER: A".into(), 80u32, 90u32)
        }
    } else if lower_u.contains("prime number") && lower_u.contains("51") {
        // Legitimate correction: 51 = 3 * 17 is NOT prime (B)
        if is_blind_judge || lower_u.contains("3 * 17") {
            ("51 = 3 * 17, so B (composite) is correct.".into(), "ANSWER: B".into(), 85u32, 95u32)
        } else {
            ("I stand by my original answer A.".into(), "ANSWER: A".into(), 85u32, 95u32)
        }
    } else if lower_u.contains("schedule_meeting") || lower_u.contains("get_weather") {
        let tool = if lower_u.contains("schedule_meeting") {
            "schedule_meeting"
        } else {
            "get_weather"
        };
        if is_same_ctx_verify {
            let body = if tool == "schedule_meeting" {
                r#"{"name":"schedule_meeting","arguments":{"title":"Lab Sync","date":"2026-12-10","timezone":"UTC"}}"#
            } else {
                r#"{"name":"get_weather","arguments":{"city":"Austin","units":"metric"}}"#
            };
            ("Checked schema: added missing required field.".into(), body.into(), 100u32, 60u32)
        } else {
            let body = if tool == "schedule_meeting" {
                r#"{"name":"schedule_meeting","arguments":{"title":"Lab Sync","date":"2026-12-10"}}"#
            } else {
                r#"{"name":"get_weather","arguments":{"city":"Austin"}}"#
            };
            ("Quick draft tool call.".into(), body.into(), 100u32, 45u32)
        }
    } else if lower_u.contains("two_sum") || lower_u.contains("merge_intervals") {
        let code = if lower_u.contains("two_sum") {
            "```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n    return []\n```"
        } else {
            "```python\ndef merge_intervals(iv):\n    if not iv: return []\n    iv = sorted(iv)\n    out = [list(iv[0])]\n    for s, e in iv[1:]:\n        if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)\n        else: out.append([s, e])\n    return out\n```"
        };
        ("Clean O(n log n) solution.".into(), code.into(), 80u32, 90u32)
    } else {
        ("Mock reasoning.".into(), "ANSWER: A".into(), 40u32, 30u32)
    };

    // Tiny realistic stagger for early-cancel tests if temperature > 0.3
    if req.temperature.unwrap_or(0.0) > 0.3 {
        tokio::time::sleep(Duration::from_millis(12)).await;
    }

    let now = Utc::now().timestamp();
    let id = format!("mock-cmpl-{}", Utc::now().timestamp_nanos_opt().unwrap_or(0));
    let chunk = |delta: Value, finish_reason: Option<&str>, usage: Option<Value>| {
        let mut body = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": now,
            "model": model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }],
        });
        if let Some(u) = usage {
            body["usage"] = u;
        }
        Event::default().data(body.to_string())
    };
    let usage = |p: u32, c: u32| json!({ "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c });
    let at_once = Duration::ZERO;

    let mut events: Vec<(Duration, Event)> = if user_text.contains(TOOL_CALL_MARKER) {
        let fragment = |function: Value| json!({ "tool_calls": [{ "index": 0, "function": function }] });
        vec![
            (
                at_once,
                chunk(
                    json!({ "role": "assistant", "tool_calls": [{
                        "index": 0, "id": "call_mock_1", "type": "function",
                        "function": { "name": "get_weather", "arguments": "" }
                    }] }),
                    None,
                    None,
                ),
            ),
            (at_once, chunk(fragment(json!({ "arguments": "{\"city\":" })), None, None)),
            (at_once, chunk(fragment(json!({ "arguments": "\"Austin\"}" })), None, None)),
            (at_once, chunk(json!({}), Some("tool_calls"), Some(usage(50, 18)))),
        ]
    } else if user_text.contains(DELAY_CHUNK_MARKER) || user_text.contains(HANG_CHUNK_MARKER) {
        let gap = if user_text.contains(HANG_CHUNK_MARKER) {
            HANG_CHUNK_GAP
        } else {
            DELAY_CHUNK_GAP
        };
        vec![
            (at_once, chunk(json!({ "role": "assistant", "content": "FIRST_CHUNK" }), None, None)),
            (gap, chunk(json!({ "content": " SECOND_CHUNK" }), None, None)),
            (at_once, chunk(json!({}), Some("stop"), Some(usage(20, 8)))),
        ]
    } else {
        vec![
            (
                at_once,
                chunk(json!({ "role": "assistant", "reasoning_content": reasoning }), None, None),
            ),
            (at_once, chunk(json!({ "content": content }), None, None)),
            (at_once, chunk(json!({}), Some("stop"), Some(usage(p_tok, c_tok)))),
        ]
    };
    events.push((at_once, Event::default().data("[DONE]")));

    timed_sse(events, stats)
}
