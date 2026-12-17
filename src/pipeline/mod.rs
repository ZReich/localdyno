//! LocalDyno 4-Stage Chained Multi-Stage Inference Pipeline
//!
//! Chains four verified, orthogonal stages in deterministic sequence on a single OpenAI-compatible request:
//!   `Stage 1 (Pre-Prompt KV Layout: WILD-Z93)`
//!     `-> Stage 2 (Memory / Bitemporal / Phantom Ledger: WILD-Z65 + Z72 + Z92)`
//!     `-> Stage 3 (Decode Dialect + Carbon Paper / Rosetta: WILD-Z82 + Z57b + Z74b)`
//!     `-> Stage 4 (Opt-In Deterministic Compilers & SQL Fanout Guard: WILD-Z89 + Z71)`
//!
//! Security & Engineering Invariants (hardened per Astra 6.3 audit):
//! - **Zero cross-session bleed:** Requests without an explicit `X-Dyno-Session` / `X-Session-Id`
//!   run strictly stateless (never sharing a global `"default"` mutable session).
//! - **Per-session locking + LRU:** Each session holds its own async `Mutex`, never stalling sibling
//!   sessions during hashing or ledger reduction; distinct session IDs never collide on truncation.
//! - **No untrusted privilege promotion:** User-supplied directives (`<dyno_memory>`, `<grain_schema>`)
//!   are stripped before forwarding and injected ONLY as attributed user-level context (never promoted
//!   into the `system` role), so rejected/future-dated facts never leak and `fresh_kv` never wipes them.
//! - **Honest accounting:** Separates measured counters (`avoided_upstream_calls`, `expanded_output_bytes`,
//!   `estimated_prefix_tokens_reused`) and never adds fabricated token constants.
//! - **Zero TTFT regression on ordinary coding streams:** Only buffers SSE when a post-GPU transform
//!   was explicitly negotiated (`carbon_paper_source`, `grain_profile`, or opt-in Z89 compiler).

pub mod agent_guard;
pub mod assert_repair;
pub mod block_index;
pub mod empty_tool_rescue;
pub mod equation_salvage;
pub mod exact_ops;
pub mod exec_feedback;
pub mod forced_slot;
pub mod formal_verifiers;
pub mod lazy_handle;
pub mod localization_checkpoint;
pub mod memory_ledger;
pub mod model_rescue;
pub mod neuro_symbolic;
pub mod omp_edit;
pub mod patch_guard;
pub mod patch_minimizer;
pub mod prefix_layout;
pub mod prompt_constraints;
pub mod provenance_lock;
pub mod repo_slicer;
pub mod schema_guard;
pub mod shell_effect;
pub mod stage3_decode;
pub mod stage4_compilers;
pub mod swap_router;
pub mod sycophancy_guard;
pub mod thinking_cache;
pub mod tool_firewall;
pub mod type_ripple;

use crate::openai::{ChatCompletionRequest, ChatMessage};
use crate::router::Workload;
use crate::schema::TaskDomain;
use agent_guard::{AgentGuardState, GuardEnforcementReport};
use block_index::{
    auto_profile_embedded_table, auto_profile_sql_ddl, slice_long_prompt_verbatim,
};
use exact_ops::auto_detect_locale_tomography_hint;
use forced_slot::{compile_forced_slot_plan, reconstruct_forced_slot_json, ForcedSlotPlan};
use lazy_handle::{dyno_slice_handle_tool_def, HandleQuery, HandleQueryResult, LazyHandleStore};
use type_ripple::analyze_type_ripple;
use memory_ledger::{run_stage2_memory, Stage2MemoryEngine};
use prefix_layout::{optimize_prefix_layout, PrefixThermodynamicsState};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use stage3_decode::{
    apply_carbon_paper_patch, index_code_spans, select_drafter_dialect, DrafterDialectDecision,
};
use stage4_compilers::{
    compile_recurrence_ir, detect_sql_fanout_hazard, parse_recurrence_ir_detailed,
    profile_table_grains, GrainProfile,
};
use tool_firewall::{CompiledToolRegistry, ToolGroundingContext};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use tokio::sync::{Mutex as AsyncMutex, RwLock};

const MAX_SESSIONS: usize = 256;

/// Single source of truth for compiled Rust mechanisms inside the LocalDyno proxy.
/// Used by `src/publication.rs` and `docs/how-it-works.md` so documentation never drifts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeMechanism {
    pub name: &'static str,
    pub codename: &'static str,
    pub activation: &'static str,
    pub source: &'static str,
}

pub const NATIVE_MECHANISMS: &[NativeMechanism] = &[
    NativeMechanism {
        name: "Prefix reordering for KV cache reuse",
        codename: "WILD-Z93",
        activation: "automatic (--chain)",
        source: "src/pipeline/prefix_layout.rs",
    },
    NativeMechanism {
        name: "Verbatim 2-hop long-document slicing",
        codename: "WILD-Z17d/Z19",
        activation: "automatic (--chain)",
        source: "src/pipeline/block_index.rs",
    },
    NativeMechanism {
        name: "Session memory ledger and zero-GPU cache",
        codename: "WILD-Z65/Z72/Z92",
        activation: "session header (--chain)",
        source: "src/pipeline/memory_ledger.rs",
    },
    NativeMechanism {
        name: "CSV and Markdown table profiler",
        codename: "WILD-Z43b",
        activation: "automatic (--chain)",
        source: "src/pipeline/block_index.rs",
    },
    NativeMechanism {
        name: "SQL table grain profiler and fanout guard",
        codename: "WILD-Z71",
        activation: "automatic (--chain)",
        source: "src/pipeline/stage4_compilers.rs",
    },
    NativeMechanism {
        name: "Drafter dialect hinting",
        codename: "WILD-Z82",
        activation: "automatic (--chain)",
        source: "src/pipeline/stage3_decode.rs",
    },
    NativeMechanism {
        name: "Code span patch expansion",
        codename: "WILD-Z57b",
        activation: "opt-in tag (--chain)",
        source: "src/pipeline/stage3_decode.rs",
    },
    NativeMechanism {
        name: "Tool-call schema and grounding firewall",
        codename: "WILD-Z22b + BLOCK9-R6/R14",
        activation: "automatic (tools[])",
        source: "src/pipeline/tool_firewall.rs",
    },
    NativeMechanism {
        name: "Loop detection and model-family tool rescue",
        codename: "ModelRescue / LoopBreaker",
        activation: "automatic",
        source: "src/pipeline/model_rescue.rs",
    },
    NativeMechanism {
        name: "Handles for oversized tool results",
        codename: "WILD-Z100",
        activation: "session header (--chain)",
        source: "src/pipeline/lazy_handle.rs",
    },
    NativeMechanism {
        name: "Flat JSON schema slot compiler",
        codename: "WILD-Z96",
        activation: "automatic (response_format, --chain)",
        source: "src/pipeline/forced_slot.rs",
    },
    NativeMechanism {
        name: "Secret sealing information diode",
        codename: "BLOCK4-A15",
        activation: "automatic (--chain)",
        source: "src/pipeline/agent_guard.rs",
    },
    NativeMechanism {
        name: "Idempotent tool commit receipts",
        codename: "WILD-Z97",
        activation: "policy opt-in",
        source: "src/pipeline/agent_guard.rs",
    },
    NativeMechanism {
        name: "Delegation scope intersection",
        codename: "WILD-Z113",
        activation: "policy opt-in",
        source: "src/pipeline/agent_guard.rs",
    },
    NativeMechanism {
        name: "Agent spend and call budget ledger",
        codename: "WILD-Z114",
        activation: "policy opt-in",
        source: "src/pipeline/agent_guard.rs",
    },
    NativeMechanism {
        name: "Point-of-no-return action guard",
        codename: "BLOCK4-A16",
        activation: "policy opt-in",
        source: "src/pipeline/agent_guard.rs",
    },
    NativeMechanism {
        name: "Refactored signature caller analyzer",
        codename: "WILD-Z101",
        activation: "automatic (--chain) / endpoint",
        source: "src/pipeline/type_ripple.rs",
    },
    NativeMechanism {
        name: "Adaptive escalating second opinion",
        codename: "WILD-Z106",
        activation: "header opt-in / max-iq",
        source: "src/proxy.rs",
    },
    NativeMechanism {
        name: "Exact interval, date, and matrix operators",
        codename: "WILD-Z98/Z111/Z112",
        activation: "automatic date hint / endpoint",
        source: "src/pipeline/exact_ops.rs",
    },
    NativeMechanism {
        name: "Truncated derivation equation salvage",
        codename: "BLOCK4-A2",
        activation: "automatic on truncation (--chain) / endpoint",
        source: "src/pipeline/equation_salvage.rs",
    },
    NativeMechanism {
        name: "Byte-span dossier citation lock",
        codename: "BLOCK4-G18",
        activation: "automatic on indexed dossiers / header / endpoint",
        source: "src/pipeline/provenance_lock.rs",
    },
    NativeMechanism {
        name: "Minimal failing diff reducer",
        codename: "BLOCK4-G5",
        activation: "endpoint",
        source: "src/pipeline/patch_minimizer.rs",
    },
    NativeMechanism {
        name: "Recurrence-IR dynamic programming compiler",
        codename: "WILD-Z89",
        activation: "header opt-in (X-Dyno-Compiler: z89)",
        source: "src/pipeline/stage4_compilers.rs",
    },
    NativeMechanism {
        name: "Zero-gold formal verifiers and SQL window guard",
        codename: "BLOCK8-N26/N35/N36/N38/N53/N58",
        activation: "automatic SQL guard (--chain) / endpoint",
        source: "src/pipeline/formal_verifiers.rs",
    },
    NativeMechanism {
        name: "Zero-gold prompt constraint guard and multi-turn tracker",
        codename: "BLOCK9-R8/R27 + Multi-IF",
        activation: "automatic on explicit prompt constraints (--chain) / endpoint",
        source: "src/pipeline/prompt_constraints.rs",
    },
    NativeMechanism {
        name: "Structural swap-chain router and zero-copy PROMPT_TEXT Python offload",
        codename: "BLOCK9-R29",
        activation: "automatic on swap chains (--chain) / header / endpoint",
        source: "src/pipeline/swap_router.rs",
    },
    NativeMechanism {
        name: "Prompt-visible example assert, doctest, and Sample-I/O execution gate",
        codename: "BLOCK9-R32/R47/R1",
        activation: "automatic on prompt asserts/doctests/samples (--chain) / header / endpoint",
        source: "src/pipeline/assert_repair.rs",
    },
    NativeMechanism {
        name: "Evidence-aware multi-turn pushback detector and Fresh-KV blind audit",
        codename: "BLOCK9-R39/R44 + WILD-J2",
        activation: "header opt-in (X-Dyno-Blind-Audit: 1) / endpoint",
        source: "src/pipeline/sycophancy_guard.rs",
    },
    NativeMechanism {
        name: "Cross-turn execution-feedback and false-completion guard",
        codename: "BLOCK9-R54 / ExecGuard",
        activation: "automatic on tool transcripts (--chain) / endpoint",
        source: "src/pipeline/exec_feedback.rs",
    },
    NativeMechanism {
        name: "Cross-family heterogeneous multi-rig escalation and fast-agreement bypass",
        codename: "BLOCK9-R41/R42/R46/R62 + WILD-Z106",
        activation: "multi-rig max-iq / X-Dyno-Cross-Family: 1",
        source: "src/proxy.rs",
    },
    NativeMechanism {
        name: "Production JSON-Schema validation and surgical repair guard",
        codename: "BLOCK9-R60",
        activation: "automatic on response_format json_schema (--chain) / endpoint",
        source: "src/pipeline/schema_guard.rs",
    },
    NativeMechanism {
        name: "Real-file SEARCH/REPLACE patch integrity and Python AST syntax/symbol guard",
        codename: "BLOCK9-R55/R69",
        activation: "automatic on SEARCH/REPLACE patches (--chain) / endpoint",
        source: "src/pipeline/patch_guard.rs",
    },
    NativeMechanism {
        name: "Multi-file AST-block and whole-repo symbol skeleton slicer",
        codename: "BLOCK9-R56b",
        activation: "header opt-in (X-Dyno-Repo-Slice: 1) / endpoint",
        source: "src/pipeline/repo_slicer.rs",
    },
    NativeMechanism {
        name: "Closed-schema neuro-symbolic state-tracking and allocation solver",
        codename: "BLOCK9-R48/R49/R50",
        activation: "header opt-in (X-Dyno-Neuro-Symbolic: 1) / endpoint",
        source: "src/pipeline/neuro_symbolic.rs",
    },
    NativeMechanism {
        name: "Selected-tool full-schema invocation MicroAudit",
        codename: "BLOCK9-R6 S2_MicroAudit",
        activation: "header opt-in (X-Dyno-Tool-Micro-Audit: 1)",
        source: "src/proxy.rs",
    },
    NativeMechanism {
        name: "Stateful tool_call_id-keyed interleaved-thinking cache and DeepSeek 400-guard",
        codename: "BLOCK10-T1",
        activation: "model-class auto (X-Dyno-Thinking-Cache: 0|1)",
        source: "src/pipeline/thinking_cache.rs",
    },
    NativeMechanism {
        name: "Empty-tool-turn prose rescue and same-prompt thinking-truncation cap escalation",
        codename: "BLOCK10-T4/T8",
        activation: "model-class auto on tools[] (X-Dyno-Empty-Tool-Rescue: 0|1)",
        source: "src/pipeline/empty_tool_rescue.rs",
    },
    NativeMechanism {
        name: "Default low reasoning-effort throttle for unmodified multi-turn coding agents",
        codename: "BLOCK10-T16",
        activation: "model-class auto on local qwen*/inkling* + glm-5*/glm-4.5* tools[] (X-Dyno-Effort-Throttle: 0|1|low|medium|high)",
        source: "src/pipeline/thinking_cache.rs",
    },
    NativeMechanism {
        name: "Zero-extra-call 1-shot KV-safe localization checkpoint for browsing paralysis",
        codename: "BLOCK10-T10",
        activation: "model-class auto on gemma-4* tools[] (X-Dyno-Loc-Checkpoint: 0|1)",
        source: "src/pipeline/localization_checkpoint.rs",
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineStageId {
    Stage1PrefixLayout,
    Stage2MemoryLedger,
    Stage3DecodeDag,
    Stage4CompilersGuard,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageReport {
    pub stage: PipelineStageId,
    pub strategies: Vec<String>,
    pub active: bool,
    pub wall_ms: u64,
    pub wall_us: u64,
    pub detail: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PipelineTelemetry {
    pub chained: bool,
    pub session_id: String,
    pub stateful_session: bool,
    pub stages: Vec<StageReport>,
    pub total_overhead_ms: u64,
    pub total_overhead_us: u64,
    pub cache_hit: bool,
    pub early_stop: bool,
    pub compiler_lowered: bool,
    pub fanout_guard_triggered: bool,
    pub dialect_applied: Option<String>,
    pub prefix_tokens_preserved: usize,
    pub avoided_upstream_calls: u64,
    pub expanded_output_bytes: u64,
    pub prompt_tokens_trimmed: u64,
    /// Measured/honest saved token estimate (prefix reuse + verbatim trimmed prompt + expanded span bytes/4; ZERO constants!).
    pub tokens_saved: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carbon_paper_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fanout_warning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z89_fallback_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verbatim_slice_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table_xray_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_firewall_status: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lazy_handles: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forced_slot_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_guard_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_rescue_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub type_ripple_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exact_ops_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escrow_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub equation_salvage_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance_lock_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formal_verify_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraint_guard_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_router_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assert_gate_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blind_audit_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exec_guard_status: Option<String>,
    #[serde(default)]
    pub diode_secrets_sealed: usize,
    /// Proxy-internal `dyno_slice_handle` rounds answered from RAM (transparent Z100 loop).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub z100_internal_rounds: usize,
    /// `resolved(N_rounds)` / `capped(N_rounds)` / `stripped(N_calls)` (`X-LocalDyno-Z100-Loop`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z100_loop_status: Option<String>,
    /// `verified` / `repaired` / `flagged` / `unsupported_schema` (`X-LocalDyno-Schema-Guard`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_guard_status: Option<String>,
    /// `verified` / `repaired` / `advisory_undefined_symbol` / `flagged` (`X-LocalDyno-Patch-Guard`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch_guard_status: Option<String>,
    /// `sliced` / `sliced_fallback_full` (`X-LocalDyno-Repo-Slice`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo_slice_status: Option<String>,
    /// `solved_object_placements` / `solved_team_allocation` / `fallback` (`X-LocalDyno-Neuro-Symbolic`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neuro_symbolic_status: Option<String>,
    pub summary_header: String,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl PipelineTelemetry {
    pub fn build_header(&mut self) {
        let mut parts = Vec::with_capacity(self.stages.len());
        for s in &self.stages {
            let tag = match s.stage {
                PipelineStageId::Stage1PrefixLayout => "s1:z93",
                PipelineStageId::Stage2MemoryLedger => "s2:z65+z72+z92",
                PipelineStageId::Stage3DecodeDag => "s3:decode+dag",
                PipelineStageId::Stage4CompilersGuard => "s4:z89+z71",
            };
            let state = if s.active { "on" } else { "pass" };
            parts.push(format!("{tag}={state}({}us)", s.wall_us));
        }
        let mut flags = Vec::new();
        if self.cache_hit {
            flags.push("cache_hit=1".to_string());
        }
        if self.early_stop {
            flags.push("early_stop=1".to_string());
        }
        if self.compiler_lowered {
            flags.push("compiler_lowered=1".to_string());
        }
        if self.fanout_guard_triggered {
            flags.push("fanout_guard=1".to_string());
        }
        if self.expanded_output_bytes > 0 {
            flags.push(format!("expanded_bytes={}", self.expanded_output_bytes));
        }
        if !self.lazy_handles.is_empty() {
            flags.push(format!("z100_handles={}", self.lazy_handles.len()));
        }
        if let Some(ref fs) = self.forced_slot_status {
            flags.push(format!("z96={fs}"));
        }
        if let Some(ref ag) = self.agent_guard_status {
            flags.push(format!("guard={ag}"));
        }
        if let Some(ref mr) = self.model_rescue_status {
            flags.push(format!("rescue={mr}"));
        }
        if self.type_ripple_note.is_some() {
            flags.push("z101_ripple=1".into());
        }
        if self.exact_ops_note.is_some() {
            flags.push("exact_ops=1".into());
        }
        if let Some(ref es) = self.escrow_status {
            flags.push(format!("z106={es}"));
        }
        if let Some(ref zl) = self.z100_loop_status {
            flags.push(format!("z100_loop={zl}"));
        }
        if self.diode_secrets_sealed > 0 {
            flags.push(format!("a15_sealed={}", self.diode_secrets_sealed));
        }
        if self.prompt_tokens_trimmed > 0 {
            flags.push(format!("prompt_trimmed={}tok", self.prompt_tokens_trimmed));
        }
        if self.prefix_tokens_preserved > 0 {
            flags.push(format!("prefix_reused={}tok", self.prefix_tokens_preserved));
        }
        if let Some(ref sr) = self.swap_router_status {
            flags.push(format!("r29={sr}"));
        }
        if let Some(ref ag) = self.assert_gate_status {
            flags.push(format!("r32={ag}"));
        }
        if let Some(ref ba) = self.blind_audit_status {
            flags.push(format!("r39={ba}"));
        }
        if let Some(ref sg) = self.schema_guard_status {
            flags.push(format!("r60={sg}"));
        }
        if let Some(ref pg) = self.patch_guard_status {
            flags.push(format!("r55={pg}"));
        }
        if let Some(ref rs) = self.repo_slice_status {
            flags.push(format!("r56b={rs}"));
        }
        if let Some(ref ns) = self.neuro_symbolic_status {
            flags.push(format!("r50={ns}"));
        }
        self.summary_header = if flags.is_empty() {
            parts.join(" -> ")
        } else {
            format!("{} | {}", parts.join(" -> "), flags.join(","))
        };
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PipelineSession {
    pub prefix: PrefixThermodynamicsState,
    pub memory: Stage2MemoryEngine,
    pub handles: LazyHandleStore,
    pub guard: AgentGuardState,
    pub requests_seen: u64,
}

/// Sharded-lock LRU in-memory session store shared across `proxy.rs` and `mcp.rs`.
/// Holding the outer map lock ONLY for handle lookup/LRU touch means slow parsing or ledger work
/// in one session NEVER blocks concurrent requests in any other session.
#[derive(Default)]
pub struct SessionStore {
    inner: RwLock<SessionStoreInner>,
}

#[derive(Default)]
struct SessionStoreInner {
    sessions: HashMap<String, Arc<AsyncMutex<PipelineSession>>>,
    lru_order: VecDeque<String>,
}

impl SessionStore {
    pub fn new() -> Self {
        Self::default()
    }

    async fn get_or_insert_handle(&self, session_key: &str) -> Arc<AsyncMutex<PipelineSession>> {
        // Fast path: read lock check
        {
            let guard = self.inner.read().await;
            if let Some(h) = guard.sessions.get(session_key) {
                return h.clone();
            }
        }
        // Slow path: insert + LRU eviction under write lock
        let mut guard = self.inner.write().await;
        if let Some(h) = guard.sessions.get(session_key).cloned() {
            // Touch LRU position
            if let Some(pos) = guard.lru_order.iter().position(|k| k == session_key) {
                guard.lru_order.remove(pos);
            }
            guard.lru_order.push_back(session_key.to_string());
            return h;
        }
        if guard.sessions.len() >= MAX_SESSIONS {
            // NEVER evict armed security/workflow policy sessions: only evict an unarmed session!
            let mut evict_idx: Option<usize> = None;
            for (idx, cand_key) in guard.lru_order.iter().enumerate() {
                if let Some(h) = guard.sessions.get(cand_key) {
                    if let Ok(sess) = h.try_lock() {
                        if !sess.guard.is_policy_armed() {
                            evict_idx = Some(idx);
                            break;
                        }
                    }
                }
            }
            if let Some(idx) = evict_idx {
                if let Some(oldest) = guard.lru_order.remove(idx) {
                    guard.sessions.remove(&oldest);
                }
            }
        }
        let handle = Arc::new(AsyncMutex::new(PipelineSession::default()));
        guard.lru_order.push_back(session_key.to_string());
        guard.sessions.insert(session_key.to_string(), handle.clone());
        handle
    }

    pub async fn with_session_mut<F, R>(&self, session_id: &str, f: F) -> R
    where
        F: FnOnce(&mut PipelineSession) -> R,
    {
        let key = canonical_session_key(session_id);
        let handle = self.get_or_insert_handle(&key).await;
        let mut sess = handle.lock().await;
        sess.requests_seen = sess.requests_seen.saturating_add(1);
        f(&mut sess)
    }

    pub async fn snapshot(&self, session_id: &str) -> Option<PipelineSession> {
        let key = canonical_session_key(session_id);
        let handle = { self.inner.read().await.sessions.get(&key).cloned() }?;
        let sess = handle.lock().await;
        Some(sess.clone())
    }

    pub async fn session_count(&self) -> usize {
        self.inner.read().await.sessions.len()
    }

    pub async fn query_lazy_handle(&self, session_id: &str, q: &HandleQuery) -> HandleQueryResult {
        let key = canonical_session_key(session_id);
        let handle = { self.inner.read().await.sessions.get(&key).cloned() };
        match handle {
            Some(h) => {
                let sess = h.lock().await;
                sess.handles.query(q)
            }
            None => HandleQueryResult {
                ok: false,
                handle: q.handle.clone(),
                op: q.op.clone(),
                matched_count: 0,
                total_records: 0,
                data: serde_json::Value::Null,
                error: Some(format!("no active Z100 session found for '{session_id}'")),
            },
        }
    }

    pub async fn enforce_session_guard(
        &self,
        session_id: &str,
        tool_calls: &mut Option<serde_json::Value>,
    ) -> GuardEnforcementReport {
        self.with_session_mut(session_id, |sess| sess.guard.enforce_tool_calls(tool_calls))
            .await
    }
}

/// Uniform, collision-free canonical session key: hashes EVERY non-empty identifier with full
/// SHA-256 so distinct raw session IDs can NEVER collide or overlap namespaces!
pub fn canonical_session_key(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "ephemeral".to_string();
    }
    let mut h = Sha256::new();
    h.update(trimmed.as_bytes());
    format!("sha256:{}", hex::encode(h.finalize()))
}

/// Context carried from pre-GPU stages (1, 2, 3a) to post-GPU stages (3b, 4).
pub struct PreStageOutput {
    pub telemetry: PipelineTelemetry,
    /// When `Some`, Stage 2 `Z92 PHANTOM DEPENDENCY` returned an instant `0ms` cache hit!
    pub short_circuit_content: Option<String>,
    /// Original source code indexed by Stage 3 `Z57b CARBON PAPER`, awaiting span patch expansion.
    pub carbon_paper_source: Option<String>,
    /// Table grain profile computed by Stage 3/4 `Z71 GRAIN LASER` (from `<grain_schema>` OR auto-detected SQL DDL).
    pub grain_profile: Option<GrainProfile>,
    /// Compiled `Z22b` Tool-Contract Schema Firewall when request carries OpenAI `tools[]`.
    pub tool_firewall: Option<CompiledToolRegistry>,
    /// True ONLY when the caller explicitly requested Z89 Recurrence-IR compiler lowering.
    pub compiler_z89_requested: bool,
    /// True when native Stage 1/2/3/4 pre-processors already handled this workload
    /// (`Z17d/Z19` verbatim slice, `Z43b` CSV X-Ray, `Z71` SQL DDL profile, or opt-in `Z89` compiler),
    /// so `balanced`/`fast-agent` should use single-call passthrough instead of stacking a redundant multi-call DAG!
    pub native_handled_single_call: bool,
    /// True ONLY when Stage 3b/4 has an active post-GPU transform (never forces buffering on ordinary chat/coding!).
    pub requires_post_processing: bool,
    /// Active Stage-3/4 `WILD-Z96` Forced-Slot Express plan when `response_format` was compiled.
    pub forced_slot_plan: Option<ForcedSlotPlan>,
    /// Ephemeral `AgentGuardState` snapshot for stateless requests (stateful sessions live in `SessionStore`).
    pub ephemeral_guard: Option<AgentGuardState>,
    /// Immutable source dossier captured before slicing for `BLOCK4-G18` Byte-Span Provenance Lock.
    pub provenance_source: Option<String>,
    /// Inferred target entity code (`ENT_407B`, etc.) for `BLOCK4-G18` verification & slicing.
    pub provenance_entity: Option<String>,
    /// Secret-safe `user` + `tool` + `system`/`developer` grounding context captured strictly AFTER
    /// `A15` sealing and BEFORE Stage 1b/1c lossy slicing for `BLOCK9-R6`/`R14` `S1_Ground` inside `Z22b`.
    pub grounding_context: Option<ToolGroundingContext>,
    /// Secret-safe raw-prompt verifiable constraints accumulated across user turns (`BLOCK9-R8` + `Multi-IF`).
    pub prompt_constraints: Vec<prompt_constraints::PromptConstraint>,
    /// Secret-safe visible `assert ...` examples extracted strictly from the last user turn (`BLOCK9-R32`).
    pub prompt_asserts: Vec<String>,
    /// Secret-safe raw user prompt captured immediately AFTER `A15` sealing and BEFORE Stage 1b/1c
    /// slicing/reordering/context injection for `BLOCK9-R29` Zero-Copy `PROMPT_TEXT` binding.
    pub raw_user_prompt: Option<String>,
    /// Secret-safe cross-turn tool/compiler/test execution observation captured AFTER `A15` sealing
    /// for v0.3.0 Execution-Feedback & False-Completion Guard (`--no-python-sandbox` compatible!).
    pub exec_observation: Option<exec_feedback::ToolExecObservation>,
    /// Prompt-visible Sample Input/Output cases captured AFTER `A15` sealing (`BLOCK9-R1`).
    pub prompt_sample_io: Vec<assert_repair::SampleIoCase>,
    /// Active `response_format.json_schema` object when `Z96` Forced-Slot did not consume it (`BLOCK9-R60`).
    pub response_format_schema: Option<serde_json::Value>,
    /// Primary target source file extracted AFTER `A15` sealing for `BLOCK9-R55/R69` PatchGuard.
    pub patch_target_source: Option<String>,
    /// Untouched original messages saved when opt-in `BLOCK9-R56b` RepoSlicer compressed the prompt
    /// so `NEED_MORE_CONTEXT` triggers an exact 1-shot full-context fallback.
    pub repo_slice_original_messages: Option<Vec<ChatMessage>>,
}

/// Builds a secret-safe grounding context from `user`/`tool` and `system`/`developer` messages.
pub fn build_tool_grounding_context(messages: &[ChatMessage]) -> ToolGroundingContext {
    let user_and_tool = messages
        .iter()
        .filter(|m| m.role == "user" || m.role == "tool")
        .map(|m| m.content_as_str())
        .filter(|s| !s.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let system_and_dev = messages
        .iter()
        .filter(|m| m.role == "system" || m.role == "developer")
        .map(|m| m.content_as_str())
        .filter(|s| !s.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let last_turn_single_file = omp_edit::extract_last_turn_single_file(messages);
    ToolGroundingContext {
        user_and_tool,
        system_and_dev,
        last_turn_single_file,
    }
}

#[derive(Debug, Clone, Deserialize)]
struct GrainSchemaInput {
    tables: Vec<GrainTableInput>,
}

#[derive(Debug, Clone, Deserialize)]
struct GrainTableInput {
    table: String,
    join_key: String,
    total_rows: usize,
    distinct_keys: usize,
}

/// True when the request carries explicit upstream prompt-cache breakpoints (`cache_control`)
/// in any message content block, message metadata, or tool definition.
pub fn request_has_cache_control(req: &ChatCompletionRequest) -> bool {
    let msg_has_cc = req.messages.iter().any(|m| {
        m.extra.contains_key("cache_control")
            || m.content.as_array().is_some_and(|parts| {
                parts
                    .iter()
                    .any(|p| p.get("cache_control").is_some_and(|v| !v.is_null()))
            })
    });
    let tool_has_cc = req
        .tools
        .as_ref()
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter()
                .any(|t| t.get("cache_control").is_some_and(|v| !v.is_null()))
        });
    msg_has_cc || tool_has_cc
}

/// Executes **Stage 1 (Prefix Layout) -> Stage 2 (Memory/Bitemporal/Phantom Ledger) -> Stage 3 Pre-Decode**
/// in deterministic order on a mutable `ChatCompletionRequest`.
///
/// - When `session_id` is `None`, runs strictly **stateless** (zero cross-user contamination!).
/// - Consumed `<dyno_memory>`, `<grain_schema>`, and `<dyno_compiler>` directives are **stripped**
///   from the forwarded prompt so rejected drafts and future disclosures never leak to the model.
/// - Deterministic RAM state summaries are attached as an attributed `[LOCALDYNO RUNTIME CONTEXT]`
///   user-level block (NEVER promoted to `system` role, and automatically preserved across `fresh_kv` calls).
pub async fn run_pre_stages(
    store: &SessionStore,
    session_id: Option<&str>,
    req: &mut ChatCompletionRequest,
    domain: Option<&TaskDomain>,
    workload: Workload,
    engine_guess: &str,
    explicit_spec_k: Option<u32>,
    explicit_compiler: Option<&str>,
    forced_slot_override: Option<bool>,
    constraints_enabled: bool,
    exec_guard_enabled: bool,
    repo_slice_enabled: bool,
    allow_lazy_handles: bool,
) -> PreStageOutput {
    let t_total = std::time::Instant::now();
    let stateful_session = session_id.map(|s| !s.trim().is_empty()).unwrap_or(false);
    let sess_key = session_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| "stateless".to_string());

    let mut stages = Vec::with_capacity(4);
    let mut avoided_upstream_calls = 0u64;
    let mut cache_hit = false;
    let mut short_circuit_content = None;
    let mut memory_context_to_inject = None;

    // ── Stage 1a: BLOCK4-A15 INFORMATION DIODE (preauthorized sink lock + $SEC_N secret sealing) ──
    let (diode_rep, ephemeral_guard) = if stateful_session {
        let rep = store
            .with_session_mut(&sess_key, |sess| sess.guard.diode.seal_messages(&mut req.messages))
            .await;
        (rep, None)
    } else {
        let mut g = AgentGuardState::default();
        let rep = g.diode.seal_messages(&mut req.messages);
        (rep, Some(g))
    };
    let diode_secrets_sealed = diode_rep.secrets_sealed;

    // Capture secret-safe grounding context STRICTLY AFTER A15 secret sealing and BEFORE
    // Stage 1b Z100 lazy materialization or Stage 3 Z17d lossy slicing.
    let grounding_context = req
        .tools
        .as_ref()
        .map(|_| build_tool_grounding_context(&req.messages));

    // Capture secret-safe cross-turn execution observation (unresolved tool/compiler/test failures
    // + SHA-256 failed tool-call hashes) STRICTLY AFTER A15 sealing when ExecGuard is enabled!
    let exec_observation = if exec_guard_enabled {
        let obs = exec_feedback::observe_execution_history(&req.messages);
        obs.is_active().then_some(obs)
    } else {
        None
    };

    // Capture secret-safe BLOCK9-R8 + Multi-IF explicit raw-prompt constraints across user turns
    // STRICTLY AFTER A15 secret sealing and BEFORE Stage 1b/1c lossy slicing.
    // Opt-out (`X-Dyno-Constraints: 0`), structured outputs (`response_format`), tool requests,
    // coding/SQL workloads, and handle-bearing conversations skip extraction entirely (zero CPU cost!).
    let has_ld_handles_in_msgs = req
        .messages
        .iter()
        .any(|m| m.content_as_str().contains("$LD_H"));
    let prompt_constraints = if constraints_enabled
        && req.tools.is_none()
        && !req.extra.contains_key("response_format")
        && !matches!(
            workload,
            Workload::SourceEdit
                | Workload::TestFailure
                | Workload::AlgorithmicDp
                | Workload::SqlAnalytics
        )
        && !has_ld_handles_in_msgs
    {
        let user_owned: Vec<String> = req
            .messages
            .iter()
            .filter(|m| m.role == "user")
            .map(|m| m.content_as_str())
            .collect();
        let user_turns: Vec<&str> = user_owned.iter().map(String::as_str).collect();
        prompt_constraints::accumulate_conversation_constraints(&user_turns)
    } else {
        Vec::new()
    };

    // Capture secret-safe raw latest user prompt immediately AFTER A15 sealing and BEFORE Stage
    // 1b/1c/2 slicing or context injection so `BLOCK9-R29` gets the clean unmodified `PROMPT_TEXT`.
    let raw_user_prompt = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content_as_str());

    // Capture visible Python `assert ...` example tests from the latest user turn (strictly AFTER A15
    // secret sealing and BEFORE lossy slicing) for `BLOCK9-R32` monotone prompt-assert gating.
    let prompt_asserts = if req.tools.is_none()
        && !req.extra.contains_key("response_format")
        && !has_ld_handles_in_msgs
    {
        req.messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| assert_repair::extract_prompt_asserts(&m.content_as_str()))
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let prompt_sample_io = if req.tools.is_none()
        && !req.extra.contains_key("response_format")
        && !has_ld_handles_in_msgs
        && prompt_asserts.is_empty()
    {
        req.messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| assert_repair::extract_prompt_sample_io(&m.content_as_str()))
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let patch_target_source = if req.tools.is_none() && !req.extra.contains_key("response_format") {
        patch_guard::extract_primary_source_from_messages(&req.messages)
    } else {
        None
    };

    // Capture immutable indexed dossier lines STRICTLY AFTER A15 secret sealing (zero raw secret
    // leakage into G18 repair calls!) and BEFORE Stage 1b/1c lossy slicing!
    let (provenance_source, provenance_entity) =
        if provenance_lock::prompt_has_indexed_dossier(&req.messages) {
            let joined: String = req
                .messages
                .iter()
                .filter(|m| m.role == "user" || m.role == "tool")
                .map(|m| m.content_as_str())
                .collect::<Vec<_>>()
                .join("\n");
            let ent = provenance_lock::infer_target_entity(&joined);
            (Some(joined), ent)
        } else {
            (None, None)
        };

    // ── Stage 1b: WILD-Z100 LAZY MATERIALIZATION (intercept giant `role: "tool"` payloads) ──
    // Strictly requires BOTH a stateful session (`X-Dyno-Session`) AND `allow_lazy_handles`
    // (disabled by default under `--profile fast-agent` so KV prefix caches stay intact unless
    // explicitly opted in via `X-Dyno-Lazy-Handles: 1`).
    let mat_rep = if stateful_session && allow_lazy_handles {
        store
            .with_session_mut(&sess_key, |sess| {
                sess.handles
                    .materialize_oversized_tool_messages(&mut req.messages)
            })
            .await
    } else {
        lazy_handle::MaterializationReport::default()
    };
    let lazy_handles = mat_rep.handles_created;
    let z100_trimmed_tokens = mat_rep.prompt_tokens_trimmed;

    // If Z100 materialized any handle AND caller already passes OpenAI `tools[]`, expose the
    // read-only `dyno_slice_handle` tool alongside existing tools (deduplicated by name).
    if !lazy_handles.is_empty() {
        if let Some(serde_json::Value::Array(ref mut arr)) = req.tools {
            let already = arr.iter().any(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    == Some("dyno_slice_handle")
            });
            if !already {
                arr.push(dyno_slice_handle_tool_def());
            }
        }
    }

    // ── Stage 1: WILD-Z93 PREFIX THERMODYNAMICS + Stage 2: WILD-Z65/Z72/Z92 ──
    let last_user_text = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content_as_str())
        .unwrap_or_default();

    // STRICT UPSTREAM KV PROMPT-CACHE PRESERVATION:
    // For multi-turn conversations (`messages.len() > 2`), tool-calling agent sessions
    // (`tools.is_some()`), or requests with explicit `cache_control` breakpoints, NEVER reorder
    // `system` or historical turns via Z93 and NEVER prepend automatic runtime context notes into
    // `user` messages (which would break byte-for-byte KV prefix caching on Turn 2+!).
    let preserve_prefix_cache =
        req.tools.is_some() || req.messages.len() > 2 || request_has_cache_control(req);

    let (s1_applied, s1_reordered, s1_blocks, s1_us, prefix_tokens_preserved, s2_short, s2_report) =
        if stateful_session {
            store
                .with_session_mut(&sess_key, |sess| {
                    apply_stage1_and_stage2(
                        sess,
                        &mut req.messages,
                        &last_user_text,
                        preserve_prefix_cache,
                    )
                })
                .await
        } else {
            let mut ephemeral = PipelineSession::default();
            apply_stage1_and_stage2(
                &mut ephemeral,
                &mut req.messages,
                &last_user_text,
                preserve_prefix_cache,
            )
        };

    stages.push(StageReport {
        stage: PipelineStageId::Stage1PrefixLayout,
        strategies: vec!["wild-z93-prefix-thermodynamics".into()],
        active: s1_applied,
        wall_ms: s1_us / 1000,
        wall_us: s1_us,
        detail: if s1_applied {
            format!(
                "blocks={s1_blocks}, reordered={s1_reordered}, prefix_preserved={prefix_tokens_preserved}tok"
            )
        } else {
            "passthrough (<2 reorderable blocks)".into()
        },
    });

    if let Some(cached) = s2_short {
        cache_hit = true;
        avoided_upstream_calls = 1;
        short_circuit_content = Some(cached);
    }
    if let Some(ref block) = s2_report.injected_context_block {
        memory_context_to_inject = Some(block.clone());
    }

    let s2_active = s2_report.active_intents > 0
        || s2_report.bitemporal_commits > 0
        || s2_report.phantom_nodes > 0
        || cache_hit
        || !s2_report.dirty_nodes.is_empty();
    stages.push(StageReport {
        stage: PipelineStageId::Stage2MemoryLedger,
        strategies: vec![
            "wild-z65-intent-git".into(),
            "wild-z72-double-exposure".into(),
            "wild-z92-phantom-dependency".into(),
        ],
        active: s2_active,
        wall_ms: s2_report.wall_us / 1000,
        wall_us: s2_report.wall_us,
        detail: format!(
            "stateful={}, intents={}, bitemporal={}, phantom_nodes={}, cache_hit={}, dirty={}",
            stateful_session,
            s2_report.active_intents,
            s2_report.bitemporal_commits,
            s2_report.phantom_nodes,
            cache_hit,
            s2_report.dirty_nodes.len()
        ),
    });

    // ── Stage 3 Pre-Decode: Z82 DRAFTER DIALECT + Z57b CARBON PAPER + Z71 GRAIN MAP ──
    let t_s3_pre = std::time::Instant::now();
    let is_structured_or_coding = matches!(
        domain,
        Some(TaskDomain::HardCoding | TaskDomain::ToolCalling)
    ) || req.tools.is_some();
    let dialect: DrafterDialectDecision = select_drafter_dialect(
        engine_guess,
        &req.model,
        explicit_spec_k,
        is_structured_or_coding,
    );

    let mut carbon_paper_source = None;
    let mut grain_profile = None;
    let mut verbatim_slice_note = None;
    let mut prompt_tokens_trimmed = z100_trimmed_tokens;
    let mut table_xray_note = None;
    let mut type_ripple_note = None;
    let mut exact_ops_note = None;
    let mut user_context_notes: Vec<String> = Vec::new();
    let tool_firewall = CompiledToolRegistry::from_openai_tools(req.tools.as_ref());

    // ── Stage 3a: WILD-Z96 FORCED-SLOT EXPRESS (compile flat `response_format.json_schema`) ──
    // Only strip `response_format` when we can actually inject the slot directive into a plain
    // string user turn AND we are not in prefix-cache preservation mode (prevents losing native
    // schema enforcement on structured-array user messages or cached conversations!).
    let last_user_is_plain_str = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .is_some_and(|m| m.content.is_string());
    let mut forced_slot_plan: Option<ForcedSlotPlan> = None;
    if forced_slot_override != Some(false)
        && last_user_is_plain_str
        && (!preserve_prefix_cache || forced_slot_override == Some(true))
    {
        if let Some(rf) = req.extra.get("response_format") {
            if let Some(plan) = compile_forced_slot_plan(rf) {
                user_context_notes.push(plan.prompt_directive.clone());
                req.extra.remove("response_format");
                forced_slot_plan = Some(plan);
            }
        }
    }

    let response_format_schema = if forced_slot_plan.is_none() {
        req.extra
            .get("response_format")
            .and_then(schema_guard::extract_response_format_schema)
    } else {
        None
    };
    let mut repo_slice_original_messages: Option<Vec<ChatMessage>> = None;
    let mut repo_slice_status: Option<String> = None;
    if let Some(mem_block) = memory_context_to_inject {
        user_context_notes.push(mem_block);
    }
    if !preserve_prefix_cache {
        if let Some(ref hint) = dialect.system_hint {
            user_context_notes.push(hint.clone());
        }
    }

    // Opt-in Z89 compiler check (NEVER opportunistically hijacks arbitrary app JSON!)
    let compiler_z89_requested = explicit_compiler
        .map(|c| c.eq_ignore_ascii_case("z89") || c.eq_ignore_ascii_case("asymptote"))
        .unwrap_or(false)
        || extract_tag_inner(&last_user_text, "dyno_compiler")
            .map(|c| c.trim().eq_ignore_ascii_case("z89") || c.trim().eq_ignore_ascii_case("asymptote"))
            .unwrap_or(false);

    // Opt-in BLOCK9-R56b Multi-File AST + Whole-Repo Skeleton Slicer: snapshot untouched messages
    // BEFORE mutating `req.messages` so `NEED_MORE_CONTEXT` can fall back cleanly!
    let pre_slice_messages = (repo_slice_enabled
        && !preserve_prefix_cache
        && req.tools.is_none()
        && short_circuit_content.is_none())
    .then(|| req.messages.clone());

    // Strip consumed `<dyno_memory>`, `<grain_schema>`, and `<dyno_compiler>` directives from
    // the forwarded user message, AND apply zero-XML native real-traffic preprocessors
    // (`Z17d/Z19` verbatim block slicing, `Z43b` CSV/Markdown table X-ray, `Z71` SQL DDL profiling)!
    if let Some(u) = req.messages.iter_mut().rev().find(|m| m.role == "user") {
        if let Some(orig) = u.content.as_str() {
            let mut cleaned = strip_tag_block(orig, "dyno_memory");
            cleaned = strip_tag_block(&cleaned, "dyno_compiler");

            // Check for `<carbon_paper_source>`
            if let Some(src) = extract_tag_inner(&cleaned, "carbon_paper_source") {
                let idx = index_code_spans(&src);
                if !idx.spans.is_empty() {
                    carbon_paper_source = Some(src.clone());
                    let old_tag = format!("<carbon_paper_source>{src}</carbon_paper_source>");
                    let new_tag = format!(
                        "<carbon_paper_spans>\n{}\n</carbon_paper_spans>",
                        idx.annotated_source
                    );
                    cleaned = cleaned.replace(&old_tag, &new_tag);
                    user_context_notes.push(
                        "[Z57b CARBON PAPER] Emit edits ONLY as `REPLACE S### (symbol) sha=xxxxxx` \
                         blocks; untouched spans are expanded byte-exact from RAM."
                            .into(),
                    );
                }
            }

            // Check for explicit `<grain_schema>` OR auto-detect SQL `CREATE TABLE` DDL (zero XML!)
            if let Some(raw_schema) = extract_tag_inner(&cleaned, "grain_schema") {
                if let Ok(parsed) = serde_json::from_str::<GrainSchemaInput>(raw_schema.trim()) {
                    let tuples: Vec<(&str, &str, usize, usize)> = parsed
                        .tables
                        .iter()
                        .map(|t| (t.table.as_str(), t.join_key.as_str(), t.total_rows, t.distinct_keys))
                        .collect();
                    let prof = profile_table_grains(&tuples);
                    user_context_notes.push(prof.summary_map.clone());
                    grain_profile = Some(prof);
                }
                cleaned = strip_tag_block(&cleaned, "grain_schema");
            } else if !preserve_prefix_cache && matches!(workload, Workload::SqlAnalytics) {
                if let Some(prof) = auto_profile_sql_ddl(&cleaned) {
                    user_context_notes.push(prof.summary_map.clone());
                    grain_profile = Some(prof);
                }
            }

            // Native `Z43b` CSV/TSV/Markdown Table X-Ray profiler (zero XML!)
            if !preserve_prefix_cache && matches!(workload, Workload::TabularAnalytics) {
                if let Some(xray) = auto_profile_embedded_table(&cleaned) {
                    table_xray_note = Some(xray.summary.clone());
                    user_context_notes.push(xray.summary);
                }
            }

            // Native `Z101` Type Ripple broken-caller analyzer (zero XML on refactored diffs!)
            if !preserve_prefix_cache {
                let ripple = analyze_type_ripple(&cleaned);
                if ripple.active {
                    type_ripple_note = Some(format!(
                        "{} sig(s), {}/{} broken caller(s)",
                        ripple.changes.len(),
                        ripple.broken_call_sites.len(),
                        ripple.total_call_sites
                    ));
                    user_context_notes.push(ripple.summary);
                }
            }

            // Native `Z111` Locale Tomography zero-XML date disambiguator
            if !preserve_prefix_cache {
                if let Some(loc_hint) = auto_detect_locale_tomography_hint(&cleaned) {
                    exact_ops_note = Some(loc_hint.clone());
                    user_context_notes.push(loc_hint);
                }
            }

            // Opt-in `BLOCK9-R56b` Multi-File AST + Whole-Repo Skeleton Slicer (explicit `X-Dyno-Repo-Slice: 1`)
            if let Some(ref orig_msgs) = pre_slice_messages {
                if let Some((query, files)) = repo_slicer::parse_multifile_prompt(&cleaned) {
                    let srep = repo_slicer::slice_multi_file_repo(
                        &query,
                        &files,
                        repo_slicer::DEFAULT_REPO_SLICE_CHAR_BUDGET,
                    );
                    if srep.applied {
                        let trimmed_bytes = srep.original_bytes.saturating_sub(srep.sliced_bytes);
                        prompt_tokens_trimmed =
                            prompt_tokens_trimmed.saturating_add((trimmed_bytes / 4) as u64);
                        repo_slice_original_messages = Some(orig_msgs.clone());
                        repo_slice_status = Some("sliced".into());
                        cleaned = srep.sliced_prompt;
                    }
                }
            }

            // Native `Z17d/Z19` Verbatim Block Index & 2-Hop Alias Slicer for ordinary long prompts (zero XML!)
            // v0.4.3: NEVER run prose block-grep over multi-file `=== FILE:` repositories or when
            // `X-Dyno-Repo-Slice: 1` is active (even when repo is < 16 KB and skipped R56b slicing!).
            if !preserve_prefix_cache
                && !s1_applied
                && !repo_slice_enabled
                && repo_slice_original_messages.is_none()
                && repo_slicer::parse_multifile_prompt(&cleaned).is_none()
                && matches!(workload, Workload::TargetedDocument)
                && short_circuit_content.is_none()
            {
                let (sliced, brep) = slice_long_prompt_verbatim(&cleaned, 6_000, 8);
                if brep.applied {
                    let trimmed_bytes = brep.original_bytes.saturating_sub(brep.sliced_bytes);
                    prompt_tokens_trimmed =
                        prompt_tokens_trimmed.saturating_add((trimmed_bytes / 4) as u64);
                    verbatim_slice_note = Some(format!(
                        "{}/{} blocks (hop1={}, hop2={}), {}->{} bytes",
                        brep.hop1_blocks + brep.hop2_alias_blocks,
                        brep.total_blocks,
                        brep.hop1_blocks,
                        brep.hop2_alias_blocks,
                        brep.original_bytes,
                        brep.sliced_bytes
                    ));
                    cleaned = sliced;
                }
            }

            // Attach attributed user-level runtime context (NEVER promoted to system authority,
            // and automatically preserved across `fresh_kv: true` DAG calls!).
            if !user_context_notes.is_empty() && short_circuit_content.is_none() {
                let prefix = format!(
                    "[LOCALDYNO RUNTIME CONTEXT]\n{}\n[/LOCALDYNO RUNTIME CONTEXT]\n\n",
                    user_context_notes.join("\n")
                );
                cleaned = format!("{prefix}{}", cleaned.trim_start());
            }

            u.content = serde_json::Value::String(cleaned);
        }
    }

    let s3_pre_us = t_s3_pre.elapsed().as_micros() as u64;
    let s3_pre_active = dialect.preferred_dialect.is_some() || carbon_paper_source.is_some();
    stages.push(StageReport {
        stage: PipelineStageId::Stage3DecodeDag,
        strategies: vec![
            "wild-z82-drafter-dialect".into(),
            "wild-z57b-carbon-paper".into(),
            "wild-z74b-rosetta-stencil".into(),
        ],
        active: s3_pre_active,
        wall_ms: s3_pre_us / 1000,
        wall_us: s3_pre_us,
        detail: format!(
            "dialect={}, carbon_spans={}",
            dialect.preferred_dialect.as_deref().unwrap_or("default"),
            carbon_paper_source.is_some()
        ),
    });

    // ONLY force buffered post-processing when an actual post-GPU transform is armed!
    // Ordinary `hard_coding` streaming requests now get instant live SSE TTFT!
    let requires_post_processing = carbon_paper_source.is_some()
        || grain_profile.is_some()
        || compiler_z89_requested
        || forced_slot_plan.is_some();
    let native_handled_single_call = compiler_z89_requested
        || verbatim_slice_note.is_some()
        || table_xray_note.is_some()
        || grain_profile.is_some()
        || carbon_paper_source.is_some()
        || forced_slot_plan.is_some()
        || type_ripple_note.is_some();

    let total_us = t_total.elapsed().as_micros() as u64;
    let mut telemetry = PipelineTelemetry {
        chained: true,
        session_id: sess_key,
        stateful_session,
        stages,
        total_overhead_ms: total_us / 1000,
        total_overhead_us: total_us,
        cache_hit,
        early_stop: false,
        compiler_lowered: false,
        fanout_guard_triggered: false,
        dialect_applied: dialect.preferred_dialect,
        prefix_tokens_preserved,
        avoided_upstream_calls,
        expanded_output_bytes: 0,
        prompt_tokens_trimmed,
        tokens_saved: (prefix_tokens_preserved as u64).saturating_add(prompt_tokens_trimmed),
        carbon_paper_note: None,
        fanout_warning: None,
        z89_fallback_reason: None,
        verbatim_slice_note,
        table_xray_note,
        tool_firewall_status: None,
        lazy_handles,
        forced_slot_status: forced_slot_plan.as_ref().map(|_| "compiled".to_string()),
        agent_guard_status: None,
        model_rescue_status: None,
        type_ripple_note,
        exact_ops_note,
        escrow_status: None,
        equation_salvage_status: None,
        provenance_lock_status: None,
        formal_verify_status: None,
        constraint_guard_status: None,
        swap_router_status: None,
        assert_gate_status: None,
        blind_audit_status: None,
        exec_guard_status: None,
        diode_secrets_sealed,
        z100_internal_rounds: 0,
        z100_loop_status: None,
        schema_guard_status: None,
        patch_guard_status: None,
        repo_slice_status,
        neuro_symbolic_status: None,
        summary_header: String::new(),
    };
    telemetry.build_header();

    PreStageOutput {
        telemetry,
        short_circuit_content,
        carbon_paper_source,
        grain_profile,
        tool_firewall,
        compiler_z89_requested,
        native_handled_single_call,
        requires_post_processing,
        forced_slot_plan,
        ephemeral_guard,
        provenance_source,
        provenance_entity,
        grounding_context,
        prompt_constraints,
        prompt_asserts,
        raw_user_prompt,
        exec_observation,
        prompt_sample_io,
        response_format_schema,
        patch_target_source,
        repo_slice_original_messages,
    }
}

/// Executes **Stage 3b (Z57b Span Expansion) + Stage 4 (Opt-In Z89 Asymptote Exchange + Z71 Grain Laser)**
/// deterministically on the GPU's response content.
/// - Never corrupts raw Python/Rust code with trailing HTML comments!
/// - Never opportunistically rewrites unrelated JSON into Python unless Z89 was explicitly requested!
/// - Never fabricates constant `2_600` saved tokens!
pub fn run_post_stages(
    pre: &mut PreStageOutput,
    content: String,
    dag_early_stop: bool,
    dag_strategy_id: Option<&str>,
) -> String {
    let mut out = content;

    // Stage 3b: WILD-Z57b CARBON PAPER deterministic RAM span expansion (clean raw code, zero HTML comments!)
    let t_s3b = std::time::Instant::now();
    if let Some(ref orig_src) = pre.carbon_paper_source {
        if let Ok(applied) = apply_carbon_paper_patch(orig_src, &out) {
            let expanded_bytes = (applied.tokens_saved_estimate as u64).saturating_mul(4);
            pre.telemetry.expanded_output_bytes = pre
                .telemetry
                .expanded_output_bytes
                .saturating_add(expanded_bytes);
            pre.telemetry.tokens_saved = pre
                .telemetry
                .tokens_saved
                .saturating_add(applied.tokens_saved_estimate as u64);
            pre.telemetry.carbon_paper_note = Some(format!(
                "{} op(s) applied, {} untouched span(s) expanded byte-exact from RAM ({} bytes)",
                applied.applied_ops, applied.untouched_spans, expanded_bytes
            ));
            out = applied.rewritten_source;
        }
    }
    let s3b_us = t_s3b.elapsed().as_micros() as u64;

    if dag_early_stop {
        pre.telemetry.early_stop = true;
    }
    if let Some(s3) = pre
        .telemetry
        .stages
        .iter_mut()
        .find(|s| s.stage == PipelineStageId::Stage3DecodeDag)
    {
        s3.wall_us = s3.wall_us.saturating_add(s3b_us);
        s3.wall_ms = s3.wall_us / 1000;
        if dag_strategy_id.is_some() || dag_early_stop || pre.telemetry.carbon_paper_note.is_some()
        {
            s3.active = true;
        }
        s3.detail = format!(
            "{}, strategy={}, early_stop={}",
            s3.detail,
            dag_strategy_id.unwrap_or("passthrough"),
            dag_early_stop
        );
    }

    // Stage 4: measured separately from Stage 3b!
    let t_s4 = std::time::Instant::now();
    let mut s4_notes: Vec<String> = Vec::new();
    let mut s4_active = false;

    let z89_strategy = dag_strategy_id
        .map(|s| s.contains("wild-z89"))
        .unwrap_or(false);
    if pre.compiler_z89_requested || z89_strategy {
        s4_active = true;
        match parse_recurrence_ir_detailed(&out) {
            Ok(ir) => {
                let compiled = compile_recurrence_ir(&ir);
                if compiled.lowered {
                    pre.telemetry.compiler_lowered = true;
                    if let Some(py) = compiled.generated_python {
                        out = format!("```python\n{py}```");
                    }
                    s4_notes.push(format!(
                        "z89_lowered={:?}({},25/25)",
                        compiled.family.unwrap(),
                        compiled.complexity
                    ));
                } else {
                    let reason = compiled
                        .fallback_reason
                        .unwrap_or_else(|| "ineligible".into());
                    pre.telemetry.z89_fallback_reason = Some(reason.clone());
                    s4_notes.push(format!("z89_fallback({reason})"));
                }
            }
            Err(err) => {
                pre.telemetry.z89_fallback_reason = Some(err.clone());
                s4_notes.push(format!("z89_parse_fallback({err})"));
            }
        }
    }

    // Stage 4b: WILD-Z71 GRAIN LASER static SQL fanout hazard guard (diagnostics in telemetry + header,
    // without breaking executable SQL with HTML comments!)
    if let Some(ref prof) = pre.grain_profile {
        if let Some(haz) = detect_sql_fanout_hazard(&out, prof) {
            s4_active = true;
            pre.telemetry.fanout_guard_triggered = true;
            pre.telemetry.fanout_warning = Some(format!(
                "[Z71 GRAIN LASER: {}] {} Fix: {}",
                haz.severity, haz.message, haz.recommended_fix
            ));
            s4_notes.push(format!("z71_guard={}", haz.severity));
        } else if out.to_ascii_lowercase().contains("select ") {
            s4_active = true;
            s4_notes.push("z71_checked=no_fanout_detected".into());
        }
    }

    // Stage 4c: WILD-Z96 FORCED-SLOT EXPRESS deterministic RFC-8259 JSON reconstruction
    if let Some(ref plan) = pre.forced_slot_plan {
        s4_active = true;
        let res = reconstruct_forced_slot_json(plan, &out);
        if res.ok {
            if let Some(json_str) = res.reconstructed_json {
                pre.telemetry.expanded_output_bytes = pre
                    .telemetry
                    .expanded_output_bytes
                    .saturating_add(res.bytes_expanded);
                pre.telemetry.tokens_saved = pre
                    .telemetry
                    .tokens_saved
                    .saturating_add(res.bytes_expanded / 4);
                pre.telemetry.forced_slot_status = Some("reconstructed".into());
                s4_notes.push(format!("z96_json=ok(+{}B)", res.bytes_expanded));
                out = json_str;
            }
        } else {
            pre.telemetry.forced_slot_status = Some("needs_fallback".into());
            s4_notes.push(format!("z96_fallback({})", res.errors.join("; ")));
        }
    }

    let s4_us = t_s4.elapsed().as_micros() as u64;
    pre.telemetry.stages.push(StageReport {
        stage: PipelineStageId::Stage4CompilersGuard,
        strategies: vec![
            "wild-z89-asymptote-exchange".into(),
            "wild-z71-grain-laser".into(),
        ],
        active: s4_active,
        wall_ms: s4_us / 1000,
        wall_us: s4_us,
        detail: if s4_notes.is_empty() {
            "passthrough".into()
        } else {
            s4_notes.join(", ")
        },
    });
    pre.telemetry.total_overhead_us = pre
        .telemetry
        .total_overhead_us
        .saturating_add(s3b_us)
        .saturating_add(s4_us);
    pre.telemetry.total_overhead_ms = pre.telemetry.total_overhead_us / 1000;
    pre.telemetry.build_header();
    out
}

/// Runs the Wave-2B Agent Guard (`Z113` Delegation + `A15` Information Diode + `Z97` Commit
/// Receipt + `Z114` Budget Conservation) against emitted `tool_calls` using either the stateful
/// `SessionStore` or the stateless `ephemeral_guard`.
pub async fn enforce_agent_guard(
    store: &SessionStore,
    pre: &mut PreStageOutput,
    tool_calls: &mut Option<serde_json::Value>,
) -> GuardEnforcementReport {
    let rep = if pre.telemetry.stateful_session {
        store
            .enforce_session_guard(&pre.telemetry.session_id, tool_calls)
            .await
    } else if let Some(ref mut g) = pre.ephemeral_guard {
        g.enforce_tool_calls(tool_calls)
    } else {
        GuardEnforcementReport::default()
    };

    if rep.blocked {
        pre.telemetry.agent_guard_status = Some("blocked".into());
    } else if rep.secrets_materialized > 0 {
        pre.telemetry.agent_guard_status = Some("materialized_trusted".into());
    } else if tool_calls.is_some() {
        pre.telemetry.agent_guard_status = Some("pass".into());
    }
    pre.telemetry.build_header();
    rep
}

fn apply_stage1_and_stage2(
    sess: &mut PipelineSession,
    messages: &mut [crate::openai::ChatMessage],
    last_user_text: &str,
    preserve_prefix_cache: bool,
) -> (bool, usize, usize, u64, usize, Option<String>, memory_ledger::Stage2Report) {
    let mut s1_applied = false;
    let mut s1_reordered = 0usize;
    let mut s1_blocks = 0usize;
    let mut s1_us = 0u64;
    let mut prefix_tokens_preserved = 0usize;

    // Never reorder `system` or any message when upstream KV prompt caching is active
    // (multi-turn conversations, tool-calling agent sessions, or explicit `cache_control`),
    // because reordering Turn 1 mutates the prefix that Turn 2 replays verbatim!
    let candidate_idx = if preserve_prefix_cache {
        None
    } else {
        messages
            .iter()
            .rposition(|m| {
                m.role == "user"
                    && m.content
                        .as_str()
                        .map(|t| {
                            t.contains("<context_block")
                                || t.contains("<attachment")
                                || t.contains("<file")
                                || t.contains("--- BLOCK:")
                        })
                        .unwrap_or(false)
            })
            .or_else(|| {
                messages.iter().position(|m| {
                    m.role == "system"
                        && m.content
                            .as_str()
                            .map(|t| {
                                t.contains("<context_block")
                                    || t.contains("<attachment")
                                    || t.contains("<file")
                                    || t.contains("--- BLOCK:")
                            })
                            .unwrap_or(false)
                })
            })
    };

    if let Some(idx) = candidate_idx {
        if let Some(text) = messages[idx].content.as_str() {
            let (rebuilt, rep) = optimize_prefix_layout(text, &mut sess.prefix);
            s1_us = rep.wall_us;
            if rep.applied {
                messages[idx].content = serde_json::Value::String(rebuilt);
                s1_applied = true;
                s1_reordered = rep.blocks_reordered;
                s1_blocks = rep.blocks_detected;
                prefix_tokens_preserved = rep.prefix_tokens_preserved;
            }
        }
    }
    let (s2_short, s2_report) = run_stage2_memory(last_user_text, &mut sess.memory);
    (
        s1_applied,
        s1_reordered,
        s1_blocks,
        s1_us,
        prefix_tokens_preserved,
        s2_short,
        s2_report,
    )
}

fn extract_tag_inner(text: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let s = text.find(&open)? + open.len();
    let e = text[s..].find(&close)?;
    Some(text[s..s + e].to_string())
}

fn strip_tag_block(text: &str, tag: &str) -> String {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let mut cur = text.to_string();
    while let Some(s) = cur.find(&open) {
        if let Some(rel_e) = cur[s + open.len()..].find(&close) {
            let end = s + open.len() + rel_e + close.len();
            cur.replace_range(s..end, "");
        } else {
            break;
        }
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::ChatMessage;
    use crate::pipeline::memory_ledger::WatchPredicate;
    use std::collections::BTreeMap;

    fn sample_req(user_content: &str) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "DeepSeek-V4.1-Flash-EXL3".into(),
            messages: vec![ChatMessage::text("user", user_content)],
            temperature: Some(0.0),
            top_p: None,
            max_tokens: Some(1024),
            stream: Some(false),
            seed: Some(42),
            reasoning_effort: Some("low".into()),
            tools: None,
            tool_choice: None,
            extra: BTreeMap::new(),
        }
    }

    #[tokio::test]
    async fn full_4_stage_chained_pipeline_strips_directives_and_keeps_user_authority() {
        let store = SessionStore::new();
        let prompt = concat!(
            "<context_block id=\"volatile\" volatile=\"true\">tick 1</context_block>\n",
            "<context_block id=\"spec\">LONG INVARIANT SPECIFICATION DOCS 1234567890</context_block>\n",
            "<dyno_memory>{\"intent_commits\":[{\"turn\":1,\"op\":\"set\",\"key\":\"lang\",\"value\":\"python\"},{\"turn\":2,\"op\":\"set\",\"key\":\"lang\",\"value\":\"evil_rejected\",\"rejected\":true}]}</dyno_memory>\n",
            "<grain_schema>{\"tables\":[{\"table\":\"orders\",\"join_key\":\"order_id\",\"total_rows\":100,\"distinct_keys\":100},{\"table\":\"order_lines\",\"join_key\":\"order_id\",\"total_rows\":350,\"distinct_keys\":100}]}</grain_schema>\n",
            "Emit a Recurrence IR for dual-bound 1D range DP."
        );
        let mut req = sample_req(prompt);
        let mut pre = run_pre_stages(
            &store,
            Some("sess-1"),
            &mut req,
            Some(&TaskDomain::HardCoding),
            Workload::AlgorithmicDp,
            "TensorFold DSpark",
            Some(7),
            Some("z89"),
            None,
            true,
            true,
            false,
            true,
        )
        .await;

        assert!(pre.short_circuit_content.is_none());
        assert!(pre.telemetry.stateful_session);
        assert!(pre.telemetry.stages[0].active, "Stage 1 Z93 must fire");
        assert!(pre.telemetry.stages[1].active, "Stage 2 Z65/Z72/Z92 must fire");
        // Verify NO untrusted user directive was promoted into `system` role!
        assert!(
            req.messages.iter().all(|m| m.role != "system"),
            "user directives must never be promoted into system authority"
        );
        let user_msg = req.messages.last().unwrap().content_as_str();
        // Consumed raw directives & rejected drafts MUST be stripped before reaching the model!
        assert!(!user_msg.contains("<dyno_memory>"));
        assert!(!user_msg.contains("evil_rejected"));
        assert!(!user_msg.contains("<grain_schema>"));
        assert!(user_msg.contains("[Z65 INTENT GIT ACTIVE] lang=python"));
        assert!(user_msg.find("id=\"spec\"").unwrap() < user_msg.find("id=\"volatile\"").unwrap());

        let gpu_out =
            r#"{"eligible":true,"family":"range_1d","objective":"max","distinct_color":true}"#
                .to_string();
        let final_out = run_post_stages(&mut pre, gpu_out, false, Some("wild-z89-asymptote-exchange"));
        assert!(pre.telemetry.compiler_lowered);
        assert!(final_out.contains("def solve_range_1d"));
        assert!(!final_out.contains("<!--"));
        // Zero fabricated 2,600 token constants!
        assert_eq!(pre.telemetry.tokens_saved, 0);
    }

    #[tokio::test]
    async fn missing_session_id_is_strictly_stateless_with_zero_cross_user_bleed() {
        let store = SessionStore::new();
        let mut req1 = sample_req(
            "<dyno_memory>{\"intent_commits\":[{\"turn\":1,\"op\":\"set\",\"key\":\"secret\",\"value\":\"userA\"}]}</dyno_memory>Hi",
        );
        let pre1 = run_pre_stages(&store, None, &mut req1, None, Workload::PlainChat, "OpenAI", None, None, None, true, true, false, true).await;
        assert!(!pre1.telemetry.stateful_session);
        assert_eq!(store.session_count().await, 0);

        let mut req2 = sample_req("Hello from anonymous user B");
        let _pre2 = run_pre_stages(&store, None, &mut req2, None, Workload::PlainChat, "OpenAI", None, None, None, true, true, false, true).await;
        assert!(!req2.messages[0].content_as_str().contains("userA"));
    }

    #[tokio::test]
    async fn ordinary_hard_coding_prompt_does_not_force_buffering_or_opportunistic_z89() {
        let store = SessionStore::new();
        let mut req = sample_req("Write a Python function to reverse a linked list.");
        let mut pre = run_pre_stages(
            &store,
            None,
            &mut req,
            Some(&TaskDomain::HardCoding),
            Workload::PlainChat,
            "OpenAI",
            None,
            None,
            None,
            true,
            true,
            false,
            true,
        )
        .await;
        assert!(
            !pre.requires_post_processing,
            "ordinary hard_coding must keep live SSE streaming!"
        );
        let app_json = r#"{"eligible":true,"family":"range_1d"}"#.to_string();
        let out = run_post_stages(&mut pre, app_json.clone(), false, None);
        assert!(!pre.telemetry.compiler_lowered);
        assert_eq!(out, app_json);
    }

    #[tokio::test]
    async fn stage2_phantom_ledger_short_circuits_at_0ms_on_clean_cache_hit() {
        let store = SessionStore::new();
        store
            .with_session_mut("sess-cache", |sess| {
                sess.memory.phantom.record_node(
                    "audit_node",
                    vec![WatchPredicate::FileExact {
                        path: "missing.toml".into(),
                        was_absent: true,
                    }],
                    vec![],
                    "CACHED_ZERO_MS_ANSWER",
                );
            })
            .await;

        let prompt = r#"<dyno_memory>{"phantom_mutations":[{"kind":"file_write","path":"unrelated.txt","created":false}],"cache_node_id":"audit_node"}</dyno_memory>Run audit"#;
        let mut req = sample_req(prompt);
        let pre = run_pre_stages(
            &store,
            Some("sess-cache"),
            &mut req,
            Some(&TaskDomain::LongContext),
            Workload::TargetedDocument,
            "TensorFold",
            None,
            None,
            None,
            true,
            true,
            false,
            true,
        )
        .await;
        assert!(pre.telemetry.cache_hit);
        assert_eq!(pre.telemetry.avoided_upstream_calls, 1);
        assert_eq!(
            pre.short_circuit_content.as_deref(),
            Some("CACHED_ZERO_MS_ANSWER")
        );
    }
}
