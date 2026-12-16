use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

pub const STRATEGY_SCHEMA_VERSION: &str = "localdyno-strategy-v1";
pub const RECEIPT_SCHEMA_VERSION: &str = "localdyno-receipt-v1";

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    ProxyDag,
    Sampling,
    WhiteboxHooks,
    QuantRecipe,
    EngineKernel,
}

impl fmt::Display for Layer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Layer::ProxyDag => "proxy_dag",
            Layer::Sampling => "sampling",
            Layer::WhiteboxHooks => "whitebox_hooks",
            Layer::QuantRecipe => "quant_recipe",
            Layer::EngineKernel => "engine_kernel",
        };
        write!(f, "{s}")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelClass {
    Universal,
    #[serde(rename = "moe_500b_plus")]
    Moe500bPlus,
    #[serde(rename = "moe_30b_a3b")]
    Moe30bA3b,
    #[serde(rename = "dense_7b_32b")]
    Dense7b32b,
    DualRigHeterogeneous,
}

impl fmt::Display for ModelClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            ModelClass::Universal => "universal",
            ModelClass::Moe500bPlus => "moe_500b_plus",
            ModelClass::Moe30bA3b => "moe_30b_a3b",
            ModelClass::Dense7b32b => "dense_7b_32b",
            ModelClass::DualRigHeterogeneous => "dual_rig_heterogeneous",
        };
        write!(f, "{s}")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskDomain {
    ScienceMcq,
    OlympiadMath,
    HardCoding,
    ToolCalling,
    AntiSycophancy,
    PremiseSafety,
    LongContext,
    General,
}

impl fmt::Display for TaskDomain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            TaskDomain::ScienceMcq => "science_mcq",
            TaskDomain::OlympiadMath => "olympiad_math",
            TaskDomain::HardCoding => "hard_coding",
            TaskDomain::ToolCalling => "tool_calling",
            TaskDomain::AntiSycophancy => "anti_sycophancy",
            TaskDomain::PremiseSafety => "premise_safety",
            TaskDomain::LongContext => "long_context",
            TaskDomain::General => "general",
        };
        write!(f, "{s}")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeTier {
    ZeroExtraFlops,
    SingleLow,
    TwoToThreeX,
    MultiCallHeavy,
    DualRig,
}

impl fmt::Display for ComputeTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            ComputeTier::ZeroExtraFlops => "zero_extra_flops",
            ComputeTier::SingleLow => "single_low",
            ComputeTier::TwoToThreeX => "two_to_three_x",
            ComputeTier::MultiCallHeavy => "multi_call_heavy",
            ComputeTier::DualRig => "dual_rig",
        };
        write!(f, "{s}")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoalProfile {
    /// All-around default: best verified capability gain per unit cost under sensible latency/token caps.
    Balanced,
    /// Hard math, science, and deep reasoning: maximizes paired accuracy lower bound across heavier compute tiers.
    MaxIq,
    /// Always-on autonomous & tool-calling agents: strict latency/token ceilings, timing required, tool-ready speed first.
    FastAgent,
    /// Preset view tuned for autonomous coding loops (`hard_coding`, `tool_calling`, concise anti-spiral).
    CodingAgent,
    /// Preset view tuned for tight VRAM / single-card rigs (`quant_recipe`, `zero_extra_flops`, `single_low`).
    LowVram,
}

impl Default for GoalProfile {
    fn default() -> Self {
        GoalProfile::Balanced
    }
}

impl GoalProfile {
    pub fn all() -> [GoalProfile; 5] {
        [
            GoalProfile::Balanced,
            GoalProfile::MaxIq,
            GoalProfile::FastAgent,
            GoalProfile::CodingAgent,
            GoalProfile::LowVram,
        ]
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "balanced" | "all" | "all-around" | "default" => Some(GoalProfile::Balanced),
            "max-iq" | "max_iq" | "maxiq" | "iq" | "math" | "science" => Some(GoalProfile::MaxIq),
            "fast-agent" | "fast_agent" | "fastagent" | "fast" | "agent" | "speed" => {
                Some(GoalProfile::FastAgent)
            }
            "coding-agent" | "coding_agent" | "codingagent" | "coding" | "code" => {
                Some(GoalProfile::CodingAgent)
            }
            "low-vram" | "low_vram" | "lowvram" | "vram" | "compact" => Some(GoalProfile::LowVram),
            _ => None,
        }
    }

    pub fn slug(&self) -> &'static str {
        match self {
            GoalProfile::Balanced => "balanced",
            GoalProfile::MaxIq => "max-iq",
            GoalProfile::FastAgent => "fast-agent",
            GoalProfile::CodingAgent => "coding-agent",
            GoalProfile::LowVram => "low-vram",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            GoalProfile::Balanced => "Balanced (All-Around)",
            GoalProfile::MaxIq => "Max IQ (Math & Science)",
            GoalProfile::FastAgent => "Fast Agent (Speed + Tools)",
            GoalProfile::CodingAgent => "Coding Agent (Dev Loops)",
            GoalProfile::LowVram => "Low VRAM (Zero-FLOP + Quant)",
        }
    }

    pub fn tagline(&self) -> &'static str {
        match self {
            GoalProfile::Balanced => {
                "Default all-around tune: maximizes verified paired lift under <= 2.5x token and wall-time caps."
            }
            GoalProfile::MaxIq => {
                "Hard math & science tune: maximizes paired accuracy lower bound across heavy & dual-rig tiers."
            }
            GoalProfile::FastAgent => {
                "Autonomous tool-calling tune: strict <= 1.25x wall & <= 1.15x token ceilings; requires measured timing."
            }
            GoalProfile::CodingAgent => {
                "Preset view for coding agents: prioritizes sandbox-verified code wins, tool checks, and anti-spiral speed."
            }
            GoalProfile::LowVram => {
                "Preset view for tight VRAM rigs: prioritizes KV/weight quant recipes and zero-extra-FLOP single-pass wins."
            }
        }
    }

    pub fn is_core_ranking(&self) -> bool {
        matches!(
            self,
            GoalProfile::Balanced | GoalProfile::MaxIq | GoalProfile::FastAgent
        )
    }

    pub fn default_tier(&self) -> ComputeTier {
        match self {
            GoalProfile::Balanced => ComputeTier::TwoToThreeX,
            GoalProfile::MaxIq => ComputeTier::MultiCallHeavy,
            GoalProfile::FastAgent => ComputeTier::SingleLow,
            GoalProfile::CodingAgent => ComputeTier::TwoToThreeX,
            GoalProfile::LowVram => ComputeTier::ZeroExtraFlops,
        }
    }

    pub fn max_tok_ratio(&self) -> Option<f64> {
        match self {
            GoalProfile::Balanced => Some(2.50),
            GoalProfile::MaxIq => None,
            GoalProfile::FastAgent => Some(1.15),
            GoalProfile::CodingAgent => Some(2.50),
            GoalProfile::LowVram => Some(1.15),
        }
    }

    pub fn max_wall_ratio(&self) -> Option<f64> {
        match self {
            GoalProfile::Balanced => Some(2.50),
            GoalProfile::MaxIq => None,
            GoalProfile::FastAgent => Some(1.25),
            GoalProfile::CodingAgent => Some(2.50),
            GoalProfile::LowVram => Some(1.50),
        }
    }

    /// True when proxy_dag strategies MUST carry measured wall-clock timing to be ranked (never impute 0ms!).
    pub fn requires_wall_timing_for_proxy(&self) -> bool {
        matches!(self, GoalProfile::FastAgent)
    }
}

impl fmt::Display for GoalProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.slug())
    }
}

/// 4-axis slot key used for O(1) King-of-the-Hill Champion lookup at proxy runtime.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotKey {
    pub layer: Layer,
    pub model_class: ModelClass,
    pub task_domain: TaskDomain,
    pub compute_tier: ComputeTier,
}

impl SlotKey {
    pub fn canonical_id(&self) -> String {
        format!(
            "{}::{}::{}::{}",
            self.layer, self.model_class, self.task_domain, self.compute_tier
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContributorRole {
    Author,
    Reproducer,
    Validator,
    Maintainer,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContributorRef {
    pub name: String,
    pub github: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_handle: Option<String>,
    #[serde(default = "default_author_role")]
    pub role: ContributorRole,
}

fn default_author_role() -> ContributorRole {
    ContributorRole::Author
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PriorArtRef {
    pub title: String,
    pub author: String,
    pub url: String,
    #[serde(default)]
    pub license: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ZombieLineage {
    #[serde(default)]
    pub is_zombie_synergy: bool,
    #[serde(default)]
    pub derived_from: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combinator: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mechanism: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpstreamSlot {
    Primary,
    Secondary,
}

impl Default for UpstreamSlot {
    fn default() -> Self {
        UpstreamSlot::Primary
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CallParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Runtime-only caller extension fields forwarded faithfully to upstream engines
    /// (e.g. `chat_template_kwargs`, `response_format`, `stop`, `parallel_tool_calls`, `top_k`).
    #[serde(skip)]
    pub extra: BTreeMap<String, serde_json::Value>,
    /// Runtime-only flag set on `X-Dyno-Bypass: 1` requests so operator-level OpenRouter
    /// provider routing is skipped strictly on bypassed calls.
    #[serde(skip)]
    pub bypass_provider_routing: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtractorKind {
    Regex,
    Boxed,
    McqLetter,
    JsonBlock,
    CodeBlock,
    Raw,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractorSpec {
    pub kind: ExtractorKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pattern: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EarlyCancelSpec {
    /// Cancel remaining in-flight SSE branches once at least `min_agree` branches agree on an extracted answer.
    #[serde(default)]
    pub min_agree: usize,
    /// Cancel remaining in-flight branches immediately once a branch finishes with `sandbox_passed == Some(true)`.
    #[serde(default)]
    pub on_sandbox_pass: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxMode {
    /// Execute extracted Python script and ground downstream judges/answers with stdout/stderr/passed.
    StdoutVerify,
    /// Execute extracted Python code (optionally with a companion `test_node` fuzzer/unit-test suite)
    /// and gate downstream repair or parallel `early_cancel: { on_sandbox_pass: true }` on zero errors.
    UnitTestGate,
}

impl Default for SandboxMode {
    fn default() -> Self {
        SandboxMode::StdoutVerify
    }
}

fn default_sandbox_timeout_ms() -> u64 {
    5000
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JudgeTrigger {
    Always,
    BranchesDisagree,
    EmptyExtraction,
}

impl Default for JudgeTrigger {
    fn default() -> Self {
        JudgeTrigger::BranchesDisagree
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StackMode {
    /// Run strategies sequentially, handing each stage's detoxed answer to the next stage as fresh-KV context.
    SequentialRefine,
    /// Run all constituent strategies concurrently and majority-vote on extracted answers.
    ParallelVote,
    /// Run first two strategies concurrently; only invoke strategies 3..N if the first two disagree.
    EscalateOnDisagree,
}

impl Default for StackMode {
    fn default() -> Self {
        StackMode::SequentialRefine
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DagOp {
    ChatCall {
        #[serde(default)]
        upstream: UpstreamSlot,
        #[serde(default = "default_true")]
        fresh_kv: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_prompt_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_prompt: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        user_template: Option<String>,
        #[serde(default)]
        params: CallParams,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extract: Option<ExtractorSpec>,
    },
    Parallel {
        branches: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        early_cancel: Option<EarlyCancelSpec>,
    },
    StreamWatch {
        /// Node id of a ChatCall template to run while monitoring live thinking/completion tokens.
        source: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_reasoning_tokens: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_total_tokens: Option<u32>,
        /// If true, drop the upstream SSE stream immediately when the threshold is crossed (WILD-L1/L2).
        /// If false, let the stream finish naturally and trigger escalation only if it crossed the threshold (WILD-I2).
        #[serde(default)]
        abort_on_exceed: bool,
        /// Target node id to execute when the threshold is exceeded.
        on_exceed: String,
    },
    DetoxRelay {
        /// Input node id whose noisy CoT is stripped before handing off to a fresh-KV solver.
        input: String,
        #[serde(default = "default_true")]
        strip_reasoning: bool,
        /// When true and `input` already passed `sandbox_exec`, skip the relay LLM call cleanly (0 extra tokens).
        #[serde(default)]
        skip_if_input_passed: bool,
        #[serde(default)]
        upstream: UpstreamSlot,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_prompt_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_prompt: Option<String>,
        #[serde(default)]
        params: CallParams,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extract: Option<ExtractorSpec>,
    },
    BlindJudge {
        #[serde(default)]
        when: JudgeTrigger,
        candidates: Vec<String>,
        #[serde(default = "default_true")]
        fresh_kv: bool,
        #[serde(default = "default_true")]
        shuffle_candidates: bool,
        #[serde(default)]
        strip_authority_framing: bool,
        #[serde(default)]
        upstream: UpstreamSlot,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_prompt_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        system_prompt: Option<String>,
        #[serde(default)]
        params: CallParams,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extract: Option<ExtractorSpec>,
        fallback: String,
    },
    SameCtxVerify {
        input: String,
        #[serde(default)]
        upstream: UpstreamSlot,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        verify_prompt_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        verify_prompt: Option<String>,
        #[serde(default)]
        params: CallParams,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extract: Option<ExtractorSpec>,
    },
    Vote {
        candidates: Vec<String>,
        fallback: String,
    },
    Select {
        source: String,
    },
    /// Invoke another registered declarative strategy by ID (cycle-checked, bounded recursion depth <= 8).
    CallStrategy {
        strategy_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        input_node: Option<String>,
        #[serde(default = "default_true")]
        strip_reasoning: bool,
    },
    /// Compose 2..8 registered strategies into a single verified composite Champion (gated by held-out synergy & cost/latency budgets).
    Stack {
        strategies: Vec<String>,
        #[serde(default)]
        mode: StackMode,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extract: Option<ExtractorSpec>,
    },
    /// Execute an extracted Python block in a best-effort restricted Python subprocess (AST allowlist + restricted builtins + wall timeout; not an OS/VM container boundary).
    SandboxExec {
        /// Upstream node ID whose ```python``` block will be executed.
        input: String,
        /// Optional node ID providing unit tests / differential fuzzer checks (`unit_test_gate`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        test_node: Option<String>,
        #[serde(default)]
        mode: SandboxMode,
        /// Hard wall-clock timeout in milliseconds (default 5000, allowed 100..=30000).
        #[serde(default = "default_sandbox_timeout_ms")]
        timeout_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extract: Option<ExtractorSpec>,
    },
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagNode {
    pub id: String,
    /// Optional dependency hint present in some research-only strategy manifests.
    /// The DAG runtime only executes explicit `DagOp` edges (`input`, `branches`, etc.), so
    /// nodes carrying `depends_on` mark the manifest non-executable in the proxy rather than
    /// silently dropping the declared dependency.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
    #[serde(flatten)]
    pub op: DagOp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagSpec {
    pub output: String,
    pub nodes: Vec<DagNode>,
}

/// Returns `true` iff every node in `dag` is wired via real executable `DagOp` edges reachable
/// from `dag.output` (including `BlindJudge`'s sibling `Parallel` auto-pairing) and no node relies
/// on an unimplemented `depends_on` placeholder field.
pub fn dag_is_faithfully_executable(dag: &DagSpec) -> bool {
    if dag.nodes.is_empty() {
        return false;
    }
    if dag.nodes.iter().any(|n| !n.depends_on.is_empty()) {
        return false;
    }
    let mut node_map: HashMap<&str, &DagNode> = HashMap::with_capacity(dag.nodes.len());
    for n in &dag.nodes {
        if node_map.insert(n.id.as_str(), n).is_some() {
            return false;
        }
    }
    if !node_map.contains_key(dag.output.as_str()) {
        return false;
    }
    let mut visited: HashSet<&str> = HashSet::with_capacity(dag.nodes.len());
    let mut stack: Vec<&str> = vec![dag.output.as_str()];
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        let Some(node) = node_map.get(cur) else {
            return false;
        };
        match &node.op {
            DagOp::ChatCall { .. } | DagOp::Stack { .. } => {}
            DagOp::Parallel { branches, .. } => {
                for b in branches {
                    stack.push(b.as_str());
                }
            }
            DagOp::StreamWatch {
                source, on_exceed, ..
            } => {
                stack.push(source.as_str());
                stack.push(on_exceed.as_str());
            }
            DagOp::DetoxRelay { input, .. } | DagOp::SameCtxVerify { input, .. } => {
                stack.push(input.as_str());
            }
            DagOp::BlindJudge {
                when,
                candidates,
                fallback,
                ..
            } => {
                let cand_set: BTreeSet<&str> = candidates.iter().map(String::as_str).collect();
                for c in candidates {
                    stack.push(c.as_str());
                }
                stack.push(fallback.as_str());
                for other in &dag.nodes {
                    if let DagOp::Parallel { branches, .. } = &other.op {
                        if branches.iter().any(|b| b.as_str() == cur) {
                            continue;
                        }
                        let bset: BTreeSet<&str> = branches.iter().map(String::as_str).collect();
                        let exact = bset == cand_set;
                        let gate = matches!(when, JudgeTrigger::BranchesDisagree)
                            && bset.len() >= 2
                            && bset.len() < cand_set.len()
                            && bset.is_subset(&cand_set);
                        if exact || gate {
                            stack.push(other.id.as_str());
                        }
                    }
                }
            }
            DagOp::Vote {
                candidates,
                fallback,
            } => {
                for c in candidates {
                    stack.push(c.as_str());
                }
                stack.push(fallback.as_str());
            }
            DagOp::Select { source } => {
                stack.push(source.as_str());
            }
            DagOp::CallStrategy { input_node, .. } => {
                if let Some(in_ref) = input_node {
                    stack.push(in_ref.as_str());
                }
            }
            DagOp::SandboxExec {
                input, test_node, ..
            } => {
                stack.push(input.as_str());
                if let Some(tn) = test_node {
                    stack.push(tn.as_str());
                }
            }
        }
    }
    visited.len() == node_map.len()
}

/// Returns `true` iff `manifest` is a `proxy_dag` whose DAG (and any transitively invoked
/// `call_strategy` / `stack` children) can be executed faithfully by the proxy DAG runtime.
pub fn manifest_is_faithfully_executable(
    manifest: &StrategyManifest,
    manifests: &BTreeMap<String, StrategyManifest>,
) -> bool {
    let mut active = HashSet::new();
    manifest_is_faithfully_executable_inner(manifest, manifests, &mut active)
}

fn manifest_is_faithfully_executable_inner(
    manifest: &StrategyManifest,
    manifests: &BTreeMap<String, StrategyManifest>,
    active: &mut HashSet<String>,
) -> bool {
    if manifest.slot.layer != Layer::ProxyDag {
        return false;
    }
    let Some(dag) = manifest.dag.as_ref() else {
        return false;
    };
    if !dag_is_faithfully_executable(dag) {
        return false;
    }
    if !active.insert(manifest.id.clone()) {
        return false;
    }
    let ok = dag.nodes.iter().all(|n| match &n.op {
        DagOp::CallStrategy { strategy_id, .. } => manifests
            .get(strategy_id)
            .map(|child| manifest_is_faithfully_executable_inner(child, manifests, active))
            .unwrap_or(false),
        DagOp::Stack { strategies, .. } => {
            strategies.len() >= 2
                && strategies.iter().all(|sid| {
                    manifests
                        .get(sid)
                        .map(|child| manifest_is_faithfully_executable_inner(child, manifests, active))
                        .unwrap_or(false)
                })
        }
        _ => true,
    });
    active.remove(&manifest.id);
    ok
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ControlRequirements {
    #[serde(default)]
    pub baseline_arm: String,
    #[serde(default)]
    pub require_negative_control: bool,
    #[serde(default)]
    pub min_paired_items: usize,
    #[serde(default)]
    pub guard_domains: Vec<TaskDomain>,
}

/// Declarative Strategy Manifest (`registry/strategies/<id>.yaml`).
/// Strictly typed YAML/JSON — contributors never write Rust or untrusted Python to run in the proxy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyManifest {
    #[serde(default = "default_strategy_schema")]
    pub schema_version: String,
    pub id: String,
    pub version: String,
    pub title: String,
    pub plain_summary: String,
    pub engineer_summary: String,
    pub slot: SlotKey,
    /// Optional orthogonal subsystem key for non-proxy layers (e.g. `prefill_attn`, `moe_gemm`, `kv_cache`, `sampling_temp`)
    /// so disjoint speed/quant/hook recipes can ALL hold active Champion status simultaneously without overwriting each other.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subsystem: Option<String>,
    pub authors: Vec<ContributorRef>,
    #[serde(default)]
    pub inspired_by: Vec<PriorArtRef>,
    #[serde(default)]
    pub lineage: ZombieLineage,
    #[serde(default)]
    pub conflicts_with: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub controls: ControlRequirements,
    /// Optional for non-proxy layers (whitebox_hooks, quant_recipe, engine_kernel).
    /// Mandatory for `layer == proxy_dag`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dag: Option<DagSpec>,
    /// Optional descriptive parameters for non-proxy layers (e.g., layer range, scale factor).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub layer_params: BTreeMap<String, serde_json::Value>,
    /// Expected / documented outcome class (cross-checked against receipts, never overrides receipts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_status: Option<String>,
}

fn default_strategy_schema() -> String {
    STRATEGY_SCHEMA_VERSION.to_string()
}

impl StrategyManifest {
    pub fn canonical_sha256(&self) -> String {
        let canonical = serde_json::to_string(self).unwrap_or_default();
        let mut hasher = Sha256::new();
        hasher.update(canonical.as_bytes());
        hex::encode(hasher.finalize())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunFingerprint {
    pub engine: String,
    #[serde(default)]
    pub engine_version: String,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_model_id: Option<String>,
    #[serde(default)]
    pub quant_format: String,
    pub hardware_chip: String,
    #[serde(default)]
    pub patch_stack: String,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkMeta {
    pub dataset_id: String,
    #[serde(default)]
    pub split: String,
    #[serde(default = "default_metric_kind")]
    pub metric_kind: String,
    pub baseline_arm: String,
    pub candidate_arm: String,
}

fn default_metric_kind() -> String {
    "paired_binary_accuracy".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NegativeControlResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedItem {
    pub id: String,
    #[serde(default = "default_domain")]
    pub domain: String,
    pub baseline_ok: bool,
    pub candidate_ok: bool,
    #[serde(default)]
    pub baseline_tok: u32,
    #[serde(default)]
    pub candidate_tok: u32,
    #[serde(default)]
    pub baseline_trunc: bool,
    #[serde(default)]
    pub candidate_trunc: bool,
    #[serde(default)]
    pub baseline_ms: u64,
    #[serde(default)]
    pub candidate_ms: u64,
    /// Optional time from proxy ingress until a complete, schema-valid tool call is ready to dispatch (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_ready_ms: Option<u64>,
    /// Optional time-to-first-token (TTFT) measured on streaming execution (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    /// True when the grader itself could not run for either arm (missing interpreter, broken sandbox helper).
    /// Such items stay in the denominator but never count as a model pass, fail, or flip.
    #[serde(default, skip_serializing_if = "is_false")]
    pub infra_error: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infra_error_detail: Option<String>,
    /// Explicit attestation that the candidate arm satisfied this item via a 0-token local cache /
    /// deterministic short-circuit hit (zero GPU call), distinguishing real cache hits from missing telemetry.
    #[serde(default, skip_serializing_if = "is_false")]
    pub candidate_cache_hit: bool,
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn default_domain() -> String {
    "general".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationLevel {
    ItemVerified,
    LegacySummary,
}

impl Default for VerificationLevel {
    fn default() -> Self {
        VerificationLevel::ItemVerified
    }
}

/// Canonical `(kind, unit)` pairs accepted for `TypedMeasurement`.
pub const MEASUREMENT_KINDS: [(&str, &str); 7] = [
    ("kv_bitwidth_bpw", "bpw"),
    ("weight_bitwidth_bpw", "bpw"),
    ("kl_divergence", "kld"),
    ("throughput_tok_s", "tok/s"),
    ("ttft_ms", "ms"),
    ("tool_ready_ms", "ms"),
    ("speedup_pct", "%"),
];

/// A physical measurement with an explicit unit, so bit-widths, KL divergence, and throughput
/// never get smuggled into token-count fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypedMeasurement {
    /// One of `MEASUREMENT_KINDS` (e.g. `kv_bitwidth_bpw`, `kl_divergence`, `throughput_tok_s`).
    pub kind: String,
    /// Unit matching `kind` (`bpw` | `kld` | `tok/s` | `ms` | `%`).
    pub unit: String,
    pub label: String,
    pub baseline: f64,
    pub candidate: f64,
    pub lower_is_better: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workload: Option<String>,
}

/// Optional fallback metrics strictly for imported historical receipts whose raw per-item logs
/// were not binary-paired (e.g., PPL/KL microbenchmarks or notebook-logged runs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SummaryMetrics {
    pub n_items: usize,
    pub baseline_correct: usize,
    pub candidate_correct: usize,
    pub n01_improved: usize,
    pub n10_regressed: usize,
    pub avg_baseline_tok: f64,
    pub avg_candidate_tok: f64,
    #[serde(default)]
    pub baseline_trunc_pct: f64,
    #[serde(default)]
    pub candidate_trunc_pct: f64,
    #[serde(default)]
    pub tok_s_delta_pct: Option<f64>,
}

/// Machine-verifiable Receipt (`registry/receipts/<slug>.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Receipt {
    #[serde(default = "default_receipt_schema")]
    pub schema_version: String,
    pub receipt_id: String,
    pub strategy_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strategy_sha256: Option<String>,
    pub created_at: String,
    pub submitter: ContributorRef,
    #[serde(default)]
    pub is_reproduction: bool,
    #[serde(default)]
    pub verification_level: VerificationLevel,
    pub fingerprint: RunFingerprint,
    pub benchmark: BenchmarkMeta,
    #[serde(default)]
    pub negative_controls: Vec<NegativeControlResult>,
    #[serde(default)]
    pub items: Vec<PairedItem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary_override: Option<SummaryMetrics>,
    /// Typed physical measurements (bit-widths, KL divergence, throughput) with explicit units.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measurements: Vec<TypedMeasurement>,
    /// True when the receipt reuses its sweep-selection (pilot) items, so it cannot dethrone a confirmed Champion.
    #[serde(default, skip_serializing_if = "is_false")]
    pub provisional: bool,
    /// Number of candidates the sweep tried before selecting this one (multiplicity family size).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep_trials_count: Option<usize>,
    /// Immediate parent strategy this candidate was compared against on the exact same items (e.g. stack `S1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_comparator: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_acc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_delta_pp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_tok_ratio: Option<f64>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub source_artifact: Option<String>,
}

fn default_receipt_schema() -> String {
    RECEIPT_SCHEMA_VERSION.to_string()
}

/// Legacy catalog item imported from `ZReich/local-ai-lab` (`docs/data/experiments.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegacyCatalogEntry {
    pub id: String,
    pub wave: String,
    pub name: String,
    pub cat: String,
    pub status: String,
    pub result: String,
    pub transfers_to: String,
    pub layer: Layer,
    pub source_repo: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    VerifiedWin,
    DomainSplit,
    Saturated,
    HonestKill,
    ControlRejected,
    Inconclusive,
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Verdict::VerifiedWin => "verified_win",
            Verdict::DomainSplit => "domain_split",
            Verdict::Saturated => "saturated",
            Verdict::HonestKill => "honest_kill",
            Verdict::ControlRejected => "control_rejected",
            Verdict::Inconclusive => "inconclusive",
        };
        write!(f, "{s}")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainStat {
    pub domain: String,
    pub n_items: usize,
    pub baseline_ok: usize,
    pub candidate_ok: usize,
    pub delta_pp: f64,
    pub n01: usize,
    pub n10: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputedReceiptStats {
    pub n_items: usize,
    pub baseline_ok: usize,
    pub candidate_ok: usize,
    pub baseline_acc: f64,
    pub candidate_acc: f64,
    pub delta_pp: f64,
    pub wilson_95_low: f64,
    pub wilson_95_high: f64,
    pub n01_improved: usize,
    pub n10_regressed: usize,
    pub mcnemar_p: f64,
    pub avg_baseline_tok: f64,
    pub avg_candidate_tok: f64,
    pub tok_ratio: f64,
    pub baseline_trunc_pct: f64,
    pub candidate_trunc_pct: f64,
    pub trunc_delta_pp: f64,
    pub cap_guard_failed: bool,
    pub negative_controls_ok: bool,
    pub domain_breakdown: Vec<DomainStat>,
    pub verdict: Verdict,
    pub tok_s_delta_pct: Option<f64>,
    /// Unit of `tok_ratio`: `tok` (completion tokens) or `bpw` (bit-width ratio from a typed measurement
    /// when the receipt carries no token counts).
    #[serde(default = "default_cost_unit")]
    pub cost_unit: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measurements: Vec<TypedMeasurement>,
    /// Items whose grader could not run. They stay in `n_items` and force the verdict to `inconclusive`.
    #[serde(default)]
    pub infra_error_count: usize,
    #[serde(default)]
    pub provisional: bool,
    /// Bonferroni upper bound `min(1, mcnemar_p * sweep_trials_count)` when the receipt came from a sweep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multiplicity_adjusted_p: Option<f64>,
    /// Human-readable comparator label derived strictly from `benchmark.baseline_arm` / `parent_comparator`
    /// (e.g., `"Stock"` vs. `"WILD-P1"` — never mislabels non-stock baselines as Stock!).
    #[serde(default = "default_baseline_label")]
    pub baseline_label: String,
    /// True only when real positive wall-clock timing was recorded (missing `0ms` fields are NEVER treated as fast!).
    #[serde(default)]
    pub has_wall_timing: bool,
    /// True only when positive completion token counts exist for both baseline and candidate arms.
    #[serde(default)]
    pub has_token_telemetry: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_baseline_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_candidate_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_tool_ready_ms: Option<f64>,
    /// Honest 90% paired confidence interval on `delta_pp` (lower bound = conservative ranking floor).
    #[serde(default)]
    pub paired_delta_ci90_low: f64,
    #[serde(default)]
    pub paired_delta_ci90_high: f64,
    /// True when sample size (`n < 20`) or discordant flips (`n01 + n10 < 4` or `mcnemar_p > 0.10`) are underpowered.
    #[serde(default)]
    pub is_underpowered: bool,
}

fn default_baseline_label() -> String {
    "Stock".to_string()
}

fn default_cost_unit() -> String {
    "tok".to_string()
}

/// Prompt frame registry (`prompts/frames.yaml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FrameCatalog {
    pub frames: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BountyKind {
    /// Pair or triple of non-conflicting verified wins that have never been stacked and tested together yet.
    UntestedStack,
    /// Verified strategy with 0 independent reproductions yet (needs another rig to earn `Reproduced`).
    NeedsReproduction,
    /// Non-conflicting Kill+Kill or Kill+Proven pair never tested for Zombie Synergy yet.
    UntestedZombie,
    /// Active Champion with no receipt yet on the user's detected model.
    UntestedOnModel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BountyItem {
    pub id: String,
    pub kind: BountyKind,
    pub priority: u8,
    pub domain: TaskDomain,
    pub title: String,
    pub rationale: String,
    pub strategies: Vec<String>,
    pub baseline_strategy: Option<String>,
    pub recommended_command: String,
    pub mcp_tool: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadinessCheck {
    pub gate: String,
    pub passed: bool,
    pub required: bool,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fix_hint: Option<String>,
}

/// Machine-readable JSON Schema for `localdyno-strategy-v1` (consumed by AI agents & validators).
pub fn strategy_v1_json_schema() -> serde_json::Value {
    serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://localdyno.dev/schemas/strategy-v1.json",
        "title": "LocalDyno StrategyManifest (localdyno-strategy-v1)",
        "type": "object",
        "required": ["schema_version", "id", "version", "title", "plain_summary", "engineer_summary", "slot", "authors"],
        "properties": {
            "schema_version": { "const": STRATEGY_SCHEMA_VERSION },
            "id": { "type": "string", "pattern": "^[a-z0-9][a-z0-9_-]{2,63}$" },
            "version": { "type": "string", "example": "1.0.0" },
            "title": { "type": "string" },
            "plain_summary": { "type": "string" },
            "engineer_summary": { "type": "string" },
            "slot": {
                "type": "object",
                "required": ["layer", "model_class", "task_domain", "compute_tier"],
                "properties": {
                    "layer": { "enum": ["proxy_dag", "sampling", "whitebox_hooks", "quant_recipe", "engine_kernel"] },
                    "model_class": { "enum": ["universal", "moe_500b_plus", "moe_30b_a3b", "dense_7b_32b", "dual_rig_heterogeneous"] },
                    "task_domain": { "enum": ["science_mcq", "olympiad_math", "hard_coding", "tool_calling", "anti_sycophancy", "premise_safety", "long_context", "general"] },
                    "compute_tier": { "enum": ["zero_extra_flops", "single_low", "two_to_three_x", "multi_call_heavy", "dual_rig"] }
                }
            },
            "authors": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["name", "github"],
                    "properties": {
                        "name": { "type": "string" },
                        "github": { "type": "string" },
                        "x_handle": { "type": "string" },
                        "role": { "enum": ["author", "reproducer", "validator", "maintainer"] }
                    }
                }
            },
            "conflicts_with": { "type": "array", "items": { "type": "string" } },
            "subsystem": { "type": "string", "description": "Optional orthogonal subsystem key for non-proxy layers (e.g. prefill_attn, moe_gemm, kv_cache, sampling_temp) allowing multiple disjoint Champions to stack simultaneously." },
            "tags": { "type": "array", "items": { "type": "string" } },
            "lineage": {
                "type": "object",
                "properties": {
                    "is_zombie_synergy": { "type": "boolean" },
                    "derived_from": { "type": "array", "items": { "type": "string" } },
                    "combinator": { "type": "string" },
                    "mechanism": { "type": "string" }
                }
            },
            "dag": {
                "type": "object",
                "description": "Required when slot.layer == 'proxy_dag'. Typed 11-op declarative DAG executed natively in Rust.",
                "required": ["output", "nodes"],
                "properties": {
                    "output": { "type": "string" },
                    "nodes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["id", "op"],
                            "properties": {
                                "id": { "type": "string" },
                                "op": { "enum": ["chat_call", "parallel", "stream_watch", "detox_relay", "blind_judge", "same_ctx_verify", "vote", "select", "call_strategy", "stack", "sandbox_exec"] }
                            }
                        }
                    }
                }
            },
            "layer_params": {
                "type": "object",
                "description": "Structured parameters for non-proxy layers (engine_kernel, quant_recipe, whitebox_hooks, sampling)."
            }
        }
    })
}

/// Machine-readable JSON Schema for `localdyno-receipt-v1` (consumed by AI agents & validators).
pub fn receipt_v1_json_schema() -> serde_json::Value {
    let items_schema = serde_json::json!({
        "type": "array",
        "description": "Paired per-item A-vs-B binary outcomes. Required for item_verified receipts; LocalDyno recomputes exact McNemar p, Wilson 95% CI, cap-guard, and Verdict from items.",
        "items": {
            "type": "object",
            "required": ["id", "baseline_ok", "candidate_ok"],
            "properties": {
                "id": { "type": "string" },
                "domain": { "type": "string" },
                "baseline_ok": { "type": "boolean" },
                "candidate_ok": { "type": "boolean" },
                "baseline_tok": { "type": "integer" },
                "candidate_tok": { "type": "integer" },
                "baseline_trunc": { "type": "boolean" },
                "candidate_trunc": { "type": "boolean" },
                "baseline_ms": { "type": "integer", "minimum": 0 },
                "candidate_ms": { "type": "integer", "minimum": 0 },
                "tool_ready_ms": { "type": ["integer", "null"], "minimum": 0, "description": "Optional elapsed ms until a schema-valid tool call is ready for dispatch." },
                "ttft_ms": { "type": ["integer", "null"], "minimum": 0, "description": "Optional streaming time-to-first-token (ms)." },
                "infra_error": { "type": "boolean", "description": "Grader could not run for this item (setup error, not a model failure)." },
                "infra_error_detail": { "type": "string" },
                "candidate_cache_hit": { "type": "boolean", "description": "Explicit attestation that the candidate arm answered this item via a 0-token local cache/short-circuit hit (zero GPU call)." }
            }
        }
    });
    serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://localdyno.dev/schemas/receipt-v1.json",
        "title": "LocalDyno Receipt (localdyno-receipt-v1)",
        "type": "object",
        "required": ["schema_version", "receipt_id", "strategy_id", "created_at", "submitter", "fingerprint", "benchmark"],
        "properties": {
            "schema_version": { "const": RECEIPT_SCHEMA_VERSION },
            "receipt_id": { "type": "string" },
            "strategy_id": { "type": "string" },
            "strategy_sha256": { "type": "string" },
            "created_at": { "type": "string", "format": "date-time" },
            "is_reproduction": { "type": "boolean" },
            "verification_level": { "enum": ["item_verified", "legacy_summary"] },
            "submitter": {
                "type": "object",
                "required": ["name", "github"],
                "properties": {
                    "name": { "type": "string" },
                    "github": { "type": "string" },
                    "x_handle": { "type": "string" },
                    "role": { "enum": ["author", "reproducer", "validator", "maintainer"] }
                }
            },
            "fingerprint": {
                "type": "object",
                "required": ["engine", "model_id", "hardware_chip"],
                "properties": {
                    "engine": { "type": "string" },
                    "engine_version": { "type": "string" },
                    "model_id": { "type": "string" },
                    "secondary_model_id": { "type": "string" },
                    "quant_format": { "type": "string" },
                    "hardware_chip": { "type": "string" },
                    "patch_stack": { "type": "string" },
                    "temperature": { "type": "number" },
                    "seed": { "type": "integer" }
                }
            },
            "benchmark": {
                "type": "object",
                "required": ["dataset_id", "baseline_arm", "candidate_arm"],
                "properties": {
                    "dataset_id": { "type": "string" },
                    "split": { "type": "string" },
                    "metric_kind": { "type": "string" },
                    "baseline_arm": { "type": "string" },
                    "candidate_arm": { "type": "string" }
                }
            },
            "negative_controls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["name", "passed", "detail"],
                    "properties": {
                        "name": { "type": "string" },
                        "passed": { "type": "boolean" },
                        "detail": { "type": "string" }
                    }
                }
            },
            "items": items_schema,
            "measurements": {
                "type": "array",
                "description": "Typed physical measurements. Never store bit-widths, KL, or throughput in token fields.",
                "items": {
                    "type": "object",
                    "required": ["kind", "unit", "label", "baseline", "candidate", "lower_is_better"],
                    "properties": {
                        "kind": { "enum": MEASUREMENT_KINDS.iter().map(|(k, _)| *k).collect::<Vec<_>>() },
                        "unit": { "enum": ["bpw", "kld", "tok/s", "ms", "%"] },
                        "label": { "type": "string" },
                        "baseline": { "type": "number" },
                        "candidate": { "type": "number" },
                        "lower_is_better": { "type": "boolean" },
                        "workload": { "type": "string" }
                    }
                }
            },
            "provisional": { "type": "boolean", "description": "Receipt reuses sweep-selection items; cannot dethrone a confirmed Champion." },
            "sweep_trials_count": { "type": "integer", "description": "Candidates tried by the sweep that selected this one." },
            "parent_comparator": { "type": "string", "description": "Immediate parent strategy compared on the same items." },
            "parent_acc": { "type": "number" },
            "parent_delta_pp": { "type": "number" },
            "parent_tok_ratio": { "type": "number" },
            "notes": { "type": "string" }
        }
    })
}
