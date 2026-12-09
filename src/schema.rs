use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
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
    pub min_agree: usize,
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
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagNode {
    pub id: String,
    #[serde(flatten)]
    pub op: DagOp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagSpec {
    pub output: String,
    pub nodes: Vec<DagNode>,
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
}

/// Prompt frame registry (`prompts/frames.yaml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FrameCatalog {
    pub frames: BTreeMap<String, String>,
}
