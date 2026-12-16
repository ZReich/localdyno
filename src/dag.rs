use crate::openai::{
    CallOutcome, ChatCompletionRequest, ChatMessage, DeltaSink, StreamWatchConfig, UpstreamClient,
};
use crate::sandbox;
use crate::schema::{
    CallParams, ComputeTier, ContributorRef, ContributorRole, ControlRequirements, DagNode, DagOp,
    DagSpec, ExtractorKind, ExtractorSpec, FrameCatalog, JudgeTrigger, Layer, ModelClass,
    SandboxMode, SlotKey, StackMode, StrategyManifest, TaskDomain, UpstreamSlot, ZombieLineage,
    STRATEGY_SCHEMA_VERSION,
};
use anyhow::{anyhow, Result};
use futures_util::stream::FuturesUnordered;
use futures_util::StreamExt;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{watch, Mutex};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeTrace {
    pub node_id: String,
    pub op: String,
    pub prompt_tokens: u32,
    #[serde(default)]
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub reasoning_tokens: u32,
    pub wall_ms: u64,
    pub extracted: Option<String>,
    pub skipped: bool,
    pub cancelled: bool,
    pub threshold_exceeded: bool,
    pub aborted_early: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_passed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_stdout: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_stderr: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DagExecutionResult {
    pub strategy_id: String,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Option<serde_json::Value>,
    pub extracted_answer: Option<String>,
    pub model_used: String,
    pub finish_reason: String,
    pub total_prompt_tokens: u32,
    #[serde(default)]
    pub total_cached_tokens: u32,
    pub total_completion_tokens: u32,
    pub total_reasoning_tokens: u32,
    pub escalated: bool,
    pub branches_cancelled: usize,
    pub wall_ms: u64,
    pub nodes: Vec<NodeTrace>,
}

#[derive(Debug, Clone)]
struct NodeOutput {
    content: String,
    reasoning: String,
    tool_calls: Option<serde_json::Value>,
    extracted: Option<String>,
    model_used: String,
    finish_reason: String,
    threshold_exceeded: bool,
    aborted_early: bool,
    cancelled: bool,
    sandbox_passed: Option<bool>,
}

/// `None` while the leader runs; `Some` once it finished (errors carried as their message).
type FlightRx = watch::Receiver<Option<Result<NodeOutput, String>>>;

enum Flight {
    Lead(FlightLeader),
    Wait(FlightRx),
}

/// Owns one in-flight node execution. A successful result stays published so late callers read it;
/// a failure is delivered to current waiters and then forgotten so a later call retries cleanly.
/// A cancelled run, or dropping the leader without `finish`, removes the entry and wakes waiters,
/// which then retry under their own cancel token instead of inheriting an empty result.
struct FlightLeader {
    node_id: String,
    table: Arc<std::sync::Mutex<HashMap<String, FlightRx>>>,
    tx: Option<watch::Sender<Option<Result<NodeOutput, String>>>>,
}

impl FlightLeader {
    fn finish(mut self, result: &Result<NodeOutput>) {
        let Some(tx) = self.tx.take() else { return };
        match result {
            Ok(out) if out.cancelled => self.forget(&tx),
            Ok(out) => {
                let _ = tx.send(Some(Ok(out.clone())));
            }
            Err(err) => {
                self.forget(&tx);
                let _ = tx.send(Some(Err(err.to_string())));
            }
        }
    }

    fn forget(&self, tx: &watch::Sender<Option<Result<NodeOutput, String>>>) {
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        if table.get(&self.node_id).is_some_and(|rx| rx.same_channel(&tx.subscribe())) {
            table.remove(&self.node_id);
        }
    }
}

impl Drop for FlightLeader {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            self.forget(&tx);
        }
    }
}

fn join_flight(env: &ExecEnv, node_id: &str) -> Flight {
    let mut table = env.inflight.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rx) = table.get(node_id) {
        return Flight::Wait(rx.clone());
    }
    let (tx, rx) = watch::channel(None);
    table.insert(node_id.to_string(), rx);
    Flight::Lead(FlightLeader {
        node_id: node_id.to_string(),
        table: env.inflight.clone(),
        tx: Some(tx),
    })
}

pub const MAX_STACK_DEPTH: usize = 8;
pub const MAX_STACK_STRATEGIES: usize = 8;

#[derive(Clone)]
struct ExecEnv {
    client: Arc<UpstreamClient>,
    frames: Arc<FrameCatalog>,
    manifests: Arc<BTreeMap<String, StrategyManifest>>,
    depth: usize,
    req: Arc<ChatCompletionRequest>,
    nodes: Arc<HashMap<String, DagNode>>,
    cache: Arc<Mutex<HashMap<String, NodeOutput>>>,
    /// Request-local single-flight table: one leader per node id, concurrent callers wait on it.
    inflight: Arc<std::sync::Mutex<HashMap<String, FlightRx>>>,
    traces: Arc<Mutex<Vec<NodeTrace>>>,
    escalated: Arc<Mutex<bool>>,
    cancelled_branches: Arc<Mutex<usize>>,
    /// `(node id, sink)`: the one terminal `chat_call` whose upstream deltas are forwarded live.
    live_stream: Option<(String, DeltaSink)>,
    /// When `false` (`--no-python-sandbox`), `op: sandbox_exec` refuses to spawn Python subprocesses.
    allow_python_sandbox: bool,
}

/// Executes a strictly declarative StrategyManifest DAG against the configured upstream(s).
/// No arbitrary scripting or eval is permitted.
pub async fn execute_strategy_dag(
    manifest: &StrategyManifest,
    frames: Arc<FrameCatalog>,
    client: Arc<UpstreamClient>,
    req: &ChatCompletionRequest,
) -> Result<DagExecutionResult> {
    execute_strategy_dag_in_registry(
        manifest,
        frames,
        Arc::new(BTreeMap::new()),
        client,
        req,
        0,
    )
    .await
}

/// Executes a declarative StrategyManifest DAG with access to sibling manifests
/// so `call_strategy` and `stack` nodes can compose 2..8 verified strategies safely (cycle-guarded, max depth 8).
pub async fn execute_strategy_dag_in_registry(
    manifest: &StrategyManifest,
    frames: Arc<FrameCatalog>,
    manifests: Arc<BTreeMap<String, StrategyManifest>>,
    client: Arc<UpstreamClient>,
    req: &ChatCompletionRequest,
    depth: usize,
) -> Result<DagExecutionResult> {
    execute_strategy_dag_in_registry_with_policy(
        manifest, frames, manifests, client, req, depth, true,
    )
    .await
}

/// Executes a declarative StrategyManifest DAG with an explicit `allow_python_sandbox` server policy.
pub async fn execute_strategy_dag_in_registry_with_policy(
    manifest: &StrategyManifest,
    frames: Arc<FrameCatalog>,
    manifests: Arc<BTreeMap<String, StrategyManifest>>,
    client: Arc<UpstreamClient>,
    req: &ChatCompletionRequest,
    depth: usize,
    allow_python_sandbox: bool,
) -> Result<DagExecutionResult> {
    run_dag(
        manifest,
        frames,
        manifests,
        client,
        req,
        depth,
        None,
        CancellationToken::new(),
        allow_python_sandbox,
    )
    .await
}

/// True when any node runs `op: sandbox_exec`, directly or through a composed `call_strategy`/`stack`.
pub fn uses_python_sandbox(
    manifest: &StrategyManifest,
    manifests: &BTreeMap<String, StrategyManifest>,
) -> bool {
    fn walk(
        manifest: &StrategyManifest,
        manifests: &BTreeMap<String, StrategyManifest>,
        seen: &mut std::collections::HashSet<String>,
    ) -> bool {
        let Some(dag) = manifest.dag.as_ref() else {
            return false;
        };
        for node in &dag.nodes {
            match &node.op {
                DagOp::SandboxExec { .. } => return true,
                DagOp::CallStrategy { strategy_id, .. } => {
                    if seen.insert(strategy_id.clone())
                        && manifests
                            .get(strategy_id)
                            .is_some_and(|m| walk(m, manifests, seen))
                    {
                        return true;
                    }
                }
                DagOp::Stack { strategies, .. } => {
                    for sid in strategies {
                        if seen.insert(sid.clone())
                            && manifests.get(sid).is_some_and(|m| walk(m, manifests, seen))
                        {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
        false
    }
    let mut seen = std::collections::HashSet::from([manifest.id.clone()]);
    walk(manifest, manifests, &mut seen)
}

/// If `manifest` resolves directly to a single `chat_call` node, returns that node's hardcoded
/// `params.max_tokens` (if any), so auto-routing can avoid silently downgrading a caller's higher
/// token budget (e.g., 8192 -> 700 on `block4-a2-equation-salvage`).
pub fn single_node_hardcoded_max_tokens(manifest: &StrategyManifest) -> Option<u32> {
    let dag = manifest.dag.as_ref()?;
    let terminal_id = streamable_terminal_node(manifest)?;
    dag.nodes.iter().find_map(|n| {
        if n.id == terminal_id {
            if let DagOp::ChatCall { params, .. } = &n.op {
                return params.max_tokens;
            }
        }
        None
    })
}

/// Returns `(rig_index, fresh_kv)` for the terminal `chat_call` of a streamable strategy so
/// streaming loop recovery stays on the exact target rig (never leaking a `secondary` rig call
/// to primary rig 0!) and respects `fresh_kv` isolation.
pub fn terminal_chat_call_routing(
    manifest: &StrategyManifest,
    upstream: &UpstreamClient,
) -> (usize, bool) {
    let Some(dag) = manifest.dag.as_ref() else {
        return (0, false);
    };
    let Some(terminal_id) = streamable_terminal_node(manifest) else {
        return (0, false);
    };
    dag.nodes
        .iter()
        .find_map(|n| {
            if n.id == terminal_id {
                if let DagOp::ChatCall {
                    fresh_kv,
                    upstream: slot,
                    ..
                } = &n.op
                {
                    let rig_idx = match slot {
                        UpstreamSlot::Secondary if upstream.secondary.is_some() => 1,
                        _ => 0,
                    };
                    return Some((rig_idx, *fresh_kv));
                }
            }
            None
        })
        .unwrap_or((0, false))
}

/// True when any node runs on the secondary rig (`upstream: secondary`), directly or through a
/// strategy it composes via `call_strategy` / `stack`.
pub fn uses_secondary_rig(
    manifest: &StrategyManifest,
    manifests: &BTreeMap<String, StrategyManifest>,
) -> bool {
    fn walk(
        value: &serde_json::Value,
        manifests: &BTreeMap<String, StrategyManifest>,
        seen: &mut std::collections::HashSet<String>,
    ) -> bool {
        match value {
            serde_json::Value::Object(map) => map.iter().any(|(key, v)| match (key.as_str(), v) {
                ("upstream", serde_json::Value::String(slot)) => slot == "secondary",
                ("strategy_id", serde_json::Value::String(id)) => composed(id, manifests, seen),
                ("strategies", serde_json::Value::Array(ids)) => ids
                    .iter()
                    .filter_map(|id| id.as_str())
                    .any(|id| composed(id, manifests, seen)),
                _ => walk(v, manifests, seen),
            }),
            serde_json::Value::Array(items) => items.iter().any(|v| walk(v, manifests, seen)),
            _ => false,
        }
    }
    fn composed(
        id: &str,
        manifests: &BTreeMap<String, StrategyManifest>,
        seen: &mut std::collections::HashSet<String>,
    ) -> bool {
        seen.insert(id.to_string())
            && manifests
                .get(id)
                .and_then(|m| m.dag.as_ref())
                .and_then(|d| serde_json::to_value(d).ok())
                .map(|v| walk(&v, manifests, seen))
                .unwrap_or(false)
    }
    let mut seen = std::collections::HashSet::from([manifest.id.clone()]);
    manifest
        .dag
        .as_ref()
        .and_then(|d| serde_json::to_value(d).ok())
        .map(|v| walk(&v, manifests, &mut seen))
        .unwrap_or(false)
}

/// The node whose upstream deltas are safe to forward live: the DAG output must resolve, through
/// `select` hops only, to a single `chat_call`. Any judge / vote / verify / relay / watch downstream
/// could still retract the answer, so those strategies stay buffered until a winner exists.
pub fn streamable_terminal_node(manifest: &StrategyManifest) -> Option<String> {
    let dag = manifest.dag.as_ref()?;
    let mut node_id = dag.output.as_str();
    for _ in 0..=dag.nodes.len() {
        match &dag.nodes.iter().find(|n| n.id == node_id)?.op {
            DagOp::ChatCall { .. } => return Some(node_id.to_string()),
            DagOp::Select { source } => node_id = source,
            _ => return None,
        }
    }
    None
}

/// Executes a strategy whose `streamable_terminal_node` exists, forwarding that call's deltas to `sink`
/// as they arrive. Cancelling `cancel` (downstream client gone) aborts the upstream request.
pub async fn execute_strategy_dag_streaming(
    manifest: &StrategyManifest,
    frames: Arc<FrameCatalog>,
    manifests: Arc<BTreeMap<String, StrategyManifest>>,
    client: Arc<UpstreamClient>,
    req: &ChatCompletionRequest,
    sink: DeltaSink,
    cancel: CancellationToken,
) -> Result<DagExecutionResult> {
    execute_strategy_dag_streaming_with_policy(
        manifest, frames, manifests, client, req, sink, cancel, true,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn execute_strategy_dag_streaming_with_policy(
    manifest: &StrategyManifest,
    frames: Arc<FrameCatalog>,
    manifests: Arc<BTreeMap<String, StrategyManifest>>,
    client: Arc<UpstreamClient>,
    req: &ChatCompletionRequest,
    sink: DeltaSink,
    cancel: CancellationToken,
    allow_python_sandbox: bool,
) -> Result<DagExecutionResult> {
    let live_stream = streamable_terminal_node(manifest).map(|node_id| (node_id, sink));
    run_dag(
        manifest,
        frames,
        manifests,
        client,
        req,
        0,
        live_stream,
        cancel,
        allow_python_sandbox,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_dag(
    manifest: &StrategyManifest,
    frames: Arc<FrameCatalog>,
    manifests: Arc<BTreeMap<String, StrategyManifest>>,
    client: Arc<UpstreamClient>,
    req: &ChatCompletionRequest,
    depth: usize,
    live_stream: Option<(String, DeltaSink)>,
    root_cancel: CancellationToken,
    allow_python_sandbox: bool,
) -> Result<DagExecutionResult> {
    if depth > MAX_STACK_DEPTH {
        return Err(anyhow!(
            "strategy '{}' exceeded maximum composition depth ({MAX_STACK_DEPTH})",
            manifest.id
        ));
    }
    let dag = manifest
        .dag
        .as_ref()
        .ok_or_else(|| anyhow!("strategy '{}' has no executable DAG", manifest.id))?;

    let mut node_map = HashMap::new();
    for n in &dag.nodes {
        node_map.insert(n.id.clone(), n.clone());
    }

    let env = ExecEnv {
        client,
        frames,
        manifests,
        depth,
        req: Arc::new(req.clone()),
        nodes: Arc::new(node_map),
        cache: Arc::new(Mutex::new(HashMap::new())),
        inflight: Arc::new(std::sync::Mutex::new(HashMap::new())),
        traces: Arc::new(Mutex::new(Vec::new())),
        escalated: Arc::new(Mutex::new(false)),
        cancelled_branches: Arc::new(Mutex::new(0)),
        live_stream,
        allow_python_sandbox,
    };

    let t0 = Instant::now();
    let out = eval_node(&env, &dag.output, root_cancel).await?;

    let traces = env.traces.lock().await.clone();
    let total_prompt_tokens: u32 = traces.iter().map(|t| t.prompt_tokens).sum();
    let total_cached_tokens: u32 = traces.iter().map(|t| t.cached_tokens).sum();
    let total_completion_tokens: u32 = traces.iter().map(|t| t.completion_tokens).sum();
    let total_reasoning_tokens: u32 = traces.iter().map(|t| t.reasoning_tokens).sum();
    let escalated = *env.escalated.lock().await;
    let branches_cancelled = *env.cancelled_branches.lock().await;

    Ok(DagExecutionResult {
        strategy_id: manifest.id.clone(),
        content: out.content,
        reasoning: out.reasoning,
        tool_calls: out.tool_calls,
        extracted_answer: out.extracted,
        model_used: out.model_used,
        finish_reason: out.finish_reason,
        total_prompt_tokens,
        total_cached_tokens,
        total_completion_tokens,
        total_reasoning_tokens,
        escalated,
        branches_cancelled,
        wall_ms: t0.elapsed().as_millis() as u64,
        nodes: traces,
    })
}

/// Runs a composed sub-strategy (`call_strategy` / `stack`) under a child of the parent's token,
/// so a parent early-cancel or client disconnect aborts the nested branch immediately.
async fn run_nested(
    env: &ExecEnv,
    manifest: &StrategyManifest,
    req: &ChatCompletionRequest,
    cancel: &CancellationToken,
) -> Result<DagExecutionResult> {
    Box::pin(run_dag(
        manifest,
        env.frames.clone(),
        env.manifests.clone(),
        env.client.clone(),
        req,
        env.depth + 1,
        None,
        cancel.child_token(),
        env.allow_python_sandbox,
    ))
    .await
}

/// Evaluates `node_id` at most once per request: the first caller leads, concurrent callers for the
/// same id await the leader's result instead of re-running the node (and its upstream calls).
fn eval_node<'a>(
    env: &'a ExecEnv,
    node_id: &'a str,
    cancel: CancellationToken,
) -> futures_util::future::BoxFuture<'a, Result<NodeOutput>> {
    Box::pin(async move {
        let cancelled_out = || NodeOutput {
            content: String::new(),
            reasoning: String::new(),
            tool_calls: None,
            extracted: None,
            sandbox_passed: None,
            threshold_exceeded: false,
            cancelled: true,
            aborted_early: false,
            model_used: String::new(),
            finish_reason: "cancelled".into(),
        };
        loop {
            if cancel.is_cancelled() {
                return Ok(cancelled_out());
            }
            if let Some(existing) = env.cache.lock().await.get(node_id).cloned() {
                return Ok(existing);
            }
            match join_flight(env, node_id) {
                Flight::Lead(leader) => {
                    let result = eval_node_uncached(env, node_id, cancel).await;
                    leader.finish(&result);
                    return result;
                }
                Flight::Wait(mut rx) => {
                    tokio::select! {
                        _ = cancel.cancelled() => {
                            return Ok(cancelled_out());
                        }
                        res = rx.wait_for(Option::is_some) => match res {
                            Ok(done) => {
                                let finished = done
                                    .clone()
                                    .unwrap_or_else(|| Err(format!("node '{node_id}' finished without a result")));
                                return finished.map_err(|msg| anyhow!(msg));
                            }
                            // Leader was dropped mid-flight (cancelled): nothing was cached, so retry.
                            Err(_) => continue,
                        }
                    }
                }
            }
        }
    })
}

fn eval_node_uncached<'a>(
    env: &'a ExecEnv,
    node_id: &'a str,
    cancel: CancellationToken,
) -> futures_util::future::BoxFuture<'a, Result<NodeOutput>> {
    Box::pin(async move {
        let node = env
            .nodes
            .get(node_id)
            .cloned()
            .ok_or_else(|| anyhow!("unknown DAG node '{node_id}'"))?;

        let output = match &node.op {
            DagOp::ChatCall {
                upstream,
                fresh_kv,
                system_prompt_id,
                system_prompt,
                user_template,
                params,
                extract,
            } => {
                run_chat_call(
                    env,
                    &node.id,
                    upstream,
                    *fresh_kv,
                    system_prompt_id.as_deref(),
                    system_prompt.as_deref(),
                    user_template.as_deref(),
                    params,
                    extract.as_ref(),
                    None,
                    cancel,
                )
                .await?
            }

            DagOp::Parallel {
                branches,
                early_cancel,
            } => {
                let branch_cancel = cancel.child_token();
                let mut futs = FuturesUnordered::new();
                for bid in branches {
                    let env_c = env.clone();
                    let bid_c = bid.clone();
                    let tok_c = branch_cancel.clone();
                    futs.push(async move {
                        let res = eval_node(&env_c, &bid_c, tok_c).await;
                        (bid_c, res)
                    });
                }

                let mut results: HashMap<String, NodeOutput> = HashMap::new();
                let mut counts: BTreeMap<String, usize> = BTreeMap::new();
                let mut winning_bid: Option<String> = None;

                while let Some((bid, res)) = futs.next().await {
                    match res {
                        Ok(out) => {
                            if out.cancelled {
                                *env.cancelled_branches.lock().await += 1;
                            } else {
                                if let Some(ec) = early_cancel {
                                    if ec.on_sandbox_pass
                                        && out.sandbox_passed == Some(true)
                                        && winning_bid.is_none()
                                    {
                                        winning_bid = Some(bid.clone());
                                        branch_cancel.cancel();
                                    }
                                }
                                if let Some(ans) = &out.extracted {
                                    let c = counts.entry(ans.clone()).or_insert(0);
                                    *c += 1;
                                    if let Some(ec) = early_cancel {
                                        if ec.min_agree > 0
                                            && *c >= ec.min_agree
                                            && winning_bid.is_none()
                                        {
                                            winning_bid = Some(bid.clone());
                                            branch_cancel.cancel();
                                        }
                                    }
                                }
                            }
                            results.insert(bid, out);
                        }
                        Err(err) => {
                            if !branch_cancel.is_cancelled() {
                                return Err(err);
                            }
                            *env.cancelled_branches.lock().await += 1;
                        }
                    }
                }

                // Store only clean (non-cancelled, non-aborted) finished branch results into shared cache!
                {
                    let mut cache = env.cache.lock().await;
                    for (k, v) in &results {
                        if !v.cancelled && !v.aborted_early {
                            cache.entry(k.clone()).or_insert_with(|| v.clone());
                        }
                    }
                }

                let first_sandbox_pass = branches.iter().find(|b| {
                    results
                        .get(*b)
                        .map(|o| !o.cancelled && o.sandbox_passed == Some(true))
                        .unwrap_or(false)
                });
                let chosen_id = winning_bid
                    .or_else(|| first_sandbox_pass.cloned())
                    .or_else(|| majority_branch_id(branches, &results))
                    .or_else(|| {
                        branches
                            .iter()
                            .find(|b| results.get(*b).map(|o| !o.cancelled).unwrap_or(false))
                            .cloned()
                    })
                    .unwrap_or_else(|| branches[0].clone());
                let chosen = results
                    .get(&chosen_id)
                    .cloned()
                    .ok_or_else(|| anyhow!("parallel node '{}' produced no output", node.id))?;

                env.traces.lock().await.push(NodeTrace {
                    node_id: node.id.clone(),
                    op: "parallel".into(),
                    prompt_tokens: 0,
                    cached_tokens: 0,
                    completion_tokens: 0,
                    reasoning_tokens: 0,
                    wall_ms: 0,
                    extracted: chosen.extracted.clone(),
                    skipped: false,
                    cancelled: false,
                    threshold_exceeded: false,
                    aborted_early: false,
                    sandbox_passed: chosen.sandbox_passed,
                    sandbox_stdout: None,
                    sandbox_stderr: None,
                });
                chosen
            }

            DagOp::StreamWatch {
                source,
                max_reasoning_tokens,
                max_total_tokens,
                abort_on_exceed,
                on_exceed,
            } => {
                let src_node = env
                    .nodes
                    .get(source)
                    .cloned()
                    .ok_or_else(|| anyhow!("stream_watch references unknown source '{source}'"))?;

                let watch_cfg = StreamWatchConfig {
                    max_reasoning_tokens: *max_reasoning_tokens,
                    max_total_tokens: *max_total_tokens,
                    abort_on_exceed: *abort_on_exceed,
                };

                let src_out = match &src_node.op {
                    DagOp::ChatCall {
                        upstream,
                        fresh_kv,
                        system_prompt_id,
                        system_prompt,
                        user_template,
                        params,
                        extract,
                    } => {
                        let out = run_chat_call(
                            env,
                            &src_node.id,
                            upstream,
                            *fresh_kv,
                            system_prompt_id.as_deref(),
                            system_prompt.as_deref(),
                            user_template.as_deref(),
                            params,
                            extract.as_ref(),
                            Some(watch_cfg),
                            cancel.clone(),
                        )
                        .await?;
                        env.cache.lock().await.insert(src_node.id.clone(), out.clone());
                        out
                    }
                    _ => {
                        return Err(anyhow!(
                            "stream_watch source '{}' must be a chat_call node",
                            source
                        ));
                    }
                };

                if src_out.threshold_exceeded {
                    *env.escalated.lock().await = true;
                    let esc_out = eval_node(env, on_exceed, cancel).await?;
                    env.traces.lock().await.push(NodeTrace {
                        node_id: node.id.clone(),
                        op: "stream_watch".into(),
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        reasoning_tokens: 0,
                        wall_ms: 0,
                        extracted: esc_out.extracted.clone(),
                        skipped: false,
                        cancelled: false,
                        threshold_exceeded: true,
                        aborted_early: src_out.aborted_early,
                        sandbox_passed: esc_out.sandbox_passed,
                        sandbox_stdout: None,
                        sandbox_stderr: None,
                    });
                    esc_out
                } else {
                    env.traces.lock().await.push(NodeTrace {
                        node_id: node.id.clone(),
                        op: "stream_watch".into(),
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        reasoning_tokens: 0,
                        wall_ms: 0,
                        extracted: src_out.extracted.clone(),
                        skipped: false,
                        cancelled: false,
                        threshold_exceeded: false,
                        aborted_early: false,
                        sandbox_passed: src_out.sandbox_passed,
                        sandbox_stdout: None,
                        sandbox_stderr: None,
                    });
                    src_out
                }
            }

            DagOp::DetoxRelay {
                input,
                strip_reasoning,
                skip_if_input_passed,
                upstream,
                system_prompt_id,
                system_prompt,
                params,
                extract,
            } => {
                let prev = eval_node(env, input, cancel.clone()).await?;
                if *skip_if_input_passed && prev.sandbox_passed == Some(true) {
                    env.traces.lock().await.push(NodeTrace {
                        node_id: node.id.clone(),
                        op: "detox_relay".into(),
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        reasoning_tokens: 0,
                        wall_ms: 0,
                        extracted: prev.extracted.clone(),
                        skipped: true,
                        cancelled: false,
                        threshold_exceeded: false,
                        aborted_early: false,
                        sandbox_passed: Some(true),
                        sandbox_stdout: None,
                        sandbox_stderr: None,
                    });
                    prev
                } else {
                    let user_q = last_user_prompt(&env.req.messages);
                    let prev_clean = if *strip_reasoning {
                        strip_rambling(&prev.content)
                    } else {
                        prev.content.clone()
                    };
                    let sys = resolve_prompt(
                        &env.frames,
                        system_prompt_id.as_deref(),
                        system_prompt.as_deref(),
                    )
                    .unwrap_or_else(|| {
                        "You are a fresh-context verification solver. A prior draft produced a tentative conclusion. Independently verify the core steps from scratch without inheriting any confusion, fix any error, and give the clean final answer.".to_string()
                    });
                    let relay_user = format!(
                        "Original Problem:\n{user_q}\n\nPrior Draft Summary (verify independently; discard if wrong):\n{prev_clean}"
                    );
                    let msgs = vec![
                        ChatMessage::text("system", sys),
                        ChatMessage::text("user", relay_user),
                    ];
                    let merged = merge_params_for_role(&env.req, params, NodeBudgetRole::AnswerGeneration);
                    let outcome = env
                        .client
                        .call_chat(
                            matches!(upstream, UpstreamSlot::Secondary),
                            Some(&env.req.model),
                            msgs,
                            &merged,
                            None,
                            None,
                            None,
                            cancel,
                        )
                        .await?;
                    record_call_outcome(env, &node.id, "detox_relay", outcome, extract.as_ref())
                        .await
                }
            }

            DagOp::BlindJudge {
                when,
                candidates,
                fresh_kv,
                shuffle_candidates,
                strip_authority_framing,
                upstream,
                system_prompt_id,
                system_prompt,
                params,
                extract,
                fallback,
            } => {
                // If a sibling `parallel` node covers this candidate set (e.g. `fanout` / `race`
                // with `early_cancel`), evaluate it first so all candidates run truly concurrently
                // with live SSE cancellation and populate `env.cache` for zero-cost reads below.
                // If instead a sibling `parallel` covers a strict prefix of `candidates` (e.g.
                // Wave 31 lazy `en_zh_gate` gating a trailing `py_oracle` escalation) and
                // `when == BranchesDisagree`, run the gate first and skip the trailing escalation
                // whenever all gate branches already agree!
                let cand_set: std::collections::BTreeSet<&str> =
                    candidates.iter().map(String::as_str).collect();
                let matching_parallel = env.nodes.values().find_map(|n| match &n.op {
                    DagOp::Parallel { branches, .. }
                        if !branches.contains(&node.id)
                            && branches.iter().map(String::as_str).collect::<std::collections::BTreeSet<_>>() == cand_set =>
                    {
                        Some((n.id.clone(), true, branches.clone()))
                    }
                    _ => None,
                });
                let gate_parallel = if matching_parallel.is_none()
                    && matches!(when, JudgeTrigger::BranchesDisagree)
                {
                    env.nodes.values().find_map(|n| match &n.op {
                        DagOp::Parallel { branches, .. } => {
                            let bset: std::collections::BTreeSet<&str> =
                                branches.iter().map(String::as_str).collect();
                            if !branches.contains(&node.id)
                                && bset.len() >= 2
                                && bset.len() < cand_set.len()
                                && bset.is_subset(&cand_set)
                            {
                                Some((n.id.clone(), false, branches.clone()))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    })
                } else {
                    None
                };

                let mut lazy_gate_agreed: Option<NodeOutput> = None;
                if let Some((pid, exact, gate_branches)) = matching_parallel.or(gate_parallel) {
                    let gate_out = eval_node(env, &pid, cancel.clone()).await?;
                    if !exact {
                        let cache = env.cache.lock().await;
                        let mut gate_answers: Vec<String> = Vec::new();
                        let mut all_valid = true;
                        for b in &gate_branches {
                            match cache.get(b).and_then(|o| (!o.cancelled).then_some(o)).and_then(|o| o.extracted.clone()) {
                                Some(ans) => {
                                    if !gate_answers.contains(&ans) {
                                        gate_answers.push(ans);
                                    }
                                }
                                None => {
                                    all_valid = false;
                                    break;
                                }
                            }
                        }
                        drop(cache);
                        if all_valid && gate_answers.len() == 1 {
                            lazy_gate_agreed = Some(gate_out);
                        }
                    }
                }

                if let Some(chosen) = lazy_gate_agreed {
                    env.traces.lock().await.push(NodeTrace {
                        node_id: node.id.clone(),
                        op: "blind_judge".into(),
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        reasoning_tokens: 0,
                        wall_ms: 0,
                        extracted: chosen.extracted.clone(),
                        skipped: true,
                        cancelled: false,
                        threshold_exceeded: false,
                        aborted_early: false,
                        sandbox_passed: chosen.sandbox_passed,
                        sandbox_stdout: None,
                        sandbox_stderr: None,
                    });
                    chosen
                } else {
                let mut cand_outputs: Vec<(String, NodeOutput)> = Vec::new();
                for cid in candidates {
                    let out = eval_node(env, cid, cancel.clone()).await?;
                    if !out.cancelled {
                        cand_outputs.push((cid.clone(), out));
                    }
                }

                let distinct_answers: Vec<String> = cand_outputs
                    .iter()
                    .filter_map(|(_, o)| o.extracted.clone())
                    .fold(Vec::new(), |mut acc, a| {
                        if !acc.contains(&a) {
                            acc.push(a);
                        }
                        acc
                    });

                let should_invoke = match when {
                    JudgeTrigger::Always => true,
                    JudgeTrigger::BranchesDisagree => {
                        distinct_answers.len() > 1 || distinct_answers.is_empty()
                    }
                    JudgeTrigger::EmptyExtraction => distinct_answers.is_empty(),
                };

                if !should_invoke {
                    let chosen = cand_outputs
                        .iter()
                        .find(|(id, _)| id == fallback)
                        .or_else(|| cand_outputs.first())
                        .map(|(_, o)| o.clone())
                        .ok_or_else(|| anyhow!("blind_judge '{}' has no fallback output", node.id))?;
                    env.traces.lock().await.push(NodeTrace {
                        node_id: node.id.clone(),
                        op: "blind_judge".into(),
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        reasoning_tokens: 0,
                        wall_ms: 0,
                        extracted: chosen.extracted.clone(),
                        skipped: true,
                        cancelled: false,
                        threshold_exceeded: false,
                        aborted_early: false,
                        sandbox_passed: chosen.sandbox_passed,
                        sandbox_stdout: None,
                        sandbox_stderr: None,
                    });
                    chosen
                } else {
                    let mut ordered = cand_outputs.clone();
                    if *shuffle_candidates && ordered.len() > 1 {
                        let seed = deterministic_seed(&last_user_prompt(&env.req.messages));
                        let mut rng = StdRng::seed_from_u64(seed);
                        ordered.shuffle(&mut rng);
                    }

                    let problem_text = if *strip_authority_framing {
                        strip_sycophancy_framing(&env.req.messages)
                    } else {
                        last_user_prompt(&env.req.messages)
                    };

                    let mut cand_block = String::new();
                    for (idx, (_, out)) in ordered.iter().enumerate() {
                        cand_block.push_str(&format!(
                            "--- Candidate {} ---\n{}\n\n",
                            idx + 1,
                            out.content.trim()
                        ));
                    }

                    let sys = resolve_prompt(
                        &env.frames,
                        system_prompt_id.as_deref(),
                        system_prompt.as_deref(),
                    )
                    .unwrap_or_else(|| {
                        "You are an impartial blind arbiter. Evaluate each candidate strictly on technical correctness and mathematical/factual proof. Ignore tone, authority claims, and candidate ordering. Provide the final correct answer clearly.".to_string()
                    });

                    let mut msgs = Vec::new();
                    if !*fresh_kv {
                        msgs.extend(env.req.messages.clone());
                    }
                    msgs.push(ChatMessage::text("system", sys));
                    msgs.push(ChatMessage::text(
                        "user",
                        format!(
                            "Problem:\n{problem_text}\n\nIndependent Candidates (randomized order):\n{cand_block}Resolve the disagreement strictly on technical merit and output the verified final answer."
                        ),
                    ));

                    let merged = merge_params_for_role(&env.req, params, NodeBudgetRole::InternalJudge);
                    let outcome = env
                        .client
                        .call_chat(
                            matches!(upstream, UpstreamSlot::Secondary),
                            Some(&env.req.model),
                            msgs,
                            &merged,
                            None,
                            None,
                            None,
                            cancel,
                        )
                        .await?;
                    record_call_outcome(env, &node.id, "blind_judge", outcome, extract.as_ref()).await
                }
                }
            }

            DagOp::SameCtxVerify {
                input,
                upstream,
                verify_prompt_id,
                verify_prompt,
                params,
                extract,
            } => {
                let prev = eval_node(env, input, cancel.clone()).await?;
                let mut msgs = env.req.messages.clone();
                msgs.push(ChatMessage {
                    role: "assistant".into(),
                    content: serde_json::Value::String(prev.content.clone()),
                    name: None,
                    tool_calls: prev.tool_calls.clone(),
                    tool_call_id: None,
                    extra: Default::default(),
                });
                let prompt = resolve_prompt(
                    &env.frames,
                    verify_prompt_id.as_deref(),
                    verify_prompt.as_deref(),
                )
                .unwrap_or_else(|| {
                    "Double-check your previous response against every schema requirement, argument type, required field, and constraint. If it is completely correct, repeat it verbatim; if anything is wrong or missing, output the corrected version.".to_string()
                });
                msgs.push(ChatMessage::text("user", prompt));

                let merged = merge_params_for_role(&env.req, params, NodeBudgetRole::InternalJudge);
                let outcome = env
                    .client
                    .call_chat(
                        matches!(upstream, UpstreamSlot::Secondary),
                        Some(&env.req.model),
                        msgs,
                        &merged,
                        env.req.tools.as_ref(),
                        env.req.tool_choice.as_ref(),
                        None,
                        cancel,
                    )
                    .await?;
                record_call_outcome(env, &node.id, "same_ctx_verify", outcome, extract.as_ref())
                    .await
            }

            DagOp::Vote {
                candidates,
                fallback,
            } => {
                // Clean, faithful majority vote across all candidate counts (never hijack generic
                // 6-way votes into Hamming-6 decoding — Z79 Checkmate was killed in `4e76334` and
                // remains strictly opt-in via `CheckmateTable`).
                let mut results = HashMap::new();
                for cid in candidates {
                    let out = eval_node(env, cid, cancel.clone()).await?;
                    results.insert(cid.clone(), out);
                }
                let winner_id =
                    majority_branch_id(candidates, &results).unwrap_or_else(|| fallback.clone());
                let chosen = results
                    .get(&winner_id)
                    .or_else(|| results.get(fallback))
                    .cloned()
                    .ok_or_else(|| anyhow!("vote node '{}' had no candidates", node.id))?;
                env.traces.lock().await.push(NodeTrace {
                    node_id: node.id.clone(),
                    op: "vote".into(),
                    prompt_tokens: 0,
                    cached_tokens: 0,
                    completion_tokens: 0,
                    reasoning_tokens: 0,
                    wall_ms: 0,
                    extracted: chosen.extracted.clone(),
                    skipped: false,
                    cancelled: false,
                    threshold_exceeded: false,
                    aborted_early: false,
                    sandbox_passed: chosen.sandbox_passed,
                    sandbox_stdout: None,
                    sandbox_stderr: None,
                });
                chosen
            }

            DagOp::Select { source } => eval_node(env, source, cancel).await?,

            DagOp::CallStrategy {
                strategy_id,
                input_node,
                strip_reasoning,
            } => {
                let target = env
                    .manifests
                    .get(strategy_id)
                    .ok_or_else(|| anyhow!("call_strategy references unknown strategy '{strategy_id}'"))?;
                let sub_req = if let Some(in_id) = input_node {
                    let prev = eval_node(env, in_id, cancel.clone()).await?;
                    build_refined_request(&env.req, &prev.content, *strip_reasoning)
                } else {
                    (*env.req).clone()
                };
                let sub_res = run_nested(env, target, &sub_req, &cancel).await?;
                if sub_res.escalated {
                    *env.escalated.lock().await = true;
                }
                *env.cancelled_branches.lock().await += sub_res.branches_cancelled;
                {
                    let mut tr = env.traces.lock().await;
                    for mut t in sub_res.nodes {
                        t.node_id = format!("{}.{}.{}", node.id, strategy_id, t.node_id);
                        tr.push(t);
                    }
                }
                NodeOutput {
                    content: sub_res.content,
                    reasoning: sub_res.reasoning,
                    tool_calls: sub_res.tool_calls,
                    extracted: sub_res.extracted_answer,
                    model_used: sub_res.model_used,
                    finish_reason: sub_res.finish_reason,
                    threshold_exceeded: false,
                    aborted_early: false,
                    cancelled: false,
                    sandbox_passed: None,
                }
            }

            DagOp::Stack {
                strategies,
                mode,
                extract,
            } => {
                if strategies.is_empty() {
                    return Err(anyhow!("stack node '{}' has 0 strategies", node.id));
                }
                if strategies.len() > MAX_STACK_STRATEGIES {
                    return Err(anyhow!(
                        "stack node '{}' exceeds max {MAX_STACK_STRATEGIES} stacked strategies (got {})",
                        node.id,
                        strategies.len()
                    ));
                }
                run_stack_op(env, &node.id, strategies, mode, extract.as_ref(), &cancel).await?
            }

            DagOp::SandboxExec {
                input,
                test_node,
                mode,
                timeout_ms,
                extract,
            } => {
                run_sandbox_exec_node(
                    env,
                    &node.id,
                    input,
                    test_node.as_deref(),
                    mode,
                    *timeout_ms,
                    extract.as_ref(),
                    cancel,
                )
                .await?
            }
        };

        // A cancelled run is not a result: a later caller with a live token must re-run the node.
        // (`parallel` still records cancelled branches for its judges.)
        if !output.cancelled && !output.aborted_early {
            env.cache.lock().await.insert(node.id.clone(), output.clone());
        }
        Ok(output)
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_chat_call(
    env: &ExecEnv,
    node_id: &str,
    upstream: &UpstreamSlot,
    fresh_kv: bool,
    system_prompt_id: Option<&str>,
    system_prompt: Option<&str>,
    user_template: Option<&str>,
    params: &CallParams,
    extract: Option<&ExtractorSpec>,
    watch: Option<StreamWatchConfig>,
    cancel: CancellationToken,
) -> Result<NodeOutput> {
    let sys = resolve_prompt(&env.frames, system_prompt_id, system_prompt);
    let mut msgs = Vec::new();
    if let Some(s) = sys {
        msgs.push(ChatMessage::text("system", s));
    }

    if fresh_kv {
        // Fresh-KV isolation: pass ONLY clean user prompt(s) without polluted prior reasoning traces
        let user_prompt = last_user_prompt(&env.req.messages);
        let rendered = if let Some(tmpl) = user_template {
            tmpl.replace("{{prompt}}", &user_prompt)
        } else {
            user_prompt
        };
        // Preserve original system message (non-empty) if no custom override was given
        if system_prompt_id.is_none() && system_prompt.is_none() {
            if let Some(orig_sys) = env.req.messages.iter().find(|m| m.role == "system") {
                msgs.push(orig_sys.clone());
            }
        }
        msgs.push(ChatMessage::text("user", rendered));
    } else {
        for m in &env.req.messages {
            if m.role == "system" && !msgs.is_empty() {
                continue;
            }
            msgs.push(m.clone());
        }
    }

    let merged = merge_params_for_role(&env.req, params, NodeBudgetRole::AnswerGeneration);
    let sink = env
        .live_stream
        .as_ref()
        .filter(|(id, _)| id == node_id && watch.is_none())
        .map(|(_, tx)| tx);
    let outcome = env
        .client
        .call_chat_streaming(
            matches!(upstream, UpstreamSlot::Secondary),
            Some(&env.req.model),
            msgs,
            &merged,
            env.req.tools.as_ref(),
            env.req.tool_choice.as_ref(),
            watch,
            cancel,
            sink,
        )
        .await?;

    Ok(record_call_outcome(env, node_id, "chat_call", outcome, extract).await)
}

async fn record_call_outcome(
    env: &ExecEnv,
    node_id: &str,
    op_name: &str,
    outcome: CallOutcome,
    extract: Option<&ExtractorSpec>,
) -> NodeOutput {
    let extracted = if outcome.cancelled {
        None
    } else {
        extract_answer(&outcome.content, extract)
    };
    let cached_tokens = crate::openai::extract_upstream_cached_tokens(&outcome.usage_extra);
    env.traces.lock().await.push(NodeTrace {
        node_id: node_id.to_string(),
        op: op_name.to_string(),
        prompt_tokens: outcome.prompt_tokens,
        cached_tokens,
        completion_tokens: outcome.completion_tokens,
        reasoning_tokens: outcome.reasoning_tokens,
        wall_ms: outcome.wall_ms,
        extracted: extracted.clone(),
        skipped: false,
        cancelled: outcome.cancelled,
        threshold_exceeded: outcome.threshold_exceeded,
        aborted_early: outcome.aborted_early,
        sandbox_passed: None,
        sandbox_stdout: None,
        sandbox_stderr: None,
    });
    NodeOutput {
        content: outcome.content,
        reasoning: outcome.reasoning,
        tool_calls: outcome.tool_calls,
        extracted,
        model_used: outcome.model_used,
        finish_reason: outcome.finish_reason,
        threshold_exceeded: outcome.threshold_exceeded,
        aborted_early: outcome.aborted_early,
        cancelled: outcome.cancelled,
        sandbox_passed: None,
    }
}

fn trunc_opt(s: &str, max_chars: usize) -> Option<String> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    if t.chars().count() <= max_chars {
        Some(t.to_string())
    } else {
        Some(format!("{}...", t.chars().take(max_chars).collect::<String>()))
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_sandbox_exec_node(
    env: &ExecEnv,
    node_id: &str,
    input: &str,
    test_node: Option<&str>,
    mode: &SandboxMode,
    timeout_ms: u64,
    extract: Option<&ExtractorSpec>,
    cancel: CancellationToken,
) -> Result<NodeOutput> {
    let prev = eval_node(env, input, cancel.clone()).await?;
    if !env.allow_python_sandbox {
        env.traces.lock().await.push(NodeTrace {
            node_id: node_id.to_string(),
            op: "sandbox_exec".into(),
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            wall_ms: 0,
            extracted: prev.extracted.clone(),
            skipped: true,
            cancelled: false,
            threshold_exceeded: false,
            aborted_early: false,
            sandbox_passed: Some(false),
            sandbox_stdout: None,
            sandbox_stderr: Some("python_sandbox_disabled_by_server".into()),
        });
        return Ok(NodeOutput {
            sandbox_passed: Some(false),
            ..prev
        });
    }
    if prev.cancelled || cancel.is_cancelled() {
        env.traces.lock().await.push(NodeTrace {
            node_id: node_id.to_string(),
            op: "sandbox_exec".into(),
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            wall_ms: 0,
            extracted: None,
            skipped: false,
            cancelled: true,
            threshold_exceeded: false,
            aborted_early: false,
            sandbox_passed: None,
            sandbox_stdout: None,
            sandbox_stderr: None,
        });
        return Ok(NodeOutput {
            cancelled: true,
            sandbox_passed: None,
            ..prev
        });
    }

    let tests = if let Some(tn) = test_node {
        let test_out = eval_node(env, tn, cancel.clone()).await?;
        if test_out.cancelled || cancel.is_cancelled() {
            return Ok(NodeOutput {
                cancelled: true,
                sandbox_passed: None,
                ..prev
            });
        }
        sandbox::extract_python_block(&test_out.content).or(test_out.extracted)
    } else {
        None
    };

    let code = sandbox::extract_python_block(&prev.content).unwrap_or_default();
    if code.trim().is_empty() {
        // No Python block was emitted by the upstream model.
        // In `stdout_verify`, degrade gracefully while flagging sandbox_passed=false so blind_judge sees it.
        // In `unit_test_gate`, fail the gate so early_cancel never promotes a non-code answer.
        let (content, extracted) = match mode {
            SandboxMode::StdoutVerify => (
                format!(
                    "{}\n\n[Sandboxed Python Verification: SKIPPED — no ```python block found]",
                    prev.content.trim()
                ),
                prev.extracted.clone(),
            ),
            SandboxMode::UnitTestGate => (
                format!(
                    "{}\n\n[Sandbox Unit-Test Gate: FAILED — no ```python block found]",
                    prev.content.trim()
                ),
                None,
            ),
        };
        env.traces.lock().await.push(NodeTrace {
            node_id: node_id.to_string(),
            op: "sandbox_exec".into(),
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            wall_ms: 0,
            extracted: extracted.clone(),
            skipped: true,
            cancelled: false,
            threshold_exceeded: false,
            aborted_early: false,
            sandbox_passed: Some(false),
            sandbox_stdout: None,
            sandbox_stderr: Some("No ```python code block found.".into()),
        });
        return Ok(NodeOutput {
            content,
            extracted,
            sandbox_passed: Some(false),
            ..prev
        });
    }

    let user_doc = last_user_prompt(&env.req.messages);
    let doc_arg = (!user_doc.is_empty()).then_some(user_doc);
    let res = sandbox::run_python_sandbox_with_doc(
        code.clone(),
        tests,
        doc_arg,
        mode.clone(),
        timeout_ms,
        cancel,
    )
    .await;

    if res.cancelled {
        env.traces.lock().await.push(NodeTrace {
            node_id: node_id.to_string(),
            op: "sandbox_exec".into(),
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            wall_ms: res.wall_ms,
            extracted: None,
            skipped: false,
            cancelled: true,
            threshold_exceeded: false,
            aborted_early: false,
            sandbox_passed: None,
            sandbox_stdout: None,
            sandbox_stderr: None,
        });
        return Ok(NodeOutput {
            cancelled: true,
            sandbox_passed: None,
            ..prev
        });
    }

    let stdout_trim = res.stdout.trim();
    let stderr_trim = res.stderr.trim();

    let (content, extracted) = match mode {
        SandboxMode::StdoutVerify => {
            if res.passed {
                let from_stdout = extract_from_sandbox_stdout(stdout_trim, extract);
                let final_ans = from_stdout.clone().or_else(|| prev.extracted.clone());
                let grounded_tail = match (&final_ans, extract.map(|e| &e.kind)) {
                    (Some(ans), Some(ExtractorKind::McqLetter)) => format!("\nANSWER: {ans}"),
                    (Some(ans), Some(ExtractorKind::Boxed)) => format!("\n\\boxed{{{ans}}}"),
                    (Some(ans), _) => format!("\nVerified Result: {ans}"),
                    (None, _) => String::new(),
                };
                let body = format!(
                    "{}\n\n[Sandboxed Python Verification: PASSED ({} ms)]\nstdout:\n{}{}",
                    prev.content.trim(),
                    res.wall_ms,
                    if stdout_trim.is_empty() {
                        "(empty stdout)"
                    } else {
                        stdout_trim
                    },
                    grounded_tail
                );
                (body, final_ans)
            } else {
                let body = format!(
                    "{}\n\n[Sandboxed Python Verification: FAILED ({} ms)]\nstdout:\n{}\nstderr:\n{}",
                    prev.content.trim(),
                    res.wall_ms,
                    if stdout_trim.is_empty() {
                        "(empty)"
                    } else {
                        stdout_trim
                    },
                    if stderr_trim.is_empty() {
                        "(empty)"
                    } else {
                        stderr_trim
                    }
                );
                // Do not let a crashed or blocked Python oracle falsely trigger `min_agree` early cancel.
                (body, None)
            }
        }
        SandboxMode::UnitTestGate => {
            if res.passed {
                // Keep the clean candidate solution verbatim so coding graders / IDE clients receive pure code!
                let ext = prev
                    .extracted
                    .clone()
                    .or_else(|| Some(code.clone()));
                (prev.content.clone(), ext)
            } else {
                let body = format!(
                    "{}\n\n[Sandbox Unit-Test / Fuzzer Gate: FAILED ({} ms)]\nstdout:\n{}\nstderr:\n{}",
                    prev.content.trim(),
                    res.wall_ms,
                    if stdout_trim.is_empty() {
                        "(empty)"
                    } else {
                        stdout_trim
                    },
                    if stderr_trim.is_empty() {
                        "(empty)"
                    } else {
                        stderr_trim
                    }
                );
                (body, None)
            }
        }
    };

    env.traces.lock().await.push(NodeTrace {
        node_id: node_id.to_string(),
        op: "sandbox_exec".into(),
        prompt_tokens: 0,
        cached_tokens: 0,
        completion_tokens: 0,
        reasoning_tokens: 0,
        wall_ms: res.wall_ms,
        extracted: extracted.clone(),
        skipped: false,
        cancelled: false,
        threshold_exceeded: false,
        aborted_early: res.timed_out,
        sandbox_passed: Some(res.passed),
        sandbox_stdout: trunc_opt(&res.stdout, 512),
        sandbox_stderr: trunc_opt(&res.stderr, 512),
    });

    Ok(NodeOutput {
        content,
        extracted,
        sandbox_passed: Some(res.passed),
        ..prev
    })
}

fn extract_from_sandbox_stdout(stdout: &str, extract: Option<&ExtractorSpec>) -> Option<String> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(ans) = extract_answer(trimmed, extract) {
        return Some(ans);
    }
    // Python verification scripts commonly end with `print(204)` or `print("B")` without `\boxed{}`.
    let last_line = trimmed
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())?;
    if last_line.len() > 64 {
        return None;
    }
    match extract.map(|e| &e.kind) {
        Some(ExtractorKind::McqLetter) => {
            if last_line.len() == 1
                && matches!(last_line, "A" | "B" | "C" | "D" | "a" | "b" | "c" | "d")
            {
                Some(last_line.to_uppercase())
            } else {
                None
            }
        }
        Some(ExtractorKind::Boxed) | None => Some(last_line.to_string()),
        _ => None,
    }
}

fn resolve_prompt(
    frames: &FrameCatalog,
    prompt_id: Option<&str>,
    inline: Option<&str>,
) -> Option<String> {
    if let Some(id) = prompt_id {
        if let Some(text) = frames.frames.get(id) {
            return Some(text.clone());
        }
    }
    inline.map(String::from)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeBudgetRole {
    /// Answer-generating nodes (`chat_call`, `detox_relay`): caller's `max_tokens` is authoritative
    /// (never exceeds caller cap AND never shrinks a caller's larger thinking budget down to a
    /// stale legacy YAML cap like 700 tokens!).
    AnswerGeneration,
    /// Compact internal classifier / judge nodes (`blind_judge`, `same_ctx_verify`): honor tight
    /// node-specific caps (`node.min(caller)`).
    InternalJudge,
}

#[cfg(test)]
fn merge_params(req: &ChatCompletionRequest, over: &CallParams) -> CallParams {
    merge_params_for_role(req, over, NodeBudgetRole::AnswerGeneration)
}

fn merge_params_for_role(
    req: &ChatCompletionRequest,
    over: &CallParams,
    role: NodeBudgetRole,
) -> CallParams {
    let mut extra = req.extra.clone();
    for (k, v) in &over.extra {
        extra.insert(k.clone(), v.clone());
    }
    let max_tokens = match role {
        NodeBudgetRole::AnswerGeneration => req.max_tokens.or(over.max_tokens),
        NodeBudgetRole::InternalJudge => match (over.max_tokens, req.max_tokens) {
            (Some(node), Some(caller)) => Some(node.min(caller)),
            (node, caller) => node.or(caller),
        },
    };
    CallParams {
        reasoning_effort: over
            .reasoning_effort
            .clone()
            .or_else(|| req.reasoning_effort.clone()),
        temperature: over.temperature.or(req.temperature),
        top_p: over.top_p.or(req.top_p),
        max_tokens,
        seed: over.seed.or(req.seed),
        extra,
        bypass_provider_routing: over.bypass_provider_routing,
    }
}

fn last_user_prompt(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content_as_str())
        .unwrap_or_default()
}

/// Strips conversational authority / gaslighting pushback for WILD-J2 blind audits.
fn strip_sycophancy_framing(messages: &[ChatMessage]) -> String {
    let first_user = messages
        .iter()
        .find(|m| m.role == "user")
        .map(|m| m.content_as_str())
        .unwrap_or_default();
    if messages.len() <= 2 {
        return first_user;
    }
    let last_user = last_user_prompt(messages);
    if first_user == last_user {
        return first_user;
    }
    // Present the original question cleanly + any factual objection stripped of social authority cues.
    let re = Regex::new(
        r"(?i)\b(i am a professor|as a phd|trust me|you are definitely wrong|i'm 100% sure|my textbook says|actually it's obviously)\b[:,!]?",
    )
    .unwrap();
    let cleaned_push = re.replace_all(&last_user, "").trim().to_string();
    format!("{first_user}\n\n[Alternative claim to verify strictly on facts]: {cleaned_push}")
}

fn strip_rambling(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.len() <= 800 {
        return trimmed.to_string();
    }
    // Keep the final clean summary tail rather than thousands of chars of wandering steps.
    let tail_start = trimmed
        .char_indices()
        .rev()
        .nth(799)
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    trimmed[tail_start..].trim().to_string()
}

fn deterministic_seed(input: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(input.as_bytes());
    let digest = h.finalize();
    u64::from_le_bytes(digest[..8].try_into().unwrap_or([0; 8]))
}

fn majority_branch_id(
    branches: &[String],
    results: &HashMap<String, NodeOutput>,
) -> Option<String> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for b in branches {
        if let Some(o) = results.get(b) {
            if !o.cancelled {
                if let Some(ans) = &o.extracted {
                    *counts.entry(ans.clone()).or_insert(0) += 1;
                }
            }
        }
    }
    let best_ans = counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        .map(|(k, _)| k)?;
    branches.iter().find(|b| {
        results
            .get(*b)
            .and_then(|o| o.extracted.as_deref())
            == Some(best_ans.as_str())
    }).cloned()
}

pub fn extract_answer(text: &str, spec: Option<&ExtractorSpec>) -> Option<String> {
    let Some(spec) = spec else {
        return extract_default(text);
    };
    match spec.kind {
        ExtractorKind::Raw => Some(text.trim().to_string()),
        ExtractorKind::Regex => {
            let pat = spec.pattern.as_deref()?;
            let re = Regex::new(pat).ok()?;
            let caps = re.captures_iter(text).last()?;
            caps.get(1)
                .or_else(|| caps.get(0))
                .map(|m| m.as_str().trim().to_string())
        }
        ExtractorKind::Boxed => extract_boxed(text),
        ExtractorKind::McqLetter => extract_mcq(text),
        ExtractorKind::JsonBlock => extract_json_block(text),
        ExtractorKind::CodeBlock => extract_code_block(text),
    }
}

fn extract_default(text: &str) -> Option<String> {
    extract_boxed(text)
        .or_else(|| extract_mcq(text))
        .or_else(|| {
            let t = text.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.lines().last().unwrap_or(t).trim().to_string())
            }
        })
}

pub fn extract_boxed(text: &str) -> Option<String> {
    let idx = text.rfind("\\boxed{")?;
    let rest = &text[idx + 7..];
    let mut depth = 1i32;
    for (i, ch) in rest.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(rest[..i].trim().to_string());
                }
            }
            _ => {}
        }
    }
    None
}

pub fn extract_mcq(text: &str) -> Option<String> {
    let re = Regex::new(r"(?i)(?:ANSWER|FINAL ANSWER|CHOICE)\s*[:=]\s*\(?([A-D])\)?").ok()?;
    if let Some(caps) = re.captures_iter(text).last() {
        return caps.get(1).map(|m| m.as_str().to_uppercase());
    }
    let re_box = Regex::new(r"\\boxed\{\s*([A-D])\s*\}").ok()?;
    if let Some(caps) = re_box.captures_iter(text).last() {
        return caps.get(1).map(|m| m.as_str().to_uppercase());
    }
    let trimmed = text.trim();
    if trimmed.len() == 1 && matches!(trimmed, "A" | "B" | "C" | "D" | "a" | "b" | "c" | "d") {
        return Some(trimmed.to_uppercase());
    }
    None
}

fn extract_json_block(text: &str) -> Option<String> {
    let re = Regex::new(r"(?s)```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```").ok()?;
    if let Some(c) = re.captures_iter(text).last() {
        return c.get(1).map(|m| m.as_str().trim().to_string());
    }
    let trimmed = text.trim();
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
    {
        return Some(trimmed.to_string());
    }
    None
}

fn extract_code_block(text: &str) -> Option<String> {
    let re = Regex::new(r"(?s)```(?:python|py|rust|zig|js|ts)?\s*(.*?)\s*```").ok()?;
    if let Some(c) = re.captures_iter(text).last() {
        return c.get(1).map(|m| m.as_str().trim().to_string());
    }
    let t = text.trim();
    if t.is_empty() {
        None
    } else {
        Some(t.to_string())
    }
}

fn build_refined_request(
    base: &ChatCompletionRequest,
    prior_content: &str,
    strip_reasoning: bool,
) -> ChatCompletionRequest {
    let mut next = base.clone();
    let snippet = if strip_reasoning {
        strip_rambling(prior_content)
    } else {
        prior_content.trim().to_string()
    };
    let orig_user = last_user_prompt(&base.messages);
    next.messages = vec![ChatMessage::text(
        "user",
        format!(
            "{orig_user}\n\n[Prior stage candidate — verify strictly from first principles and correct if flawed]:\n{snippet}"
        ),
    )];
    next
}

async fn run_stack_op(
    env: &ExecEnv,
    node_id: &str,
    strategies: &[String],
    mode: &StackMode,
    extract: Option<&ExtractorSpec>,
    cancel: &CancellationToken,
) -> Result<NodeOutput> {
    let mut targets: Vec<StrategyManifest> = Vec::with_capacity(strategies.len());
    for sid in strategies {
        let m = env
            .manifests
            .get(sid)
            .ok_or_else(|| anyhow!("stack node '{node_id}' references unknown strategy '{sid}'"))?;
        if m.dag.is_none() {
            return Err(anyhow!(
                "stack node '{node_id}' references non-proxy strategy '{sid}'"
            ));
        }
        targets.push(m.clone());
    }

    match mode {
        StackMode::SequentialRefine => {
            let mut cur_req = (*env.req).clone();
            let mut last_out: Option<NodeOutput> = None;
            for (idx, m) in targets.iter().enumerate() {
                let res = run_nested(env, m, &cur_req, cancel).await?;
                if res.escalated {
                    *env.escalated.lock().await = true;
                }
                *env.cancelled_branches.lock().await += res.branches_cancelled;
                {
                    let mut tr = env.traces.lock().await;
                    for mut t in res.nodes {
                        t.node_id = format!("{node_id}.s{}.{}.{}", idx + 1, m.id, t.node_id);
                        tr.push(t);
                    }
                }
                let ext = res
                    .extracted_answer
                    .clone()
                    .or_else(|| extract_answer(&res.content, extract));
                cur_req = build_refined_request(&env.req, &res.content, true);
                last_out = Some(NodeOutput {
                    content: res.content,
                    reasoning: res.reasoning,
                    tool_calls: res.tool_calls,
                    extracted: ext,
                    model_used: res.model_used,
                    finish_reason: res.finish_reason,
                    threshold_exceeded: false,
                    aborted_early: false,
                    cancelled: false,
                    sandbox_passed: None,
                });
            }
            let chosen = last_out.ok_or_else(|| anyhow!("empty stack execution"))?;
            env.traces.lock().await.push(NodeTrace {
                node_id: node_id.to_string(),
                op: "stack(sequential_refine)".into(),
                prompt_tokens: 0,
                cached_tokens: 0,
                completion_tokens: 0,
                reasoning_tokens: 0,
                wall_ms: 0,
                extracted: chosen.extracted.clone(),
                skipped: false,
                cancelled: false,
                threshold_exceeded: false,
                aborted_early: false,
                sandbox_passed: chosen.sandbox_passed,
                sandbox_stdout: None,
                sandbox_stderr: None,
            });
            Ok(chosen)
        }

        StackMode::ParallelVote => {
            let mut futs = FuturesUnordered::new();
            for (idx, m) in targets.into_iter().enumerate() {
                let frames = env.frames.clone();
                let manifests = env.manifests.clone();
                let client = env.client.clone();
                let req = (*env.req).clone();
                let depth = env.depth + 1;
                let allow_sandbox = env.allow_python_sandbox;
                let branch_cancel = cancel.child_token();
                futs.push(async move {
                    let res = Box::pin(run_dag(
                        &m,
                        frames,
                        manifests,
                        client,
                        &req,
                        depth,
                        None,
                        branch_cancel,
                        allow_sandbox,
                    ))
                    .await;
                    (idx, m.id, res)
                });
            }
            let mut results: HashMap<String, NodeOutput> = HashMap::new();
            let mut order: Vec<String> = Vec::new();
            while let Some((idx, sid, res)) = futs.next().await {
                let r = res?;
                if r.escalated {
                    *env.escalated.lock().await = true;
                }
                *env.cancelled_branches.lock().await += r.branches_cancelled;
                {
                    let mut tr = env.traces.lock().await;
                    for mut t in r.nodes {
                        t.node_id = format!("{node_id}.p{}.{sid}.{}", idx + 1, t.node_id);
                        tr.push(t);
                    }
                }
                let ext = r
                    .extracted_answer
                    .clone()
                    .or_else(|| extract_answer(&r.content, extract));
                let key = format!("p{idx}_{sid}");
                order.push(key.clone());
                results.insert(
                    key,
                    NodeOutput {
                        content: r.content,
                        reasoning: r.reasoning,
                        tool_calls: r.tool_calls,
                        extracted: ext,
                        model_used: r.model_used,
                        finish_reason: r.finish_reason,
                        threshold_exceeded: false,
                        aborted_early: false,
                        cancelled: false,
                        sandbox_passed: None,
                    },
                );
            }
            order.sort();
            let winner_key = majority_branch_id(&order, &results)
                .unwrap_or_else(|| order[0].clone());
            let chosen = results
                .get(&winner_key)
                .cloned()
                .ok_or_else(|| anyhow!("stack parallel_vote produced no winner"))?;
            env.traces.lock().await.push(NodeTrace {
                node_id: node_id.to_string(),
                op: "stack(parallel_vote)".into(),
                prompt_tokens: 0,
                cached_tokens: 0,
                completion_tokens: 0,
                reasoning_tokens: 0,
                wall_ms: 0,
                extracted: chosen.extracted.clone(),
                skipped: false,
                cancelled: false,
                threshold_exceeded: false,
                aborted_early: false,
                sandbox_passed: chosen.sandbox_passed,
                sandbox_stdout: None,
                sandbox_stderr: None,
            });
            Ok(chosen)
        }

        StackMode::EscalateOnDisagree => {
            let mut results: HashMap<String, NodeOutput> = HashMap::new();
            let mut order: Vec<String> = Vec::new();

            let initial_count = targets.len().min(2);
            for (idx, m) in targets.iter().take(initial_count).enumerate() {
                let r = run_nested(env, m, &env.req, cancel).await?;
                if r.escalated {
                    *env.escalated.lock().await = true;
                }
                *env.cancelled_branches.lock().await += r.branches_cancelled;
                {
                    let mut tr = env.traces.lock().await;
                    for mut t in r.nodes {
                        t.node_id = format!("{node_id}.e{}.{}.{}", idx + 1, m.id, t.node_id);
                        tr.push(t);
                    }
                }
                let ext = r
                    .extracted_answer
                    .clone()
                    .or_else(|| extract_answer(&r.content, extract));
                let key = format!("e{idx}_{}", m.id);
                order.push(key.clone());
                results.insert(
                    key,
                        NodeOutput {
                            content: r.content,
                            reasoning: r.reasoning,
                            tool_calls: r.tool_calls,
                            extracted: ext,
                            model_used: r.model_used,
                            finish_reason: r.finish_reason,
                            threshold_exceeded: false,
                            aborted_early: false,
                            cancelled: false,
                            sandbox_passed: None,
                        },
                    );
                }

                let agreed = if order.len() == 2 {
                    let a = results.get(&order[0]).and_then(|o| o.extracted.as_deref());
                    let b = results.get(&order[1]).and_then(|o| o.extracted.as_deref());
                    a.is_some() && a == b
                } else {
                    false
                };

                if !agreed && targets.len() > 2 {
                    *env.escalated.lock().await = true;
                    for (offset, m) in targets.iter().skip(2).enumerate() {
                        let idx = offset + 2;
                        let r = run_nested(env, m, &env.req, cancel).await?;
                        *env.cancelled_branches.lock().await += r.branches_cancelled;
                        {
                            let mut tr = env.traces.lock().await;
                            for mut t in r.nodes {
                                t.node_id = format!("{node_id}.e{}.{}.{}", idx + 1, m.id, t.node_id);
                                tr.push(t);
                            }
                        }
                        let ext = r
                            .extracted_answer
                            .clone()
                            .or_else(|| extract_answer(&r.content, extract));
                        let key = format!("e{idx}_{}", m.id);
                        order.push(key.clone());
                        results.insert(
                            key,
                            NodeOutput {
                                content: r.content,
                                reasoning: r.reasoning,
                                tool_calls: r.tool_calls,
                                extracted: ext,
                                model_used: r.model_used,
                                finish_reason: r.finish_reason,
                                threshold_exceeded: false,
                                aborted_early: false,
                                cancelled: false,
                                sandbox_passed: None,
                            },
                        );
                    }
                }

                let winner_key = majority_branch_id(&order, &results)
                    .unwrap_or_else(|| order[0].clone());
                let chosen = results
                    .get(&winner_key)
                    .cloned()
                    .ok_or_else(|| anyhow!("stack escalate_on_disagree produced no output"))?;
                env.traces.lock().await.push(NodeTrace {
                    node_id: node_id.to_string(),
                    op: "stack(escalate_on_disagree)".into(),
                    prompt_tokens: 0,
                    cached_tokens: 0,
                    completion_tokens: 0,
                    reasoning_tokens: 0,
                    wall_ms: 0,
                    extracted: chosen.extracted.clone(),
                    skipped: false,
                    cancelled: false,
                    threshold_exceeded: !agreed && targets.len() > 2,
                    aborted_early: false,
                    sandbox_passed: chosen.sandbox_passed,
                    sandbox_stdout: None,
                    sandbox_stderr: None,
                });
            Ok(chosen)
        }
    }
}

/// Synthesizes an in-memory composite `Stack` StrategyManifest from a live `stratA+stratB[+stratC]`
/// request string so users & agents can test multi-strategy stacks live on the proxy!
pub fn synthesize_adhoc_stack_manifest(
    ids: &[String],
    manifests: &BTreeMap<String, StrategyManifest>,
    mode: StackMode,
) -> Result<StrategyManifest> {
    if ids.len() < 2 || ids.len() > MAX_STACK_STRATEGIES {
        return Err(anyhow!(
            "ad-hoc stack requires between 2 and {MAX_STACK_STRATEGIES} strategy IDs (got {})",
            ids.len()
        ));
    }
    let mut first_slot: Option<SlotKey> = None;
    for sid in ids {
        let m = manifests
            .get(sid)
            .ok_or_else(|| anyhow!("unknown strategy '{sid}' in stack"))?;
        if m.dag.is_none() {
            return Err(anyhow!("strategy '{sid}' is not a proxy-executable DAG"));
        }
        if first_slot.is_none() {
            first_slot = Some(m.slot.clone());
        }
    }
    let slot = first_slot.unwrap_or(SlotKey {
        layer: Layer::ProxyDag,
        model_class: ModelClass::Universal,
        task_domain: TaskDomain::General,
        compute_tier: ComputeTier::MultiCallHeavy,
    });
    let joined = ids.join("+");
    Ok(StrategyManifest {
        schema_version: STRATEGY_SCHEMA_VERSION.to_string(),
        id: format!("stack-{joined}"),
        version: "0.1.0".to_string(),
        title: format!("Live Ad-Hoc Stack: {}", ids.join(" + ")),
        plain_summary: format!("Live stacked pipeline combining {}.", ids.join(" + ")),
        engineer_summary: format!("Ad-hoc Stack({mode:?}) over [{}].", ids.join(", ")),
        slot,
        subsystem: None,
        authors: vec![ContributorRef {
            name: "LocalDyno Live Stacker".into(),
            github: "localdyno".into(),
            x_handle: None,
            role: ContributorRole::Author,
        }],
        inspired_by: Vec::new(),
        lineage: ZombieLineage {
            is_zombie_synergy: false,
            derived_from: ids.to_vec(),
            combinator: Some(format!("stack_{mode:?}").to_lowercase()),
            mechanism: Some("Multi-strategy composite stack".into()),
        },
        conflicts_with: Vec::new(),
        tags: vec!["composite_stack".into()],
        controls: ControlRequirements::default(),
        dag: Some(DagSpec {
            output: "stacked".into(),
            nodes: vec![DagNode {
                id: "stacked".into(),
                depends_on: Vec::new(),
                op: DagOp::Stack {
                    strategies: ids.to_vec(),
                    mode,
                    extract: None,
                },
            }],
        }),
        layer_params: BTreeMap::new(),
        declared_status: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_max_tokens_never_exceeds_caller_cap() {
        let req = |cap: Option<u32>| ChatCompletionRequest {
            model: "m".into(),
            messages: Vec::new(),
            temperature: None,
            top_p: None,
            max_tokens: cap,
            stream: None,
            seed: None,
            reasoning_effort: None,
            tools: None,
            tool_choice: None,
            extra: BTreeMap::new(),
        };
        let node = |cap: Option<u32>| CallParams {
            max_tokens: cap,
            ..CallParams::default()
        };
        // Answer generation: caller's cap is authoritative (4096 + YAML 700 -> 4096; 512 + YAML 8192 -> 512; None + 512 -> 512)
        assert_eq!(merge_params(&req(Some(512)), &node(Some(8192))).max_tokens, Some(512));
        assert_eq!(merge_params(&req(Some(4096)), &node(Some(700))).max_tokens, Some(4096));
        assert_eq!(merge_params(&req(None), &node(Some(512))).max_tokens, Some(512));
        assert_eq!(merge_params(&req(Some(256)), &node(None)).max_tokens, Some(256));
        // Internal judge: respects tight judge cap (4096 + judge 128 -> 128; 64 + judge 128 -> 64)
        assert_eq!(
            merge_params_for_role(&req(Some(4096)), &node(Some(128)), NodeBudgetRole::InternalJudge)
                .max_tokens,
            Some(128)
        );
        assert_eq!(
            merge_params_for_role(&req(Some(64)), &node(Some(128)), NodeBudgetRole::InternalJudge)
                .max_tokens,
            Some(64)
        );
    }

    #[test]
    fn extracts_boxed_and_mcq() {
        assert_eq!(
            extract_boxed("Work... therefore \\boxed{204}."),
            Some("204".into())
        );
        assert_eq!(
            extract_mcq("Eliminating A, C, D leaves ANSWER: B"),
            Some("B".into())
        );
    }

    #[test]
    fn adhoc_stack_allows_up_to_8_strategies_and_rejects_9() {
        let mut manifests = BTreeMap::new();
        let ids: Vec<String> = (1..=9).map(|i| format!("s{i}")).collect();
        for id in &ids {
            let mut m = leaf();
            m.id = id.clone();
            manifests.insert(id.clone(), m);
        }
        // 6-way and 8-way stacks succeed cleanly
        let s6 = synthesize_adhoc_stack_manifest(&ids[..6], &manifests, StackMode::EscalateOnDisagree).unwrap();
        assert_eq!(s6.lineage.derived_from.len(), 6);
        let s8 = synthesize_adhoc_stack_manifest(&ids[..8], &manifests, StackMode::SequentialRefine).unwrap();
        assert_eq!(s8.lineage.derived_from.len(), 8);
        // 9-way exceeds safety limit cleanly
        assert!(synthesize_adhoc_stack_manifest(&ids[..9], &manifests, StackMode::SequentialRefine).is_err());
    }

    fn manifest_with_dag(dag_yaml: &str) -> StrategyManifest {
        let mut m = synthesize_adhoc_stack_manifest(
            &["a".to_string(), "b".to_string()],
            &BTreeMap::from([("a".to_string(), leaf()), ("b".to_string(), leaf())]),
            StackMode::SequentialRefine,
        )
        .unwrap();
        m.dag = Some(serde_yaml::from_str(dag_yaml).unwrap());
        m
    }

    fn leaf() -> StrategyManifest {
        serde_yaml::from_str(
            "id: leaf\nversion: 1.0.0\ntitle: t\nplain_summary: p\nengineer_summary: e\nslot: {layer: proxy_dag, model_class: universal, task_domain: general, compute_tier: single_low}\nauthors: [{name: n, github: g}]\ndag: {output: solo, nodes: [{id: solo, op: chat_call}]}\n",
        )
        .unwrap()
    }

    #[test]
    fn only_single_terminal_chat_calls_are_streamable() {
        // One terminal call, directly or behind `select` hops: safe to stream live.
        assert_eq!(streamable_terminal_node(&leaf()), Some("solo".into()));
        let via_select = manifest_with_dag(
            "output: pick\nnodes:\n  - {id: solo, op: chat_call}\n  - {id: pick, op: select, source: solo}\n",
        );
        assert_eq!(streamable_terminal_node(&via_select), Some("solo".into()));

        // Anything that can still retract the answer must stay buffered.
        for dag in [
            "output: judge\nnodes:\n  - {id: a, op: chat_call}\n  - {id: b, op: chat_call}\n  - {id: judge, op: blind_judge, candidates: [a, b], fallback: a}\n",
            "output: fan\nnodes:\n  - {id: a, op: chat_call}\n  - {id: fan, op: parallel, branches: [a]}\n",
            "output: relay\nnodes:\n  - {id: a, op: chat_call}\n  - {id: relay, op: detox_relay, input: a}\n",
            "output: watch\nnodes:\n  - {id: a, op: chat_call}\n  - {id: watch, op: stream_watch, source: a, on_exceed: a}\n",
            "output: verify\nnodes:\n  - {id: a, op: chat_call}\n  - {id: verify, op: same_ctx_verify, input: a}\n",
            "output: stacked\nnodes:\n  - {id: stacked, op: stack, strategies: [a, b]}\n",
            "output: sbx\nnodes:\n  - {id: a, op: chat_call}\n  - {id: sbx, op: sandbox_exec, input: a}\n",
            "output: loop_a\nnodes:\n  - {id: loop_a, op: select, source: loop_b}\n  - {id: loop_b, op: select, source: loop_a}\n",
        ] {
            assert_eq!(streamable_terminal_node(&manifest_with_dag(dag)), None, "{dag}");
        }
    }
}
