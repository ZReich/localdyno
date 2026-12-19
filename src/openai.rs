use crate::schema::CallParams;
use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Preserves vendor/cache fields (e.g. `cache_control`, `reasoning_content`) untouched.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, Value>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Value::String(content.into()),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            extra: BTreeMap::new(),
        }
    }

    pub fn content_as_str(&self) -> String {
        match &self.content {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            Value::Null => String::new(),
            other => other.to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
    #[serde(default)]
    pub total_tokens: u32,
    /// Preserves provider cache/reasoning usage metadata (`prompt_tokens_details.cached_tokens`,
    /// `completion_tokens_details`, `cache_read_input_tokens`, `cache_creation_input_tokens`, etc.).
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, Value>,
}

impl Usage {
    pub fn cached_input_tokens(&self) -> Option<u64> {
        self.extra
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|v| v.as_u64())
            .or_else(|| {
                self.extra
                    .get("input_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
            })
            .or_else(|| {
                self.extra
                    .get("cache_read_input_tokens")
                    .and_then(|v| v.as_u64())
            })
            .or_else(|| {
                self.extra
                    .get("prompt_cache_hit_tokens")
                    .and_then(|v| v.as_u64())
            })
    }

    pub fn cache_creation_tokens(&self) -> Option<u64> {
        self.extra
            .get("cache_creation_input_tokens")
            .and_then(|v| v.as_u64())
            .or_else(|| {
                self.extra
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cache_creation_tokens"))
                    .and_then(|v| v.as_u64())
            })
    }

    /// True when `prompt_tokens` follows OpenAI's inclusive convention (cached tokens included in `prompt_tokens`).
    pub fn is_inclusive_prompt_accounting(&self) -> bool {
        self.extra.contains_key("prompt_tokens_details")
            || self.extra.contains_key("input_tokens_details")
            || self.extra.contains_key("prompt_cache_hit_tokens")
    }
}

/// Accumulates recognized cache and reasoning token counters across multi-call internal rounds/retries cleanly.
pub fn merge_usage_extra(dst: &mut BTreeMap<String, Value>, src: &BTreeMap<String, Value>) {
    let add_nested = |dst: &mut BTreeMap<String, Value>, parent: &str, key: &str, delta: u64| {
        let entry = dst
            .entry(parent.to_string())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
        if let Some(map) = entry.as_object_mut() {
            let cur = map.get(key).and_then(|v| v.as_u64()).unwrap_or(0);
            map.insert(key.to_string(), json!(cur.saturating_add(delta)));
        }
    };
    for nested_parent in [
        "prompt_tokens_details",
        "input_tokens_details",
        "completion_tokens_details",
        "output_tokens_details",
    ] {
        if let Some(d) = src.get(nested_parent).and_then(|v| v.as_object()) {
            for (k, v) in d {
                if let Some(n) = v.as_u64() {
                    add_nested(dst, nested_parent, k, n);
                }
            }
        }
    }
    for flat_key in [
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
        "reasoning_tokens",
    ] {
        if let Some(n) = src.get(flat_key).and_then(|v| v.as_u64()) {
            let cur = dst.get(flat_key).and_then(|v| v.as_u64()).unwrap_or(0);
            dst.insert(flat_key.to_string(), json!(cur.saturating_add(n)));
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseChoice {
    pub index: usize,
    pub message: ResponseMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ResponseChoice>,
    #[serde(default)]
    pub usage: Usage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub localdyno_trace: Option<Value>,
}

#[derive(Clone)]
pub struct UpstreamEndpoint {
    pub base_url: String,
    pub model: Option<String>,
    pub api_key: Option<String>,
    /// Human-readable rig name (e.g. `spark-2`), shown in the Hub and accepted by `endpoint_by_target`.
    pub label: Option<String>,
}

impl std::fmt::Debug for UpstreamEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UpstreamEndpoint")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("label", &self.label)
            .finish()
    }
}

/// Parses one rig spec: `LABEL=URL` (e.g. `spark-2=http://127.0.0.1:8896/v1`) or a bare `URL` / `mock`,
/// which takes `fallback_label`.
pub fn parse_rig_spec(raw: &str, api_key: Option<String>, fallback_label: &str) -> Result<UpstreamEndpoint> {
    let raw = raw.trim();
    let (label, url) = match raw.split_once('=') {
        // A `://` before the first `=` means the `=` belongs to a bare URL's query string.
        Some((label, url)) if !label.contains("://") => {
            let (label, url) = (label.trim(), url.trim());
            if label.is_empty() {
                return Err(anyhow!("rig spec '{raw}' has an empty label (expected [LABEL=]URL)"));
            }
            if url.is_empty() {
                return Err(anyhow!("rig spec '{raw}' has an empty URL (expected [LABEL=]URL)"));
            }
            let lower = url.to_ascii_lowercase();
            if lower != "mock" && !lower.starts_with("http://") && !lower.starts_with("https://") {
                return Err(anyhow!(
                    "rig spec '{raw}': URL must start with http:// or https://, or be 'mock'"
                ));
            }
            (label, url)
        }
        _ => (fallback_label, raw),
    };
    if url.is_empty() {
        return Err(anyhow!("rig spec has an empty URL (expected [LABEL=]URL)"));
    }
    Ok(UpstreamEndpoint {
        base_url: url.to_string(),
        model: None,
        api_key,
        label: Some(label.to_string()),
    })
}

fn split_url_query(url: &str) -> (&str, Option<&str>) {
    match url.split_once('?') {
        Some((p, q)) => (p.trim_end_matches('/'), Some(q)),
        None => (url.trim_end_matches('/'), None),
    }
}

/// True when `path_only` already ends with an explicit API version/compatibility prefix
/// (e.g. `/v1`, `/v2`, `/v4`, `/v1beta`, `/openai`, `/beta`) so `/chat/completions` and
/// `/models` should be appended directly without injecting a duplicate `/v1`.
fn has_explicit_api_prefix(path_only: &str) -> bool {
    let after_scheme = match path_only.find("://") {
        Some(idx) => &path_only[idx + 3..],
        None => path_only,
    };
    let Some(slash_idx) = after_scheme.find('/') else {
        return false;
    };
    let path = &after_scheme[slash_idx..];
    let seg = path.rsplit('/').next().unwrap_or("").to_ascii_lowercase();
    if matches!(seg.as_str(), "openai" | "beta") {
        return true;
    }
    let bytes = seg.as_bytes();
    bytes.len() >= 2
        && bytes[0] == b'v'
        && bytes[1].is_ascii_digit()
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'.' || *b == b'-' || *b == b'_')
}

fn append_url_suffix(path_only: &str, suffix: &str, query: Option<&str>) -> String {
    match query {
        Some(q) => format!("{path_only}{suffix}?{q}"),
        None => format!("{path_only}{suffix}"),
    }
}

impl UpstreamEndpoint {
    pub fn chat_url(&self) -> String {
        let (base, query) = split_url_query(&self.base_url);
        if base.ends_with("/chat/completions") {
            append_url_suffix(base, "", query)
        } else if has_explicit_api_prefix(base) {
            append_url_suffix(base, "/chat/completions", query)
        } else {
            append_url_suffix(base, "/v1/chat/completions", query)
        }
    }

    pub fn models_url(&self) -> String {
        let (base, query) = split_url_query(&self.base_url);
        let base = base.strip_suffix("/chat/completions").unwrap_or(base);
        if base.ends_with("/models") {
            append_url_suffix(base, "", query)
        } else if has_explicit_api_prefix(base) {
            append_url_suffix(base, "/models", query)
        } else {
            append_url_suffix(base, "/v1/models", query)
        }
    }
}

/// `/v1/models` discovery deadline: an unreachable rig must never stall probing for the full
/// connect/request timeout.
pub const MODEL_PROBE_TIMEOUT: Duration = Duration::from_secs(4);

#[derive(Debug, Clone)]
pub struct UpstreamClient {
    http: Client,
    /// Zero-pooling client (`pool_max_idle_per_host(0)`) used strictly for the single bounded
    /// pre-response retry when a pooled HTTP/1.1 keep-alive socket fails before headers arrive
    /// (e.g. `uvicorn` / `vLLM` / `muse-inference` 5s `--timeout-keep-alive` close race).
    http_fresh: Client,
    pub primary: UpstreamEndpoint,
    pub secondary: Option<UpstreamEndpoint>,
    /// Rigs #3..#N. Rig #2 stays in `secondary` so dual-rig strategies keep working unchanged.
    pub extra_rigs: Vec<UpstreamEndpoint>,
    /// Last probe result per `all_endpoints` position (`None` until the first probe round).
    rig_health: Arc<RwLock<Option<Vec<bool>>>>,
    /// Per-endpoint flag recording whether each rig was given an explicit user label (`LABEL=URL`).
    explicit_labels: Vec<bool>,
    /// Optional operator-configured OpenRouter `provider` routing object, injected strictly on
    /// outbound calls whose resolved endpoint targets `openrouter.ai` (never leaking to non-OpenRouter rigs).
    pub openrouter_provider: Option<serde_json::Map<String, Value>>,
}

#[derive(Debug, Clone)]
pub struct StreamWatchConfig {
    pub max_reasoning_tokens: Option<u32>,
    pub max_total_tokens: Option<u32>,
    pub abort_on_exceed: bool,
}

#[derive(Debug, Clone)]
pub struct CallOutcome {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Option<Value>,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub reasoning_tokens: u32,
    pub finish_reason: String,
    pub threshold_exceeded: bool,
    pub aborted_early: bool,
    pub cancelled: bool,
    pub wall_ms: u64,
    pub model_used: String,
    /// Extra upstream `usage` keys (`prompt_tokens_details`, `cache_read_input_tokens`, etc.).
    pub usage_extra: BTreeMap<String, Value>,
}

/// One incremental upstream SSE delta, forwarded to a downstream client as it arrives.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    /// Raw OpenAI `delta.tool_calls` fragment (index / id / function name / argument pieces).
    ToolCalls(Value),
}

/// Receives live deltas while `call_chat_streaming` is still reading the upstream stream.
pub type DeltaSink = UnboundedSender<StreamDelta>;

fn emit_delta(sink: Option<&DeltaSink>, delta: StreamDelta) {
    let empty = match &delta {
        StreamDelta::Reasoning(t) | StreamDelta::Content(t) => t.is_empty(),
        StreamDelta::ToolCalls(v) => v.as_array().map(|a| a.is_empty()).unwrap_or(true),
    };
    if let (Some(tx), false) = (sink, empty) {
        // A closed receiver means the client left; the caller's CancellationToken stops the read loop.
        let _ = tx.send(delta);
    }
}

const MAX_TOOL_CALLS: usize = 64;

/// Folds one streamed `delta.tool_calls` fragment into complete `message.tool_calls` entries.
/// Fragments address their call by `index`; engines that omit it are matched by `id`, else appended to the last call.
pub fn merge_tool_call_delta(calls: &mut Vec<Value>, delta: &Value) {
    let Some(fragments) = delta.as_array() else {
        return;
    };
    for frag in fragments {
        let frag_id = frag.get("id").and_then(|v| v.as_str()).filter(|s| !s.is_empty());
        let idx = match frag.get("index").and_then(|v| v.as_u64()) {
            Some(i) => i as usize,
            None => frag_id
                .and_then(|id| calls.iter().position(|c| c["id"] == id))
                .unwrap_or(if frag_id.is_some() {
                    calls.len()
                } else {
                    calls.len().saturating_sub(1)
                }),
        };
        if idx >= MAX_TOOL_CALLS {
            continue;
        }
        while calls.len() <= idx {
            calls.push(json!({ "type": "function", "function": { "name": "", "arguments": "" } }));
        }
        let call = &mut calls[idx];
        if let Some(id) = frag_id {
            call["id"] = json!(id);
        }
        if let Some(kind) = frag.get("type").and_then(|v| v.as_str()) {
            call["type"] = json!(kind);
        }
        for field in ["name", "arguments"] {
            if let Some(piece) = frag
                .get("function")
                .and_then(|f| f.get(field))
                .and_then(|v| v.as_str())
            {
                let merged = format!("{}{piece}", call["function"][field].as_str().unwrap_or(""));
                call["function"][field] = json!(merged);
            }
        }
    }
}

impl UpstreamClient {
    pub fn new(primary: UpstreamEndpoint, secondary: Option<UpstreamEndpoint>) -> Result<Self> {
        Self::new_multi(primary, secondary, Vec::new())
    }

    pub fn new_multi(
        primary: UpstreamEndpoint,
        secondary: Option<UpstreamEndpoint>,
        extra_rigs: Vec<UpstreamEndpoint>,
    ) -> Result<Self> {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(600))
            .tcp_nodelay(true)
            .http2_adaptive_window(true)
            // Stay safely below Python uvicorn/vLLM/SGLang/muse-inference's 5s `--timeout-keep-alive`
            // default so idle pooled sockets are evicted before the server half-closes them.
            .pool_idle_timeout(Duration::from_secs(4))
            .pool_max_idle_per_host(32)
            .build()?;
        let http_fresh = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(600))
            .tcp_nodelay(true)
            .http2_adaptive_window(true)
            .pool_max_idle_per_host(0)
            .build()?;
        Ok(Self {
            http,
            http_fresh,
            primary,
            secondary,
            extra_rigs,
            rig_health: Arc::default(),
            explicit_labels: Vec::new(),
            openrouter_provider: None,
        })
    }

    pub fn set_explicit_labels(&mut self, flags: Vec<bool>) {
        self.explicit_labels = flags;
    }

    pub fn is_explicit_label(&self, idx: usize) -> Option<bool> {
        self.explicit_labels.get(idx).copied()
    }

    pub fn set_openrouter_provider(
        &mut self,
        provider: Option<serde_json::Map<String, Value>>,
    ) {
        self.openrouter_provider = provider;
    }

    /// Records which rigs answered the latest probe round (indexed like `all_endpoints`).
    pub fn set_rig_health(&self, healthy: Vec<bool>) {
        if let Ok(mut slot) = self.rig_health.write() {
            *slot = Some(healthy);
        }
    }

    /// True once any probe round has recorded rig health.
    pub fn rig_health_known(&self) -> bool {
        self.rig_health.read().map(|h| h.is_some()).unwrap_or(false)
    }

    /// First healthy non-primary rig, preferring `secondary`. `None` when health is unknown or
    /// no non-primary rig answered the last probe.
    fn healthy_non_primary(&self) -> Option<&UpstreamEndpoint> {
        let health = self.rig_health.read().ok()?.clone()?;
        self.all_endpoints()
            .into_iter()
            .enumerate()
            .skip(1)
            .find(|(i, _)| health.get(*i).copied().unwrap_or(false))
            .map(|(_, (_, ep))| ep)
    }

    /// Every configured rig in order, keyed by role: `primary`, `secondary`, then `rig-3`, `rig-4`, ...
    pub fn all_endpoints(&self) -> Vec<(String, &UpstreamEndpoint)> {
        let mut all = vec![("primary".to_string(), &self.primary)];
        if let Some(s) = &self.secondary {
            all.push(("secondary".to_string(), s));
        }
        for (i, ep) in self.extra_rigs.iter().enumerate() {
            all.push((format!("rig-{}", i + 3), ep));
        }
        all
    }

    /// Position in `all_endpoints` of the rig addressed by role (`primary`, `secondary`),
    /// number (`rig-N`, 1-based), or case-insensitive label.
    pub fn endpoint_index_by_target(&self, target: &str) -> Option<usize> {
        let t = target.trim().to_ascii_lowercase();
        let rig_number = match t.as_str() {
            "primary" => Some(1),
            "secondary" => Some(2),
            _ => t.strip_prefix("rig-").and_then(|n| n.parse::<usize>().ok()),
        };
        let all = self.all_endpoints();
        let by_number = rig_number.and_then(|n| {
            let role = match n {
                1 => "primary".to_string(),
                2 => "secondary".to_string(),
                _ => format!("rig-{n}"),
            };
            all.iter().position(|(r, _)| *r == role)
        });
        by_number.or_else(|| {
            all.iter()
                .position(|(_, ep)| ep.label.as_deref().is_some_and(|l| l.eq_ignore_ascii_case(&t)))
        })
    }

    pub fn endpoint_by_target(&self, target: &str) -> Option<&UpstreamEndpoint> {
        self.endpoint_index_by_target(target).map(|idx| self.endpoint_at(idx))
    }

    /// The rig at position `index` of `all_endpoints`; an out-of-range index yields the primary.
    pub fn endpoint_at(&self, index: usize) -> &UpstreamEndpoint {
        self.all_endpoints()
            .get(index)
            .map(|(_, ep)| *ep)
            .unwrap_or(&self.primary)
    }

    /// The rig a dual-rig node runs on: `secondary` (else the first extra rig), failing over to the
    /// first healthy non-primary rig when the last probe found the preferred one offline.
    pub fn endpoint_for(&self, secondary: bool) -> &UpstreamEndpoint {
        if !secondary {
            return &self.primary;
        }
        self.healthy_non_primary()
            .or(self.secondary.as_ref())
            .or_else(|| self.extra_rigs.first())
            .unwrap_or(&self.primary)
    }

    /// True when a dual-rig node has a real non-primary rig to run on.
    pub fn has_non_primary_rig(&self) -> bool {
        self.secondary.is_some() || !self.extra_rigs.is_empty()
    }

    pub async fn probe_models(&self, secondary: bool) -> Result<Vec<String>> {
        self.probe_models_for_endpoint(self.endpoint_for(secondary)).await
    }

    pub async fn probe_models_for_endpoint(&self, ep: &UpstreamEndpoint) -> Result<Vec<String>> {
        let send_probe = |client: &Client| {
            let mut req = client.get(ep.models_url()).timeout(MODEL_PROBE_TIMEOUT);
            if let Some(key) = &ep.api_key {
                req = req.bearer_auth(key);
            }
            req.send()
        };
        let resp = match send_probe(&self.http).await {
            Ok(r) => r,
            Err(err) if is_retryable_pre_response_error(&err) => {
                tracing::warn!(
                    url = %ep.models_url(),
                    error = %err,
                    "stale keep-alive socket on /v1/models probe; retrying once on a fresh TCP connection"
                );
                send_probe(&self.http_fresh)
                    .await
                    .context("failed probing /v1/models")?
            }
            Err(err) => return Err(err).context("failed probing /v1/models"),
        };
        if !resp.status().is_success() {
            return Err(anyhow!("/v1/models returned HTTP {}", resp.status()));
        }
        let val: Value = resp.json().await?;
        let ids = val
            .get("data")
            .and_then(|d| d.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.get("id").and_then(|i| i.as_str()).map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        Ok(ids)
    }

    /// Executes an upstream chat call over SSE when streaming/watching/cancellable,
    /// cleanly falling back to non-streaming JSON if the upstream ignores `stream: true`.
    #[allow(clippy::too_many_arguments)]
    pub async fn call_chat(
        &self,
        use_secondary: bool,
        model_override: Option<&str>,
        messages: Vec<ChatMessage>,
        params: &CallParams,
        passthrough_tools: Option<&Value>,
        passthrough_tool_choice: Option<&Value>,
        watch: Option<StreamWatchConfig>,
        cancel: CancellationToken,
    ) -> Result<CallOutcome> {
        self.call_chat_streaming(
            use_secondary,
            model_override,
            messages,
            params,
            passthrough_tools,
            passthrough_tool_choice,
            watch,
            cancel,
            None,
        )
        .await
    }

    /// `call_chat` that also forwards every `content` / `reasoning_content` / `tool_calls` delta to `sink`
    /// the moment it arrives. Cancelling `cancel` drops the upstream connection mid-stream.
    #[allow(clippy::too_many_arguments)]
    pub async fn call_chat_streaming(
        &self,
        use_secondary: bool,
        model_override: Option<&str>,
        messages: Vec<ChatMessage>,
        params: &CallParams,
        passthrough_tools: Option<&Value>,
        passthrough_tool_choice: Option<&Value>,
        watch: Option<StreamWatchConfig>,
        cancel: CancellationToken,
        sink: Option<&DeltaSink>,
    ) -> Result<CallOutcome> {
        self.call_chat_streaming_on(
            self.endpoint_for(use_secondary),
            model_override,
            messages,
            params,
            passthrough_tools,
            passthrough_tool_choice,
            watch,
            cancel,
            sink,
        )
        .await
    }

    /// `call_chat_streaming` against an explicit rig (any entry of `all_endpoints`).
    #[allow(clippy::too_many_arguments)]
    pub async fn call_chat_streaming_on(
        &self,
        ep: &UpstreamEndpoint,
        model_override: Option<&str>,
        messages: Vec<ChatMessage>,
        params: &CallParams,
        passthrough_tools: Option<&Value>,
        passthrough_tool_choice: Option<&Value>,
        watch: Option<StreamWatchConfig>,
        cancel: CancellationToken,
        sink: Option<&DeltaSink>,
    ) -> Result<CallOutcome> {
        let model = ep
            .model
            .clone()
            .or_else(|| model_override.map(String::from))
            .unwrap_or_else(|| "default".to_string());

        let mut payload = json!({
            "model": model,
            "messages": messages,
            "stream": true,
            "stream_options": { "include_usage": true },
        });

        if let Some(obj) = payload.as_object_mut() {
            // Forward caller/vendor extension fields (e.g. `chat_template_kwargs`, `response_format`,
            // `stop`, `parallel_tool_calls`, `max_completion_tokens`, `top_k`, `min_p`) faithfully
            // without letting `extra` clobber transport-managed fields.
            for (k, v) in &params.extra {
                if !matches!(
                    k.as_str(),
                    "model" | "messages" | "stream" | "stream_options" | "tools" | "tool_choice"
                ) {
                    obj.insert(k.clone(), v.clone());
                }
            }
            // v0.6.8: Inject operator OpenRouter `provider` routing strictly against the ACTUAL
            // outbound endpoint (`ep.base_url`) so mixed multi-rig DAGs never leak `provider`
            // onto non-OpenRouter rigs and OpenRouter secondary rigs always receive it.
            if !params.bypass_provider_routing {
                crate::upstreams::maybe_apply_openrouter_provider(
                    obj,
                    &ep.base_url,
                    self.openrouter_provider.as_ref(),
                );
            }
            if let Some(t) = params.temperature {
                obj.insert("temperature".into(), json!(t));
            }
            if let Some(tp) = params.top_p {
                obj.insert("top_p".into(), json!(tp));
            }
            if let Some(mt) = params.max_tokens {
                obj.insert("max_tokens".into(), json!(mt));
            }
            if let Some(s) = params.seed {
                obj.insert("seed".into(), json!(s));
            }
            if let Some(ref re) = params.reasoning_effort {
                // TensorFold rejects conflicting `enable_thinking: false` / `thinking: false` paired
                // with `reasoning_effort`; omit `reasoning_effort` whenever thinking is already disabled.
                let thinking_disabled = obj
                    .get("chat_template_kwargs")
                    .and_then(|v| v.as_object())
                    .map(|m| {
                        m.get("enable_thinking") == Some(&Value::Bool(false))
                            || m.get("thinking") == Some(&Value::Bool(false))
                    })
                    .unwrap_or(false);
                if !thinking_disabled {
                    obj.insert("reasoning_effort".into(), json!(re));
                }
            }
            // v0.6.12: Clamp unsupported `reasoning_effort` values on `mistral*`/`nemochonk*`
            // (vLLM `--reasoning-parser mistral` strictly accepts `low|high|max` and rejects
            // `medium`/`xhigh`/`minimal`/`none` with HTTP 400). Skipped on `X-Dyno-Bypass: 1`.
            if !params.bypass_provider_routing {
                if let Some(cur) = obj
                    .get("reasoning_effort")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                {
                    if let Some(clamped) =
                        crate::pipeline::thinking_cache::clamp_reasoning_effort_for_model(&model, &cur)
                    {
                        obj.insert("reasoning_effort".into(), Value::String(clamped.to_string()));
                    }
                }
                if let Some(Value::Object(rmap)) = obj.get_mut("reasoning") {
                    if let Some(cur) = rmap
                        .get("effort")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                    {
                        if let Some(clamped) =
                            crate::pipeline::thinking_cache::clamp_reasoning_effort_for_model(&model, &cur)
                        {
                            rmap.insert("effort".into(), Value::String(clamped.to_string()));
                        }
                    }
                }
            }
            if let Some(tools) = passthrough_tools {
                obj.insert("tools".into(), tools.clone());
            }
            if let Some(tc) = passthrough_tool_choice {
                obj.insert("tool_choice".into(), tc.clone());
            }
        }

        let t0 = Instant::now();
        let build_post = |client: &Client| {
            let mut req = client.post(ep.chat_url()).json(&payload);
            if let Some(key) = &ep.api_key {
                req = req.bearer_auth(key);
            }
            req
        };

        let first_attempt = tokio::select! {
            _ = cancel.cancelled() => return Ok(cancelled_outcome(model, t0)),
            r = build_post(&self.http).send() => r,
        };
        let resp = match first_attempt {
            Ok(r) => r,
            Err(err)
                if !cancel.is_cancelled()
                    && t0.elapsed() < Duration::from_secs(2)
                    && is_retryable_pre_response_error(&err) =>
            {
                tracing::warn!(
                    url = %ep.chat_url(),
                    error = %err,
                    elapsed_ms = t0.elapsed().as_millis() as u64,
                    "stale keep-alive socket failed before upstream headers; retrying once on a fresh TCP connection"
                );
                tokio::select! {
                    _ = cancel.cancelled() => return Ok(cancelled_outcome(model, t0)),
                    r = build_post(&self.http_fresh).send() => r.context("upstream chat request failed after fresh-socket retry")?,
                }
            }
            Err(err) => return Err(err).context("upstream chat request failed"),
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let body = tokio::select! {
                _ = cancel.cancelled() => return Ok(cancelled_outcome(model, t0)),
                b = resp.text() => b.unwrap_or_default(),
            };
            if let Ok(val) = serde_json::from_str::<Value>(&body) {
                if let Some(api_err) = extract_upstream_api_error(&val, Some(status.as_u16())) {
                    return Err(anyhow::Error::new(api_err));
                }
            }
            return Err(anyhow!("upstream HTTP {status}: {body}"));
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_lowercase();

        // If upstream returned plain JSON instead of text/event-stream, decode cleanly.
        if content_type.contains("application/json") {
            let body: Value = tokio::select! {
                _ = cancel.cancelled() => return Ok(cancelled_outcome(model, t0)),
                b = resp.json() => b?,
            };
            if let Some(api_err) = extract_upstream_api_error(&body, None) {
                return Err(anyhow::Error::new(api_err));
            }
            let out =
                parse_non_stream_json(&body, &model, t0.elapsed().as_millis() as u64, watch.as_ref());
            emit_delta(sink, StreamDelta::Reasoning(out.reasoning.clone()));
            emit_delta(sink, StreamDelta::Content(out.content.clone()));
            if let Some(calls) = &out.tool_calls {
                emit_delta(sink, StreamDelta::ToolCalls(indexed_tool_calls(calls)));
            }
            return Ok(out);
        }

        let mut stream = resp.bytes_stream();
        // Raw bytes until a full line arrives, so a multibyte UTF-8 character split across two
        // network chunks is decoded intact.
        let mut buf: Vec<u8> = Vec::new();
        let mut done = false;
        // Set when the upstream reported a real `finish_reason`; with `done` it separates a clean
        // end of stream from a dropped connection.
        let mut saw_finish_reason = false;
        let mut at_eof = false;
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = 0u32;
        let mut completion_tokens = 0u32;
        let mut usage_extra: BTreeMap<String, Value> = BTreeMap::new();
        let mut est_reasoning_tokens = 0u32;
        let mut est_content_tokens = 0u32;
        let mut inside_think_tag = false;
        let mut threshold_exceeded = false;
        let mut aborted_early = false;
        let mut cancelled = false;
        let mut model_used = model;

        loop {
            let next_chunk = tokio::select! {
                _ = cancel.cancelled() => {
                    cancelled = true;
                    finish_reason = "cancelled".into();
                    break;
                }
                c = stream.next() => c,
            };

            let chunk = match next_chunk {
                Some(chunk_res) => chunk_res.context("SSE stream chunk error")?,
                // A last line with no trailing newline (e.g. `data: [DONE]` at EOF) still counts.
                None if !buf.is_empty() => {
                    at_eof = true;
                    bytes::Bytes::from_static(b"
")
                }
                None => break,
            };
            buf.extend_from_slice(&chunk);

            // Zero-shift line scan: advance `read_pos` across lines in `buf`, compacting only once
            // per network chunk instead of `buf.drain(..=pos)` shifting on every single SSE line.
            let mut read_pos = 0usize;
            while let Some(rel) = buf[read_pos..].iter().position(|b| *b == b'\n') {
                let end = read_pos + rel + 1;
                let line = String::from_utf8_lossy(&buf[read_pos..end]).trim().to_string();
                read_pos = end;
                if line.is_empty() || line.starts_with(':') {
                    continue;
                }
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    done = true;
                    break;
                }
                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(api_err) = extract_upstream_api_error(&val, None) {
                    return Err(anyhow::Error::new(api_err));
                }
                if let Some(m) = val.get("model").and_then(|v| v.as_str()) {
                    if !m.is_empty() {
                        model_used = m.to_string();
                    }
                }
                if let Some(usage) = val.get("usage").and_then(|u| u.as_object()) {
                    if let Some(pt) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
                        prompt_tokens = pt as u32;
                    }
                    if let Some(ct) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
                        completion_tokens = ct as u32;
                    }
                    for (k, v) in usage {
                        if !matches!(k.as_str(), "prompt_tokens" | "completion_tokens" | "total_tokens")
                            && !v.is_null()
                        {
                            usage_extra.insert(k.clone(), v.clone());
                        }
                    }
                }
                if let Some(choice) = val
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                {
                    if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                        if !fr.is_empty() {
                            finish_reason = fr.to_string();
                            saw_finish_reason = true;
                        }
                    }
                    if let Some(delta) = choice.get("delta") {
                        if let Some(rc) = extract_reasoning_str(delta) {
                            reasoning.push_str(rc);
                            est_reasoning_tokens += estimate_delta_tokens(rc);
                            emit_delta(sink, StreamDelta::Reasoning(rc.to_string()));
                        }
                        if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                            // Track inline <think>...</think> blocks cleanly in real time
                            if c.contains("<think>") {
                                inside_think_tag = true;
                            }
                            if inside_think_tag {
                                est_reasoning_tokens += estimate_delta_tokens(c);
                            } else {
                                est_content_tokens += estimate_delta_tokens(c);
                            }
                            if c.contains("</think>") {
                                inside_think_tag = false;
                            }
                            content.push_str(c);
                            emit_delta(sink, StreamDelta::Content(c.to_string()));
                        }
                        if let Some(tc) = delta.get("tool_calls") {
                            merge_tool_call_delta(&mut tool_calls, tc);
                            emit_delta(sink, StreamDelta::ToolCalls(tc.clone()));
                        }
                    }
                }

                // Live token threshold watchdog (WILD-I2 / WILD-L1 / WILD-L2)
                if let Some(w) = &watch {
                    let cur_total = completion_tokens.max(est_reasoning_tokens + est_content_tokens);
                    let over_r = w
                        .max_reasoning_tokens
                        .map(|thr| est_reasoning_tokens > thr)
                        .unwrap_or(false);
                    let over_t = w
                        .max_total_tokens
                        .map(|thr| cur_total > thr)
                        .unwrap_or(false);
                    if over_r || over_t {
                        threshold_exceeded = true;
                        if w.abort_on_exceed {
                            aborted_early = true;
                            finish_reason = "dyno_threshold_abort".into();
                            break;
                        }
                    }
                }
            }
            if read_pos > 0 {
                if read_pos >= buf.len() {
                    buf.clear();
                } else {
                    buf.drain(..read_pos);
                }
            }
            if aborted_early || done || at_eof {
                break;
            }
        }

        // The stream ended with neither `[DONE]` nor a `finish_reason`: the upstream dropped mid-reply.
        // Never report that as a clean `stop`, and never emit half-assembled tool-call JSON.
        if !done && !saw_finish_reason && !cancelled && !aborted_early {
            finish_reason = "incomplete".into();
            tool_calls.clear();
        } else if finish_reason == "length" || cancelled || aborted_early {
            // Truncated or cancelled streams may carry partial/unverified tool-call arguments; suppress them!
            tool_calls.clear();
        }

        // Separate inline <think>...</think> if upstream embedded it in `content`
        let (clean_content, inline_reasoning) = split_think_tags(&content);
        if reasoning.is_empty() && !inline_reasoning.is_empty() {
            reasoning = inline_reasoning;
        }
        let final_content = if clean_content.is_empty() {
            content
        } else {
            clean_content
        };
        let final_reasoning_tok = if let Some(rt) = extract_upstream_reasoning_tokens(&usage_extra) {
            rt
        } else if est_reasoning_tokens > 0 {
            est_reasoning_tokens
        } else {
            estimate_tokens(&reasoning)
        };
        let final_completion_tok = if completion_tokens > 0 {
            completion_tokens
        } else {
            (final_reasoning_tok + estimate_tokens(&final_content)).max(1)
        };

        // Re-check threshold using authoritative final token count for WILD-I2 natural-finish escalation
        if let Some(w) = &watch {
            if w.max_reasoning_tokens
                .map(|thr| final_reasoning_tok > thr)
                .unwrap_or(false)
                || w.max_total_tokens
                    .map(|thr| final_completion_tok > thr)
                    .unwrap_or(false)
            {
                threshold_exceeded = true;
            }
        }

        Ok(CallOutcome {
            content: final_content,
            reasoning,
            tool_calls: (!tool_calls.is_empty()).then_some(Value::Array(tool_calls)),
            prompt_tokens,
            completion_tokens: final_completion_tok,
            reasoning_tokens: final_reasoning_tok,
            finish_reason,
            threshold_exceeded,
            aborted_early,
            cancelled,
            wall_ms: t0.elapsed().as_millis() as u64,
            model_used,
            usage_extra,
        })
    }
}

/// True when a pre-response `reqwest::Error` (before any HTTP status/headers/body bytes were
/// received) indicates a half-closed / stale keep-alive TCP socket or HTTP/2 GOAWAY that is safe
/// to retry once on a brand-new connection.
fn is_retryable_pre_response_error(err: &reqwest::Error) -> bool {
    if err.is_timeout() || err.is_builder() || err.is_status() || err.is_decode() {
        return false;
    }
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(io_err) = e.downcast_ref::<std::io::Error>() {
            if matches!(
                io_err.kind(),
                std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::UnexpectedEof
                    | std::io::ErrorKind::ConnectionAborted
            ) {
                return true;
            }
        }
        cur = e.source();
    }
    let mut msg = format!("{err}").to_ascii_lowercase();
    let mut src = std::error::Error::source(err);
    while let Some(s) = src {
        msg.push(' ');
        msg.push_str(&s.to_string().to_ascii_lowercase());
        src = s.source();
    }
    msg.contains("connection closed before message completed")
        || msg.contains("incomplete message")
        || msg.contains("connection reset")
        || msg.contains("broken pipe")
        || msg.contains("unexpected eof")
        || msg.contains("channel closed")
        || msg.contains("connection was closed")
        || msg.contains("error writing a body to connection")
        || msg.contains("goaway")
        || msg.contains("stream closed")
}

fn cancelled_outcome(model: String, t0: Instant) -> CallOutcome {
    CallOutcome {
        content: String::new(),
        reasoning: String::new(),
        tool_calls: None,
        prompt_tokens: 0,
        completion_tokens: 0,
        reasoning_tokens: 0,
        finish_reason: "cancelled".into(),
        threshold_exceeded: false,
        aborted_early: false,
        cancelled: true,
        wall_ms: t0.elapsed().as_millis() as u64,
        model_used: model,
        usage_extra: BTreeMap::new(),
    }
}

/// True when a completion stopped before its natural end: the token budget ran out (`length`) or
/// the upstream stream dropped without `[DONE]` / `finish_reason` (`incomplete`).
pub fn is_truncated_finish(finish_reason: &str) -> bool {
    matches!(finish_reason, "length" | "incomplete")
}

/// Structured OpenAI-compatible upstream API/SSE error preserving `type`, `code`, and `param`
/// (e.g. `muse-inference` `ToolOutputError`: `type: "server_error"`, `code: "invalid_tool_output"`)
/// so downstream clients like `omp` can apply their native retry policies identically to Direct.
#[derive(Debug, Clone, PartialEq)]
pub struct UpstreamApiError {
    pub message: String,
    pub error_type: Option<String>,
    pub code: Option<Value>,
    pub param: Option<Value>,
    pub status: Option<u16>,
}

impl std::fmt::Display for UpstreamApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(status) = self.status {
            write!(f, "upstream HTTP {status}: {}", self.message)
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for UpstreamApiError {}

impl UpstreamApiError {
    pub fn plain(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            error_type: None,
            code: None,
            param: None,
            status: None,
        }
    }

    pub fn from_anyhow(err: &anyhow::Error) -> Self {
        for cause in err.chain() {
            if let Some(api_err) = cause.downcast_ref::<UpstreamApiError>() {
                return api_err.clone();
            }
        }
        Self::plain(err.to_string())
    }

    pub fn is_invalid_tool_output(&self) -> bool {
        self.code
            .as_ref()
            .and_then(|v| v.as_str())
            .is_some_and(|c| c.eq_ignore_ascii_case("invalid_tool_output"))
    }

    pub fn to_error_json(&self, fallback_type: &str) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("message".into(), Value::String(self.message.clone()));
        obj.insert(
            "type".into(),
            Value::String(
                self.error_type
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(fallback_type)
                    .to_string(),
            ),
        );
        if let Some(ref code) = self.code {
            if !code.is_null() {
                obj.insert("code".into(), code.clone());
            }
        }
        if let Some(ref param) = self.param {
            if !param.is_null() {
                obj.insert("param".into(), param.clone());
            }
        }
        json!({ "error": Value::Object(obj) })
    }
}

/// Extracts a structured `UpstreamApiError` from an OpenAI-style `{"error": ...}` JSON payload
/// (object with `message`/`type`/`code`/`param`, or a bare string).
pub(crate) fn extract_upstream_api_error(val: &Value, status: Option<u16>) -> Option<UpstreamApiError> {
    let err = val.get("error").filter(|e| !e.is_null())?;
    let message = err
        .get("message")
        .and_then(|m| m.as_str())
        .or_else(|| err.as_str())
        .map(String::from)
        .unwrap_or_else(|| err.to_string());
    let error_type = err
        .get("type")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let code = err.get("code").filter(|v| !v.is_null()).cloned();
    let param = err.get("param").filter(|v| !v.is_null()).cloned();
    Some(UpstreamApiError {
        message,
        error_type,
        code,
        param,
        status,
    })
}

/// The message of an OpenAI-style `{"error": ...}` payload (object with `message`, or a bare string).
pub(crate) fn upstream_error_message(val: &Value) -> Option<String> {
    extract_upstream_api_error(val, None).map(|e| e.message)
}

/// Extracts upstream-reported cached prompt tokens across OpenAI/Z.AI/OpenRouter
/// (`prompt_tokens_details.cached_tokens`), OpenAI Responses (`input_tokens_details.cached_tokens`),
/// DeepSeek (`prompt_cache_hit_tokens`), and Anthropic (`cache_read_input_tokens`).
pub fn extract_upstream_cached_tokens(usage_extra: &BTreeMap<String, Value>) -> u32 {
    let u64_at = |obj_key: &str, field: &str| {
        usage_extra
            .get(obj_key)
            .and_then(|v| v.get(field))
            .and_then(|v| v.as_u64())
    };
    u64_at("prompt_tokens_details", "cached_tokens")
        .or_else(|| u64_at("input_tokens_details", "cached_tokens"))
        .or_else(|| {
            usage_extra
                .get("prompt_cache_hit_tokens")
                .and_then(|v| v.as_u64())
        })
        .or_else(|| {
            usage_extra
                .get("cache_read_input_tokens")
                .and_then(|v| v.as_u64())
        })
        .unwrap_or(0)
        .min(u32::MAX as u64) as u32
}

/// Extracts authoritative upstream-reported reasoning tokens when present in `usage`.
pub fn extract_upstream_reasoning_tokens(usage_extra: &BTreeMap<String, Value>) -> Option<u32> {
    let u64_at = |obj_key: &str, field: &str| {
        usage_extra
            .get(obj_key)
            .and_then(|v| v.get(field))
            .and_then(|v| v.as_u64())
    };
    u64_at("completion_tokens_details", "reasoning_tokens")
        .or_else(|| u64_at("output_tokens_details", "reasoning_tokens"))
        .or_else(|| usage_extra.get("reasoning_tokens").and_then(|v| v.as_u64()))
        .map(|v| v.min(u32::MAX as u64) as u32)
}

fn parse_non_stream_json(
    val: &Value,
    default_model: &str,
    wall_ms: u64,
    watch: Option<&StreamWatchConfig>,
) -> CallOutcome {
    let model_used = val
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(default_model)
        .to_string();
    let choice = val
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first());
    let raw_content = choice
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let mut reasoning = choice
        .and_then(|c| c.get("message"))
        .and_then(extract_reasoning_str)
        .unwrap_or("")
        .to_string();
    let tool_calls = choice
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("tool_calls"))
        .filter(|v| !v.is_null())
        .cloned();
    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .unwrap_or("stop")
        .to_string();

    let (clean_content, inline_r) = split_think_tags(&raw_content);
    if reasoning.is_empty() && !inline_r.is_empty() {
        reasoning = inline_r;
    }
    let content = if clean_content.is_empty() {
        raw_content
    } else {
        clean_content
    };
    let prompt_tokens = val
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    let completion_tokens = val
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .unwrap_or_else(|| estimate_tokens(&content) + estimate_tokens(&reasoning));
    let mut usage_extra: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(u_obj) = val.get("usage").and_then(|u| u.as_object()) {
        for (k, v) in u_obj {
            if !matches!(k.as_str(), "prompt_tokens" | "completion_tokens" | "total_tokens")
                && !v.is_null()
            {
                usage_extra.insert(k.clone(), v.clone());
            }
        }
    }
    let reasoning_tokens = extract_upstream_reasoning_tokens(&usage_extra)
        .unwrap_or_else(|| estimate_tokens(&reasoning));

    let threshold_exceeded = watch
        .map(|w| {
            w.max_reasoning_tokens
                .map(|thr| reasoning_tokens > thr)
                .unwrap_or(false)
                || w.max_total_tokens
                    .map(|thr| completion_tokens > thr)
                    .unwrap_or(false)
        })
        .unwrap_or(false);

    CallOutcome {
        content,
        reasoning,
        tool_calls,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        finish_reason,
        threshold_exceeded,
        aborted_early: false,
        cancelled: false,
        wall_ms,
        model_used,
        usage_extra,
    }
}

/// Complete `message.tool_calls` re-shaped as a streaming delta: every entry needs an `index`.
pub fn indexed_tool_calls(calls: &Value) -> Value {
    let Some(arr) = calls.as_array() else {
        return calls.clone();
    };
    Value::Array(
        arr.iter()
            .enumerate()
            .map(|(i, call)| {
                let mut call = call.clone();
                if let Some(obj) = call.as_object_mut() {
                    obj.entry("index").or_insert(json!(i));
                }
                call
            })
            .collect(),
    )
}

pub fn split_think_tags(raw: &str) -> (String, String) {
    if let (Some(start), Some(end)) = (raw.find("<think>"), raw.find("</think>")) {
        if end > start + 7 {
            let think = raw[start + 7..end].trim().to_string();
            let mut rest = String::new();
            rest.push_str(raw[..start].trim());
            if !rest.is_empty() {
                rest.push('\n');
            }
            rest.push_str(raw[end + 8..].trim());
            return (rest.trim().to_string(), think);
        }
    }
    (raw.trim().to_string(), String::new())
}

pub fn estimate_tokens(text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }
    let words = text.split_whitespace().count();
    let chars = text.len();
    let by_words = ((words as f64) * 1.3).round() as u32;
    let by_chars = ((chars + 3) / 4) as u32;
    by_words.max(by_chars).max(1)
}

/// Extracts reasoning text from an OpenAI-compatible `delta` or `message` object,
/// falling back to `reasoning` even when `reasoning_content` is present as `null` or `""`
/// (OpenRouter's standard wire format for MiniMax, Nemotron, Gemma-4, MiMo, etc.).
fn extract_reasoning_str(obj: &Value) -> Option<&str> {
    obj.get("reasoning_content")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            obj.get("reasoning")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
        })
}

fn estimate_delta_tokens(delta: &str) -> u32 {
    if delta.is_empty() {
        return 0;
    }
    // Each SSE token delta from local engines is typically 1-2 tokens.
    ((delta.len() + 3) / 4).max(1) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(url: &str, label: &str) -> UpstreamEndpoint {
        parse_rig_spec(url, None, label).unwrap()
    }

    #[test]
    fn parses_labelled_and_bare_rig_specs() {
        let labelled = parse_rig_spec("spark-2=http://127.0.0.1:8896/v1", Some("k".into()), "rig-3").unwrap();
        assert_eq!(labelled.label.as_deref(), Some("spark-2"));
        assert_eq!(labelled.base_url, "http://127.0.0.1:8896/v1");
        assert_eq!(labelled.api_key.as_deref(), Some("k"));

        let bare = parse_rig_spec(" http://127.0.0.1:8896/v1 ", None, "rig-3").unwrap();
        assert_eq!(bare.label.as_deref(), Some("rig-3"));
        assert_eq!(bare.base_url, "http://127.0.0.1:8896/v1");

        assert_eq!(parse_rig_spec("mock", None, "primary").unwrap().base_url, "mock");
        assert_eq!(parse_rig_spec("spark-1=mock", None, "rig-2").unwrap().label.as_deref(), Some("spark-1"));

        // An `=` inside a bare URL's query string is not a label separator.
        let query = parse_rig_spec("http://127.0.0.1:8896/v1?tenant=a", None, "rig-3").unwrap();
        assert_eq!(query.label.as_deref(), Some("rig-3"));
        assert_eq!(query.base_url, "http://127.0.0.1:8896/v1?tenant=a");
    }

    #[test]
    fn rejects_malformed_rig_specs() {
        for bad in ["", "   ", "spark-2=", "=http://127.0.0.1:8896/v1", "spark-2=127.0.0.1:8896"] {
            let err = parse_rig_spec(bad, None, "rig-3").unwrap_err().to_string();
            assert!(err.contains("rig spec"), "{bad:?} -> {err}");
        }
    }

    #[test]
    fn two_rig_constructor_has_no_extra_rigs() {
        let client = UpstreamClient::new(ep("http://127.0.0.1:1/v1", "primary"), None).unwrap();
        assert!(client.extra_rigs.is_empty());
        assert_eq!(client.all_endpoints().len(), 1);
        assert_eq!(client.endpoint_for(true).base_url, "http://127.0.0.1:1/v1");
    }

    #[test]
    fn lists_and_targets_every_rig() {
        let client = UpstreamClient::new_multi(
            ep("server-1=http://127.0.0.1:1/v1", "primary"),
            Some(ep("spark-1=http://127.0.0.1:2/v1", "secondary")),
            vec![ep("Spark-2=http://127.0.0.1:3/v1", "rig-3"), ep("http://127.0.0.1:4/v1", "rig-4")],
        )
        .unwrap();
        let roles: Vec<String> = client.all_endpoints().into_iter().map(|(r, _)| r).collect();
        assert_eq!(roles, ["primary", "secondary", "rig-3", "rig-4"]);

        let url = |t: &str| client.endpoint_by_target(t).map(|e| e.base_url.as_str());
        assert_eq!(url("primary"), Some("http://127.0.0.1:1/v1"));
        assert_eq!(url("rig-1"), Some("http://127.0.0.1:1/v1"));
        assert_eq!(url("secondary"), Some("http://127.0.0.1:2/v1"));
        assert_eq!(url("RIG-2"), Some("http://127.0.0.1:2/v1"));
        assert_eq!(url("rig-3"), Some("http://127.0.0.1:3/v1"));
        assert_eq!(url("spark-2"), Some("http://127.0.0.1:3/v1"));
        assert_eq!(url("server-1"), Some("http://127.0.0.1:1/v1"));
        assert_eq!(url("rig-4"), Some("http://127.0.0.1:4/v1"));
        assert_eq!(url("rig-5"), None);
        assert_eq!(url("rig-0"), None);
        assert_eq!(url("nope"), None);
        assert_eq!(client.endpoint_for(true).base_url, "http://127.0.0.1:2/v1");
        assert_eq!(client.endpoint_for(false).base_url, "http://127.0.0.1:1/v1");
    }

    #[test]
    fn secondary_slot_falls_back_to_first_extra_rig() {
        let client = UpstreamClient::new_multi(
            ep("http://127.0.0.1:1/v1", "primary"),
            None,
            vec![ep("http://127.0.0.1:3/v1", "rig-3")],
        )
        .unwrap();
        assert_eq!(client.endpoint_for(true).base_url, "http://127.0.0.1:3/v1");
        assert!(client.endpoint_by_target("secondary").is_none());
        assert_eq!(client.endpoint_by_target("rig-3").unwrap().base_url, "http://127.0.0.1:3/v1");
    }

    #[test]
    fn dual_rig_calls_fail_over_to_first_healthy_non_primary_rig() {
        let client = UpstreamClient::new_multi(
            ep("http://127.0.0.1:1/v1", "primary"),
            Some(ep("http://127.0.0.1:2/v1", "secondary")),
            vec![ep("http://127.0.0.1:3/v1", "rig-3")],
        )
        .unwrap();
        assert!(!client.rig_health_known());
        assert_eq!(client.endpoint_for(true).base_url, "http://127.0.0.1:2/v1");
        client.set_rig_health(vec![true, false, true]);
        assert!(client.rig_health_known());
        assert_eq!(client.endpoint_for(true).base_url, "http://127.0.0.1:3/v1");
        assert_eq!(client.endpoint_for(false).base_url, "http://127.0.0.1:1/v1");
        // Nothing healthy: keep the configured secondary rather than silently using the primary.
        client.set_rig_health(vec![true, false, false]);
        assert_eq!(client.endpoint_for(true).base_url, "http://127.0.0.1:2/v1");
    }

    /// Serves one raw SSE response written in `pieces`, each flushed separately.
    async fn raw_sse_server(pieces: Vec<Vec<u8>>) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req = [0u8; 8192];
            let _ = sock.read(&mut req).await;
            let head = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n";
            sock.write_all(head.as_bytes()).await.unwrap();
            for piece in pieces {
                sock.write_all(&piece).await.unwrap();
                sock.flush().await.unwrap();
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        });
        format!("http://{addr}/v1")
    }

    async fn stream_once(base: &str) -> Result<CallOutcome> {
        let client = UpstreamClient::new(ep(base, "primary"), None).unwrap();
        client
            .call_chat(
                false,
                Some("m"),
                vec![ChatMessage::text("user", "hi")],
                &CallParams::default(),
                None,
                None,
                None,
                CancellationToken::new(),
            )
            .await
    }

    #[tokio::test]
    async fn sse_decoder_keeps_split_multibyte_chars_and_stops_at_done() {
        let event = "data: {\"choices\":[{\"delta\":{\"content\":\"caf\u{e9} \u{1F600}\"}}]}\n\n";
        let bytes = event.as_bytes();
        // Split inside the two-byte `é` and inside the four-byte emoji.
        let e_pos = event.find('\u{e9}').unwrap() + 1;
        let emoji_pos = event.find('\u{1F600}').unwrap() + 2;
        let pieces = vec![
            bytes[..e_pos].to_vec(),
            bytes[e_pos..emoji_pos].to_vec(),
            bytes[emoji_pos..].to_vec(),
            b"data: [DONE]\n\n".to_vec(),
            b"data: {\"choices\":[{\"delta\":{\"content\":\"LEAK\"}}]}\n\n".to_vec(),
        ];
        let out = stream_once(&raw_sse_server(pieces).await).await.unwrap();
        assert_eq!(out.content, "caf\u{e9} \u{1F600}");
    }

    #[tokio::test]
    async fn sse_decoder_extracts_openrouter_delta_reasoning_when_reasoning_content_is_null() {
        let pieces = vec![
            b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":null,\"reasoning\":\"step 1 \",\"content\":\"\"}}]}\n\n".to_vec(),
            b"data: {\"choices\":[{\"delta\":{\"reasoning\":\"step 2\",\"content\":\"done\"}}]}\n\n".to_vec(),
            b"data: [DONE]\n\n".to_vec(),
        ];
        let out = stream_once(&raw_sse_server(pieces).await).await.unwrap();
        assert_eq!(out.reasoning, "step 1 step 2");
        assert_eq!(out.content, "done");
    }

    #[tokio::test]
    async fn sse_error_payload_surfaces_as_error() {
        let pieces = vec![b"data: {\"error\":{\"message\":\"context length exceeded\"}}\n\n".to_vec()];
        let err = stream_once(&raw_sse_server(pieces).await).await.unwrap_err();
        assert!(err.to_string().contains("context length exceeded"), "{err}");
    }

    #[test]
    fn reads_openai_error_payloads() {
        assert_eq!(
            upstream_error_message(&json!({"error": {"message": "model not loaded"}})).as_deref(),
            Some("model not loaded")
        );
        assert_eq!(upstream_error_message(&json!({"error": "boom"})).as_deref(), Some("boom"));
        assert!(upstream_error_message(&json!({"choices": []})).is_none());
        assert!(upstream_error_message(&json!({"error": null})).is_none());
    }

    #[test]
    fn splits_think_blocks() {
        let (c, r) = split_think_tags("<think>step 1\nstep 2</think>\nANSWER: B");
        assert_eq!(c, "ANSWER: B");
        assert_eq!(r, "step 1\nstep 2");
    }

    #[test]
    fn merges_fragmented_tool_call_deltas() {
        let mut calls = Vec::new();
        for frag in [
            json!([{ "index": 0, "id": "call_a", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":" } }]),
            json!([{ "index": 0, "function": { "arguments": "\"Austin\"}" } }]),
            json!([{ "index": 1, "id": "call_b", "function": { "name": "get_time", "arguments": "{}" } }]),
        ] {
            merge_tool_call_delta(&mut calls, &frag);
        }
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["id"], "call_a");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Austin\"}");
        assert_eq!(calls[1]["function"]["name"], "get_time");
    }

    #[test]
    fn url_joining_supports_v1_v4_gemini_and_bare_hosts() {
        let cases = [
            (
                "http://127.0.0.1:8890",
                "http://127.0.0.1:8890/v1/chat/completions",
                "http://127.0.0.1:8890/v1/models",
            ),
            (
                "http://127.0.0.1:8890/v1/",
                "http://127.0.0.1:8890/v1/chat/completions",
                "http://127.0.0.1:8890/v1/models",
            ),
            (
                "https://api.deepseek.com",
                "https://api.deepseek.com/v1/chat/completions",
                "https://api.deepseek.com/v1/models",
            ),
            (
                "https://openrouter.ai/api/v1",
                "https://openrouter.ai/api/v1/chat/completions",
                "https://openrouter.ai/api/v1/models",
            ),
            (
                "https://api.z.ai/api/coding/paas/v4",
                "https://api.z.ai/api/coding/paas/v4/chat/completions",
                "https://api.z.ai/api/coding/paas/v4/models",
            ),
            (
                "https://open.bigmodel.cn/api/paas/v4/",
                "https://open.bigmodel.cn/api/paas/v4/chat/completions",
                "https://open.bigmodel.cn/api/paas/v4/models",
            ),
            (
                "https://generativelanguage.googleapis.com/v1beta/openai",
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                "https://generativelanguage.googleapis.com/v1beta/openai/models",
            ),
            (
                "https://api.z.ai/api/coding/paas/v4/chat/completions",
                "https://api.z.ai/api/coding/paas/v4/chat/completions",
                "https://api.z.ai/api/coding/paas/v4/models",
            ),
            (
                "http://127.0.0.1:8896/v1?tenant=a",
                "http://127.0.0.1:8896/v1/chat/completions?tenant=a",
                "http://127.0.0.1:8896/v1/models?tenant=a",
            ),
            (
                "http://my-proxy.local/llm",
                "http://my-proxy.local/llm/v1/chat/completions",
                "http://my-proxy.local/llm/v1/models",
            ),
        ];
        for (raw, want_chat, want_models) in cases {
            let e = ep(raw, "primary");
            assert_eq!(e.chat_url(), want_chat, "chat_url for {raw}");
            assert_eq!(e.models_url(), want_models, "models_url for {raw}");
        }
    }

    #[test]
    fn merges_index_less_tool_calls_by_id() {
        let mut calls = Vec::new();
        merge_tool_call_delta(&mut calls, &json!([{ "id": "a", "function": { "name": "f", "arguments": "{" } }]));
        merge_tool_call_delta(&mut calls, &json!([{ "function": { "arguments": "}" } }]));
        merge_tool_call_delta(&mut calls, &json!([{ "id": "b", "function": { "name": "g", "arguments": "{}" } }]));
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["arguments"], "{}");
        assert_eq!(calls[1]["id"], "b");
        // Absurd indexes from a hostile upstream are ignored instead of allocating.
        merge_tool_call_delta(&mut calls, &json!([{ "index": 9_000_000, "function": { "name": "x" } }]));
        assert_eq!(calls.len(), 2);
        assert_eq!(indexed_tool_calls(&Value::Array(calls))[1]["index"], 1);
    }

    #[tokio::test]
    async fn stale_keep_alive_socket_retries_once_on_fresh_connection() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted_conns = Arc::new(AtomicUsize::new(0));
        let first_conn_reads = Arc::new(AtomicUsize::new(0));
        let accepted_srv = accepted_conns.clone();
        let reads_srv = first_conn_reads.clone();

        // Deterministically prove reuse + fresh-socket retry:
        // Connection #1 replies 200 OK with `Connection: keep-alive`, stays OPEN until Request #2
        // actually arrives on the reused pooled socket, then closes with ZERO response bytes
        // (triggering `hyper::Error(IncompleteMessage)` on the exact reused socket!).
        // Connection #2 receives the automatic retry on `http_fresh` and returns 200 OK.
        // Connection #3 returns HTTP 500 and must NOT be retried!
        let srv = tokio::spawn(async move {
            let body1 = r#"{"id":"c1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"first_ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}"#;
            let resp1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: keep-alive\r\nContent-Length: {}\r\n\r\n{}",
                body1.len(),
                body1
            );
            let (mut sock1, _) = listener.accept().await.unwrap();
            accepted_srv.fetch_add(1, Ordering::SeqCst);
            let mut req_buf = vec![0u8; 4096];
            let n1 = sock1.read(&mut req_buf).await.unwrap();
            assert!(n1 > 0);
            reads_srv.fetch_add(1, Ordering::SeqCst);
            sock1.write_all(resp1.as_bytes()).await.unwrap();
            sock1.flush().await.unwrap();

            // Wait for Request #2 to actually arrive on the reused keep-alive socket, then drop!
            let n2 = sock1.read(&mut req_buf).await.unwrap();
            assert!(n2 > 0, "second request must reuse pooled connection #1");
            reads_srv.fetch_add(1, Ordering::SeqCst);
            drop(sock1);

            let body2 = r#"{"id":"c2","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"recovered_on_fresh_socket"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}"#;
            let resp2 = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                body2.len(),
                body2
            );
            let (mut sock2, _) = listener.accept().await.unwrap();
            accepted_srv.fetch_add(1, Ordering::SeqCst);
            let mut req_buf2 = vec![0u8; 4096];
            let _ = sock2.read(&mut req_buf2).await.unwrap();
            sock2.write_all(resp2.as_bytes()).await.unwrap();
            sock2.flush().await.unwrap();

            // Connection #3 returns HTTP 500 — must NEVER trigger a retry!
            let (mut sock3, _) = listener.accept().await.unwrap();
            accepted_srv.fetch_add(1, Ordering::SeqCst);
            let mut req_buf3 = vec![0u8; 4096];
            let _ = sock3.read(&mut req_buf3).await.unwrap();
            let err_body = r#"{"error":{"message":"boom"}}"#;
            let resp3 = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                err_body.len(),
                err_body
            );
            sock3.write_all(resp3.as_bytes()).await.unwrap();
            sock3.flush().await.unwrap();
        });

        let client = UpstreamClient::new(
            UpstreamEndpoint {
                base_url: format!("http://{addr}/v1"),
                model: Some("glimmer_1_5".into()),
                api_key: None,
                label: None,
            },
            None,
        )
        .unwrap();

        let out1 = client
            .call_chat(
                false,
                None,
                vec![ChatMessage::text("user", "ping 1")],
                &CallParams::default(),
                None,
                None,
                None,
                CancellationToken::new(),
            )
            .await
            .expect("first call must succeed");
        assert_eq!(out1.content, "first_ok");

        let out2 = client
            .call_chat(
                false,
                None,
                vec![ChatMessage::text("user", "ping 2")],
                &CallParams::default(),
                None,
                None,
                None,
                CancellationToken::new(),
            )
            .await
            .expect("second call must auto-recover on a fresh TCP connection instead of 502");
        assert_eq!(out2.content, "recovered_on_fresh_socket");
        assert_eq!(
            first_conn_reads.load(Ordering::SeqCst),
            2,
            "Request #2 must have actually reused Connection #1 before failing and retrying"
        );
        assert_eq!(accepted_conns.load(Ordering::SeqCst), 2);

        // Negative control: HTTP 500 must fail immediately with zero retry.
        let err3 = client
            .call_chat(
                false,
                None,
                vec![ChatMessage::text("user", "ping 3")],
                &CallParams::default(),
                None,
                None,
                None,
                CancellationToken::new(),
            )
            .await
            .expect_err("HTTP 500 must not be masked");
        assert!(err3.to_string().contains("500"));
        srv.await.unwrap();
        assert_eq!(accepted_conns.load(Ordering::SeqCst), 3, "HTTP 500 must not retry");
    }

    #[test]
    fn extract_upstream_api_error_preserves_type_code_and_param() {
        let val = json!({
            "error": {
                "message": "Tool 'todo' arguments violate 'type' at /items/0",
                "type": "server_error",
                "code": "invalid_tool_output",
                "param": "items"
            }
        });
        let err = extract_upstream_api_error(&val, Some(502)).unwrap();
        assert_eq!(err.message, "Tool 'todo' arguments violate 'type' at /items/0");
        assert_eq!(err.error_type.as_deref(), Some("server_error"));
        assert_eq!(err.code, Some(json!("invalid_tool_output")));
        assert_eq!(err.param, Some(json!("items")));
        assert!(err.is_invalid_tool_output());
        let serialized = err.to_error_json("upstream_error");
        assert_eq!(serialized["error"]["type"], "server_error");
        assert_eq!(serialized["error"]["code"], "invalid_tool_output");
        assert_eq!(serialized["error"]["message"], "Tool 'todo' arguments violate 'type' at /items/0");

        let plain = UpstreamApiError::from_anyhow(&anyhow!("plain failure"));
        assert!(!plain.is_invalid_tool_output());
        assert_eq!(plain.to_error_json("upstream_error")["error"]["type"], "upstream_error");
        assert!(plain.to_error_json("upstream_error")["error"].get("code").is_none());
    }
}
