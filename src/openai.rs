use crate::schema::CallParams;
use anyhow::{anyhow, Context, Result};
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};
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
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Value::String(content.into()),
            name: None,
            tool_calls: None,
            tool_call_id: None,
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

#[derive(Debug, Clone)]
pub struct UpstreamEndpoint {
    pub base_url: String,
    pub model: Option<String>,
    pub api_key: Option<String>,
}

impl UpstreamEndpoint {
    pub fn chat_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if base.ends_with("/chat/completions") {
            base.to_string()
        } else if base.ends_with("/v1") {
            format!("{base}/chat/completions")
        } else {
            format!("{base}/v1/chat/completions")
        }
    }

    pub fn models_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if base.ends_with("/v1") {
            format!("{base}/models")
        } else {
            format!("{base}/v1/models")
        }
    }
}

#[derive(Debug, Clone)]
pub struct UpstreamClient {
    http: Client,
    pub primary: UpstreamEndpoint,
    pub secondary: Option<UpstreamEndpoint>,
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
}

impl UpstreamClient {
    pub fn new(primary: UpstreamEndpoint, secondary: Option<UpstreamEndpoint>) -> Result<Self> {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(600))
            .pool_max_idle_per_host(32)
            .build()?;
        Ok(Self {
            http,
            primary,
            secondary,
        })
    }

    pub fn endpoint_for(&self, secondary: bool) -> &UpstreamEndpoint {
        if secondary {
            self.secondary.as_ref().unwrap_or(&self.primary)
        } else {
            &self.primary
        }
    }

    pub async fn probe_models(&self, secondary: bool) -> Result<Vec<String>> {
        let ep = self.endpoint_for(secondary);
        let mut req = self.http.get(ep.models_url());
        if let Some(key) = &ep.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.context("failed probing /v1/models")?;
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
        let ep = self.endpoint_for(use_secondary);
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
                obj.insert("reasoning_effort".into(), json!(re));
            }
            if let Some(tools) = passthrough_tools {
                obj.insert("tools".into(), tools.clone());
            }
            if let Some(tc) = passthrough_tool_choice {
                obj.insert("tool_choice".into(), tc.clone());
            }
        }

        let t0 = Instant::now();
        let mut req = self.http.post(ep.chat_url()).json(&payload);
        if let Some(key) = &ep.api_key {
            req = req.bearer_auth(key);
        }

        let resp = tokio::select! {
            _ = cancel.cancelled() => {
                return Ok(CallOutcome {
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
                });
            }
            r = req.send() => r.context("upstream chat request failed")?,
        };

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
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
            let body: Value = resp.json().await?;
            return Ok(parse_non_stream_json(&body, &model, t0.elapsed().as_millis() as u64, watch.as_ref()));
        }

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls_accum: Option<Value> = None;
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = 0u32;
        let mut completion_tokens = 0u32;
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

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let chunk = chunk_res.context("SSE stream chunk error")?;
            buf.push_str(&String::from_utf8_lossy(&chunk));

            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim().to_string();
                buf.drain(..=pos);
                if line.is_empty() || line.starts_with(':') {
                    continue;
                }
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    break;
                }
                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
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
                }
                if let Some(choice) = val
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                {
                    if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                        if !fr.is_empty() {
                            finish_reason = fr.to_string();
                        }
                    }
                    if let Some(delta) = choice.get("delta") {
                        if let Some(rc) = delta
                            .get("reasoning_content")
                            .or_else(|| delta.get("reasoning"))
                            .and_then(|v| v.as_str())
                        {
                            reasoning.push_str(rc);
                            est_reasoning_tokens += estimate_delta_tokens(rc);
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
                        }
                        if let Some(tc) = delta.get("tool_calls") {
                            tool_calls_accum = Some(tc.clone());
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
            if aborted_early {
                break;
            }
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
        let final_reasoning_tok = if est_reasoning_tokens > 0 {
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
            tool_calls: tool_calls_accum,
            prompt_tokens,
            completion_tokens: final_completion_tok,
            reasoning_tokens: final_reasoning_tok,
            finish_reason,
            threshold_exceeded,
            aborted_early,
            cancelled,
            wall_ms: t0.elapsed().as_millis() as u64,
            model_used,
        })
    }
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
        .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let tool_calls = choice
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("tool_calls"))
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
    let reasoning_tokens = estimate_tokens(&reasoning);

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
    }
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

    #[test]
    fn splits_think_blocks() {
        let (c, r) = split_think_tags("<think>step 1\nstep 2</think>\nANSWER: B");
        assert_eq!(c, "ANSWER: B");
        assert_eq!(r, "step 1\nstep 2");
    }
}
