//! Persistent Lifetime Token Odometer for `localdyno serve` and real `localdyno lab` runs.
//!
//! Tracks cumulative prompt + completion tokens and request counts permanently across restarts
//! in `<state_dir>/token_odometer.json` (default `~/.localdyno/token_odometer.json`, overridable
//! via `--state-dir` or `LOCALDYNO_STATE_DIR`). Never writes inside the git repository.
//!
//! The request path only touches memory: `record*` updates the snapshot and bumps a dirty
//! generation. A single background Tokio task coalesces bursts (500ms) and writes off the hot
//! path; `flush()` and `Drop` persist deterministically on shutdown.

use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;

pub const ODOMETER_SCHEMA_VERSION: &str = "localdyno-odometer-v1";
pub const ODOMETER_FILENAME: &str = "token_odometer.json";
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenTotals {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub requests: u64,
}

impl TokenTotals {
    fn add(&mut self, prompt: u64, completion: u64, reqs: u64) {
        self.prompt_tokens = self.prompt_tokens.saturating_add(prompt);
        self.completion_tokens = self.completion_tokens.saturating_add(completion);
        self.total_tokens = self
            .total_tokens
            .saturating_add(prompt.saturating_add(completion));
        self.requests = self.requests.saturating_add(reqs);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OdometerSummary {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    #[serde(default)]
    pub tokens_saved: u64,
    #[serde(default)]
    pub avoided_upstream_calls: u64,
    #[serde(default)]
    pub expanded_output_bytes: u64,
    #[serde(default)]
    pub prompt_tokens_trimmed: u64,
    #[serde(default)]
    pub estimated_prefix_tokens_reused: u64,
    pub requests: u64,
    pub started_at: String,
    pub updated_at: String,
    pub persistent: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenOdometerSnapshot {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    pub started_at: String,
    pub updated_at: String,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub tokens_saved: u64,
    #[serde(default)]
    pub avoided_upstream_calls: u64,
    #[serde(default)]
    pub expanded_output_bytes: u64,
    #[serde(default)]
    pub prompt_tokens_trimmed: u64,
    #[serde(default)]
    pub estimated_prefix_tokens_reused: u64,
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub by_model: BTreeMap<String, TokenTotals>,
    #[serde(default)]
    pub by_rig: BTreeMap<String, TokenTotals>,
    #[serde(default)]
    pub by_strategy: BTreeMap<String, TokenTotals>,
}

fn default_schema_version() -> String {
    ODOMETER_SCHEMA_VERSION.to_string()
}

impl TokenOdometerSnapshot {
    fn fresh(now: String) -> Self {
        Self {
            schema_version: ODOMETER_SCHEMA_VERSION.to_string(),
            started_at: now.clone(),
            updated_at: now,
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            tokens_saved: 0,
            avoided_upstream_calls: 0,
            expanded_output_bytes: 0,
            prompt_tokens_trimmed: 0,
            estimated_prefix_tokens_reused: 0,
            requests: 0,
            by_model: BTreeMap::new(),
            by_rig: BTreeMap::new(),
            by_strategy: BTreeMap::new(),
        }
    }

    pub fn summary(&self, persistent: bool) -> OdometerSummary {
        OdometerSummary {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            total_tokens: self.total_tokens,
            tokens_saved: self.tokens_saved,
            avoided_upstream_calls: self.avoided_upstream_calls,
            expanded_output_bytes: self.expanded_output_bytes,
            prompt_tokens_trimmed: self.prompt_tokens_trimmed,
            estimated_prefix_tokens_reused: self.estimated_prefix_tokens_reused,
            requests: self.requests,
            started_at: self.started_at.clone(),
            updated_at: self.updated_at.clone(),
            persistent,
        }
    }
}

/// Resolves the local state directory for persistent LocalDyno telemetry.
/// Precedence: explicit CLI `--state-dir` -> `LOCALDYNO_STATE_DIR` env -> `~/.localdyno`.
pub fn resolve_state_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        if !dir.as_os_str().is_empty() {
            return Some(dir.to_path_buf());
        }
    }
    if let Some(env_dir) = std::env::var_os("LOCALDYNO_STATE_DIR") {
        if !env_dir.is_empty() {
            return Some(PathBuf::from(env_dir));
        }
    }
    let home = std::env::var_os("USERPROFILE")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()))?;
    Some(PathBuf::from(home).join(".localdyno"))
}

/// How long the background flusher waits after the first dirty mark, so a burst of requests
/// coalesces into one disk write.
const FLUSH_COALESCE: Duration = Duration::from_millis(500);

#[derive(Debug)]
struct OdometerInner {
    path: Option<PathBuf>,
    state: Mutex<TokenOdometerSnapshot>,
    /// Serializes disk writes so an older snapshot can never race ahead and overwrite a newer one.
    persist_lock: Mutex<()>,
    /// Bumped on every in-memory update; `flushed_gen` trails it until the next disk write lands.
    dirty_gen: AtomicU64,
    flushed_gen: AtomicU64,
    notify: Notify,
    flusher_started: AtomicBool,
}

impl OdometerInner {
    fn snapshot(&self) -> TokenOdometerSnapshot {
        self.state
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|e| e.into_inner().clone())
    }

    fn flush(&self) -> Result<()> {
        let Some(ref path) = self.path else {
            return Ok(());
        };
        let _flush = self.persist_lock.lock().unwrap_or_else(|e| e.into_inner());
        let target = self.dirty_gen.load(Ordering::Acquire);
        if target <= self.flushed_gen.load(Ordering::Acquire) {
            return Ok(());
        }
        persist_atomic(path, &self.snapshot())?;
        self.flushed_gen.fetch_max(target, Ordering::AcqRel);
        Ok(())
    }
}

/// Lifetime token counter. Request-path updates are in-memory only; persistent odometers are
/// written to disk by one coalescing background Tokio task, by `flush()`, and on drop.
#[derive(Debug)]
pub struct TokenOdometer {
    inner: Arc<OdometerInner>,
}

impl TokenOdometer {
    fn with_state(path: Option<PathBuf>, initial: TokenOdometerSnapshot) -> Self {
        Self {
            inner: Arc::new(OdometerInner {
                path,
                state: Mutex::new(initial),
                persist_lock: Mutex::new(()),
                dirty_gen: AtomicU64::new(0),
                flushed_gen: AtomicU64::new(0),
                notify: Notify::new(),
                flusher_started: AtomicBool::new(false),
            }),
        }
    }

    /// Pure in-memory odometer (used by unit tests & `self-test` so user state is never polluted).
    pub fn in_memory() -> Self {
        Self::with_state(None, TokenOdometerSnapshot::fresh(Utc::now().to_rfc3339()))
    }

    /// Loads or initializes a persistent odometer inside `<state_dir>/token_odometer.json`.
    pub fn load_for_state_dir(explicit_dir: Option<&Path>) -> Self {
        let Some(dir) = resolve_state_dir(explicit_dir) else {
            return Self::in_memory();
        };
        let path = dir.join(ODOMETER_FILENAME);
        let initial = fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<TokenOdometerSnapshot>(&raw).ok())
            .unwrap_or_else(|| TokenOdometerSnapshot::fresh(Utc::now().to_rfc3339()));
        Self::with_state(Some(path), initial)
    }

    pub fn is_persistent(&self) -> bool {
        self.inner.path.is_some()
    }

    pub fn snapshot(&self) -> TokenOdometerSnapshot {
        self.inner.snapshot()
    }

    pub fn summary(&self) -> OdometerSummary {
        self.snapshot().summary(self.is_persistent())
    }

    /// True while some in-memory update has not reached disk yet.
    pub fn is_dirty(&self) -> bool {
        self.inner.dirty_gen.load(Ordering::Acquire) > self.inner.flushed_gen.load(Ordering::Acquire)
    }

    /// Synchronously writes any pending update to disk (atomic temp file + rename).
    /// No-op for in-memory odometers and when nothing changed since the last flush.
    pub fn flush(&self) -> Result<()> {
        self.inner.flush()
    }

    /// Starts the single coalescing background flusher on the current Tokio runtime (idempotent).
    /// Returns false for in-memory odometers or when called outside a runtime; `record*` calls this
    /// lazily, so an explicit call is only needed to start flushing before the first request.
    pub fn start_background_flusher(&self) -> bool {
        if self.inner.path.is_none() {
            return false;
        }
        let Ok(rt) = tokio::runtime::Handle::try_current() else {
            return false;
        };
        if self.inner.flusher_started.swap(true, Ordering::AcqRel) {
            return true;
        }
        // The task holds one strong ref; when it is the last one the owner was dropped (and
        // already flushed in `Drop`), so the task exits. If its runtime shuts down first, the
        // guard re-arms `start_background_flusher` for the next runtime that records.
        let guard = FlusherGuard(Arc::clone(&self.inner));
        rt.spawn(async move {
            let inner = &guard.0;
            loop {
                inner.notify.notified().await;
                if Arc::strong_count(inner) == 1 {
                    break;
                }
                // Let the burst settle, then write once off the request path.
                tokio::time::sleep(FLUSH_COALESCE).await;
                let job = Arc::clone(inner);
                if let Ok(Err(err)) = tokio::task::spawn_blocking(move || job.flush()).await {
                    tracing::warn!("failed persisting token odometer: {err}");
                }
                if Arc::strong_count(inner) == 1 {
                    break;
                }
            }
        });
        true
    }

    fn mark_dirty(&self) {
        if self.inner.path.is_none() {
            return;
        }
        self.inner.dirty_gen.fetch_add(1, Ordering::AcqRel);
        if self.start_background_flusher() {
            self.inner.notify.notify_one();
        }
    }

    /// Records one completed inference request (or lab batch). In-memory only; see `flush`.
    pub fn record(
        &self,
        prompt_tokens: u64,
        completion_tokens: u64,
        model: &str,
        rig: &str,
        strategy: Option<&str>,
    ) {
        self.record_many(prompt_tokens, completion_tokens, 1, model, rig, strategy);
    }

    /// Records `requests` completed calls (used both by proxy requests and lab evaluation batches).
    pub fn record_many(
        &self,
        prompt_tokens: u64,
        completion_tokens: u64,
        requests: u64,
        model: &str,
        rig: &str,
        strategy: Option<&str>,
    ) {
        let model_key = normalize_key(model, "unknown-model");
        let rig_key = normalize_key(rig, "primary");
        let strat_key = normalize_key(strategy.unwrap_or("passthrough"), "passthrough");
        let now = Utc::now().to_rfc3339();

        {
            let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.updated_at = now;
            guard.prompt_tokens = guard.prompt_tokens.saturating_add(prompt_tokens);
            guard.completion_tokens = guard.completion_tokens.saturating_add(completion_tokens);
            guard.total_tokens = guard
                .total_tokens
                .saturating_add(prompt_tokens.saturating_add(completion_tokens));
            guard.requests = guard.requests.saturating_add(requests);

            guard
                .by_model
                .entry(model_key)
                .or_default()
                .add(prompt_tokens, completion_tokens, requests);
            guard
                .by_rig
                .entry(rig_key)
                .or_default()
                .add(prompt_tokens, completion_tokens, requests);
            guard
                .by_strategy
                .entry(strat_key)
                .or_default()
                .add(prompt_tokens, completion_tokens, requests);
        }
        self.mark_dirty();
    }

    /// Records honest, measured pipeline efficiency telemetry after a completed request:
    /// - `avoided_calls`: actual upstream GPU calls avoided (e.g. Z92 clean cache hit).
    /// - `expanded_bytes`: exact byte count of untouched Z57b spans expanded from RAM.
    /// - `est_prefix_tokens_reused`: estimated KV prefix tokens preserved by Z93 layout.
    pub fn record_pipeline_metrics(
        &self,
        avoided_calls: u64,
        expanded_bytes: u64,
        prompt_tokens_trimmed: u64,
        est_prefix_tokens_reused: u64,
    ) {
        if avoided_calls == 0
            && expanded_bytes == 0
            && prompt_tokens_trimmed == 0
            && est_prefix_tokens_reused == 0
        {
            return;
        }
        let now = Utc::now().to_rfc3339();
        {
            let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.updated_at = now;
            guard.avoided_upstream_calls = guard
                .avoided_upstream_calls
                .saturating_add(avoided_calls);
            guard.expanded_output_bytes = guard
                .expanded_output_bytes
                .saturating_add(expanded_bytes);
            guard.prompt_tokens_trimmed = guard
                .prompt_tokens_trimmed
                .saturating_add(prompt_tokens_trimmed);
            guard.estimated_prefix_tokens_reused = guard
                .estimated_prefix_tokens_reused
                .saturating_add(est_prefix_tokens_reused);
            // Backward-compatible aggregate reflects ONLY measured reused/trimmed/expanded bytes (zero constants!).
            let measured_est = est_prefix_tokens_reused
                .saturating_add(prompt_tokens_trimmed)
                .saturating_add(expanded_bytes / 4);
            guard.tokens_saved = guard.tokens_saved.saturating_add(measured_est);
        }
        self.mark_dirty();
    }
}

/// Clears `flusher_started` when the background task ends for any reason.
struct FlusherGuard(Arc<OdometerInner>);

impl Drop for FlusherGuard {
    fn drop(&mut self) {
        self.0.flusher_started.store(false, Ordering::Release);
    }
}

impl Drop for TokenOdometer {
    fn drop(&mut self) {
        if let Err(err) = self.inner.flush() {
            tracing::warn!("failed persisting token odometer on shutdown: {err}");
        }
        // Wake the flusher so it observes the dropped owner and exits.
        self.inner.notify.notify_one();
    }
}

fn normalize_key(raw: &str, fallback: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.chars().take(120).collect()
    }
}

fn persist_atomic(path: &Path, snap: &TokenOdometerSnapshot) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("odometer path has no parent directory"))?;
    fs::create_dir_all(parent)
        .with_context(|| format!("failed creating odometer dir {}", parent.display()))?;
    let payload = format!("{}\n", serde_json::to_string_pretty(snap)?);

    // Create a unique sibling temp file exclusively, then rename into place with Windows retry.
    let pid = std::process::id();
    let mut tmp_path = None;
    for _ in 0..32 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!("{ODOMETER_FILENAME}.tmp.{pid}.{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(mut f) => {
                f.write_all(payload.as_bytes())?;
                f.sync_all().ok();
                tmp_path = Some(candidate);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    let tmp = tmp_path.ok_or_else(|| anyhow::anyhow!("could not allocate temp odometer file"))?;

    let mut last_err = None;
    for attempt in 0..5 {
        match fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(err) => {
                // On Windows, fs::rename does not overwrite an existing destination directly.
                if cfg!(windows) && path.exists() {
                    let backup = parent.join(format!("{ODOMETER_FILENAME}.bak.{pid}.{attempt}"));
                    let _ = fs::remove_file(&backup);
                    if fs::rename(path, &backup).is_ok() {
                        match fs::rename(&tmp, path) {
                            Ok(()) => {
                                let _ = fs::remove_file(&backup);
                                return Ok(());
                            }
                            Err(e2) => {
                                let _ = fs::rename(&backup, path);
                                last_err = Some(e2);
                            }
                        }
                    } else {
                        last_err = Some(err);
                    }
                } else {
                    last_err = Some(err);
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        }
    }
    let _ = fs::remove_file(&tmp);
    Err(anyhow::anyhow!(
        "failed replacing odometer file: {}",
        last_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| "unknown error".into())
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tempdir::TempDirGuard;

    #[test]
    fn persists_across_restarts_with_breakdowns() {
        let dir = TempDirGuard::new("odometer").unwrap();
        let odo1 = TokenOdometer::load_for_state_dir(Some(dir.path()));
        assert!(odo1.is_persistent());
        odo1.record(1200, 450, "GLM-5.3-Flash", "server-1", Some("wild-z41"));
        odo1.record(300, 200, "Qwen4-35B-A3B", "spark-1", None);
        odo1.record(800, 150, "GLM-5.3-Flash", "server-1", Some("wild-z41"));
        drop(odo1);

        let odo2 = TokenOdometer::load_for_state_dir(Some(dir.path()));
        let snap = odo2.snapshot();
        assert_eq!(snap.prompt_tokens, 2300);
        assert_eq!(snap.completion_tokens, 800);
        assert_eq!(snap.total_tokens, 3100);
        assert_eq!(snap.requests, 3);
        assert_eq!(snap.by_model["GLM-5.3-Flash"].total_tokens, 2600);
        assert_eq!(snap.by_model["GLM-5.3-Flash"].requests, 2);
        assert_eq!(snap.by_rig["spark-1"].completion_tokens, 200);
        assert_eq!(snap.by_strategy["passthrough"].requests, 1);
        assert_eq!(snap.by_strategy["wild-z41"].total_tokens, 2600);
    }

    #[test]
    fn in_memory_does_not_write_files() {
        let odo = TokenOdometer::in_memory();
        assert!(!odo.is_persistent());
        odo.record(100, 50, "mock", "primary", None);
        let s = odo.snapshot();
        assert_eq!(s.total_tokens, 150);
        assert_eq!(s.requests, 1);
    }
}
