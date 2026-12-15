//! Throwaway working directories for subprocesses and staged syncs.

use anyhow::{Context, Result, bail};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static RUN_COUNTER: AtomicU64 = AtomicU64::new(1);
const MAX_ATTEMPTS: u32 = 64;

/// A fresh, empty working directory under the system temp dir, removed on drop.
///
/// The directory is created exclusively with `fs::create_dir`, so an existing
/// directory is never reused and never deleted by this guard.
pub struct TempDirGuard(PathBuf);

impl TempDirGuard {
    pub fn new(tag: &str) -> Result<Self> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..MAX_ATTEMPTS {
            let seq = RUN_COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let dir = base.join(format!("localdyno_{tag}_{pid}_{nanos}_{seq}"));
            match fs::create_dir(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!("failed to create temp dir {}", dir.display())
                    });
                }
            }
        }
        bail!("failed to create a unique temp dir for {tag} after {MAX_ATTEMPTS} attempts")
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        // Bounded short retries handle transient Windows file-handle release delays on drop.
        for attempt in 0..4 {
            match fs::remove_dir_all(&self.0) {
                Ok(()) => return,
                Err(e) if e.kind() == ErrorKind::NotFound => return,
                Err(_) if attempt < 3 => {
                    std::thread::sleep(std::time::Duration::from_millis(25 * (attempt + 1)));
                }
                Err(e) => {
                    eprintln!(
                        "localdyno: warning: failed to remove temp dir {}: {e}",
                        self.0.display()
                    );
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_distinct_fresh_dirs_and_cleans_up_on_panic() {
        let a = TempDirGuard::new("t").unwrap();
        let b = TempDirGuard::new("t").unwrap();
        assert_ne!(a.path(), b.path());
        assert!(a.path().is_dir() && b.path().is_dir());
        let pa = a.path().to_path_buf();
        drop(a);
        assert!(!pa.exists());

        let mut panicked_path = PathBuf::new();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let guard = TempDirGuard::new("panic_cleanup").unwrap();
            panicked_path = guard.path().to_path_buf();
            fs::write(panicked_path.join("probe.txt"), "ok").unwrap();
            panic!("simulated test failure");
        }));
        assert!(res.is_err());
        assert!(!panicked_path.exists(), "TempDirGuard must clean up on unwind");
    }
}
