//! Hardened zero-network, zero-filesystem Python sandbox for declarative `op: sandbox_exec`.
//!
//! Security model (defense-in-depth):
//! 1. Rust side: caps source length, clears inherited environment secrets (API keys/tokens),
//!    runs in a fresh throwaway temp directory, enforces a strict wall-clock timeout
//!    (100..=30_000 ms) and `CancellationToken` kill, and caps captured stdout/stderr.
//! 2. Python AST static validator (before any code executes): blocks non-allowlisted imports
//!    (network, filesystem, shell, ctypes, importlib, subprocess, etc.), dangerous builtins
//!    (`open`, `exec`, `eval`, `compile`, `__import__`, `globals`, `locals`, `vars`, `getattr`,
//!    `setattr`, `delattr`, `breakpoint`, `input`), and dunder-escape attribute traversal
//!    (`__class__`, `__bases__`, `__subclasses__`, `__mro__`, `__globals__`, `__builtins__`, etc.).
//! 3. Python runtime sandbox: executes inside a restricted `__builtins__` namespace with an
//!    allowlist-only `__import__` (plus a safe minimal `sys` stub for competitive-programming
//!    `sys.maxsize` / `sys.setrecursionlimit`) and prints a single sentinel-prefixed JSON verdict.

use crate::schema::SandboxMode;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

pub const MIN_TIMEOUT_MS: u64 = 100;
pub const MAX_TIMEOUT_MS: u64 = 30_000;
pub const DEFAULT_TIMEOUT_MS: u64 = 5_000;
const MAX_SOURCE_BYTES: usize = 65_536;
const MAX_CAPTURE_BYTES: usize = 32_768;
const VERDICT_PREFIX: &str = "LOCALDYNO_SANDBOX_JSON:";

static RUN_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxResult {
    pub passed: bool,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub cancelled: bool,
    pub blocked_reason: Option<String>,
    pub wall_ms: u64,
}

#[derive(Debug, Deserialize)]
struct PySandboxPayload {
    passed: bool,
    #[serde(default)]
    stdout: String,
    #[serde(default)]
    stderr: String,
    #[serde(default)]
    blocked_reason: Option<String>,
}

/// Self-contained hardened Python verifier executed via `python -E -B -c`.
const SANDBOX_EXEC_PY: &str = r#"
import ast, builtins, contextlib, io, json, sys, types

VERDICT_PREFIX = "LOCALDYNO_SANDBOX_JSON:"
MAX_OUT = 16384

ALLOWED_MODULES = frozenset({
    "abc", "array", "base64", "binascii", "bisect", "calendar", "cmath",
    "collections", "copy", "dataclasses", "datetime", "decimal", "enum",
    "fractions", "functools", "hashlib", "heapq", "itertools", "json",
    "math", "mpmath", "numbers", "numpy", "operator", "queue", "random",
    "re", "scipy", "statistics", "string", "struct", "sympy", "typing", "z3",
})

BLOCKED_CALLS = frozenset({
    "open", "exec", "eval", "compile", "__import__", "breakpoint", "input",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "memoryview",
    "dir", "help", "exit", "quit",
})

BLOCKED_ATTRS = frozenset({
    "__class__", "__base__", "__bases__", "__subclasses__", "__mro__",
    "__globals__", "__builtins__", "__code__", "__closure__", "__dict__",
    "__import__", "__loader__", "__spec__", "__getattribute__", "__setattr__",
    "__delattr__", "__reduce__", "__reduce_ex__", "__getstate__", "__setstate__",
    "__init_subclass__", "__func__", "__self__", "__module__", "gi_frame",
    "cr_frame", "ag_frame", "f_globals", "f_locals", "f_builtins", "f_back",
    "tb_frame",
})

def _check_ast(src: str, label: str):
    tree = ast.parse(src, filename=label, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root != "sys" and root not in ALLOWED_MODULES:
                    return f"Blocked import: '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return "Blocked relative import"
            mod = (node.module or "").split(".")[0]
            if mod != "sys" and mod not in ALLOWED_MODULES:
                return f"Blocked import: '{node.module}'"
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTRS or (node.attr.startswith("__") and node.attr.endswith("__") and node.attr not in {"__name__", "__len__", "__iter__", "__next__", "__str__", "__repr__", "__eq__", "__lt__", "__le__", "__gt__", "__ge__", "__hash__", "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__", "__pow__", "__getitem__", "__setitem__", "__contains__", "__bool__", "__int__", "__float__", "__abs__", "__neg__", "__pos__", "__init__", "__call__"}):
                return f"Blocked attribute access: '{node.attr}'"
        elif isinstance(node, ast.Name):
            if node.id in {"__builtins__", "__loader__", "__spec__", "__import__"}:
                return f"Blocked identifier: '{node.id}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in BLOCKED_CALLS:
                    return f"Blocked builtin call: '{node.func.id}'"
                if node.func.id == "type" and len(node.args) >= 3:
                    return "Blocked dynamic 3-arg type() construction"
    return None

def _make_safe_sys():
    m = types.ModuleType("sys")
    m.maxsize = sys.maxsize
    m.float_info = sys.float_info
    m.int_info = sys.int_info
    m.stdin = io.StringIO("")
    def _setrec(n):
        n = int(n)
        if n < 100:
            n = 100
        if n > 10000:
            n = 10000
        sys.setrecursionlimit(n)
    m.setrecursionlimit = _setrec
    if hasattr(sys, "set_int_max_str_digits"):
        def _setdigits(n):
            n = max(640, min(int(n), 20000))
            sys.set_int_max_str_digits(n)
        m.set_int_max_str_digits = _setdigits
    return m

_SAFE_SYS = _make_safe_sys()
_REAL_IMPORT = builtins.__import__

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("Relative imports are blocked in LocalDyno sandbox")
    root = name.split(".")[0]
    if root == "sys":
        return _SAFE_SYS
    if root not in ALLOWED_MODULES:
        raise ImportError(f"Blocked import: '{name}'")
    return _REAL_IMPORT(name, globals, locals, fromlist, 0)

SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
    "callable", "chr", "classmethod", "complex", "dict", "divmod", "enumerate",
    "filter", "float", "format", "frozenset", "hash", "hex", "id", "int",
    "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min",
    "next", "object", "oct", "ord", "pow", "print", "property", "range",
    "repr", "reversed", "round", "set", "slice", "sorted", "staticmethod",
    "str", "sum", "super", "tuple", "zip",
    "ArithmeticError", "AssertionError", "AttributeError", "EOFError",
    "Exception", "FloatingPointError", "IndexError", "KeyError",
    "LookupError", "MemoryError", "NameError", "NotImplementedError",
    "OverflowError", "RecursionError", "RuntimeError", "StopIteration",
    "SyntaxError", "TypeError", "ValueError", "ZeroDivisionError",
    "__build_class__",
)

def _safe_type(*args):
    if len(args) != 1:
        raise TypeError("Dynamic 3-arg type() is blocked in LocalDyno sandbox")
    return type(args[0])

def _emit(passed, stdout_s, stderr_s, blocked=None):
    payload = {
        "passed": bool(passed),
        "stdout": stdout_s[:MAX_OUT],
        "stderr": stderr_s[:MAX_OUT],
        "blocked_reason": blocked,
    }
    sys.__stdout__.write(VERDICT_PREFIX + json.dumps(payload) + "\n")
    sys.__stdout__.flush()

def main():
    raw = sys.stdin.read()
    data = json.loads(raw)
    code = data.get("code") or ""
    tests = data.get("tests") or ""
    if not code.strip():
        _emit(False, "", "No Python code block found to execute.")
        return

    try:
        err = _check_ast(code, "<sandbox_code>")
        if err:
            _emit(False, "", err, blocked=err)
            return
        if tests.strip():
            err_t = _check_ast(tests, "<sandbox_tests>")
            if err_t:
                _emit(False, "", err_t, blocked=err_t)
                return
    except SyntaxError as exc:
        _emit(False, "", f"SyntaxError: {exc}")
        return

    safe_builtins = {k: getattr(builtins, k) for k in SAFE_BUILTIN_NAMES if hasattr(builtins, k)}
    safe_builtins["__import__"] = _safe_import
    safe_builtins["type"] = _safe_type

    ns = {"__builtins__": safe_builtins, "__name__": "__main__"}
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            exec(compile(code, "<sandbox_code>", "exec"), ns, ns)
            if tests.strip():
                exec(compile(tests, "<sandbox_tests>", "exec"), ns, ns)
    except BaseException as exc:
        err_text = err_buf.getvalue()
        msg = f"{type(exc).__name__}: {exc}"
        full_err = f"{err_text}\n{msg}".strip() if err_text else msg
        blocked = msg if isinstance(exc, ImportError) and "Blocked import" in msg else None
        _emit(False, out_buf.getvalue(), full_err, blocked=blocked)
        return

    _emit(True, out_buf.getvalue(), err_buf.getvalue())

if __name__ == "__main__":
    main()
"#;

/// Extracts the last fenced ```python ... ``` block from LLM output, falling back to any fenced
/// block if it looks like Python, or returning `None` if no code block is present.
pub fn extract_python_block(text: &str) -> Option<String> {
    let re_py = regex::Regex::new(r"(?s)```(?:python3?|py)\s*\r?\n?(.*?)\s*```").ok()?;
    if let Some(cap) = re_py.captures_iter(text).last() {
        let s = cap.get(1)?.as_str().trim();
        if !s.is_empty() {
            return Some(s.to_string());
        }
    }
    let re_any = regex::Regex::new(r"(?s)```\s*\r?\n?(.*?)\s*```").ok()?;
    if let Some(cap) = re_any.captures_iter(text).last() {
        let s = cap.get(1)?.as_str().trim();
        if !s.is_empty() {
            return Some(s.to_string());
        }
    }
    None
}

/// Executes Python source (and optional test/fuzzer block) inside the hardened zero-network sandbox.
pub async fn run_python_sandbox(
    code: String,
    tests: Option<String>,
    mode: SandboxMode,
    timeout_ms: u64,
    cancel: CancellationToken,
) -> SandboxResult {
    let clamped_ms = timeout_ms.clamp(MIN_TIMEOUT_MS, MAX_TIMEOUT_MS);
    tokio::task::spawn_blocking(move || {
        run_python_sandbox_blocking(&code, tests.as_deref(), mode, clamped_ms, &cancel)
    })
    .await
    .unwrap_or_else(|e| SandboxResult {
        passed: false,
        stdout: String::new(),
        stderr: format!("sandbox worker panicked: {e}"),
        timed_out: false,
        cancelled: false,
        blocked_reason: None,
        wall_ms: 0,
    })
}

fn read_capped<R: Read>(mut reader: R, limit: usize) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    while buf.len() < limit {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let take = n.min(limit - buf.len());
                buf.extend_from_slice(&chunk[..take]);
            }
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&buf).to_string()
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_python_sandbox_blocking(
    code: &str,
    tests: Option<&str>,
    _mode: SandboxMode,
    timeout_ms: u64,
    cancel: &CancellationToken,
) -> SandboxResult {
    let t0 = Instant::now();

    if cancel.is_cancelled() {
        return SandboxResult {
            passed: false,
            stdout: String::new(),
            stderr: "Cancelled before sandbox launch".into(),
            timed_out: false,
            cancelled: true,
            blocked_reason: None,
            wall_ms: 0,
        };
    }

    if code.trim().is_empty() {
        return SandboxResult {
            passed: false,
            stdout: String::new(),
            stderr: "No Python code block found to execute.".into(),
            timed_out: false,
            cancelled: false,
            blocked_reason: None,
            wall_ms: 0,
        };
    }

    let total_len = code.len() + tests.map(|s| s.len()).unwrap_or(0);
    if total_len > MAX_SOURCE_BYTES {
        return SandboxResult {
            passed: false,
            stdout: String::new(),
            stderr: format!("Code exceeds sandbox size limit ({MAX_SOURCE_BYTES} bytes)."),
            timed_out: false,
            cancelled: false,
            blocked_reason: Some("source_size_limit".into()),
            wall_ms: 0,
        };
    }

    let seq = RUN_COUNTER.fetch_add(1, Ordering::Relaxed);
    let iso_dir = std::env::temp_dir().join(format!(
        "localdyno_sbx_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::create_dir_all(&iso_dir);
    let _guard = TempDirGuard(iso_dir.clone());

    let payload = serde_json::json!({
        "code": code,
        "tests": tests.unwrap_or(""),
    })
    .to_string();

    let mut last_err = "no `python` or `python3` interpreter could be started".to_string();

    for py in ["python", "python3"] {
        let mut cmd = Command::new(py);
        cmd.args(["-E", "-B", "-c", SANDBOX_EXEC_PY])
            .current_dir(&iso_dir)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        // Forward ONLY minimal OS startup environment (never API keys, tokens, or secrets).
        for keep in ["PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT"] {
            if let Ok(val) = std::env::var(keep) {
                cmd.env(keep, val);
            }
        }
        cmd.env("TEMP", &iso_dir)
            .env("TMP", &iso_dir)
            .env("HOME", &iso_dir)
            .env("PYTHONIOENCODING", "utf-8");

        let Ok(mut child) = cmd.spawn() else {
            continue;
        };

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(payload.as_bytes());
        }

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();
        let out_handle = thread::spawn(move || {
            stdout_pipe
                .map(|p| read_capped(p, MAX_CAPTURE_BYTES))
                .unwrap_or_default()
        });
        let err_handle = thread::spawn(move || {
            stderr_pipe
                .map(|p| read_capped(p, MAX_CAPTURE_BYTES))
                .unwrap_or_default()
        });

        let deadline = Duration::from_millis(timeout_ms);
        let mut timed_out = false;
        let mut cancelled = false;

        loop {
            if cancel.is_cancelled() {
                cancelled = true;
                let _ = child.kill();
                let _ = child.wait();
                break;
            }
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if t0.elapsed() >= deadline {
                        timed_out = true;
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
            }
        }

        let raw_stdout = out_handle.join().unwrap_or_default();
        let raw_stderr = err_handle.join().unwrap_or_default();
        let wall_ms = t0.elapsed().as_millis() as u64;

        if cancelled {
            return SandboxResult {
                passed: false,
                stdout: String::new(),
                stderr: "Sandbox execution cancelled by parallel early-cancel or client disconnect."
                    .into(),
                timed_out: false,
                cancelled: true,
                blocked_reason: None,
                wall_ms,
            };
        }

        if timed_out {
            return SandboxResult {
                passed: false,
                stdout: String::new(),
                stderr: format!("Sandbox timeout exceeded ({timeout_ms} ms)."),
                timed_out: true,
                cancelled: false,
                blocked_reason: Some("timeout".into()),
                wall_ms,
            };
        }

        // Parse structured verdict sentinel (if absent, e.g. Windows Store stub, try next interpreter)
        if let Some(json_line) = raw_stdout
            .lines()
            .rev()
            .find_map(|l| l.trim().strip_prefix(VERDICT_PREFIX))
        {
            if let Ok(parsed) = serde_json::from_str::<PySandboxPayload>(json_line) {
                return SandboxResult {
                    passed: parsed.passed,
                    stdout: parsed.stdout,
                    stderr: parsed.stderr,
                    timed_out: false,
                    cancelled: false,
                    blocked_reason: parsed.blocked_reason,
                    wall_ms,
                };
            }
        }

        last_err = format!(
            "`{py}` sandbox exited without verdict: {}",
            raw_stderr.lines().next().unwrap_or("no stderr")
        );
    }

    SandboxResult {
        passed: false,
        stdout: String::new(),
        stderr: last_err,
        timed_out: false,
        cancelled: false,
        blocked_reason: Some("interpreter_unavailable".into()),
        wall_ms: t0.elapsed().as_millis() as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn sandbox_executes_pure_math_and_captures_stdout() {
        let res = run_python_sandbox(
            "import math, fractions\nprint(math.comb(10, 3) + int(fractions.Fraction(84, 1)))".into(),
            None,
            SandboxMode::StdoutVerify,
            5000,
            CancellationToken::new(),
        )
        .await;
        assert!(res.passed, "expected pass, got stderr={}", res.stderr);
        assert_eq!(res.stdout.trim(), "204");
        assert!(res.blocked_reason.is_none());
    }

    #[tokio::test]
    async fn sandbox_blocks_network_shell_filesystem_and_dunder_escapes() {
        for (label, code) in [
            ("os", "import os\nprint(os.listdir('.'))"),
            ("subprocess", "import subprocess\nsubprocess.run(['echo', 'hi'])"),
            ("socket", "import socket\nsocket.socket()"),
            ("open", "open('secret.txt', 'w').write('x')"),
            ("dunder", "print(().__class__.__bases__[0].__subclasses__())"),
            ("eval", "eval('1+1')"),
        ] {
            let res = run_python_sandbox(
                code.into(),
                None,
                SandboxMode::StdoutVerify,
                5000,
                CancellationToken::new(),
            )
            .await;
            assert!(!res.passed, "security escape succeeded for {label}!");
            assert!(
                res.blocked_reason.is_some(),
                "expected blocked_reason for {label}, got stderr={}",
                res.stderr
            );
        }
    }

    #[tokio::test]
    async fn sandbox_enforces_timeout_and_unit_test_gate() {
        let slow = run_python_sandbox(
            "while True:\n    pass".into(),
            None,
            SandboxMode::StdoutVerify,
            250,
            CancellationToken::new(),
        )
        .await;
        assert!(!slow.passed && slow.timed_out);

        let pass_gate = run_python_sandbox(
            "import sys\nsys.setrecursionlimit(5000)\ndef add(a, b): return a + b".into(),
            Some("assert add(2, 3) == 5".into()),
            SandboxMode::UnitTestGate,
            5000,
            CancellationToken::new(),
        )
        .await;
        assert!(pass_gate.passed, "stderr={}", pass_gate.stderr);

        let fail_gate = run_python_sandbox(
            "def add(a, b): return a - b".into(),
            Some("assert add(2, 3) == 5".into()),
            SandboxMode::UnitTestGate,
            5000,
            CancellationToken::new(),
        )
        .await;
        assert!(!fail_gate.passed && fail_gate.stderr.contains("AssertionError"));
    }
}
