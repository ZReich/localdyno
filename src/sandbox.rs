//! Best-effort restricted Python subprocess for declarative `op: sandbox_exec`
//! (AST allowlist + restricted builtins + wall timeout; not an OS/VM container boundary).
//!
//! Layers (defense-in-depth, none of them a kernel-enforced isolation boundary):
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
use crate::tempdir::TempDirGuard;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

static PYTHON_SANDBOX_DISABLED: AtomicBool = AtomicBool::new(false);

/// Returns `true` when env var `LOCALDYNO_NO_PYTHON_SANDBOX` is set to a truthy value.
pub fn env_python_sandbox_disabled() -> bool {
    std::env::var("LOCALDYNO_NO_PYTHON_SANDBOX")
        .map(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes")
        })
        .unwrap_or(false)
}

/// Process-wide authoritative kill-switch for ALL host Python subprocess launches
/// (proxy `R29`/`R32`/`sandbox_exec`, `/dyno/verify/formal`, `/dyno/crunch`, `--auto-crunch`,
/// and `CodeSandbox` eval grading/preflight).
pub fn set_python_sandbox_disabled(disabled: bool) {
    PYTHON_SANDBOX_DISABLED.store(disabled, Ordering::SeqCst);
}

/// Authoritative launch-boundary check for whether host Python execution is disabled.
pub fn is_python_sandbox_disabled() -> bool {
    PYTHON_SANDBOX_DISABLED.load(Ordering::SeqCst) || env_python_sandbox_disabled()
}

pub const MIN_TIMEOUT_MS: u64 = 100;
pub const MAX_TIMEOUT_MS: u64 = 30_000;
pub const DEFAULT_TIMEOUT_MS: u64 = 5_000;
const MAX_SOURCE_BYTES: usize = 65_536;
const MAX_CAPTURE_BYTES: usize = 32_768;
const VERDICT_PREFIX: &str = "LOCALDYNO_SANDBOX_JSON:";
/// How long to wait for pipe readers after the child exits or is killed.
const READER_GRACE_MS: u64 = 500;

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

/// Self-contained restricted Python verifier executed via `python -E -B -c`.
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

class _BoundedWriter:
    """Text sink that keeps the first LIMIT chars and silently discards the rest."""
    LIMIT = 65536

    def __init__(self):
        self._parts = []
        self._size = 0

    def write(self, s):
        s = str(s)
        room = self.LIMIT - self._size
        if room > 0:
            chunk = s[:room]
            self._parts.append(chunk)
            self._size += len(chunk)
        return len(s)

    def flush(self):
        pass

    def getvalue(self):
        return "".join(self._parts)

def _check_ast(src: str, label: str, allow_input: bool = False):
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
                if node.func.id in BLOCKED_CALLS and not (allow_input and node.func.id == "input"):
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
    doc = data.get("doc") or ""
    sample_stdin = data.get("sample_stdin")
    has_sample_stdin = isinstance(sample_stdin, str)
    require_tests = bool(data.get("require_tests", False))
    require_assert_only_tests = bool(data.get("require_assert_only_tests", False))
    if not code.strip():
        _emit(False, "", "No Python code block found to execute.")
        return

    try:
        err = _check_ast(code, "<sandbox_code>", allow_input=has_sample_stdin)
        if err:
            _emit(False, "", err, blocked=err)
            return
        if tests.strip():
            err_t = _check_ast(tests, "<sandbox_tests>")
            if err_t:
                _emit(False, "", err_t, blocked=err_t)
                return
            if require_assert_only_tests:
                ttree = ast.parse(tests, filename="<sandbox_tests>", mode="exec")
                assert_count = 0
                for stmt in ttree.body:
                    if isinstance(stmt, ast.Import) and len(stmt.names) == 1 and stmt.names[0].name == "math" and stmt.names[0].asname is None:
                        continue
                    if isinstance(stmt, ast.Assert):
                        assert_count += 1
                    else:
                        _emit(False, "", "AssertGate rejected: non-assert statement in test payload.", blocked="non_assert_statement")
                        return
                if assert_count == 0:
                    _emit(False, "", "AssertGate rejected: zero assert statements in test payload.", blocked="zero_asserts")
                    return
        if require_tests and not tests.strip():
            tree = ast.parse(code, filename="<sandbox_code>")
            has_assert = any(isinstance(n, ast.Assert) for n in ast.walk(tree))
            if not has_assert:
                _emit(False, "", "UnitTestGate rejected: no tests or assertions were executed.")
                return
    except SyntaxError as exc:
        _emit(False, "", f"SyntaxError: {exc}")
        return

    safe_builtins = {k: getattr(builtins, k) for k in SAFE_BUILTIN_NAMES if hasattr(builtins, k)}
    safe_builtins["__import__"] = _safe_import
    safe_builtins["type"] = _safe_type
    if has_sample_stdin:
        _SAFE_SYS.stdin = io.StringIO(sample_stdin)
        def _safe_input(prompt=""):
            if prompt:
                _SAFE_SYS.stdout.write(str(prompt))
            line = _SAFE_SYS.stdin.readline()
            if line == "":
                raise EOFError("EOF when reading sample stdin")
            return line.rstrip("\r\n")
        safe_builtins["input"] = _safe_input

    ns = {"__builtins__": safe_builtins, "__name__": "__main__"}
    if isinstance(doc, str) and doc:
        ns["DOC"] = doc
        ns["PROMPT_TEXT"] = doc
        ns["LINES"] = doc.splitlines()
        ns["BLOCKS"] = [b for b in doc.split("\n\n") if b.strip()]
    out_buf = _BoundedWriter()
    err_buf = _BoundedWriter()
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

/// Executes Python source (and optional test/fuzzer block) in the best-effort restricted subprocess.
pub async fn run_python_sandbox(
    code: String,
    tests: Option<String>,
    mode: SandboxMode,
    timeout_ms: u64,
    cancel: CancellationToken,
) -> SandboxResult {
    run_python_sandbox_with_doc(code, tests, None, mode, timeout_ms, cancel).await
}

/// Executes Python source with optional `DOC`/`LINES`/`BLOCKS` pre-loaded into the sandbox namespace
/// so lossless block-grep RLM strategies (`WILD-Z17d`, `WILD-Z19`) run faithfully over real documents.
pub async fn run_python_sandbox_with_doc(
    code: String,
    tests: Option<String>,
    doc: Option<String>,
    mode: SandboxMode,
    timeout_ms: u64,
    cancel: CancellationToken,
) -> SandboxResult {
    run_python_sandbox_inner(code, tests, doc, None, mode, false, timeout_ms, cancel).await
}

/// Executes Python source against strictly AST-verified `assert`-only tests (`BLOCK9-R32`).
pub async fn run_python_sandbox_assert_gate(
    code: String,
    tests: String,
    timeout_ms: u64,
    cancel: CancellationToken,
) -> SandboxResult {
    run_python_sandbox_inner(
        code,
        Some(tests),
        None,
        None,
        SandboxMode::UnitTestGate,
        true,
        timeout_ms,
        cancel,
    )
    .await
}

/// Executes Python source against a single prompt-visible Sample Input string via bounded
/// `io.StringIO` stdin/stdout inside the centralized AST-restricted sandbox (`BLOCK9-R1`).
/// Strictly honors `--no-python-sandbox`.
pub async fn run_python_sandbox_sample_io(
    code: String,
    sample_stdin: String,
    timeout_ms: u64,
    cancel: CancellationToken,
) -> SandboxResult {
    run_python_sandbox_inner(
        code,
        None,
        None,
        Some(sample_stdin),
        SandboxMode::StdoutVerify,
        false,
        timeout_ms,
        cancel,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_python_sandbox_inner(
    code: String,
    tests: Option<String>,
    doc: Option<String>,
    sample_stdin: Option<String>,
    mode: SandboxMode,
    require_assert_only_tests: bool,
    timeout_ms: u64,
    cancel: CancellationToken,
) -> SandboxResult {
    if is_python_sandbox_disabled() {
        return SandboxResult {
            passed: false,
            stdout: String::new(),
            stderr: "python_sandbox_disabled_by_server".into(),
            timed_out: false,
            cancelled: false,
            blocked_reason: Some("python_sandbox_disabled_by_server".into()),
            wall_ms: 0,
        };
    }
    let clamped_ms = timeout_ms.clamp(MIN_TIMEOUT_MS, MAX_TIMEOUT_MS);
    tokio::task::spawn_blocking(move || {
        run_python_sandbox_blocking(
            &code,
            tests.as_deref(),
            doc.as_deref(),
            sample_stdin.as_deref(),
            mode,
            require_assert_only_tests,
            clamped_ms,
            &cancel,
        )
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

/// Keeps the first `limit` bytes and drains the rest, so a chatty child never blocks on a full pipe.
fn read_capped<R: Read>(mut reader: R, limit: usize) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let take = n.min(limit.saturating_sub(buf.len()));
                buf.extend_from_slice(&chunk[..take]);
            }
        }
    }
    String::from_utf8_lossy(&buf).to_string()
}

/// Captured result of one `run_isolated_python` call.
pub(crate) struct IsolatedRun {
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    pub(crate) status: Option<std::process::ExitStatus>,
    pub(crate) timed_out: bool,
    pub(crate) cancelled: bool,
}

/// Runs `py <args>` with stdin `payload` in `work_dir`, with an environment cleared down to the
/// minimal OS variables an interpreter needs (no API keys, tokens, or user profile paths), and
/// kills the child at `timeout` or when `cancel` fires. `None` means the interpreter did not start.
pub(crate) fn run_isolated_python(
    py: &str,
    args: &[&str],
    payload: &str,
    work_dir: &Path,
    timeout: Duration,
    cancel: Option<&CancellationToken>,
) -> Option<IsolatedRun> {
    if is_python_sandbox_disabled() {
        return None;
    }
    let mut cmd = Command::new(py);
    cmd.args(args)
        .current_dir(work_dir)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for keep in ["PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT"] {
        if let Ok(val) = std::env::var(keep) {
            cmd.env(keep, val);
        }
    }
    // Home and temp point at the throwaway directory, never the real user profile.
    for var in ["TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE"] {
        cmd.env(var, work_dir);
    }
    cmd.env("PYTHONIOENCODING", "utf-8");

    // The deadline covers the stdin write too: a child that never reads stdin cannot stall us.
    let started = Instant::now();
    let mut child = cmd.spawn().ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        let bytes = payload.as_bytes().to_vec();
        // Detached writer: dropping `stdin` at the end closes the pipe (EOF for the child).
        // If the child never reads, the write unblocks with an error once the child is killed.
        thread::spawn(move || {
            let _ = stdin.write_all(&bytes);
        });
    }
    let out_rx = spawn_capped_reader(child.stdout.take());
    let err_rx = spawn_capped_reader(child.stderr.take());

    let (mut timed_out, mut cancelled, mut status) = (false, false, None);
    loop {
        if cancel.map(|c| c.is_cancelled()).unwrap_or(false) {
            cancelled = true;
            break;
        }
        match child.try_wait() {
            Ok(Some(st)) => {
                status = Some(st);
                break;
            }
            Ok(None) if started.elapsed() >= timeout => {
                timed_out = true;
                break;
            }
            Ok(None) => thread::sleep(Duration::from_millis(10)),
            Err(_) => break,
        }
    }
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    // A grandchild can inherit the pipes and keep them open after the kill; never wait on it
    // longer than a short grace period (the reader thread is detached, not joined).
    let grace = Duration::from_millis(READER_GRACE_MS);
    Some(IsolatedRun {
        stdout: out_rx.recv_timeout(grace).unwrap_or_default(),
        stderr: err_rx.recv_timeout(grace).unwrap_or_default(),
        status,
        timed_out,
        cancelled,
    })
}

/// Drains `pipe` on a detached thread, delivering the capped text over a channel.
fn spawn_capped_reader<R: Read + Send + 'static>(pipe: Option<R>) -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let text = pipe.map(|p| read_capped(p, MAX_CAPTURE_BYTES)).unwrap_or_default();
        let _ = tx.send(text);
    });
    rx
}

fn floor_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[allow(clippy::too_many_arguments)]
fn run_python_sandbox_blocking(
    code: &str,
    tests: Option<&str>,
    doc: Option<&str>,
    sample_stdin: Option<&str>,
    mode: SandboxMode,
    require_assert_only_tests: bool,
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

    let iso_dir = match TempDirGuard::new("sbx") {
        Ok(dir) => dir,
        Err(e) => {
            return SandboxResult {
                passed: false,
                stdout: String::new(),
                stderr: format!("could not create sandbox working directory: {e}"),
                timed_out: false,
                cancelled: false,
                blocked_reason: Some("interpreter_unavailable".into()),
                wall_ms: t0.elapsed().as_millis() as u64,
            };
        }
    };

    let capped_doc = doc.map(|d| floor_utf8_prefix(d, 262_144)).unwrap_or("");
    let capped_stdin = sample_stdin.map(|s| floor_utf8_prefix(s, 32_768));
    let payload = serde_json::json!({
        "code": code,
        "tests": tests.unwrap_or(""),
        "doc": capped_doc,
        "sample_stdin": capped_stdin,
        "require_tests": matches!(mode, SandboxMode::UnitTestGate),
        "require_assert_only_tests": require_assert_only_tests,
    })
    .to_string();

    let mut last_err = "no `python` or `python3` interpreter could be started".to_string();
    let deadline = Duration::from_millis(timeout_ms);

    for py in ["python", "python3"] {
        let Some(run) = run_isolated_python(
            py,
            &["-E", "-B", "-c", SANDBOX_EXEC_PY],
            &payload,
            iso_dir.path(),
            deadline.saturating_sub(t0.elapsed()),
            Some(cancel),
        ) else {
            continue;
        };
        let (raw_stdout, raw_stderr) = (run.stdout, run.stderr);
        let (timed_out, cancelled) = (run.timed_out, run.cancelled);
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

    /// A child that never reads stdin (with a payload larger than any pipe buffer) must still be
    /// killed at the deadline instead of stalling the caller on the stdin write.
    #[test]
    fn deadline_holds_when_child_never_reads_stdin() {
        let dir = TempDirGuard::new("sbx_stdin").unwrap();
        let payload = "x".repeat(4 * 1024 * 1024);
        let started = Instant::now();
        let Some(run) = run_isolated_python(
            "python",
            &["-c", "import time; time.sleep(60)"],
            &payload,
            dir.path(),
            Duration::from_millis(500),
            None,
        ) else {
            return; // no interpreter on this machine
        };
        assert!(run.timed_out);
        assert!(started.elapsed() < Duration::from_secs(5), "took {:?}", started.elapsed());
    }

    #[tokio::test]
    async fn runaway_prints_are_capped_not_buffered_forever() {
        let res = run_python_sandbox(
            "for _ in range(200000):\n    print('y' * 100)".into(),
            None,
            SandboxMode::StdoutVerify,
            20_000,
            CancellationToken::new(),
        )
        .await;
        if res.blocked_reason.as_deref() == Some("interpreter_unavailable") {
            return;
        }
        assert!(res.passed, "stderr={}", res.stderr);
        assert!(res.stdout.len() <= 16_384, "stdout len {}", res.stdout.len());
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
