#!/usr/bin/env python3
"""Thin grading adapter for LocalDyno `hard_coding` (code_sandbox) eval items.

Reads JSON {"code": "...", "tests": "..."} from stdin (or --json-input) and
executes both in a fresh namespace.

Isolation is best-effort and supplied by the caller (src/evals.rs): an isolated
interpreter (`python -I`), a scrubbed environment with no inherited secrets, a
throwaway working directory, and a hard wall-clock timeout that kills this
process. This script itself applies no AST allowlist; it is not an OS/VM
container boundary, so only grade code you are willing to run locally.

Verdict protocol (consumed by src/evals.rs):
  - prints `LOCALDYNO_GRADE:PASS` and exits 0 iff every assertion passed
  - prints `LOCALDYNO_GRADE:FAIL` and exits 1 when the candidate or its tests raised
    (including SystemExit, so `sys.exit(0)` in candidate code can never count as a pass)
  - any exit without a sentinel line is treated by LocalDyno as an infrastructure
    error, never as a model failure
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys

PASS = "LOCALDYNO_GRADE:PASS"
FAIL = "LOCALDYNO_GRADE:FAIL"


class BoundedWriter:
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-input", default=None)
    args = parser.parse_args()
    raw = args.json_input if args.json_input is not None else sys.stdin.read()
    data = json.loads(raw)
    code = data.get("code", "")
    tests = data.get("tests", "")
    nonce = data.get("nonce", "")
    del data
    pass_line = f"{PASS}:{nonce}" if nonce else PASS
    fail_line = f"{FAIL}:{nonce}" if nonce else FAIL
    ns: dict[str, object] = {}
    verdict_out = sys.stdout
    try:
        # Candidate prints must not be able to forge or corrupt the verdict line.
        with contextlib.redirect_stdout(BoundedWriter()), contextlib.redirect_stderr(BoundedWriter()):
            exec(compile(code, "<candidate>", "exec"), ns, ns)
            exec(compile(tests, "<tests>", "exec"), ns, ns)
    except BaseException as exc:  # noqa: BLE001 - SystemExit/KeyboardInterrupt are candidate failures too
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(fail_line, file=verdict_out)
        return 1
    print(pass_line, file=verdict_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
