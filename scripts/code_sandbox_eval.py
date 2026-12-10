#!/usr/bin/env python3
"""Optional thin Python sandbox adapter for LocalDyno code-execution benchmarks.

Reads JSON {"code": "...", "tests": "..."} from stdin (or --json-input) and
executes both in an isolated namespace.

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
import io
import json
import sys

PASS = "LOCALDYNO_GRADE:PASS"
FAIL = "LOCALDYNO_GRADE:FAIL"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-input", default=None)
    args = parser.parse_args()
    raw = args.json_input if args.json_input is not None else sys.stdin.read()
    data = json.loads(raw)
    code = data.get("code", "")
    tests = data.get("tests", "")
    ns: dict[str, object] = {}
    verdict_out = sys.stdout
    try:
        # Candidate prints must not be able to forge or corrupt the verdict line.
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, "<candidate>", "exec"), ns, ns)
            exec(compile(tests, "<tests>", "exec"), ns, ns)
    except BaseException as exc:  # noqa: BLE001 - SystemExit/KeyboardInterrupt are candidate failures too
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(FAIL, file=verdict_out)
        return 1
    print(PASS, file=verdict_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
