#!/usr/bin/env python3
"""Optional thin Python sandbox adapter for LocalDyno code-execution benchmarks.

Reads JSON {"code": "...", "tests": "..."} from stdin (or --json-input),
executes in an isolated namespace, and exits 0 iff all assertions pass.
"""
from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-input", default=None)
    args = parser.parse_args()
    raw = args.json_input if args.json_input is not None else sys.stdin.read()
    data = json.loads(raw)
    code = data.get("code", "")
    tests = data.get("tests", "")
    ns: dict[str, object] = {}
    try:
        exec(compile(code, "<candidate>", "exec"), ns, ns)
        exec(compile(tests, "<tests>", "exec"), ns, ns)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
