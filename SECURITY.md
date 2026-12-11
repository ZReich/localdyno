# Security Policy

## Threat Model & Built-In Guarantees

LocalDyno is designed to sit safely in front of local LLM inference servers and accept community strategy pull requests without introducing remote code execution or host telemetry leaks:

1. **No arbitrary code in strategies:** Community strategies (`registry/strategies/*.yaml`) are strictly typed declarative DAGs limited to 10 bounded Rust operations (`chat_call`, `parallel`, `stream_watch`, `detox_relay`, `blind_judge`, `same_ctx_verify`, `vote`, `select`, `call_strategy`, `stack`) with cycle detection and a hard max composition depth of 4. No Python, shell, or arbitrary expressions are evaluated by the proxy.
2. **Zero telemetry & local-first networking:** `localdyno serve` makes **zero outbound network requests** except to the upstream engine URL(s) you configure (`--upstream`, `--secondary`) and an explicit `--hub-url` if you opt in to remote Champion sync.
3. **Hard CI privacy gate (`src/privacy.rs`):** `localdyno validate --strict` rejects any strategy manifest or receipt containing local home paths (`/home/...`, `C:\Users\...`, including JSON-escaped forms), RFC1918 LAN IPs (`10.x`, `172.16-31.x`, `192.168.x`), Tailscale `100.x` IPs, or API tokens (`sk-...`, `gh*_...`, `hf_...`). Findings print as a redacted fingerprint (`[redacted:<rule> len=N sha=abc123]`), never the matched secret.
4. **Input handle validation:** Contributor GitHub and optional X handles (`x_handle`) are strictly validated (`^[A-Za-z0-9_]{1,15}$`) before rendering links in the static Hub or SVG Dyno Cards.
5. **Python execution is best-effort, not a container:** both the `sandbox_exec` op and the `hard_coding` grader run model-written Python in a local subprocess, and neither is an OS/VM container boundary. `sandbox_exec` applies an AST allowlist and restricted builtins, clears inherited secrets from the environment, runs in a throwaway temp directory, and kills the child at its wall-clock timeout. The `hard_coding` grader (`scripts/code_sandbox_eval.py`) clears the environment, runs in a throwaway temp directory, and kills the child after 15 s, but it runs candidate code with ordinary Python builtins and no AST filter. Both cap captured output. Run untrusted coding eval packs inside an isolated container or VM.
6. **Proxy admin surface:** `localdyno serve` sends no CORS headers unless `--cors-origin <ORIGIN>` names one `http://` or `https://` origin (`*` is rejected). `--admin-token <TOKEN>` gates `POST /dyno/crunch`, `/dyno/sync`, `/dyno/override`, `/dyno/test`, and `GET /dyno/events` behind `Authorization: Bearer <TOKEN>` or `X-Dyno-Admin-Token` (a blank token is an error, not a silent disable); binding beyond loopback without it prints a warning. `POST /dyno/sync` only pulls from the configured `--hub-url` unless `--allow-custom-sync-url` is set. `--api-key` reaches only `--upstream` unless `--share-api-key` is passed; `lab reproduce --secondary` follows the same rule (or takes its own `--secondary-api-key`).

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on `ZReich/localdyno` rather than opening a public issue.
