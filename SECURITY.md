# Security Policy

## Threat Model & Built-In Guarantees

LocalDyno is designed to sit safely in front of local LLM inference servers and accept community strategy pull requests without introducing remote code execution or host telemetry leaks:

1. **No arbitrary code in strategies:** Community strategies (`registry/strategies/*.yaml`) are strictly typed declarative DAGs limited to 10 bounded Rust operations (`chat_call`, `parallel`, `stream_watch`, `detox_relay`, `blind_judge`, `same_ctx_verify`, `vote`, `select`, `call_strategy`, `stack`) with cycle detection and a hard max composition depth of 4. No Python, shell, or arbitrary expressions are evaluated by the proxy.
2. **Zero telemetry & local-first networking:** `localdyno serve` makes **zero outbound network requests** except to the upstream engine URL(s) you configure (`--upstream`, `--secondary`) and an explicit `--hub-url` if you opt in to remote Champion sync.
3. **Hard CI privacy gate (`src/privacy.rs`):** `localdyno validate --strict` rejects any strategy manifest or receipt containing local home paths (`/home/...`, `C:\Users\...`), RFC1918 LAN IPs, Tailscale `100.x` IPs, or bearer/API keys.
4. **Input handle validation:** Contributor GitHub and optional X handles (`x_handle`) are strictly validated (`^[A-Za-z0-9_]{1,15}$`) before rendering links in the static Hub or SVG Dyno Cards.
5. **Code sandbox isolation (`scripts/code_sandbox_eval.py`):** Only invoked during optional local `hard_coding` eval packs via `localdyno lab`, never during `localdyno serve`. Run untrusted coding eval packs inside an isolated container or VM.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on `ZReich/localdyno` rather than opening a public issue.
