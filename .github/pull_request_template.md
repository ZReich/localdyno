## Summary

<!-- Briefly describe the new strategy, paired reproduction receipt, composite stack, or code change. -->

## 6-Gate PR Readiness Checklist

Run locally before requesting review: `localdyno validate --strict && localdyno build-index --check && localdyno pr-check`

- [ ] **1. Schema & Declarative DAG Safety** — Valid `localdyno-strategy-v1` / `localdyno-receipt-v1`, cycle-free DAG, zero executable scripts
- [ ] **2. Privacy & Zero-PII Gate** — Zero local paths (`/home/...`, `C:\Users\...`), LAN/Tailscale IPs, or tokens
- [ ] **3. Paired A-vs-B Evidence** — Exact same item IDs for baseline and candidate (`items[]` preferred; `legacy_summary` only for historical imports)
- [ ] **4. Negative-Control & Cap-Rate Guard** — Truncation cap-guard clean, negative controls reported honestly, 0 unresolved grader infra errors
- [ ] **5. Champion Cross-Check & Speed-vs-Quality Guard** — `conflicts_with` declared where known; speed claims paired with quality checks
- [ ] **6. Attribution & Lineage** — GitHub handle (+ optional X `@handle`) and `derived_from` / `inspired_by` citations included
- [ ] **`docs/data/hub.json` rebuilt** via `localdyno build-index` (matches `build-index --check`)
