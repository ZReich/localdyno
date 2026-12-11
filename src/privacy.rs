use regex::Regex;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

/// One privacy-rule hit. `snippet` is a redacted fingerprint of the match, never the raw text,
/// so findings are safe to print in CLI, HTTP, MCP, and CI logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivacyFinding {
    pub rule: &'static str,
    pub snippet: String,
}

struct Rule {
    name: &'static str,
    regex: Regex,
}

fn compiled_rules() -> &'static Vec<Rule> {
    static RULES: OnceLock<Vec<Rule>> = OnceLock::new();
    RULES.get_or_init(|| {
        let rule = |name, pattern: &str| Rule {
            name,
            regex: Regex::new(pattern).unwrap(),
        };
        vec![
            rule("unix_home_path", r"(?i)/(?:home|Users)/[A-Za-z0-9._-]+"),
            rule("windows_user_path", r"(?i)[A-Z]:[/\\]Users[/\\][^/\s\\]+"),
            // `C:\\Users\\alice` as it appears inside a JSON string literal.
            rule("windows_user_path_escaped", r#"(?i)[A-Z]:\\\\Users\\\\[^"\s\\]+"#),
            rule(
                "tailscale_cgnat_ip",
                r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b",
            ),
            rule("private_rfc1918_192", r"\b192\.168\.\d{1,3}\.\d{1,3}\b"),
            rule("private_rfc1918_172", r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b"),
            rule("private_rfc1918_10", r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
            rule(
                "api_secret_token",
                r"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9_]{20,})\b",
            ),
        ]
    })
}

/// Stable, non-reversible stand-in for a matched secret: rule, length, and a short hash prefix.
fn redact(rule: &str, matched: &str) -> String {
    let digest = hex::encode(Sha256::digest(matched.as_bytes()));
    format!("[redacted:{rule} len={} sha={}]", matched.len(), &digest[..6])
}

/// Scans arbitrary text (YAML, JSON, Markdown) for local paths, private IPs, or raw API secrets.
pub fn scan_text(content: &str) -> Vec<PrivacyFinding> {
    let mut findings = Vec::new();
    for rule in compiled_rules() {
        for m in rule.regex.find_iter(content) {
            findings.push(PrivacyFinding {
                rule: rule.name,
                snippet: redact(rule.name, m.as_str()),
            });
        }
    }
    findings
}

/// Returns `value` unchanged when it carries no private data, otherwise a redacted stand-in.
/// Use it on any user-supplied identifier that is echoed back into diagnostics.
pub fn redact_if_private(value: &str) -> String {
    let findings = scan_text(value);
    match findings.first() {
        None => value.to_string(),
        Some(f) => f.snippet.clone(),
    }
}

/// Sanitizes an endpoint URL before embedding it into logs or exported metadata.
pub fn sanitize_endpoint(url: &str) -> String {
    let mut out = url.to_string();
    for rule in compiled_rules() {
        out = rule.regex.replace_all(&out, "<redacted>").to_string();
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn redact_if_private_hides_secrets_and_keeps_plain_ids() {
        assert_eq!(super::redact_if_private("q-17"), "q-17");
        let secret = format!("{}{}", "sk-", "A".repeat(32));
        let out = super::redact_if_private(&format!("item-{secret}"));
        assert!(out.starts_with("[redacted:") && !out.contains(&secret), "{out}");
    }

    use super::*;

    fn rules(text: &str) -> Vec<&'static str> {
        scan_text(text).into_iter().map(|f| f.rule).collect()
    }

    #[test]
    fn catches_private_paths_and_ips() {
        let bad = "Run on /home/alice/model at 100.89.150.88 or C:\\Users\\Bob\\repo with 192.168.1.42";
        let findings = scan_text(bad);
        assert_eq!(findings.len(), 4);
    }

    #[test]
    fn allows_loopback_and_clean_metadata() {
        let ok = "endpoint=http://127.0.0.1:8000/v1 chip=NVIDIA RTX PRO 6000 Blackwell";
        assert!(scan_text(ok).is_empty());
    }

    #[test]
    fn catches_rfc1918_172_range_only() {
        assert_eq!(rules("host 172.16.4.20"), ["private_rfc1918_172"]);
        assert_eq!(rules("host 172.31.255.1"), ["private_rfc1918_172"]);
        assert!(scan_text("public 172.15.0.1 and 172.32.0.1").is_empty());
    }

    #[test]
    fn catches_json_escaped_windows_user_paths() {
        let json = r#"{"path":"C:\\Users\\alice\\repo"}"#;
        assert_eq!(rules(json), ["windows_user_path_escaped"]);
    }

    #[test]
    fn catches_hyphenated_and_extended_api_tokens() {
        let project_key = format!("key={}{}", "sk-proj-", "abcDEF123_ghiJKL456-mnoPQR");
        assert_eq!(rules(&project_key), ["api_secret_token"]);
        let gh_token = format!("{}{}", "gho_", "a".repeat(24));
        assert_eq!(rules(&gh_token), ["api_secret_token"]);
    }

    #[test]
    fn findings_never_echo_the_raw_secret() {
        let secret = format!("{}{}", "sk-proj-", "Zz9Yy8Xx7Ww6Vv5Uu4Tt3Ss2");
        let findings = scan_text(&format!("token {secret} and C:\\Users\\alice\\x"));
        assert_eq!(findings.len(), 2);
        for f in &findings {
            assert!(f.snippet.starts_with("[redacted:"), "{}", f.snippet);
            assert!(!f.snippet.contains(&secret) && !f.snippet.contains("alice"), "{}", f.snippet);
        }
        let token = findings.iter().find(|f| f.rule == "api_secret_token").unwrap();
        assert!(token.snippet.contains(&format!("len={}", secret.len())), "{}", token.snippet);
        assert_eq!(scan_text(&secret)[0].snippet, token.snippet, "fingerprint is stable");
    }
}
