use regex::Regex;
use std::sync::OnceLock;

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
        vec![
            Rule {
                name: "unix_home_path",
                regex: Regex::new(r"(?i)/(?:home|Users)/[A-Za-z0-9._-]+").unwrap(),
            },
            Rule {
                name: "windows_user_path",
                regex: Regex::new(r"(?i)[A-Z]:[/\\]Users[/\\][^/\s\\]+").unwrap(),
            },
            Rule {
                name: "tailscale_cgnat_ip",
                regex: Regex::new(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
                    .unwrap(),
            },
            Rule {
                name: "private_rfc1918_192",
                regex: Regex::new(r"\b192\.168\.\d{1,3}\.\d{1,3}\b").unwrap(),
            },
            Rule {
                name: "private_rfc1918_10",
                regex: Regex::new(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b").unwrap(),
            },
            Rule {
                name: "api_secret_token",
                regex: Regex::new(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b")
                    .unwrap(),
            },
        ]
    })
}

/// Scans arbitrary text (YAML, JSON, Markdown) for local paths, private IPs, or raw API secrets.
pub fn scan_text(content: &str) -> Vec<PrivacyFinding> {
    let mut findings = Vec::new();
    for rule in compiled_rules() {
        for m in rule.regex.find_iter(content) {
            findings.push(PrivacyFinding {
                rule: rule.name,
                snippet: m.as_str().to_string(),
            });
        }
    }
    findings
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
    use super::*;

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
}
