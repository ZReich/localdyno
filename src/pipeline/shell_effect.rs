//! Conservative Shell-Command Effect Classifier (`v0.6.9` / `BLOCK14-E1`).
//!
//! Solves a subtle real-world bug exposed in `L5-dyno` Turn 92 -> Request 93:
//! In `omp` / `opencode` / Claude Code, almost every shell command is prefixed with
//! `cd "<worktree>" && ...`. The older `is_readonly_shell_command()` rejected any command
//! containing `&&`, so `cd "full-kit" && grep -n "error TS" tsc.log` was misclassified as an
//! execution command, falsely triggering `escalated=high(reason=failed_test)` and risking a cold
//! KV prefix on 77k-token conversations.
//!
//! Design Invariants:
//! - Fail-closed / conservative: shell substitutions (`$(...)`, backticks), heredocs (`<<`),
//!   output file redirections (`>`, `>>`, `&>`, `1>`), `sed -i`, `perl -pi`, `tee`, and unknown
//!   commands NEVER classify as `ReadOnly`.
//! - Harmless `2>/dev/null` and `2>&1` stderr redirections are explicitly recognized.
//! - `cd <dir> && <cmd>` chains and `|` pipelines classify as `ReadOnly` ONLY when every single
//!   component is `cd` or a known read-only inspection command (with at least one non-`cd` command).

/// Conservative classification of a shell command's side-effect and verification role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellEffect {
    /// Pure read-only inspection (`cat`, `head`, `tail`, `nl`, `ls`, `wc`, `rg`, `grep`, `sed -n`,
    /// read-only `find`, read-only `git status|diff|log|show`), including after `cd <dir> &&`.
    ReadOnly,
    /// Recognized test, typecheck, lint, or build verification command (`vitest`, `jest`, `pytest`,
    /// `tsc`, `cargo test|check|clippy`, `go test`, `npm test`, `next build`, etc.).
    Verification,
    /// Known filesystem/git/package mutation (`rm`, `mv`, `cp`, `mkdir`, `sed -i`, `git commit`,
    /// file output redirect `>`/`>>`, etc.).
    Mutating,
    /// Unrecognized, dynamic, or ambiguous shell syntax (`python`, arbitrary scripts, `$(...)`, etc.).
    Unknown,
}

/// Splits a shell command by top-level `&&`, `||`, `;`, or `|` outside single/double quotes.
/// Returns `None` if multiline, unquoted `#` comments, unbalanced quotes, or unsafe dynamic shell
/// constructs (`$(`, backticks, heredocs `<<`, process substitution `<(`/ `>(`) are present.
fn split_shell_segments(cmd: &str) -> Option<Vec<String>> {
    // Reject multiline commands before quote processing so comments containing apostrophes
    // (`echo start # don't\npytest # don't`) can NEVER hide subsequent commands inside fake quotes!
    if cmd.contains('\n') || cmd.contains('\r') {
        return None;
    }
    let mut segs = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = cmd.char_indices().peekable();

    while let Some((_, ch)) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            cur.push(ch);
            continue;
        }
        if in_double {
            if ch == '\\' {
                cur.push(ch);
                if let Some((_, next_ch)) = chars.next() {
                    cur.push(next_ch);
                }
                continue;
            }
            if ch == '`' || (ch == '$' && chars.peek().is_some_and(|(_, c)| *c == '(')) {
                return None;
            }
            if ch == '"' {
                in_double = false;
            }
            cur.push(ch);
            continue;
        }

        // Unquoted context: reject shell comments conservatively.
        if ch == '#' && (cur.is_empty() || cur.ends_with(char::is_whitespace)) {
            return None;
        }
        if ch == '\\' {
            cur.push(ch);
            if let Some((_, next_ch)) = chars.next() {
                cur.push(next_ch);
            }
            continue;
        }
        if ch == '\'' {
            in_single = true;
            cur.push(ch);
            continue;
        }
        if ch == '"' {
            in_double = true;
            cur.push(ch);
            continue;
        }
        if ch == '`' {
            return None;
        }
        if ch == '$' && chars.peek().is_some_and(|(_, c)| *c == '(') {
            return None;
        }
        if (ch == '<' || ch == '>') && chars.peek().is_some_and(|(_, c)| *c == '(') {
            return None;
        }
        if ch == '<' && chars.peek().is_some_and(|(_, c)| *c == '<') {
            return None;
        }

        // Segment separators: `&&`, `||`, `;`, `|` (note: `2>&1` is handled inside token scan).
        if ch == '&' && chars.peek().is_some_and(|(_, c)| *c == '&') {
            chars.next();
            segs.push(std::mem::take(&mut cur));
            continue;
        }
        if ch == '|' && chars.peek().is_some_and(|(_, c)| *c == '|') {
            chars.next();
            segs.push(std::mem::take(&mut cur));
            continue;
        }
        if ch == ';' || ch == '|' {
            segs.push(std::mem::take(&mut cur));
            continue;
        }
        // Standalone background `&` outside `>&` -> unknown/conservative.
        if ch == '&' && !cur.ends_with('>') {
            return None;
        }
        cur.push(ch);
    }

    if in_single || in_double {
        return None;
    }
    segs.push(cur);
    Some(segs)
}

/// Tokenizes one shell segment into words (UTF-8 safe via `char_indices()`) while detecting any
/// output redirection other than exact harmless `2>/dev/null`, `2> /dev/null`, `2>NUL`, or `2>&1`.
fn tokenize_segment_checked(seg: &str) -> (Vec<String>, bool) {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut has_file_redirect = false;
    let mut chars = seg.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
            continue;
        }
        if in_double {
            if ch == '\\' {
                if let Some((_, next_ch)) = chars.next() {
                    cur.push(next_ch);
                }
                continue;
            }
            if ch == '"' {
                in_double = false;
            } else {
                cur.push(ch);
            }
            continue;
        }
        if ch == '\'' {
            in_single = true;
            continue;
        }
        if ch == '"' {
            in_double = true;
            continue;
        }
        if ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if ch == '>' {
            // Match ONLY exact harmless stderr discard/merge targets (`2>&1`, `2>/dev/null`, `2>nul`).
            // Never match prefixes like `2>nul.log`!
            let rest = &seg[idx + 1..];
            let target = rest
                .trim_start()
                .split_whitespace()
                .next()
                .unwrap_or("");
            let is_harmless_stderr = cur == "2"
                && (rest.starts_with("&1")
                    && (rest.len() == 2
                        || rest.as_bytes().get(2).is_some_and(|b| b.is_ascii_whitespace()))
                    || target == "/dev/null"
                    || target.eq_ignore_ascii_case("nul"));
            if is_harmless_stderr {
                cur.clear();
                // Advance iterator past whitespace and the exact target token.
                while chars.peek().is_some_and(|(_, c)| c.is_whitespace()) {
                    chars.next();
                }
                while chars.peek().is_some_and(|(_, c)| !c.is_whitespace()) {
                    chars.next();
                }
                continue;
            }
            has_file_redirect = true;
            cur.push(ch);
            continue;
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    (tokens, has_file_redirect)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegmentKind {
    NavOnly,
    ReadOnly,
    Verification,
    Mutating,
    Unknown,
}

fn strip_env_assignments<'a>(tokens: &'a [String]) -> &'a [String] {
    let mut idx = 0;
    while idx < tokens.len() {
        let t = &tokens[idx];
        if let Some((k, _)) = t.split_once('=') {
            if !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                idx += 1;
                continue;
            }
        }
        break;
    }
    &tokens[idx..]
}

fn basename_lower(prog: &str) -> String {
    let base = prog.rsplit(['/', '\\']).next().unwrap_or(prog);
    let lower = base.to_ascii_lowercase();
    lower
        .strip_suffix(".exe")
        .or_else(|| lower.strip_suffix(".cmd"))
        .or_else(|| lower.strip_suffix(".bat"))
        .unwrap_or(&lower)
        .to_string()
}

fn classify_segment(seg: &str) -> SegmentKind {
    let (raw_tokens, has_file_redirect) = tokenize_segment_checked(seg);
    if has_file_redirect {
        return SegmentKind::Mutating;
    }
    let tokens = strip_env_assignments(&raw_tokens);
    if tokens.is_empty() {
        return SegmentKind::NavOnly;
    }
    let prog = basename_lower(&tokens[0]);
    let args = &tokens[1..];

    if matches!(prog.as_str(), "cd" | "pushd" | "popd") {
        return SegmentKind::NavOnly;
    }

    // Explicit mutating binaries
    if matches!(
        prog.as_str(),
        "rm" | "rmdir" | "mv" | "cp" | "mkdir" | "touch" | "chmod" | "chown" | "tee" | "dd" | "patch"
    ) {
        return SegmentKind::Mutating;
    }

    // Pure read-only inspection binaries
    if matches!(
        prog.as_str(),
        "cat"
            | "head"
            | "tail"
            | "nl"
            | "ls"
            | "dir"
            | "wc"
            | "pwd"
            | "rg"
            | "ripgrep"
            | "grep"
            | "egrep"
            | "fgrep"
            | "cut"
            | "uniq"
            | "tr"
            | "stat"
            | "file"
            | "which"
            | "where"
            | "basename"
            | "dirname"
            | "realpath"
            | "echo"
            | "printf"
            | "true"
            | "false"
    ) {
        return SegmentKind::ReadOnly;
    }

    if prog == "sort" {
        if args.iter().any(|a| a == "-o" || a.starts_with("-o") || a.starts_with("--output")) {
            return SegmentKind::Mutating;
        }
        return SegmentKind::ReadOnly;
    }

    if prog == "sed" {
        let mut has_n = false;
        for a in args {
            let lo = a.to_ascii_lowercase();
            // Reject `-i`, `--in-place`, AND combined short flags like `-ni` / `-Ei`.
            if lo == "--in-place"
                || lo.starts_with("--in-place=")
                || (lo.starts_with('-') && !lo.starts_with("--") && lo[1..].contains('i'))
            {
                return SegmentKind::Mutating;
            }
            if lo == "-n"
                || lo == "--quiet"
                || lo == "--silent"
                || (lo.starts_with('-') && !lo.starts_with("--") && lo[1..].contains('n'))
            {
                has_n = true;
            }
        }
        return if has_n {
            SegmentKind::ReadOnly
        } else {
            SegmentKind::Unknown
        };
    }

    if prog == "find" {
        if args.iter().any(|a| {
            matches!(
                a.as_str(),
                "-exec" | "-execdir" | "-delete" | "-ok" | "-okdir" | "-fprint" | "-fprint0" | "-fprintf" | "-fls"
            )
        }) {
            return SegmentKind::Mutating;
        }
        return SegmentKind::ReadOnly;
    }

    if prog == "git" {
        // Skip global git flags like `-C <dir>` or `--no-pager`.
        let mut i = 0;
        while i < args.len() {
            let a = args[i].as_str();
            if matches!(a, "-C" | "-c" | "--git-dir" | "--work-tree") {
                i += 2;
                continue;
            }
            if a.starts_with('-') {
                i += 1;
                continue;
            }
            break;
        }
        let Some(sub) = args.get(i).map(|s| s.to_ascii_lowercase()) else {
            return SegmentKind::ReadOnly;
        };
        let sub_args = &args[i + 1..];
        return match sub.as_str() {
            "status" | "diff" | "log" | "show" | "rev-parse" | "ls-files" | "grep" | "describe" | "blame" => {
                SegmentKind::ReadOnly
            }
            "branch" => {
                let mut has_mutating_flag = false;
                let mut has_list_flag = false;
                let mut has_positional = false;
                for a in sub_args {
                    if matches!(
                        a.as_str(),
                        "-d" | "-D" | "-m" | "-M" | "-c" | "-C" | "--delete" | "--move" | "--copy" | "-u" | "--set-upstream-to"
                    ) {
                        has_mutating_flag = true;
                    } else if matches!(a.as_str(), "-l" | "--list" | "-a" | "--all" | "-r" | "--remotes" | "--show-current") {
                        has_list_flag = true;
                    } else if !a.starts_with('-') {
                        has_positional = true;
                    }
                }
                if has_mutating_flag || (has_positional && !has_list_flag) {
                    SegmentKind::Mutating
                } else {
                    SegmentKind::ReadOnly
                }
            }
            "add" | "commit" | "checkout" | "switch" | "reset" | "revert" | "merge" | "rebase"
            | "cherry-pick" | "apply" | "stash" | "clean" | "rm" | "mv" | "pull" | "push" => {
                SegmentKind::Mutating
            }
            _ => SegmentKind::Unknown,
        };
    }

    // Verification commands (tests, typecheck, lint, build)
    if matches!(
        prog.as_str(),
        "pytest" | "vitest" | "jest" | "mocha" | "tsc" | "eslint" | "biome" | "mypy" | "pyright"
            | "ruff" | "flake8" | "aislop" | "fallow"
    ) {
        return SegmentKind::Verification;
    }
    if prog == "cargo" {
        if let Some(sub) = args.first().map(|s| s.to_ascii_lowercase()) {
            if matches!(sub.as_str(), "test" | "check" | "clippy" | "build" | "bench") {
                return SegmentKind::Verification;
            }
        }
    }
    if prog == "go" {
        if let Some(sub) = args.first().map(|s| s.to_ascii_lowercase()) {
            if matches!(sub.as_str(), "test" | "vet" | "build") {
                return SegmentKind::Verification;
            }
        }
    }
    if matches!(prog.as_str(), "npm" | "pnpm" | "yarn" | "bun" | "npx") {
        let joined_args = args.join(" ").to_ascii_lowercase();
        if joined_args.contains("install") || joined_args.contains("add ") || joined_args.contains("remove ") {
            return SegmentKind::Mutating;
        }
        if joined_args.contains("vitest")
            || joined_args.contains("jest")
            || joined_args.contains("tsc")
            || joined_args.contains("eslint")
            || joined_args.contains("typecheck")
            || joined_args.contains("test")
            || joined_args.contains("build")
            || joined_args.contains("lint")
            || joined_args.contains("aislop")
            || joined_args.contains("fallow")
        {
            return SegmentKind::Verification;
        }
    }
    if prog == "node" {
        if let Some(first) = args.first().map(|s| s.to_ascii_lowercase()) {
            if first.contains("vitest")
                || first.contains("jest")
                || first.contains("tsc")
                || first.contains("eslint")
                || first.contains("next")
            {
                return SegmentKind::Verification;
            }
        }
    }
    if matches!(prog.as_str(), "python" | "python3" | "py") {
        let joined = args.join(" ").to_ascii_lowercase();
        if joined.contains("-m pytest")
            || joined.contains("-m unittest")
            || joined.contains("runtests")
        {
            return SegmentKind::Verification;
        }
    }

    SegmentKind::Unknown
}

/// Conservatively classifies a shell command's side-effect role.
pub fn classify_shell_effect(cmd_raw: &str) -> ShellEffect {
    let trimmed = cmd_raw.trim();
    if trimmed.is_empty() {
        return ShellEffect::Unknown;
    }
    let Some(segments) = split_shell_segments(trimmed) else {
        return ShellEffect::Unknown;
    };

    let mut saw_readonly = false;
    let mut saw_verification = false;
    let mut saw_unknown = false;

    for seg in segments {
        match classify_segment(&seg) {
            SegmentKind::NavOnly => {}
            SegmentKind::ReadOnly => saw_readonly = true,
            SegmentKind::Verification => saw_verification = true,
            SegmentKind::Mutating => return ShellEffect::Mutating,
            SegmentKind::Unknown => saw_unknown = true,
        }
    }

    if saw_unknown {
        ShellEffect::Unknown
    } else if saw_verification {
        ShellEffect::Verification
    } else if saw_readonly {
        ShellEffect::ReadOnly
    } else {
        ShellEffect::Unknown
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_cd_chained_readonly_inspection_as_readonly() {
        // Exact L5-dyno Turn 92 pattern that previously falsely tripped escalate_on_fail!
        assert_eq!(
            classify_shell_effect(
                r#"cd "C:/work/example repo/full-kit" && grep -n "error TS" /tmp/tsc.log 2>/dev/null | head -40"#
            ),
            ShellEffect::ReadOnly
        );
        assert_eq!(
            classify_shell_effect(
                r#"cd "full-kit" && sed -n '1,120p' src/app/page.tsx && wc -l src/app/page.tsx"#
            ),
            ShellEffect::ReadOnly
        );
        assert_eq!(
            classify_shell_effect(r#"cd "full-kit" && git log --oneline -3 && git status -s"#),
            ShellEffect::ReadOnly
        );
        // UTF-8 path safety
        assert_eq!(
            classify_shell_effect(r#"cd "src/café" && cat résumé.ts 2>/dev/null"#),
            ShellEffect::ReadOnly
        );
    }

    #[test]
    fn classifies_verification_and_mutations_conservatively() {
        assert_eq!(
            classify_shell_effect(
                r#"cd "full-kit" && ./node_modules/.bin/vitest run src/a.test.ts"#
            ),
            ShellEffect::Verification
        );
        assert_eq!(
            classify_shell_effect(r#"cd "full-kit" && npx tsc --noEmit 2>&1 | head -30"#),
            ShellEffect::Verification
        );
        assert_eq!(
            classify_shell_effect(r#"cd "full-kit" && cat foo.ts > bar.ts"#),
            ShellEffect::Mutating
        );
        assert_eq!(
            classify_shell_effect(r#"cd "full-kit" && cat foo.ts 2>nul.log"#),
            ShellEffect::Mutating
        );
        assert_eq!(
            classify_shell_effect(r#"cd "full-kit" && sed -n -Ei 's/a/b/g' foo.ts"#),
            ShellEffect::Mutating
        );
        assert_eq!(
            classify_shell_effect(r#"cd "full-kit" && git branch new-feature"#),
            ShellEffect::Mutating
        );
        assert_eq!(
            classify_shell_effect("echo start # don't skip\npytest # don't skip"),
            ShellEffect::Unknown
        );
        assert_eq!(
            classify_shell_effect(r#"cd "full-kit" && grep -n "$(rm -rf /)" foo.ts"#),
            ShellEffect::Unknown
        );
        assert_eq!(
            classify_shell_effect(r#"python -c "print('hi')""#),
            ShellEffect::Unknown
        );
    }
}
