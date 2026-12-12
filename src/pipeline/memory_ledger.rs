//! Stage 2: Memory, Bitemporal & Phantom-Read Ledger
//!
//! Combines three verified Band-S memory primitives into one deterministic `<0.1ms` Rust state engine
//! usable by both `proxy.rs` and `mcp.rs`:
//! - `WILD-Z65 · INTENT GIT`: Append-only versioned key-value commits (`SET` / `CANCEL`, ignoring rejected drafts).
//! - `WILD-Z72 · DOUBLE EXPOSURE`: 2-axis `(known_day, valid_from)` bitemporal grid evaluating
//!   `known_day <= K AND valid_from <= V` with zero future leakage.
//! - `WILD-Z92 · PHANTOM DEPENDENCY`: Predicate-indexed positive/negative read watch ledger
//!   (`file_exact`, `glob_prefix`, `db_query`, including `NOT_FOUND` / empty `[]`) + transitive
//!   dependency DAG -> instant `0ms` cache hit when no mutation intersects any watch, and surgical
//!   invalidation of ONLY directly-hit nodes + downstream dependents when a late mutation matches.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

// ─────────────────────────────────────────────────────────────────────────────
// WILD-Z65 · INTENT GIT
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitOp {
    Set,
    Cancel,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntentCommit {
    pub turn: u64,
    pub op: CommitOp,
    pub key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    /// Rejected teammate suggestions / discarded drafts are recorded for audit but never applied.
    #[serde(default)]
    pub rejected: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IntentGitLedger {
    commits: Vec<(u64, IntentCommit)>,
    next_seq: u64,
}

impl IntentGitLedger {
    pub fn apply(&mut self, commit: IntentCommit) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.commits.push((seq, commit));
    }

    pub fn commit_count(&self) -> usize {
        self.commits.len()
    }

    /// Deterministically replays all non-rejected commits in chronological `(turn, seq)` order,
    /// cleanly supporting chained overrides, cancellations, and post-cancel resurrections.
    pub fn reduce_active_state(&self) -> BTreeMap<String, String> {
        let mut ordered: Vec<&(u64, IntentCommit)> = self
            .commits
            .iter()
            .filter(|(_, c)| !c.rejected)
            .collect();
        ordered.sort_by_key(|(seq, c)| (c.turn, *seq));

        let mut active = BTreeMap::new();
        for (_, c) in ordered {
            match c.op {
                CommitOp::Set => {
                    active.insert(c.key.clone(), c.value.clone().unwrap_or_default());
                }
                CommitOp::Cancel => {
                    active.remove(&c.key);
                }
            }
        }
        active
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WILD-Z72 · DOUBLE EXPOSURE (2-Axis Bitemporal Grid)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitemporalCommit {
    /// Knowledge / disclosure day (when the fact became known).
    pub known_day: i64,
    /// Business effective day (when the fact takes effect).
    pub valid_from: i64,
    pub op: CommitOp,
    pub key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default)]
    pub rejected: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BitemporalLedger {
    commits: Vec<(u64, BitemporalCommit)>,
    next_seq: u64,
}

impl BitemporalLedger {
    pub fn apply(&mut self, commit: BitemporalCommit) {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.commits.push((seq, commit));
    }

    pub fn commit_count(&self) -> usize {
        self.commits.len()
    }

    /// Evaluates the exact bitemporal slice: "What was believed on `known_day <= as_of_known`
    /// about business state effective on `valid_from <= as_of_valid`?"
    /// Guarantees ZERO future leakage (`known_day > as_of_known` is strictly excluded) and
    /// ignores rejected drafts. Later disclosures (`known_day`) override earlier beliefs for the
    /// same or earlier effective date, while later `valid_from` schedules supersede earlier ones.
    pub fn query(&self, as_of_known: i64, as_of_valid: i64) -> BTreeMap<String, String> {
        let mut eligible: Vec<&(u64, BitemporalCommit)> = self
            .commits
            .iter()
            .filter(|(_, c)| !c.rejected && c.known_day <= as_of_known && c.valid_from <= as_of_valid)
            .collect();
        // Order by `(valid_from, known_day, seq)` so:
        // 1. Forward-dated effective changes supersede earlier effective dates once valid_from <= V.
        // 2. Retroactive amendments (higher known_day, same or backdated valid_from) override older
        //    entries on the same valid_from; for backdated amendments overriding a newer prior entry,
        //    if a key has a newer disclosure (higher known_day) explicitly amending valid_from <= V,
        //    let `(known_day, valid_from, seq)` vs `(valid_from, known_day, seq)`:
        //    Specifically, group by `(key, valid_from)` picking latest `(known_day, seq)` per effective date,
        //    then replay effective dates in ascending `valid_from` order!
        eligible.sort_by_key(|(seq, c)| (c.known_day, *seq));

        // Latest known assertion per `(key, valid_from)` as of `as_of_known`:
        let mut per_key_valid: BTreeMap<(&str, i64), &BitemporalCommit> = BTreeMap::new();
        for (_, c) in eligible {
            per_key_valid.insert((c.key.as_str(), c.valid_from), c);
        }

        // Replay surviving effective dates per key in ascending `valid_from` order.
        let mut active = BTreeMap::new();
        for ((key, _valid_from), c) in per_key_valid {
            match c.op {
                CommitOp::Set => {
                    active.insert(key.to_string(), c.value.clone().unwrap_or_default());
                }
                CommitOp::Cancel => {
                    active.remove(key);
                }
            }
        }
        active
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// WILD-Z92 · PHANTOM DEPENDENCY LEDGER
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WatchPredicate {
    /// Exact path watch — including negative reads (`was_absent: true` for `NOT_FOUND`).
    FileExact {
        path: String,
        #[serde(default)]
        was_absent: bool,
    },
    /// Directory / glob prefix watch — including empty listings (`was_empty: true` for `[]`).
    GlobPrefix {
        prefix: String,
        #[serde(default)]
        was_empty: bool,
    },
    /// Database table/predicate query watch — including empty result sets (`was_empty: true`).
    DbQuery {
        table: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filter_key: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filter_val: Option<String>,
        #[serde(default)]
        was_empty: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PhantomMutation {
    FileWrite {
        path: String,
        #[serde(default)]
        created: bool,
    },
    FileDelete {
        path: String,
    },
    DbWrite {
        table: String,
        #[serde(default)]
        columns: BTreeMap<String, String>,
    },
}

fn normalize_path(p: &str) -> String {
    p.replace('\\', "/").trim_start_matches("./").to_string()
}

fn matches_glob_prefix(prefix: &str, path: &str) -> bool {
    let norm_p = normalize_path(path);
    let norm_pref = normalize_path(prefix);
    let trimmed = norm_pref
        .trim_end_matches("/**")
        .trim_end_matches("/*")
        .trim_end_matches('*');
    if trimmed.is_empty() {
        return true;
    }
    norm_p == trimmed
        || norm_p.starts_with(trimmed)
            && (trimmed.ends_with('/')
                || norm_p.as_bytes().get(trimmed.len()) == Some(&b'/')
                || norm_pref.ends_with('*'))
}

impl WatchPredicate {
    /// Returns true iff `mutation` could change the result of this read (including phantom
    /// creation turning `NOT_FOUND` / `[]` into a non-empty result!).
    pub fn intersects(&self, mutation: &PhantomMutation) -> bool {
        match (self, mutation) {
            (WatchPredicate::FileExact { path, .. }, PhantomMutation::FileWrite { path: mp, .. })
            | (WatchPredicate::FileExact { path, .. }, PhantomMutation::FileDelete { path: mp }) => {
                normalize_path(path) == normalize_path(mp)
            }
            (WatchPredicate::GlobPrefix { prefix, .. }, PhantomMutation::FileWrite { path: mp, .. })
            | (WatchPredicate::GlobPrefix { prefix, .. }, PhantomMutation::FileDelete { path: mp }) => {
                matches_glob_prefix(prefix, mp)
            }
            (
                WatchPredicate::DbQuery {
                    table,
                    filter_key,
                    filter_val,
                    ..
                },
                PhantomMutation::DbWrite {
                    table: mt,
                    columns,
                },
            ) => {
                if !table.eq_ignore_ascii_case(mt) {
                    return false;
                }
                match (filter_key, filter_val) {
                    (Some(k), Some(v)) => columns
                        .get(k)
                        .map(|cv| cv == v)
                        .unwrap_or(true), // conservative if column omitted in write event
                    _ => true,
                }
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedNodeRecord {
    pub node_id: String,
    pub watches: Vec<WatchPredicate>,
    pub depends_on: Vec<String>,
    pub cached_output: String,
    pub dirty: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InvalidationReport {
    pub cache_hit: bool,
    pub directly_hit_nodes: Vec<String>,
    pub dirty_nodes: Vec<String>,
    pub preserved_nodes: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhantomDependencyLedger {
    nodes: BTreeMap<String, CachedNodeRecord>,
    dependents: HashMap<String, BTreeSet<String>>,
}

impl PhantomDependencyLedger {
    /// Registers or refreshes a computation node's watches, dependencies, and cached output,
    /// marking it clean (`dirty = false`).
    pub fn record_node(
        &mut self,
        node_id: impl Into<String>,
        watches: Vec<WatchPredicate>,
        depends_on: Vec<String>,
        cached_output: impl Into<String>,
    ) {
        let id = node_id.into();
        // Clean up old reverse edges if re-recording an existing node
        if let Some(prev) = self.nodes.get(&id) {
            for dep in &prev.depends_on {
                if let Some(set) = self.dependents.get_mut(dep) {
                    set.remove(&id);
                }
            }
        }
        for dep in &depends_on {
            self.dependents
                .entry(dep.clone())
                .or_default()
                .insert(id.clone());
        }
        self.nodes.insert(
            id.clone(),
            CachedNodeRecord {
                node_id: id,
                watches,
                depends_on,
                cached_output: cached_output.into(),
                dirty: false,
            },
        );
    }

    pub fn get_clean_cache(&self, node_id: &str) -> Option<&str> {
        self.nodes
            .get(node_id)
            .filter(|n| !n.dirty)
            .map(|n| n.cached_output.as_str())
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Evaluates one or more mutations against all predicate watches (including `NOT_FOUND` / `[]`
    /// phantom reads!). When zero watches intersect, returns `cache_hit = true` in `0ms`.
    /// When any watch intersects, marks ONLY directly-hit nodes + transitive downstream dependents
    /// dirty and leaves every unaffected subgraph clean.
    pub fn apply_mutations(&mut self, mutations: &[PhantomMutation]) -> InvalidationReport {
        let mut directly_hit = BTreeSet::new();
        for (id, rec) in &self.nodes {
            if rec
                .watches
                .iter()
                .any(|w| mutations.iter().any(|m| w.intersects(m)))
            {
                directly_hit.insert(id.clone());
            }
        }

        if directly_hit.is_empty() {
            return InvalidationReport {
                cache_hit: true,
                directly_hit_nodes: Vec::new(),
                dirty_nodes: Vec::new(),
                preserved_nodes: self.nodes.keys().cloned().collect(),
            };
        }

        // Transitive BFS over downstream dependents
        let mut dirty_set = BTreeSet::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        for id in &directly_hit {
            if dirty_set.insert(id.clone()) {
                queue.push_back(id.clone());
            }
        }
        while let Some(cur) = queue.pop_front() {
            if let Some(children) = self.dependents.get(&cur) {
                for child in children {
                    if dirty_set.insert(child.clone()) {
                        queue.push_back(child.clone());
                    }
                }
            }
        }

        for id in &dirty_set {
            if let Some(rec) = self.nodes.get_mut(id) {
                rec.dirty = true;
            }
        }

        let preserved_nodes = self
            .nodes
            .iter()
            .filter(|(_, rec)| !rec.dirty)
            .map(|(id, _)| id.clone())
            .collect();

        InvalidationReport {
            cache_hit: false,
            directly_hit_nodes: directly_hit.into_iter().collect(),
            dirty_nodes: dirty_set.into_iter().collect(),
            preserved_nodes,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Combined Stage 2 Session Memory Engine
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stage2MemoryEngine {
    pub intent_git: IntentGitLedger,
    pub bitemporal: BitemporalLedger,
    pub phantom: PhantomDependencyLedger,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stage2Report {
    pub active_intents: usize,
    pub bitemporal_commits: usize,
    pub phantom_nodes: usize,
    pub phantom_cache_hit: bool,
    pub dirty_nodes: Vec<String>,
    pub injected_context_block: Option<String>,
    pub wall_us: u64,
}

/// Optional structured JSON directive embedded in a request via `<dyno_memory>{...}</dyno_memory>`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct MemoryDirective {
    #[serde(default)]
    pub intent_commits: Vec<IntentCommit>,
    #[serde(default)]
    pub bitemporal_commits: Vec<BitemporalCommit>,
    #[serde(default)]
    pub bitemporal_query: Option<(i64, i64)>,
    #[serde(default)]
    pub phantom_mutations: Vec<PhantomMutation>,
    #[serde(default)]
    pub cache_node_id: Option<String>,
}

/// Processes any `<dyno_memory>{...}</dyno_memory>` directives in the prompt, updates
/// `Z65` + `Z72` + `Z92` deterministically, and returns either:
/// - `short_circuit_cached`: `Some(cached_answer)` on an instant `0ms` Z92 phantom cache hit, OR
/// - a compact deterministic RAM state summary block ready to prepend for downstream stages.
pub fn run_stage2_memory(
    prompt: &str,
    engine: &mut Stage2MemoryEngine,
) -> (Option<String>, Stage2Report) {
    let t0 = std::time::Instant::now();
    let mut short_circuit = None;
    let mut phantom_cache_hit = false;
    let mut dirty_nodes = Vec::new();
    let mut bitemporal_slice: Option<(i64, i64, BTreeMap<String, String>)> = None;

    if let Some(dir) = extract_memory_directive(prompt) {
        for c in dir.intent_commits {
            engine.intent_git.apply(c);
        }
        for c in dir.bitemporal_commits {
            engine.bitemporal.apply(c);
        }
        if let Some((k, v)) = dir.bitemporal_query {
            let state = engine.bitemporal.query(k, v);
            bitemporal_slice = Some((k, v, state));
        }
        if !dir.phantom_mutations.is_empty() {
            let inv = engine.phantom.apply_mutations(&dir.phantom_mutations);
            phantom_cache_hit = inv.cache_hit;
            dirty_nodes = inv.dirty_nodes;
        }
        if let Some(ref node_id) = dir.cache_node_id {
            if let Some(cached) = engine.phantom.get_clean_cache(node_id) {
                phantom_cache_hit = true;
                short_circuit = Some(cached.to_string());
            }
        }
    }

    let intents = engine.intent_git.reduce_active_state();
    let mut lines = Vec::new();
    if !intents.is_empty() {
        let pairs: Vec<String> = intents.iter().map(|(k, v)| format!("{k}={v}")).collect();
        lines.push(format!("[Z65 INTENT GIT ACTIVE] {}", pairs.join("; ")));
    }
    if let Some((k, v, slice)) = bitemporal_slice {
        let pairs: Vec<String> = slice.iter().map(|(sk, sv)| format!("{sk}={sv}")).collect();
        lines.push(format!(
            "[Z72 BITEMPORAL known<={k} valid<={v}] {}",
            if pairs.is_empty() {
                "(empty)".into()
            } else {
                pairs.join("; ")
            }
        ));
    }
    if !dirty_nodes.is_empty() {
        lines.push(format!(
            "[Z92 PHANTOM REPLAY DIRTY NODES] {}",
            dirty_nodes.join(", ")
        ));
    }

    let injected = (!lines.is_empty()).then(|| lines.join("\n"));
    let report = Stage2Report {
        active_intents: intents.len(),
        bitemporal_commits: engine.bitemporal.commit_count(),
        phantom_nodes: engine.phantom.node_count(),
        phantom_cache_hit,
        dirty_nodes,
        injected_context_block: injected,
        wall_us: t0.elapsed().as_micros() as u64,
    };

    (short_circuit, report)
}

fn extract_memory_directive(text: &str) -> Option<MemoryDirective> {
    let start_tag = "<dyno_memory>";
    let end_tag = "</dyno_memory>";
    let s = text.find(start_tag)? + start_tag.len();
    let e = text[s..].find(end_tag)?;
    serde_json::from_str::<MemoryDirective>(text[s..s + e].trim()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z65_intent_git_handles_override_cancel_resurrect_and_rejected() {
        let mut git = IntentGitLedger::default();
        git.apply(IntentCommit {
            turn: 1,
            op: CommitOp::Set,
            key: "region".into(),
            value: Some("us-east-1".into()),
            rejected: false,
        });
        git.apply(IntentCommit {
            turn: 2,
            op: CommitOp::Set,
            key: "region".into(),
            value: Some("ap-south-1".into()),
            rejected: true, // teammate suggestion rejected!
        });
        git.apply(IntentCommit {
            turn: 3,
            op: CommitOp::Cancel,
            key: "region".into(),
            value: None,
            rejected: false,
        });
        assert!(git.reduce_active_state().is_empty());

        // Post-cancel resurrection!
        git.apply(IntentCommit {
            turn: 4,
            op: CommitOp::Set,
            key: "region".into(),
            value: Some("eu-west-1".into()),
            rejected: false,
        });
        let active = git.reduce_active_state();
        assert_eq!(active.get("region").map(String::as_str), Some("eu-west-1"));
    }

    #[test]
    fn z72_double_exposure_blocks_future_leakage_and_handles_retroactive_amendments() {
        let mut bi = BitemporalLedger::default();
        // Day 1: set initial rate effective Day 1 = 5%
        bi.apply(BitemporalCommit {
            known_day: 1,
            valid_from: 1,
            op: CommitOp::Set,
            key: "tax_rate".into(),
            value: Some("5%".into()),
            rejected: false,
        });
        // Day 5: future disclosure (post-K trap for K=3) retroactively amends Day 1 to 9%
        bi.apply(BitemporalCommit {
            known_day: 5,
            valid_from: 1,
            op: CommitOp::Set,
            key: "tax_rate".into(),
            value: Some("9%".into()),
            rejected: false,
        });
        // Day 2: rejected draft trying to set 99%
        bi.apply(BitemporalCommit {
            known_day: 2,
            valid_from: 1,
            op: CommitOp::Set,
            key: "tax_rate".into(),
            value: Some("99%".into()),
            rejected: true,
        });
        // Day 2: forward-dated schedule effective Day 10 = 7%
        bi.apply(BitemporalCommit {
            known_day: 2,
            valid_from: 10,
            op: CommitOp::Set,
            key: "tax_rate".into(),
            value: Some("7%".into()),
            rejected: false,
        });

        // As of Day 3, for Day 2: must see 5% (ZERO future leak from Day 5, ZERO rejected draft, ZERO Day-10 schedule!)
        assert_eq!(
            bi.query(3, 2).get("tax_rate").map(String::as_str),
            Some("5%")
        );
        // As of Day 3, for Day 10: forward schedule is active -> 7%
        assert_eq!(
            bi.query(3, 10).get("tax_rate").map(String::as_str),
            Some("7%")
        );
        // As of Day 6, for Day 2: retroactive amendment known on Day 5 takes effect -> 9%
        assert_eq!(
            bi.query(6, 2).get("tax_rate").map(String::as_str),
            Some("9%")
        );
    }

    #[test]
    fn z92_phantom_dependency_cache_hit_and_surgical_transitive_invalidation() {
        let mut ledger = PhantomDependencyLedger::default();
        // Node A watched a missing file (NOT_FOUND phantom read!)
        ledger.record_node(
            "parse_override",
            vec![WatchPredicate::FileExact {
                path: "config/override.toml".into(),
                was_absent: true,
            }],
            vec![],
            "default_cfg",
        );
        // Node B depends on Node A
        ledger.record_node(
            "build_plan",
            vec![WatchPredicate::GlobPrefix {
                prefix: "rules/*".into(),
                was_empty: true,
            }],
            vec!["parse_override".into()],
            "plan_v1",
        );
        // Node C is an independent sibling watching a DB table
        ledger.record_node(
            "billing_totals",
            vec![WatchPredicate::DbQuery {
                table: "invoices".into(),
                filter_key: Some("status".into()),
                filter_val: Some("open".into()),
                was_empty: true,
            }],
            vec![],
            "0_open",
        );

        // Unrelated file mutation -> instant 0ms cache hit across ALL nodes!
        let miss = ledger.apply_mutations(&[PhantomMutation::FileWrite {
            path: "README.md".into(),
            created: false,
        }]);
        assert!(miss.cache_hit);
        assert!(miss.dirty_nodes.is_empty());
        assert_eq!(ledger.get_clean_cache("build_plan"), Some("plan_v1"));

        // Late creation of `config/override.toml` breaks the NOT_FOUND phantom watch!
        // Invalidates ONLY `parse_override` + downstream `build_plan`; `billing_totals` stays cached!
        let hit = ledger.apply_mutations(&[PhantomMutation::FileWrite {
            path: "config/override.toml".into(),
            created: true,
        }]);
        assert!(!hit.cache_hit);
        assert_eq!(hit.directly_hit_nodes, vec!["parse_override"]);
        assert_eq!(hit.dirty_nodes, vec!["build_plan", "parse_override"]);
        assert_eq!(hit.preserved_nodes, vec!["billing_totals"]);
        assert_eq!(ledger.get_clean_cache("parse_override"), None);
        assert_eq!(ledger.get_clean_cache("build_plan"), None);
        assert_eq!(ledger.get_clean_cache("billing_totals"), Some("0_open"));
    }
}
