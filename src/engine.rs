//! The decision engine, in two steps.
//!
//! `facts` reads two git trees and the config and derives, per check, whether
//! it is affected, why, and the content hash of its inputs. It is a pure
//! function of content: the same trees and config give the same facts.
//!
//! `decide` turns facts, recorded cache/ledger lookups and recorded history
//! into a decision record. It reads nothing else: no clock, no network, no
//! randomness. Replaying a record re-derives the facts from the recorded tree
//! ids and feeds `decide` the recorded lookups and history.

use crate::config::{globset, Check, Config, Kind, Mode, Tier};
use crate::git::{Change, Repo, Status, Tree};
use crate::graph::{Graph, ManifestCache};
use crate::imports::{is_code, Importer, MapOptions, SharedParseCache};
use crate::record::*;
use anyhow::{bail, Result};
use globset::GlobSet;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

/// Root toolchain pin files whose whole-blob OID is automatically folded into
/// every check's content hash without extra git subprocesses.
pub const TOOLCHAIN_PIN_FILES: [&str; 8] = [
    ".nvmrc",
    ".node-version",
    ".python-version",
    "rust-toolchain.toml",
    "rust-toolchain",
    ".tool-versions",
    "mise.toml",
    ".mise.toml",
];

/// Setup files a test runner loads without any test importing them.
pub(crate) const IMPLICIT_ENTRYPOINTS: [&str; 11] = [
    "**/jest.config.*",
    "**/jest.setup.*",
    "**/vitest.config.*",
    "**/vitest.setup.*",
    "**/playwright.config.*",
    "**/*global-setup*",
    "**/*globalSetup*",
    "**/*preload*.{ts,js,mjs}",
    "**/test-setup.*",
    "**/setup{,-tests,Tests}.{ts,js,mjs}",
    // Jest swaps these in for a mocked module or node package by location alone.
    "**/__mocks__/**",
];

#[derive(Debug, Clone)]
pub struct CheckFacts {
    /// None when the check is not affected by the change.
    pub reason: Option<Reason>,
    /// True when opted-in `semantic_hash` proved all touched code inputs were
    /// comments/formatting-only (maps to `Code::NoSemanticChange`).
    pub no_semantic_change: bool,
    /// Full-suite content hash.
    pub hash: String,
    /// Partial-slice content hash (present only when `files.is_some()`), so
    /// passing a partial slice never certifies the full suite in the ledger.
    pub slice_hash: Option<String>,
    pub files: Option<Vec<String>>,
    pub files_total: Option<usize>,
    /// With `files`: why each was selected.
    pub file_reasons: Option<BTreeMap<String, Code>>,
    pub fallbacks: Vec<Fallback>,
    /// 0-100: how close the change is to the check's own code.
    pub proximity: u32,
    /// Minimum dependency/import graph hop distance from changed files (for Layer 2).
    pub min_graph_hops: Option<u32>,
    /// Active quarantined tests for this check (after commit-ancestry grace filter).
    pub quarantined: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Facts {
    pub base: String,
    pub head: String,
    pub merge_base: String,
    pub tree: String,
    pub changed: Vec<Change>,
    pub checks: BTreeMap<String, CheckFacts>,
}

struct CompiledMapped {
    entrypoints: GlobSet,
    unaffected: GlobSet,
    opts: MapOptions,
}

struct Compiled {
    policy_hash: String,
    global: GlobSet,
    env_files: GlobSet,
    rules: Vec<(GlobSet, Vec<String>, String)>,
    inert_rules: Vec<usize>,
    databases: BTreeMap<String, GlobSet>,
    implicit: GlobSet,
    check_inputs: BTreeMap<String, GlobSet>,
    mapped: BTreeMap<String, CompiledMapped>,
    /// Pre-serialized canonical check environment (setup, services) for hashing.
    env_hash_prefix: String,
}

impl Compiled {
    fn build(cfg: &Config) -> Result<Compiled> {
        let rules: Vec<(GlobSet, Vec<String>, String)> = cfg
            .rules
            .iter()
            .map(|r| Ok((globset(&r.paths)?, r.run.clone(), r.why.clone())))
            .collect::<Result<_>>()?;
        let inert_rules: Vec<usize> = rules
            .iter()
            .enumerate()
            .filter(|(_, (_, run, _))| run.iter().all(|r| r == "none"))
            .map(|(i, _)| i)
            .collect();
        let databases: BTreeMap<String, GlobSet> = cfg
            .databases
            .iter()
            .map(|(k, v)| Ok((k.clone(), globset(v)?)))
            .collect::<Result<_>>()?;
        let check_inputs: BTreeMap<String, GlobSet> = cfg
            .checks
            .iter()
            .map(|(id, ch)| Ok((id.clone(), globset(&ch.inputs)?)))
            .collect::<Result<_>>()?;
        let mut mapped = BTreeMap::new();
        for (id, ch) in &cfg.checks {
            if ch.kind == Kind::Mapped {
                mapped.insert(
                    id.clone(),
                    CompiledMapped {
                        entrypoints: globset(&ch.entrypoints)?,
                        unaffected: globset(&ch.unaffected_by)?,
                        opts: MapOptions::for_check(cfg, ch)?,
                    },
                );
            }
        }
        let env_hash_prefix = serde_json::to_string(&(&cfg.setup, &cfg.services)).unwrap_or_default();
        Ok(Compiled {
            policy_hash: cfg.policy_hash(),
            global: globset(&cfg.global_invalidators)?,
            env_files: globset(&cfg.env_files)?,
            rules,
            inert_rules,
            databases,
            implicit: globset(&IMPLICIT_ENTRYPOINTS.map(String::from))?,
            check_inputs,
            mapped,
            env_hash_prefix,
        })
    }

    fn is_inert(&self, path: &str) -> bool {
        (path.starts_with(".gate/") || self.inert_rules.iter().any(|&i| self.rules[i].0.is_match(path)))
            && !self.global.is_match(path)
            && !self.env_files.is_match(path)
    }
}

pub struct Engine {
    pub importer: Importer,
    pub manifests: ManifestCache,
    /// Accept a check whose project is missing from the tree (replay of old commits).
    pub lenient: bool,
    /// When true, skip computing SHA-256 hashes for unaffected checks in Enforce mode
    /// (live `decide` doesn't need hashes for `NOT_AFFECTED` checks; `replay` needs them).
    pub skip_unaffected_hashes: bool,
    compiled: Option<Arc<Compiled>>,
    last_tree: Option<Tree>,
    /// Cache for directive-extracted toolchain files (`go.mod`, `go.work`, `Dockerfile`),
    /// keyed by `(kind, blob_oid)`.
    toolchain_cache: HashMap<(String, String), String>,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    pub fn new() -> Engine {
        Engine {
            importer: Importer::new(),
            manifests: ManifestCache::default(),
            lenient: false,
            skip_unaffected_hashes: false,
            compiled: None,
            last_tree: None,
            toolchain_cache: HashMap::new(),
        }
    }

    pub fn with_shared_cache(shared: Arc<SharedParseCache>) -> Engine {
        Engine {
            importer: Importer::with_shared(shared),
            manifests: ManifestCache::default(),
            lenient: false,
            skip_unaffected_hashes: false,
            compiled: None,
            last_tree: None,
            toolchain_cache: HashMap::new(),
        }
    }

    fn compiled(&mut self, cfg: &Config) -> Result<Arc<Compiled>> {
        let ph = cfg.policy_hash();
        if let Some(c) = &self.compiled {
            if c.policy_hash == ph {
                return Ok(Arc::clone(c));
            }
        }
        let c = Arc::new(Compiled::build(cfg)?);
        self.compiled = Some(Arc::clone(&c));
        Ok(c)
    }

    /// `base` and `head` are any tree-ish. `diff_base` is the tree the change is
    /// measured from (the merge base for a pull request).
    pub fn facts(&mut self, repo: &Repo, cfg: &Config, base: &str, head: &str, diff_base: &str) -> Result<Facts> {
        let tree = match &self.last_tree {
            Some(prev) if prev.overlays.is_empty() => repo.tree_incremental(prev, head)?,
            _ => repo.tree(head)?,
        };
        let changed = repo.diff(diff_base, head)?;
        let out = self.facts_from_tree_ref(repo, cfg, base, head, diff_base, &tree, changed)?;
        self.last_tree = Some(tree);
        Ok(out)
    }

    /// Compute facts from an already-constructed `(Tree, Vec<Change>)`, used by
    /// fast zero-pollute `WORKTREE` mode.
    pub fn facts_from_tree(
        &mut self,
        repo: &Repo,
        cfg: &Config,
        base: &str,
        head: &str,
        diff_base: &str,
        tree: Tree,
        changed: Vec<Change>,
    ) -> Result<Facts> {
        self.facts_from_tree_ref(repo, cfg, base, head, diff_base, &tree, changed)
    }

    #[allow(clippy::too_many_arguments)]
    fn facts_from_tree_ref(
        &mut self,
        repo: &Repo,
        cfg: &Config,
        base: &str,
        head: &str,
        diff_base: &str,
        tree: &Tree,
        changed: Vec<Change>,
    ) -> Result<Facts> {
        let graph = Graph::build_cached(repo, tree, cfg, &mut self.manifests)?;
        let c = self.compiled(cfg)?;
        for check in cfg.checks.values() {
            if !self.lenient && !check.project.is_empty() && !graph.projects.contains_key(&check.project) {
                bail!("check names project '{}', which is not in the graph at {head}", check.project);
            }
        }

        // Classify every touched path once.
        let mut global: Vec<String> = Vec::new();
        let mut unclaimed_changed: Vec<String> = Vec::new();
        let mut rule_hits: Vec<(usize, String)> = Vec::new();
        let mut db_hits: BTreeMap<String, Vec<String>> = BTreeMap::new();
        // (path, owner, still exists at head)
        let mut touched: Vec<(String, Option<String>, bool)> = Vec::new();
        for ch in &changed {
            let mut paths = vec![(ch.path.clone(), ch.status != Status::Deleted)];
            if let Some(from) = &ch.from {
                paths.push((from.clone(), false));
            }
            for (path, exists) in paths {
                let mut claimed = false;
                if c.global.is_match(&path) || c.env_files.is_match(&path) {
                    global.push(path.clone());
                    claimed = true;
                }
                for (i, (set, _, _)) in c.rules.iter().enumerate() {
                    if set.is_match(&path) {
                        rule_hits.push((i, path.clone()));
                        claimed = true;
                    }
                }
                for (db, set) in &c.databases {
                    if set.is_match(&path) {
                        db_hits.entry(db.clone()).or_default().push(path.clone());
                        claimed = true;
                    }
                }
                let owner = graph.owner(&path).map(str::to_string);
                claimed |= owner.is_some() || c.check_inputs.values().any(|s| s.is_match(&path));
                if !claimed {
                    unclaimed_changed.push(path.clone());
                }
                touched.push((path, owner, exists));
            }
        }
        unclaimed_changed.retain(|p| !c.is_inert(p));

        // Single tree pass to classify inert paths, global invalidators, env_files,
        // ALL rules, ALL databases, and check-declared inputs (zero duplicate GlobSet passes!).
        let has_any_env_files = !cfg.env_files.is_empty();
        let has_any_non_inert_rule = c.rules.iter().any(|(_, run, _)| !run.iter().all(|r| r == "none"));
        let has_any_db = !c.databases.is_empty();
        let has_any_inputs = cfg.checks.values().any(|ch| !ch.inputs.is_empty());

        let mut inert_paths: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut claimed_glob: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut shared: Vec<(&String, &String)> = Vec::new();
        let mut matched_env_files: Vec<(&String, &String)> = Vec::new();
        let mut all_rule_files: Vec<(&String, &String)> = Vec::new();
        let mut check_rule_files: HashMap<&str, Vec<(&String, &String)>> = HashMap::new();
        let mut db_files: HashMap<&str, Vec<(&String, &String)>> = HashMap::new();
        let mut check_input_files: HashMap<&str, Vec<(&String, &String)>> = HashMap::new();

        // Precompute which rules target `"all"` vs specific checks.
        let mut all_rules: Vec<usize> = Vec::new();
        let mut specific_rules: Vec<(usize, &[String])> = Vec::new();
        for (i, (_, run, _)) in c.rules.iter().enumerate() {
            if run.iter().any(|r| r == "all") {
                all_rules.push(i);
            } else if !run.iter().all(|r| r == "none") {
                specific_rules.push((i, run.as_slice()));
            }
        }
        let non_empty_inputs: Vec<(&str, &GlobSet)> = cfg
            .checks
            .iter()
            .filter(|(_, ch)| !ch.inputs.is_empty())
            .map(|(id, _)| (id.as_str(), &c.check_inputs[id]))
            .collect();

        for (path, oid) in &tree.files {
            let is_env = has_any_env_files && c.env_files.is_match(path);
            if is_env {
                matched_env_files.push((path, oid));
                claimed_glob.insert(path.as_str());
            }
            let is_global = c.global.is_match(path);
            if is_global {
                shared.push((path, oid));
                claimed_glob.insert(path.as_str());
            } else if !is_env && (path.starts_with(".gate/") || c.inert_rules.iter().any(|&i| c.rules[i].0.is_match(path))) {
                inert_paths.insert(path.as_str());
            }
            if has_any_non_inert_rule {
                let mut matched_all = false;
                for &i in &all_rules {
                    if c.rules[i].0.is_match(path) {
                        matched_all = true;
                        break;
                    }
                }
                if matched_all {
                    all_rule_files.push((path, oid));
                    claimed_glob.insert(path.as_str());
                }
                for &(i, run) in &specific_rules {
                    if c.rules[i].0.is_match(path) {
                        claimed_glob.insert(path.as_str());
                        for target in run {
                            check_rule_files.entry(target.as_str()).or_default().push((path, oid));
                        }
                    }
                }
            }
            if has_any_db {
                for (db, set) in &c.databases {
                    if set.is_match(path) {
                        claimed_glob.insert(path.as_str());
                        db_files.entry(db.as_str()).or_default().push((path, oid));
                    }
                }
            }
            if has_any_inputs {
                for &(id, set) in &non_empty_inputs {
                    if set.is_match(path) {
                        claimed_glob.insert(path.as_str());
                        check_input_files.entry(id).or_default().push((path, oid));
                    }
                }
            }
        }

        // Partition tree.files by project in O(P log F + F) with O(1) inert lookup.
        let is_inert = |p: &str| inert_paths.contains(p);
        let (by_project, unowned) = graph.partition_files(tree, &is_inert);

        // Compute ALL unclaimed non-inert files across `tree.files` (soundness fix:
        // hash is now a pure function of tree state, never diff-dependent!).
        let mut all_unclaimed_entries: Vec<(&String, &String)> = Vec::new();
        for &(path, oid) in &unowned {
            if !claimed_glob.contains(path.as_str()) {
                all_unclaimed_entries.push((path, oid));
            }
        }

        // Precompute per-tree SHA-256 Merkle digests ONCE (`O(F)` total instead of
        // `O(C × F)` across all checks, eliminating ~80% of CPU on large monorepos).
        let shared_digest = digest_entries(&shared);
        let all_rule_digest = digest_entries(&all_rule_files);
        let unclaimed_digest = digest_entries(&all_unclaimed_entries);
        let project_digests: HashMap<&str, [u8; 32]> = by_project
            .iter()
            .map(|(&proj, list)| (proj, digest_entries(list)))
            .collect();
        let db_digests: HashMap<&str, [u8; 32]> = db_files
            .iter()
            .map(|(&db, list)| (db, digest_entries(list)))
            .collect();

        // Per-tree toolchain & environment fingerprint (zero extra git subprocesses).
        let tc = self.toolchain_fingerprint(repo, tree, &matched_env_files);
        let tree_env_prefix = if tc.is_empty() {
            c.env_hash_prefix.clone()
        } else {
            format!("{}|tc={tc}", c.env_hash_prefix)
        };

        // Lazily load base tree only if at least one check enables `semantic_hash`.
        let any_semantic = cfg.checks.values().any(|ch| ch.semantic_hash);
        let base_tree = if any_semantic && !changed.is_empty() {
            repo.tree(diff_base).ok()
        } else {
            None
        };

        let mut checks = BTreeMap::new();
        for (id, check) in &cfg.checks {
            let f = self.check_facts(
                repo,
                cfg,
                tree,
                base_tree.as_ref(),
                &graph,
                &c,
                id,
                check,
                diff_base,
                &tree_env_prefix,
                &global,
                &unclaimed_changed,
                &rule_hits,
                &db_hits,
                &touched,
                &by_project,
                &shared_digest,
                &all_rule_digest,
                &unclaimed_digest,
                &project_digests,
                &db_digests,
                check_rule_files.get(id.as_str()).map(Vec::as_slice).unwrap_or(&[]),
                check_input_files.get(id.as_str()).map(Vec::as_slice).unwrap_or(&[]),
            )?;
            checks.insert(id.clone(), f);
        }
        Ok(Facts {
            base: base.to_string(),
            head: head.to_string(),
            merge_base: diff_base.to_string(),
            tree: tree.oid.clone(),
            changed,
            checks,
        })
    }

    fn toolchain_fingerprint(
        &mut self,
        repo: &Repo,
        tree: &Tree,
        matched_env_files: &[(&String, &String)],
    ) -> String {
        let mut entries: Vec<(String, String)> = Vec::new();

        // Whole-blob OID pins (zero blob reads, zero git subprocesses).
        for &pin in &TOOLCHAIN_PIN_FILES {
            if let Some(oid) = tree.files.get(pin) {
                entries.push((format!("pin:{pin}"), oid.clone()));
            }
        }

        // Directive-extracted pins (cached by `(kind, blob_oid)`).
        for path in ["go.mod", "go.work"] {
            if let Some(oid) = tree.files.get(path) {
                let val = self.cached_toolchain_extract(repo, tree, path, oid, extract_go_toolchain);
                if !val.is_empty() {
                    entries.push((format!("dir:{path}"), val));
                }
            }
        }
        if let Some(oid) = tree.files.get("Dockerfile") {
            let val = self.cached_toolchain_extract(repo, tree, "Dockerfile", oid, extract_dockerfile_from);
            if !val.is_empty() {
                entries.push(("dir:Dockerfile".to_string(), val));
            }
        }

        // Explicit `cfg.env_files` globs collected in the single tree pass.
        for &(path, oid) in matched_env_files {
            entries.push((format!("env:{path}"), oid.clone()));
        }

        if entries.is_empty() {
            return String::new();
        }

        entries.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut h = Sha256::new();
        for (k, v) in &entries {
            h.update(k.as_bytes());
            h.update([0]);
            h.update(v.as_bytes());
            h.update(b"\n");
        }
        format!("sha256:{:x}", h.finalize())
    }

    fn cached_toolchain_extract(
        &mut self,
        repo: &Repo,
        tree: &Tree,
        kind: &str,
        oid: &str,
        extract: fn(&str) -> String,
    ) -> String {
        let key = (kind.to_string(), oid.to_string());
        if let Some(cached) = self.toolchain_cache.get(&key) {
            return cached.clone();
        }
        let val = match repo.blob_in(tree, oid) {
            Ok(bytes) => extract(&String::from_utf8_lossy(&bytes)),
            Err(_) => String::new(),
        };
        self.toolchain_cache.insert(key, val.clone());
        val
    }

    #[allow(clippy::too_many_arguments)]
    fn check_facts(
        &mut self,
        repo: &Repo,
        cfg: &Config,
        tree: &Tree,
        base_tree: Option<&Tree>,
        graph: &Graph,
        c: &Compiled,
        id: &str,
        check: &Check,
        diff_base: &str,
        tree_env_prefix: &str,
        global: &[String],
        unclaimed_changed: &[String],
        rule_hits: &[(usize, String)],
        db_hits: &BTreeMap<String, Vec<String>>,
        touched: &[(String, Option<String>, bool)],
        by_project: &BTreeMap<&str, Vec<(&String, &String)>>,
        shared_digest: &[u8; 32],
        all_rule_digest: &[u8; 32],
        unclaimed_digest: &[u8; 32],
        project_digests: &HashMap<&str, [u8; 32]>,
        db_digests: &HashMap<&str, [u8; 32]>,
        my_rule_files: &[(&String, &String)],
        my_input_files: &[(&String, &String)],
    ) -> Result<CheckFacts> {
        let inputs = &c.check_inputs[id];
        let mut scope: BTreeSet<String> = if check.project.is_empty() { BTreeSet::new() } else { graph.closure(&check.project) };
        for p in &check.also_projects {
            scope.extend(graph.closure(p));
        }
        let mut fallbacks = Vec::new();
        let mut reason: Option<Reason> = None;
        let mut no_semantic_change = false;
        let mut proximity = 0;
        let mut min_graph_hops: Option<u32> = None;
        let mut files: Option<Vec<String>> = None;
        let mut files_total = None;
        let mut file_reasons: Option<BTreeMap<String, Code>> = None;

        // Filter active quarantine entries respecting commit-ancestry grace windows.
        let quarantined: Vec<String> = check
            .quarantine
            .iter()
            .filter(|q| match &q.fixed_in {
                // If `fixed_in` is already an ancestor of `diff_base`, the fix has landed
                // in this branch's base so the test is no longer in grace-window quarantine.
                Some(fix_sha) if !fix_sha.is_empty() && repo.is_ancestor(fix_sha, diff_base) => false,
                _ => true,
            })
            .map(|q| q.test.clone())
            .collect();

        let mut hash_projects: BTreeSet<String> = scope.clone();
        let mut hash_files: Option<BTreeSet<String>> = None;
        let mut hash_skip: Option<&GlobSet> = None;

        if !global.is_empty() {
            reason = Some(Reason::files(Code::GlobalInvalidator, global));
            proximity = 20;
        } else if !unclaimed_changed.is_empty() {
            reason = Some(Reason::files(Code::UnclaimedFile, unclaimed_changed));
            proximity = 20;
        }
        if reason.is_none() {
            for (i, (_, run, why)) in c.rules.iter().enumerate() {
                if run.iter().any(|r| r == "all" || r == id) {
                    let hit: Vec<String> = rule_hits.iter().filter(|(j, _)| *j == i).map(|(_, p)| p.clone()).collect();
                    if !hit.is_empty() {
                        reason = Some(Reason::files(Code::RuleMatch, &hit).detail(why.clone()));
                        proximity = 50;
                        break;
                    }
                }
            }
        }
        if reason.is_none() {
            for db in &check.databases {
                if let Some(hit) = db_hits.get(db) {
                    reason = Some(Reason::files(Code::DatabaseChanged, hit).detail(db.clone()));
                    proximity = 80;
                    break;
                }
            }
        }
        if reason.is_none() && !check.inputs.is_empty() {
            let hit: Vec<String> = touched.iter().filter(|(p, _, _)| inputs.is_match(p)).map(|(p, _, _)| p.clone()).collect();
            if !hit.is_empty() {
                reason = Some(Reason::files(Code::DeclaredInputChanged, &hit));
                proximity = 80;
            }
        }
        if reason.is_none() && check.kind == Kind::Always {
            reason = Some(Reason::new(Code::Always));
        }

        // Mapped checks: build the map when needed (or when hashing requires it).
        let mut mapped_complete = false;
        let mut slice_reach_files: Option<BTreeSet<String>> = None;
        if check.kind == Kind::Mapped {
            let cm = &c.mapped[id];
            let entry_set = &cm.entrypoints;
            let unaffected = &cm.unaffected;
            let own_root_str = graph.projects.get(&check.project).map(|p| p.root.as_str()).unwrap_or("\u{0}");
            let real: Vec<String> = tree.files.keys().filter(|p| entry_set.is_match(p.as_str())).cloned().collect();
            // Range-scan `own_root` instead of scanning all `tree.files` for implicit setup files.
            let implicit: Vec<String> = if own_root_str == "\u{0}" {
                vec![]
            } else if own_root_str.is_empty() {
                tree.files
                    .keys()
                    .filter(|p| is_code(p) && c.implicit.is_match(p.as_str()) && !entry_set.is_match(p.as_str()))
                    .cloned()
                    .collect()
            } else {
                let prefix = format!("{own_root_str}/");
                tree.files
                    .range(prefix.clone()..)
                    .take_while(|(p, _)| p.starts_with(prefix.as_str()))
                    .map(|(p, _)| p)
                    .filter(|p| is_code(p) && c.implicit.is_match(p.as_str()) && !entry_set.is_match(p.as_str()))
                    .cloned()
                    .collect()
            };
            if real.is_empty() {
                fallbacks.push(Fallback {
                    check: id.to_string(),
                    code: "NO_ENTRYPOINTS".into(),
                    examples: check.entrypoints.iter().take(3).cloned().collect(),
                    count: 0,
                });
            } else {
                let mut all = real.clone();
                all.extend(implicit.iter().cloned());
                let map = self.importer.map(repo, tree, graph, &cm.opts, &all)?;
                if !map.unresolved.is_empty() {
                    fallbacks.push(Fallback {
                        check: id.to_string(),
                        code: "UNRESOLVED_IMPORT".into(),
                        examples: map.unresolved.iter().take(3).cloned().collect(),
                        count: map.unresolved.len(),
                    });
                }
                if !map.dynamic.is_empty() {
                    fallbacks.push(Fallback {
                        check: id.to_string(),
                        code: "DYNAMIC_IMPORT".into(),
                        examples: map.dynamic.iter().take(3).cloned().collect(),
                        count: map.dynamic.len(),
                    });
                }
                if fallbacks.is_empty() {
                    mapped_complete = true;
                    files_total = Some(real.len());
                    let mut pkg_scope: BTreeMap<String, String> = BTreeMap::new();
                    for pkg in &map.packages {
                        for p in graph.closure(pkg) {
                            pkg_scope.entry(p).or_insert_with(|| pkg.clone());
                        }
                    }
                    let mut data_scope: BTreeSet<String> = BTreeSet::new();
                    data_scope.insert(check.project.clone());
                    data_scope.extend(check.also_projects.iter().cloned());
                    data_scope.extend(pkg_scope.keys().cloned());
                    for f in map.files.iter().filter(|f| !map.read.contains(*f)) {
                        if let Some(o) = graph.owner(f) {
                            data_scope.insert(o.to_string());
                        }
                    }
                    hash_projects = pkg_scope.keys().cloned().collect();
                    hash_skip = Some(unaffected);
                    let undeclared: BTreeSet<String> = map.undeclared_reads.iter().cloned().collect();
                    let always: BTreeSet<String> = if undeclared.is_empty() {
                        BTreeSet::new()
                    } else if !map.entrypoints_reaching(&implicit, &undeclared).is_empty() {
                        real.iter().cloned().collect()
                    } else {
                        map.entrypoints_reaching(&real, &undeclared)
                    };
                    if !always.is_empty() {
                        fallbacks.push(Fallback {
                            check: id.to_string(),
                            code: "UNDECLARED_READ".into(),
                            examples: map.undeclared_reads.iter().take(3).cloned().collect(),
                            count: map.undeclared_reads.len(),
                        });
                        hash_projects.extend(scope.iter().cloned());
                    }
                    let mut hf: BTreeSet<String> = map.files.union(&map.read).cloned().collect();
                    for p in &data_scope {
                        if let Some(list) = by_project.get(p.as_str()) {
                            hf.extend(
                                list.iter()
                                    .filter(|(path, _)| !is_code(path) && !unaffected.is_match(path.as_str()))
                                    .map(|(path, _)| (*path).clone()),
                            );
                        }
                    }
                    hash_files = Some(hf);

                    if reason.is_none() {
                        let mut targets: BTreeSet<String> = BTreeSet::new();
                        let mut test_files: Vec<String> = Vec::new();
                        let mut imported: Vec<String> = Vec::new();
                        let mut read_hits: Vec<String> = Vec::new();
                        let mut unmapped: Vec<String> = Vec::new();
                        let mut semantic_skipped_any = false;

                        for (path, owner, exists) in touched {
                            if unaffected.is_match(path) {
                                continue;
                            }
                            // Explicit `reads` targets take precedence over `none` inert rules!
                            let is_declared_read = map.read.contains(path)
                                || (!*exists && cm.opts.reads.iter().any(|(_, t)| t.is_match(path.as_str())));
                            if !is_declared_read && c.is_inert(path) {
                                continue;
                            }
                            let owner = owner.as_deref().unwrap_or("");
                            if map.files.contains(path) || map.read.contains(path) {
                                // Opt-in semantic hash check: skip comment/formatting-only edits on existing code files
                                if check.semantic_hash && *exists && is_code(path) && !map.read.contains(path) {
                                    if let Some(bt) = base_tree {
                                        if let (Some(bo), Some(ho)) = (bt.files.get(path), tree.files.get(path)) {
                                            if let (Ok(sb), Ok(sh)) = (
                                                self.importer.semantic_hash(repo, bt, path, bo),
                                                self.importer.semantic_hash(repo, tree, path, ho),
                                            ) {
                                                if sb == sh {
                                                    semantic_skipped_any = true;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                                targets.insert(path.clone());
                                // Tests that depend on the whole owning project (a build output) reach it too.
                                if let Some(pkg) = pkg_scope.get(owner) {
                                    targets.insert(format!("pkg:{pkg}"));
                                }
                                if entry_set.is_match(path) {
                                    test_files.push(path.clone());
                                } else if map.read.contains(path) && !map.files.contains(path) {
                                    read_hits.push(path.clone());
                                } else {
                                    imported.push(path.clone());
                                }
                            } else if let Some(pkg) = pkg_scope.get(owner) {
                                targets.insert(format!("pkg:{pkg}"));
                                imported.push(path.clone());
                            } else if !*exists
                                && (data_scope.contains(owner)
                                    || c.implicit.is_match(path.as_str())
                                    || is_declared_read
                                    || cm.opts.dynamic.iter().any(|(_, t)| t.is_match(path.as_str())))
                            {
                                // Soundness fix: deleting any code/setup/mock/read/dynamic file in scope
                                // fails open instead of silently returning NOT_AFFECTED!
                                unmapped.push(path.clone());
                            } else if data_scope.contains(owner) && !is_code(path) {
                                unmapped.push(path.clone());
                            }
                        }
                        let in_scope: Vec<String> = touched
                            .iter()
                            .filter(|(p, o, _)| !c.is_inert(p) && !unaffected.is_match(p) && o.as_deref().is_some_and(|o| scope.contains(o) || data_scope.contains(o)))
                            .map(|(p, _, _)| p.clone())
                            .collect();
                        if !unmapped.is_empty() {
                            reason = Some(Reason::files(Code::UnmappedFileInScope, &unmapped));
                            proximity = 60;
                        } else if !targets.is_empty() {
                            let selected = map.entrypoints_reaching(&real, &targets);
                            let via_setup = !map.entrypoints_reaching(&implicit, &targets).is_empty();
                            let hops = map.hop_distances(&targets);
                            min_graph_hops = selected.iter().filter_map(|t| hops.get(t).copied()).min();
                            if !imported.is_empty() {
                                reason = Some(Reason::files(Code::TestImportsChangedFile, &imported));
                            } else if !read_hits.is_empty() {
                                reason = Some(Reason::files(Code::TestReadsChangedFile, &read_hits));
                            } else {
                                reason = Some(Reason::files(Code::TestFileChanged, &test_files));
                            }
                            proximity = 100;
                            let read_targets: BTreeSet<String> = targets.iter().filter(|t| map.read.contains(*t)).cloned().collect();
                            let import_targets: BTreeSet<String> = targets.difference(&read_targets).cloned().collect();
                            let by_import = map.entrypoints_reaching(&real, &import_targets);
                            let mut why: BTreeMap<String, Code> = BTreeMap::new();
                            for t in &selected {
                                let code = if test_files.contains(t) {
                                    Code::TestFileChanged
                                } else if by_import.contains(t) {
                                    Code::TestImportsChangedFile
                                } else {
                                    Code::TestReadsChangedFile
                                };
                                why.insert(t.clone(), code);
                            }
                            for t in &always {
                                why.entry(t.clone()).or_insert(Code::UndeclaredFileRead);
                            }
                            if !via_setup && why.len() < real.len() {
                                let sel_list: Vec<String> = why.keys().cloned().collect();
                                slice_reach_files = Some(sel_list.iter().cloned().collect());
                                files = Some(sel_list);
                                file_reasons = Some(why);
                            }
                        } else if !always.is_empty() && !in_scope.is_empty() {
                            reason = Some(Reason::files(Code::UndeclaredFileRead, &in_scope).detail(format!("{} tests read files no `reads` entry names", always.len())));
                            proximity = 60;
                            if always.len() < real.len() {
                                let sel_list: Vec<String> = always.iter().cloned().collect();
                                slice_reach_files = Some(sel_list.iter().cloned().collect());
                                file_reasons = Some(always.iter().map(|t| (t.clone(), Code::UndeclaredFileRead)).collect());
                                files = Some(sel_list);
                            }
                        } else if semantic_skipped_any {
                            no_semantic_change = true;
                        }
                    }
                }
            }
        }

        // Project kind, and mapped checks whose map is incomplete.
        if reason.is_none() && check.kind != Kind::Always && !mapped_complete {
            let mut own: Vec<String> = Vec::new();
            let mut deps: Vec<String> = Vec::new();
            let mut dep_names: BTreeSet<String> = BTreeSet::new();
            let mut semantic_skipped_any = false;
            for (path, owner, exists) in touched {
                let Some(owner) = owner else { continue };
                if c.is_inert(path) || !scope.contains(owner) {
                    continue;
                }
                if check.semantic_hash && *exists && is_code(path) {
                    if let Some(bt) = base_tree {
                        if let (Some(bo), Some(ho)) = (bt.files.get(path), tree.files.get(path)) {
                            if let (Ok(sb), Ok(sh)) = (
                                self.importer.semantic_hash(repo, bt, path, bo),
                                self.importer.semantic_hash(repo, tree, path, ho),
                            ) {
                                if sb == sh {
                                    semantic_skipped_any = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
                if *owner == check.project {
                    own.push(path.clone());
                } else {
                    deps.push(path.clone());
                    dep_names.insert(owner.clone());
                }
            }
            let fell_back = check.kind == Kind::Mapped;
            if !own.is_empty() {
                let code = if fell_back { Code::MapFallback } else { Code::ProjectChanged };
                reason = Some(Reason::files(code, &own));
                proximity = 100;
                min_graph_hops = Some(0);
            } else if !deps.is_empty() {
                min_graph_hops = graph.min_hops(&check.project, &dep_names);
                let names: Vec<String> = dep_names.into_iter().collect();
                let edge = cfg.edges.iter().find(|e| e.from == check.project && names.contains(&e.to));
                reason = Some(match (fell_back, edge) {
                    (true, _) => Reason::files(Code::MapFallback, &deps).detail(names.join(", ")),
                    (false, Some(e)) => Reason::files(Code::DeclaredEdge, &deps).detail(format!("{} -> {}: {}", e.from, e.to, e.why)),
                    (false, None) => Reason::files(Code::DependencyChanged, &deps).detail(names.join(", ")),
                });
                proximity = 50;
            } else if semantic_skipped_any {
                no_semantic_change = true;
            }
        }

        // Fast path: live `Enforce` decisions never read the hash of an unaffected check.
        if self.skip_unaffected_hashes && reason.is_none() && cfg.mode_of(check) == Mode::Enforce {
            return Ok(CheckFacts {
                reason,
                no_semantic_change,
                hash: String::new(),
                slice_hash: None,
                files,
                files_total,
                file_reasons,
                fallbacks,
                proximity,
                min_graph_hops,
                quarantined,
            });
        }

        // Content hash of everything the check reads, composed from precomputed
        // per-tree SHA-256 Merkle digests (`O(|deps|)` per check instead of `O(F)`).
        let mut h = Sha256::new();
        h.update(
            format!(
                "{}\n{id}\n{}\nrunner={}\nneeds={:?}\nenv={tree_env_prefix}\n",
                crate::config::ENGINE,
                check.command,
                check.runner,
                check.needs,
            )
            .as_bytes(),
        );
        h.update(b"shared\0");
        h.update(shared_digest);
        h.update(b"all_rules\0");
        h.update(all_rule_digest);
        h.update(b"unclaimed\0");
        h.update(unclaimed_digest);

        if hash_skip.is_none() && hash_files.is_none() {
            h.update(b"projects\0");
            for proj in &hash_projects {
                if let Some(d) = project_digests.get(proj.as_str()) {
                    h.update(proj.as_bytes());
                    h.update([0]);
                    h.update(d);
                    h.update(b"\n");
                }
            }
        } else {
            h.update(b"mapped\0");
            let mut entries: BTreeMap<&str, &str> = BTreeMap::new();
            for proj in &hash_projects {
                if let Some(list) = by_project.get(proj.as_str()) {
                    for &(p, o) in list {
                        if hash_skip.is_some_and(|s| s.is_match(p.as_str())) {
                            continue;
                        }
                        entries.insert(p.as_str(), o.as_str());
                    }
                }
            }
            if let Some(hf) = &hash_files {
                for p in hf {
                    if let Some(o) = tree.files.get(p) {
                        entries.insert(p.as_str(), o.as_str());
                    }
                }
            }
            for (p, o) in entries {
                h.update(p.as_bytes());
                h.update([0]);
                h.update(o.as_bytes());
                h.update(b"\n");
            }
        }

        if !check.databases.is_empty() {
            h.update(b"dbs\0");
            let dbs: BTreeSet<&str> = check.databases.iter().map(String::as_str).collect();
            for db in dbs {
                if let Some(d) = db_digests.get(db) {
                    h.update(db.as_bytes());
                    h.update([0]);
                    h.update(d);
                    h.update(b"\n");
                }
            }
        }
        if !my_rule_files.is_empty() {
            h.update(b"my_rules\0");
            let mut prev: Option<&str> = None;
            for &(p, o) in my_rule_files {
                if prev == Some(p.as_str()) {
                    continue;
                }
                prev = Some(p.as_str());
                h.update(p.as_bytes());
                h.update([0]);
                h.update(o.as_bytes());
                h.update(b"\n");
            }
        }
        if !my_input_files.is_empty() {
            h.update(b"my_inputs\0");
            for &(p, o) in my_input_files {
                h.update(p.as_bytes());
                h.update([0]);
                h.update(o.as_bytes());
                h.update(b"\n");
            }
        }
        let full_hash = format!("{:x}", h.finalize());

        // Soundness fix: distinct `slice_hash` for partial mapped slices so a partial
        // slice pass can hit the ledger on re-runs of the SAME slice without ever
        // poisoning `full_hash` for a full-suite run or release PR!
        let slice_hash = slice_reach_files.map(|sel| {
            let mut sh = Sha256::new();
            sh.update(b"slice\0");
            sh.update(full_hash.as_bytes());
            sh.update(b"\0");
            for f in sel {
                sh.update(f.as_bytes());
                sh.update(b"\n");
            }
            format!("{:x}", sh.finalize())
        });

        Ok(CheckFacts {
            reason,
            no_semantic_change,
            hash: full_hash,
            slice_hash,
            files,
            files_total,
            file_reasons,
            fallbacks,
            proximity,
            min_graph_hops,
            quarantined,
        })
    }
}

/// SHA-256 digest of a pre-sorted `(path, oid)` slice.
fn digest_entries(entries: &[(&String, &String)]) -> [u8; 32] {
    let mut h = Sha256::new();
    for &(p, o) in entries {
        h.update(p.as_bytes());
        h.update([0]);
        h.update(o.as_bytes());
        h.update(b"\n");
    }
    h.finalize().into()
}

/// Deterministic FNV-1a 64-bit hash for reproducible exploration audits.
fn fnv64(a: &str, b: &str) -> u64 {
    let f = |h: u64, s: &str| s.bytes().fold(h, |h, x| (h ^ x as u64).wrapping_mul(0x100000001b3));
    f(f(0xcbf29ce484222325, a) ^ 0xff, b)
}

/// Compute effective shard count for a mapped slice: never collapse a 95%-full
/// 6-shard suite down to 1 shard, while avoiding wasteful runners on tiny slices.
fn effective_shards(cfg: &Config, check: &Check, selected: Option<&Vec<String>>, est_seconds: u64) -> u32 {
    if check.shards <= 1 {
        return 1;
    }
    let Some(sel) = selected else {
        return check.shards;
    };
    if sel.len() <= 1 {
        return 1;
    }
    let billing_unit = cfg.runners.get(&check.runner).map(|r| r.billing_unit_seconds).unwrap_or(60).max(1);
    let target_per_shard = (check.estimate_seconds / check.shards as u64).max(billing_unit);
    let needed = est_seconds.div_ceil(target_per_shard).max(1) as u32;
    needed.min(check.shards).min(sel.len() as u32)
}

/// The pure decision. Nothing here reads the world.
pub fn decide(
    cfg: &Config,
    facts: &Facts,
    tier: Tier,
    event: &str,
    lookups: &BTreeMap<String, Lookup>,
    history: &BTreeMap<String, Hist>,
    evidence: Option<&crate::risk::Evidence>,
) -> Result<Record> {
    if tier == Tier::Deploy {
        bail!("the deploy tier (build and roll out the change set) is v1; v0 decides local, push, ready, main and release");
    }
    let mut run: Vec<RunItem> = Vec::new();
    let mut skipped: Vec<SkipItem> = Vec::new();
    let mut fallbacks: Vec<Fallback> = Vec::new();
    let mut deferred: Vec<(u32, RunItem)> = Vec::new();
    let mut used_lookups = BTreeMap::new();
    let mut used_history = BTreeMap::new();
    // Compute DiffSummary once per decision instead of per deferred check!
    let diff_summary = crate::predict::summarize(facts.changed.iter().map(|c| c.path.clone()));
    let affected_checks_count = facts.checks.values().filter(|f| f.reason.is_some()).count() as u32;

    for (id, check) in &cfg.checks {
        let f = &facts.checks[id];
        fallbacks.extend(f.fallbacks.iter().cloned());
        let hist = history.get(id).copied();
        if let Some(h) = hist {
            used_history.insert(id.clone(), h);
        }
        // Check ledger lookup against full hash OR (for partial slices) slice_hash.
        let expected_hash = f.slice_hash.as_deref().unwrap_or(f.hash.as_str());
        let lookup = lookups.get(id).filter(|l| l.hash == f.hash || l.hash == expected_hash);
        if let Some(l) = lookup {
            used_lookups.insert(id.clone(), l.clone());
        }
        let shadow = cfg.mode_of(check) == Mode::Shadow;

        // Layer 1 verdict: required, or a reason it is safe to skip.
        let verdict: std::result::Result<Reason, Reason> = match (&f.reason, lookup.and_then(|l| l.hit.as_deref())) {
            (None, _) if f.no_semantic_change => Err(Reason::new(Code::NoSemanticChange)),
            (None, _) => Err(Reason::new(Code::NotAffected)),
            (Some(_), Some(source)) => {
                let mut r = Reason::new(if source == "cache" { Code::CacheHit } else { Code::LedgerHit });
                r.hash = Some(lookup.map(|l| l.hash.clone()).unwrap_or_else(|| expected_hash.to_string()));
                Err(r)
            }
            (Some(r), None) => Ok(r.clone()),
        };
        let (layer, reason, would_skip) = match verdict {
            Ok(r) => (Layer::Required, r, None),
            Err(skip) if shadow => (Layer::Shadow, Reason::new(Code::ShadowMode), Some(skip)),
            Err(skip) => {
                skipped.push(SkipItem { check: id.clone(), reason: skip });
                continue;
            }
        };
        let total = hist.map(|h| h.p50_seconds).filter(|s| *s > 0).unwrap_or(check.estimate_seconds);
        let est_seconds = match (&f.files, f.files_total) {
            (Some(sel), Some(t)) if t > 0 && layer == Layer::Required => (total * sel.len() as u64).div_ceil(t as u64).max(1),
            _ => total,
        };
        let selected = if layer == Layer::Required { f.files.clone() } else { None };
        let shards = effective_shards(cfg, check, selected.as_ref(), est_seconds);
        let slice_hash = if selected.is_some() { f.slice_hash.clone() } else { None };
        let item = RunItem {
            check: id.clone(),
            place: if tier == Tier::Local { "local".into() } else { "ci".into() },
            runner: check.runner.clone(),
            shards,
            layer,
            reason,
            base_reason: None,
            hash: f.hash.clone(),
            slice_hash,
            files_total: selected.as_ref().and(f.files_total),
            file_reasons: selected.as_ref().and(f.file_reasons.clone()),
            files: selected,
            would_skip,
            quarantined: f.quarantined.clone(),
            est_seconds,
            flaky: crate::predict::flaky_if_fails(cfg, id, f),
        };
        // Tier policy: a check is required from its `from` tier onward.
        // Shadow mode runs everything as today (`docs/DESIGN.md:529`), never deferring shadow checks.
        if tier < check.from && item.layer != Layer::Shadow {
            let score = crate::predict::rank_score_with_diff(
                cfg,
                &diff_summary,
                affected_checks_count,
                id,
                hist,
                f,
                evidence,
                billed_seconds(cfg, &item),
            );
            deferred.push((score, item));
        } else {
            run.push(item);
        }
    }

    // Layer 2: reorder and pull forward. It can add work, never remove it.
    let cost_fn = |i: &RunItem| billed_seconds(cfg, i).max(1);
    deferred.sort_by(|a, b| {
        (b.0 as u64 * cost_fn(&a.1))
            .cmp(&(a.0 as u64 * cost_fn(&b.1)))
            .then(cost_fn(&a.1).cmp(&cost_fn(&b.1)))
            .then(a.1.check.cmp(&b.1.check))
    });

    // With a calibrated schema-2 model, use the **submodular ChangeRecall expected-cost rule**:
    // catching >= 1 failure on a broken push stops the developer before ready, so each
    // additional check's marginal catch probability is discounted by `prod(1 - p_s)` of
    // already-selected deferred checks on this push. (For 1 check, reduces identically to
    // `score * late > cost * 1000`.)
    let late = if tier == Tier::Push {
        cfg.model.as_deref().and_then(|m| m.late_cost_seconds(cfg.ranking.late_cost_minutes))
    } else {
        None
    };
    let mut budget = if tier == Tier::Push { cfg.ranking.push_budget } else { 0 };
    let mut seconds_left = cfg.ranking.push_minutes.map(|m| m * 60);
    // Remaining probability that NO pulled check so far catches a failure (in millionths, 1_000_000 = 1.0).
    let mut uncaught_ppm: u64 = 1_000_000;

    for (score, mut item) in deferred {
        let cost = billed_seconds(cfg, &item);
        let fits = seconds_left.is_none_or(|s| cost <= s);
        let (wanted, is_explore) = match late {
            Some(late) => {
                // Marginal probability = (score / 1000) * (uncaught_ppm / 1_000_000)
                // Wanted iff score * uncaught_ppm * late > cost * 1_000_000_000
                let lhs = (score as u128) * (uncaught_ppm as u128) * (late as u128);
                let rhs = (cost as u128) * 1_000_000_000u128;
                if lhs > rhs {
                    (true, false)
                } else if tier == Tier::Push && cfg.ranking.explore_permille > 0 && (fnv64(&facts.head, &item.check) % 1000) < cfg.ranking.explore_permille as u64 {
                    (true, true)
                } else {
                    (false, false)
                }
            }
            None => {
                if budget > 0 && score >= cfg.ranking.min_score * 10 {
                    (true, false)
                } else if tier == Tier::Push && cfg.ranking.explore_permille > 0 && (fnv64(&facts.head, &item.check) % 1000) < cfg.ranking.explore_permille as u64 {
                    (true, true)
                } else {
                    (false, false)
                }
            }
        };
        if wanted && fits && item.layer == Layer::Required {
            if !is_explore {
                budget = budget.saturating_sub(1);
                // Update remaining uncaught probability: uncaught *= (1 - score/1000)
                let p_miss = 1000u64.saturating_sub(score.min(1000) as u64);
                uncaught_ppm = uncaught_ppm * p_miss / 1000;
            }
            seconds_left = seconds_left.map(|s| s - cost);
            item.base_reason = Some(item.reason.code);
            item.layer = Layer::Ranked;
            let mut r = Reason::new(if is_explore { Code::ExploreAudit } else { Code::RankedHighRisk });
            if !is_explore {
                r.score = Some(score as f64 / 1000.0);
            }
            r.files = item.reason.files.clone();
            item.reason = r;
            run.push(item);
        } else {
            let mut r = Reason::new(Code::DeferredToTier);
            r.tier = Some(cfg.checks[&item.check].from);
            skipped.push(SkipItem { check: item.check, reason: r });
        }
    }
    run.sort_by(|a, b| a.check.cmp(&b.check));
    skipped.sort_by(|a, b| a.check.cmp(&b.check));

    let estimate = estimate(cfg, &run);
    Ok(Record {
        schema: 1,
        policy: cfg.policy_hash(),
        model: cfg.model.as_ref().map(|m| m.hash.clone()),
        inputs: Inputs {
            base: facts.base.clone(),
            head: facts.head.clone(),
            merge_base: facts.merge_base.clone(),
            tree: facts.tree.clone(),
            tier,
            event: event.to_string(),
            changed_files: facts.changed.len(),
            lookups: used_lookups,
            history: used_history,
            evidence: evidence.cloned(),
        },
        run,
        skipped,
        fallbacks,
        estimate,
    })
}

/// Billed seconds of one run item: each shard bills its own rounded units.
pub fn billed_seconds(cfg: &Config, item: &RunItem) -> u64 {
    let unit = cfg.runners.get(&item.runner).map(|r| r.billing_unit_seconds).unwrap_or(60).max(1);
    let per_shard = item.est_seconds.div_ceil(item.shards.max(1) as u64).max(1);
    per_shard.div_ceil(unit) * unit * item.shards.max(1) as u64
}

fn estimate(cfg: &Config, run: &[RunItem]) -> Estimate {
    let mut billed = 0u64;
    let mut wall = 0u64;
    let mut usd = 0.0f64;
    for item in run {
        let runner = cfg.runners.get(&item.runner);
        let rate = runner.map(|r| r.usd_per_minute).unwrap_or(0.006);
        let per_shard = item.est_seconds.div_ceil(item.shards.max(1) as u64).max(1);
        let b = billed_seconds(cfg, item);
        billed += b;
        wall = wall.max(per_shard);
        usd += (b as f64 / 60.0) * rate;
    }
    Estimate { runner_minutes: billed.div_ceil(60), wall_seconds: wall, usd: (usd * 1000.0).round() / 1000.0 }
}

/// Extract Go toolchain directives (`go ...` and `toolchain ...`) from a root
/// `go.mod` or `go.work` file, stripping comments and normalizing whitespace.
/// Dependency (`require`/`replace`/`use`) edits do not change the output.
pub fn extract_go_toolchain(text: &str) -> String {
    let mut out = Vec::new();
    for raw in text.lines() {
        let no_comment = raw.split("//").next().unwrap_or(raw).trim();
        if no_comment.is_empty() {
            continue;
        }
        let mut parts = no_comment.split_whitespace();
        let Some(kw) = parts.next() else { continue };
        if kw == "go" || kw == "toolchain" {
            let rest: Vec<&str> = parts.collect();
            if !rest.is_empty() {
                out.push(format!("{kw} {}", rest.join(" ")));
            }
        }
    }
    out.join(";")
}

/// Extract `FROM` directives (case-insensitively) from a root `Dockerfile`,
/// stripping comments and normalizing whitespace. Edits to `RUN`/`COPY` or
/// comments do not change the output.
pub fn extract_dockerfile_from(text: &str) -> String {
    let mut out = Vec::new();
    for raw in text.lines() {
        let no_comment = raw.split('#').next().unwrap_or(raw).trim();
        if no_comment.is_empty() {
            continue;
        }
        let mut parts = no_comment.split_whitespace();
        let Some(kw) = parts.next() else { continue };
        if kw.eq_ignore_ascii_case("FROM") {
            let rest: Vec<&str> = parts.collect();
            if !rest.is_empty() {
                out.push(format!("FROM {}", rest.join(" ")));
            }
        }
    }
    out.join(";")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_go_toolchain_catches_go_and_toolchain_ignores_deps_and_comments() {
        let base = r#"
module example.com/app

// go 1.20
go 1.22 // minimum version

toolchain   go1.22.5 // pinned

require (
    github.com/pkg/errors v0.9.1
    go.uber.org/zap v1.27.0
)
"#;
        let dep_changed = r#"
module example.com/app

// updated comment about go 1.24
go   1.22

toolchain go1.22.5

require (
    github.com/pkg/errors v0.9.2
    github.com/stretchr/testify v1.9.0
)
"#;
        let go_bumped = base.replace("go 1.22", "go 1.23");
        let toolchain_bumped = base.replace("go1.22.5", "go1.22.6");

        assert_eq!(extract_go_toolchain(base), "go 1.22;toolchain go1.22.5");
        assert_eq!(extract_go_toolchain(base), extract_go_toolchain(dep_changed));
        assert_ne!(extract_go_toolchain(base), extract_go_toolchain(&go_bumped));
        assert_ne!(extract_go_toolchain(base), extract_go_toolchain(&toolchain_bumped));
        assert_eq!(extract_go_toolchain("module example.com/only\nrequire foo v1.0.0\n"), "");
    }

    #[test]
    fn extract_dockerfile_from_catches_from_ignores_run_copy_and_comments() {
        let base = r#"
# FROM node:18-alpine
FROM node:20-alpine AS builder
WORKDIR /app
COPY package.json .
RUN npm ci

from   debian:bookworm-slim   AS   runtime # runtime image
COPY --from=builder /app/dist /app/dist
RUN echo "hello"
"#;
        let body_changed = r#"
# another comment
FROM   node:20-alpine   AS   builder
WORKDIR /srv
COPY . .
RUN npm ci && npm run build

FROM debian:bookworm-slim AS runtime
RUN echo "changed"
"#;
        let base_bumped = base.replace("node:20-alpine", "node:22-alpine");

        assert_eq!(
            extract_dockerfile_from(base),
            "FROM node:20-alpine AS builder;FROM debian:bookworm-slim AS runtime"
        );
        assert_eq!(extract_dockerfile_from(base), extract_dockerfile_from(body_changed));
        assert_ne!(extract_dockerfile_from(base), extract_dockerfile_from(&base_bumped));
        assert_eq!(extract_dockerfile_from("# comment only\nRUN echo hi\nCOPY a b\n"), "");
    }
}

