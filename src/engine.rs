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
use crate::graph::Graph;
use crate::imports::{is_code, Importer};
use crate::record::*;
use anyhow::{bail, Result};
use globset::GlobSet;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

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
    pub hash: String,
    pub files: Option<Vec<String>>,
    pub files_total: Option<usize>,
    /// With `files`: why each was selected.
    pub file_reasons: Option<BTreeMap<String, Code>>,
    pub fallbacks: Vec<Fallback>,
    /// 0-100: how close the change is to the check's own code.
    pub proximity: u32,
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

pub struct Engine {
    pub importer: Importer,
    /// Accept a check whose project is missing from the tree (replay of old commits).
    pub lenient: bool,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

struct Compiled {
    global: GlobSet,
    rules: Vec<(GlobSet, Vec<String>, String)>,
    databases: BTreeMap<String, GlobSet>,
    implicit: GlobSet,
}

impl Engine {
    pub fn new() -> Engine {
        Engine { importer: Importer::new(), lenient: false }
    }

    /// `base` and `head` are any tree-ish. `diff_base` is the tree the change is
    /// measured from (the merge base for a pull request).
    pub fn facts(&mut self, repo: &Repo, cfg: &Config, base: &str, head: &str, diff_base: &str) -> Result<Facts> {
        let tree = repo.tree(head)?;
        let changed = repo.diff(diff_base, head)?;
        let graph = Graph::build(repo, &tree, cfg)?;
        let c = Compiled {
            global: globset(&cfg.global_invalidators)?,
            rules: cfg
                .rules
                .iter()
                .map(|r| Ok((globset(&r.paths)?, r.run.clone(), r.why.clone())))
                .collect::<Result<_>>()?,
            databases: cfg.databases.iter().map(|(k, v)| Ok((k.clone(), globset(v)?))).collect::<Result<_>>()?,
            implicit: globset(&IMPLICIT_ENTRYPOINTS.map(String::from))?,
        };
        for check in cfg.checks.values() {
            if !self.lenient && !check.project.is_empty() && !graph.projects.contains_key(&check.project) {
                bail!("check names project '{}', which is not in the graph at {head}", check.project);
            }
        }
        let check_inputs: BTreeMap<&String, GlobSet> =
            cfg.checks.iter().map(|(id, ch)| Ok((id, globset(&ch.inputs)?))).collect::<Result<_>>()?;

        // Classify every touched path once.
        let mut global: Vec<String> = Vec::new();
        let mut unclaimed: Vec<String> = Vec::new();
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
                if c.global.is_match(&path) {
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
                claimed |= owner.is_some() || check_inputs.values().any(|s| s.is_match(&path));
                if !claimed {
                    unclaimed.push(path.clone());
                }
                touched.push((path, owner, exists));
            }
        }
        // A file a `none` rule claims is inert: it selects nothing and is not hashed.
        let inert: Vec<&GlobSet> = c.rules.iter().filter(|(_, run, _)| run.iter().all(|r| r == "none")).map(|(s, _, _)| s).collect();
        // gate's own state (.gate/) is recorded in the decision, never an input to a check.
        let is_inert = |p: &str| (p.starts_with(".gate/") || inert.iter().any(|s| s.is_match(p))) && !c.global.is_match(p);
        unclaimed.retain(|p| !is_inert(p));

        let mut by_project: BTreeMap<&str, Vec<(&String, &String)>> = BTreeMap::new();
        let mut shared: Vec<(&String, &String)> = Vec::new();
        for (path, oid) in &tree.files {
            if is_inert(path) {
                continue;
            }
            if c.global.is_match(path) {
                shared.push((path, oid));
            }
            if let Some(owner) = graph.owner(path) {
                by_project.entry(owner).or_default().push((path, oid));
            }
        }

        let mut checks = BTreeMap::new();
        for (id, check) in &cfg.checks {
            let f = self.check_facts(repo, cfg, &tree, &graph, &c, id, check, &check_inputs[id], &global, &unclaimed, &rule_hits, &db_hits, &touched, &is_inert, &by_project, &shared)?;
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

    #[allow(clippy::too_many_arguments)]
    fn check_facts(
        &mut self,
        repo: &Repo,
        cfg: &Config,
        tree: &Tree,
        graph: &Graph,
        c: &Compiled,
        id: &str,
        check: &Check,
        inputs: &GlobSet,
        global: &[String],
        unclaimed: &[String],
        rule_hits: &[(usize, String)],
        db_hits: &BTreeMap<String, Vec<String>>,
        touched: &[(String, Option<String>, bool)],
        is_inert: &dyn Fn(&str) -> bool,
        by_project: &BTreeMap<&str, Vec<(&String, &String)>>,
        shared: &[(&String, &String)],
    ) -> Result<CheckFacts> {
        let mut scope: BTreeSet<String> = if check.project.is_empty() { BTreeSet::new() } else { graph.closure(&check.project) };
        for p in &check.also_projects {
            scope.extend(graph.closure(p));
        }
        let mut fallbacks = Vec::new();
        let mut reason: Option<Reason> = None;
        let mut proximity = 0;
        let mut files = None;
        let mut files_total = None;
        let mut file_reasons: Option<BTreeMap<String, Code>> = None;

        // The hashed input set: project kind hashes the whole scope; a mapped
        // check with a complete map hashes only what its tests can reach.
        let mut hash_projects: BTreeSet<String> = scope.clone();
        let mut hash_files: Option<BTreeSet<String>> = None;
        let mut hash_skip: Option<GlobSet> = None;

        if !global.is_empty() {
            reason = Some(Reason::files(Code::GlobalInvalidator, global));
            proximity = 20;
        } else if !unclaimed.is_empty() {
            reason = Some(Reason::files(Code::UnclaimedFile, unclaimed));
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
        if reason.is_none() {
            let hit: Vec<String> = touched.iter().filter(|(p, _, _)| inputs.is_match(p)).map(|(p, _, _)| p.clone()).collect();
            if !hit.is_empty() {
                reason = Some(Reason::files(Code::DeclaredInputChanged, &hit));
                proximity = 80;
            }
        }
        if reason.is_none() && check.kind == Kind::Always {
            reason = Some(Reason::new(Code::Always));
        }

        // Mapped checks: build the map even when another rule already selected
        // the check, because the hash depends on it.
        let mut mapped_complete = false;
        if check.kind == Kind::Mapped {
            let own_root = format!("{}/", graph.projects.get(&check.project).map(|p| p.root.as_str()).unwrap_or("\u{0}"));
            let entry_set = globset(&check.entrypoints)?;
            let unaffected = globset(&check.unaffected_by)?;
            let real: Vec<String> = tree.files.keys().filter(|p| entry_set.is_match(p.as_str())).cloned().collect();
            let implicit: Vec<String> = tree
                .files
                .keys()
                .filter(|p| p.starts_with(&own_root) && is_code(p) && c.implicit.is_match(p.as_str()) && !entry_set.is_match(p.as_str()))
                .cloned()
                .collect();
            if real.is_empty() {
                fallbacks.push(Fallback { check: id.to_string(), code: "NO_ENTRYPOINTS".into(), examples: check.entrypoints.iter().take(3).cloned().collect(), count: 0 });
            } else {
                let mut all = real.clone();
                all.extend(implicit.iter().cloned());
                let opts = crate::imports::MapOptions::for_check(cfg, check)?;
                let map = self.importer.map(repo, tree, graph, &opts, &all)?;
                if !map.unresolved.is_empty() {
                    fallbacks.push(Fallback { check: id.to_string(), code: "UNRESOLVED_IMPORT".into(), examples: map.unresolved.iter().take(3).cloned().collect(), count: map.unresolved.len() });
                }
                if !map.dynamic.is_empty() {
                    fallbacks.push(Fallback { check: id.to_string(), code: "DYNAMIC_IMPORT".into(), examples: map.dynamic.iter().take(3).cloned().collect(), count: map.dynamic.len() });
                }
                if fallbacks.is_empty() {
                    mapped_complete = true;
                    files_total = Some(real.len());
                    // Projects the tests load as whole packages, with what those need.
                    let mut pkg_scope: BTreeMap<String, String> = BTreeMap::new();
                    for pkg in &map.packages {
                        for p in graph.closure(pkg) {
                            pkg_scope.entry(p).or_insert_with(|| pkg.clone());
                        }
                    }
                    // Non-code files count wherever the tests' own code lives.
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
                    hash_skip = Some(unaffected.clone());
                    // Tests that read files nobody declared may read anything in
                    // the scope a project check reads: so do their hash and selection.
                    let undeclared: BTreeSet<String> = map.undeclared_reads.iter().cloned().collect();
                    let always: BTreeSet<String> = if undeclared.is_empty() {
                        BTreeSet::new()
                    } else if !map.entrypoints_reaching(&implicit, &undeclared).is_empty() {
                        real.iter().cloned().collect()
                    } else {
                        map.entrypoints_reaching(&real, &undeclared)
                    };
                    if !always.is_empty() {
                        fallbacks.push(Fallback { check: id.to_string(), code: "UNDECLARED_READ".into(), examples: map.undeclared_reads.iter().take(3).cloned().collect(), count: map.undeclared_reads.len() });
                        hash_projects.extend(scope.iter().cloned());
                    }
                    let mut hf: BTreeSet<String> = map.files.union(&map.read).cloned().collect();
                    for p in &data_scope {
                        if let Some(list) = by_project.get(p.as_str()) {
                            hf.extend(list.iter().filter(|(path, _)| !is_code(path) && !unaffected.is_match(path.as_str())).map(|(path, _)| (*path).clone()));
                        }
                    }
                    hash_files = Some(hf);

                    if reason.is_none() {
                        let mut targets: BTreeSet<String> = BTreeSet::new();
                        let mut test_files: Vec<String> = Vec::new();
                        let mut imported: Vec<String> = Vec::new();
                        let mut unmapped: Vec<String> = Vec::new();
                        for (path, owner, exists) in touched {
                            if is_inert(path) || unaffected.is_match(path) {
                                continue;
                            }
                            let owner = owner.as_deref().unwrap_or("");
                            if map.files.contains(path) || map.read.contains(path) {
                                targets.insert(path.clone());
                                if entry_set.is_match(path) {
                                    test_files.push(path.clone());
                                } else {
                                    imported.push(path.clone());
                                }
                            } else if let Some(pkg) = pkg_scope.get(owner) {
                                targets.insert(format!("pkg:{pkg}"));
                                imported.push(path.clone());
                            } else if data_scope.contains(owner) && (!is_code(path) || (!*exists && entry_set.is_match(path))) {
                                unmapped.push(path.clone());
                            }
                        }
                        // What a project check would see: a touched file in the scope.
                        let in_scope: Vec<String> = touched
                            .iter()
                            .filter(|(p, o, _)| !is_inert(p) && !unaffected.is_match(p) && o.as_deref().is_some_and(|o| scope.contains(o) || data_scope.contains(o)))
                            .map(|(p, _, _)| p.clone())
                            .collect();
                        if !unmapped.is_empty() {
                            reason = Some(Reason::files(Code::UnmappedFileInScope, &unmapped));
                            proximity = 60;
                        } else if !targets.is_empty() {
                            let selected = map.entrypoints_reaching(&real, &targets);
                            let via_setup = !map.entrypoints_reaching(&implicit, &targets).is_empty();
                            if !imported.is_empty() {
                                reason = Some(Reason::files(Code::TestImportsChangedFile, &imported));
                            } else {
                                reason = Some(Reason::files(Code::TestFileChanged, &test_files));
                            }
                            proximity = 100;
                            let read_targets: BTreeSet<String> = targets.iter().filter(|t| map.read.contains(*t)).cloned().collect();
                            let by_import = map.entrypoints_reaching(&real, &targets.difference(&read_targets).cloned().collect());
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
                                files = Some(why.keys().cloned().collect());
                                file_reasons = Some(why);
                            }
                        } else if !always.is_empty() && !in_scope.is_empty() {
                            reason = Some(Reason::files(Code::UndeclaredFileRead, &in_scope).detail(format!("{} tests read files no `reads` entry names", always.len())));
                            proximity = 60;
                            if always.len() < real.len() {
                                file_reasons = Some(always.iter().map(|t| (t.clone(), Code::UndeclaredFileRead)).collect());
                                files = Some(always.into_iter().collect());
                            }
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
            for (path, owner, _) in touched {
                let Some(owner) = owner else { continue };
                if is_inert(path) || !scope.contains(owner) {
                    continue;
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
            } else if !deps.is_empty() {
                let names: Vec<String> = dep_names.into_iter().collect();
                let edge = cfg.edges.iter().find(|e| e.from == check.project && names.contains(&e.to));
                reason = Some(match (fell_back, edge) {
                    (true, _) => Reason::files(Code::MapFallback, &deps).detail(names.join(", ")),
                    (false, Some(e)) => Reason::files(Code::DeclaredEdge, &deps).detail(format!("{} -> {}: {}", e.from, e.to, e.why)),
                    (false, None) => Reason::files(Code::DependencyChanged, &deps).detail(names.join(", ")),
                });
                proximity = 50;
            }
        }

        // Content hash of everything the check reads.
        let mut h = Sha256::new();
        h.update(format!("{}\n{id}\n{}\n", crate::config::ENGINE, check.command).as_bytes());
        let mut entries: BTreeMap<&str, &str> = BTreeMap::new();
        for (p, o) in shared {
            entries.insert(p.as_str(), o.as_str());
        }
        for proj in &hash_projects {
            if let Some(list) = by_project.get(proj.as_str()) {
                for (p, o) in list {
                    // What cannot select the check must not change its hash either,
                    // or a docs edit would discard a pass the ledger already holds.
                    if hash_skip.as_ref().is_some_and(|s| s.is_match(p.as_str())) {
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
        let db_sets: Vec<&GlobSet> = check.databases.iter().filter_map(|d| c.databases.get(d)).collect();
        let rule_sets: Vec<&GlobSet> = c.rules.iter().filter(|(_, run, _)| run.iter().any(|r| r == "all" || r == id)).map(|(s, _, _)| s).collect();
        if !check.inputs.is_empty() || !db_sets.is_empty() || !rule_sets.is_empty() {
            for (p, o) in &tree.files {
                if inputs.is_match(p.as_str()) || db_sets.iter().any(|s| s.is_match(p.as_str())) || rule_sets.iter().any(|s| s.is_match(p.as_str())) {
                    entries.insert(p.as_str(), o.as_str());
                }
            }
        }
        // A file nothing claims selects every check; it must also change every
        // hash, or a ledger hit would skip what the fail-open rule just selected.
        for p in unclaimed {
            entries.insert(p.as_str(), tree.files.get(p).map(String::as_str).unwrap_or("deleted"));
        }
        for (p, o) in entries {
            h.update(p.as_bytes());
            h.update([0]);
            h.update(o.as_bytes());
            h.update(b"\n");
        }
        Ok(CheckFacts { reason, hash: format!("{:x}", h.finalize()), files, files_total, file_reasons, fallbacks, proximity })
    }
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

    for (id, check) in &cfg.checks {
        let f = &facts.checks[id];
        fallbacks.extend(f.fallbacks.iter().cloned());
        let hist = history.get(id).copied();
        if let Some(h) = hist {
            used_history.insert(id.clone(), h);
        }
        let lookup = lookups.get(id).filter(|l| l.hash == f.hash);
        if let Some(l) = lookup {
            used_lookups.insert(id.clone(), l.clone());
        }
        let shadow = cfg.mode_of(check) == Mode::Shadow;

        // Layer 1 verdict: required, or a reason it is safe to skip.
        let verdict: std::result::Result<Reason, Reason> = match (&f.reason, lookup.and_then(|l| l.hit.as_deref())) {
            (None, _) => Err(Reason::new(Code::NotAffected)),
            (Some(_), Some(source)) => {
                let mut r = Reason::new(if source == "cache" { Code::CacheHit } else { Code::LedgerHit });
                r.hash = Some(f.hash.clone());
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
        let item = RunItem {
            check: id.clone(),
            place: if tier == Tier::Local { "local".into() } else { "ci".into() },
            runner: check.runner.clone(),
            shards: if selected.is_some() { 1 } else { check.shards },
            layer,
            reason,
            hash: f.hash.clone(),
            files_total: selected.as_ref().and(f.files_total),
            file_reasons: selected.as_ref().and(f.file_reasons.clone()),
            files: selected,
            would_skip,
            est_seconds,
            flaky: crate::predict::flaky_if_fails(cfg, id, f),
        };
        // Tier policy: a check is required from its `from` tier onward.
        if tier < check.from {
            let score = crate::predict::rank_score(cfg, facts, id, hist, f, evidence, billed_seconds(cfg, &item));
            deferred.push((score, item));
        } else {
            run.push(item);
        }
    }

    // Layer 2: reorder and pull forward. It can add work, never remove it.
    // Highest score per estimated runner minute first, so a minute budget buys
    // the most expected failures; then the cheaper check, then the id.
    let cost = |i: &RunItem| billed_seconds(cfg, i).max(1);
    deferred.sort_by(|a, b| (b.0 as u64 * cost(&a.1)).cmp(&(a.0 as u64 * cost(&b.1))).then(cost(&a.1).cmp(&cost(&b.1))).then(a.1.check.cmp(&b.1.check)));
    // With a calibrated model, the expected-cost rule: pull a check forward when
    // P(it fails) x the cost of finding that only at ready exceeds what
    // running it now bills. `pushMinutes` stays a hard cap; the count budget
    // and `minScore` belong to the budget rule.
    let late = if tier == Tier::Push { cfg.model.as_deref().and_then(|m| m.late_cost_seconds(cfg.ranking.late_cost_minutes)) } else { None };
    let mut budget = if tier == Tier::Push { cfg.ranking.push_budget } else { 0 };
    let mut seconds_left = cfg.ranking.push_minutes.map(|m| m * 60);
    for (score, mut item) in deferred {
        let cost = billed_seconds(cfg, &item);
        let fits = seconds_left.is_none_or(|s| cost <= s);
        let wanted = match late {
            Some(late) => score as u64 * late > cost * 1000,
            None => budget > 0 && score >= cfg.ranking.min_score * 10,
        };
        if wanted && fits && item.layer == Layer::Required {
            budget = budget.saturating_sub(1);
            seconds_left = seconds_left.map(|s| s - cost);
            item.layer = Layer::Ranked;
            let mut r = Reason::new(Code::RankedHighRisk);
            r.score = Some(score as f64 / 1000.0);
            r.files = item.reason.files.clone();
            item.reason = r;
            run.push(item);
        } else {
            let mut r = Reason::new(Code::DeferredToTier);
            r.tier = Some(cfg.checks[&item.check].from.min(Tier::Ready));
            skipped.push(SkipItem { check: item.check, reason: r });
        }
    }
    run.sort_by(|a, b| a.check.cmp(&b.check));
    skipped.sort_by(|a, b| a.check.cmp(&b.check));

    let mut total_billed = 0u64;
    let mut wall = 0u64;
    let mut usd = 0f64;
    for item in &run {
        let billed = billed_seconds(cfg, item);
        let price = cfg.runners.get(&item.runner).map(|r| r.usd_per_minute).unwrap_or(0.0);
        total_billed += billed;
        usd += billed as f64 / 60.0 * price;
        wall = wall.max(item.est_seconds.div_ceil(item.shards as u64));
    }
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
        estimate: Estimate { runner_minutes: total_billed.div_ceil(60), wall_seconds: wall, usd: (usd * 100.0).round() / 100.0 },
    })
}

/// Estimated runner seconds an item bills: each shard rounded up to the runner's billing unit.
pub fn billed_seconds(cfg: &Config, item: &RunItem) -> u64 {
    let unit = cfg.runners.get(&item.runner).map(|r| r.billing_unit_seconds.max(1)).unwrap_or(60);
    item.est_seconds.div_ceil(item.shards as u64).div_ceil(unit) * unit * item.shards as u64
}

/// Hashes of every check, for the lookups a gather step has to make.
pub fn hashes(facts: &Facts) -> BTreeMap<String, String> {
    facts.checks.iter().map(|(k, v)| (k.clone(), v.hash.clone())).collect()
}
