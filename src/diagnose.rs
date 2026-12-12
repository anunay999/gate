//! `gate diagnose`: what is broken, flaky, slow or imprecise, each with the
//! evidence and the smallest fix. Written for an agent to act on: every
//! finding names a file, a test or a config field.

use crate::config::{Check, Config, Kind, Tier};
use crate::git::{Repo, Tree};
use crate::imports::{Importer, MapOptions, SharedParseCache, TestMap};
use crate::learn;
use crate::record::Hist;
use crate::replay::Report;
use crate::shard::Timings;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

/// A test file this slow, taking this share of its suite, limits how evenly shards can be packed.
const SLOW_FILE_MS: u64 = 10_000;
const SLOW_FILE_SHARE: f64 = 0.25;
/// A single test this slow is worth naming.
const SLOW_CASE_SECONDS: f64 = 10.0;
/// Past this median, an unsharded check should be split.
const SPLIT_SECONDS: u64 = 600;
const SHARD_TARGET_SECONDS: u64 = 300;
/// Where a check belongs by how long it takes: on the developer's machine,
/// on every push, or only once the change is ready.
const LOCAL_SECONDS: u64 = 60;
const PUSH_SECONDS: u64 = 180;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FindingKind {
    Broken,
    Flaky,
    Slow,
    Imprecise,
    /// A check that should exist, or one placed at the wrong stage.
    Structure,
}

/// Finding category filter for `gate diagnose --fail-on`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailOn {
    Broken,
    Flaky,
    Slow,
    Imprecise,
    Structure,
    Any,
}

impl FailOn {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "broken" => Ok(FailOn::Broken),
            "flaky" => Ok(FailOn::Flaky),
            "slow" => Ok(FailOn::Slow),
            "imprecise" => Ok(FailOn::Imprecise),
            "structure" => Ok(FailOn::Structure),
            "any" => Ok(FailOn::Any),
            _ => bail!("unknown --fail-on value '{s}' (expected broken, flaky, slow, imprecise, structure, or any)"),
        }
    }

    pub fn matches(self, kind: FindingKind) -> bool {
        match self {
            FailOn::Any => true,
            FailOn::Broken => kind == FindingKind::Broken,
            FailOn::Flaky => kind == FindingKind::Flaky,
            FailOn::Slow => kind == FindingKind::Slow,
            FailOn::Imprecise => kind == FindingKind::Imprecise,
            FailOn::Structure => kind == FindingKind::Structure,
        }
    }

    pub fn should_fail(findings: &[Finding], fail_on: &[FailOn]) -> bool {
        should_fail(findings, fail_on)
    }
}

/// Return true if any finding matches at least one requested `--fail-on` filter.
pub fn should_fail(findings: &[Finding], fail_on: &[FailOn]) -> bool {
    if fail_on.is_empty() {
        return false;
    }
    findings.iter().any(|f| fail_on.iter().any(|fo| fo.matches(f.kind)))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Finding {
    pub kind: FindingKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test: Option<String>,
    pub what: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<String>,
    pub fix: String,
    /// True when the fix is a config change, which needs a human review.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub needs_review: bool,
    /// Flaky findings from the model: P(this failure is flaky).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probability: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Outcome {
    Passed,
    Failed,
    Skipped,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Case {
    pub file: String,
    pub name: String,
    pub seconds: f64,
    pub outcome: Outcome,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub message: String,
}

/// What `gate run` leaves behind for one check and shard.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RunResult {
    pub check: String,
    pub shard: String,
    pub hash: String,
    pub head: String,
    pub passed: bool,
    pub seconds: u64,
    /// Why the decision ran it, in words.
    pub why: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_reason: Option<crate::record::Code>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub would_skip: Option<crate::record::Code>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_files: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cases: Vec<Case>,
}

/// Every test case of a JUnit report. A case that failed and then passed on a
/// retry (Playwright, pytest-rerunfailures, Surefire) is reported as both.
pub fn junit_cases(xml: &str) -> Result<Vec<Case>> {
    let doc = roxmltree::Document::parse(xml).context("parsing JUnit XML")?;
    let mut out = Vec::new();
    for case in doc.descendants().filter(|n| n.has_tag_name("testcase")) {
        let file = case
            .attribute("file")
            .or_else(|| case.ancestors().find_map(|a| a.attribute("file")))
            .or_else(|| case.attribute("classname"))
            .or_else(|| case.ancestors().filter(|a| a.has_tag_name("testsuite")).find_map(|a| a.attribute("name")))
            .unwrap_or("")
            .to_string();
        let name = case.attribute("name").unwrap_or("").to_string();
        let seconds: f64 = case.attribute("time").and_then(|t| t.parse().ok()).unwrap_or(0.0);
        let child = |tags: &[&str]| case.children().find(|c| tags.iter().any(|t| c.has_tag_name(*t)));
        let text = |n: roxmltree::Node| {
            let body = n.attribute("message").map(str::to_string).filter(|m| !m.trim().is_empty()).or_else(|| n.text().map(str::to_string)).unwrap_or_default();
            body.lines().map(str::trim).filter(|l| !l.is_empty()).take(6).collect::<Vec<_>>().join("\n")
        };
        if let Some(retry) = child(&["flakyFailure", "flakyError", "rerunFailure", "rerunError"]) {
            out.push(Case { file: file.clone(), name: name.clone(), seconds, outcome: Outcome::Failed, message: text(retry) });
        }
        let (outcome, message) = match child(&["failure", "error"]) {
            Some(f) => (Outcome::Failed, text(f)),
            None if child(&["skipped"]).is_some() => (Outcome::Skipped, String::new()),
            None => (Outcome::Passed, String::new()),
        };
        out.push(Case { file, name, seconds, outcome, message });
    }
    Ok(out)
}

/// The JUnit files under the given paths (a file, or a directory searched for `.xml`).
pub fn junit_files(root: &Path, paths: &[String]) -> Vec<std::path::PathBuf> {
    fn walk(p: &Path, out: &mut Vec<std::path::PathBuf>) {
        if p.is_dir() {
            let mut entries: Vec<_> = std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| e.path()).collect();
            entries.sort();
            entries.iter().for_each(|e| walk(e, out));
        } else if p.extension().is_some_and(|e| e == "xml") {
            out.push(p.to_path_buf());
        }
    }
    let mut out = Vec::new();
    paths.iter().for_each(|p| walk(&root.join(p), &mut out));
    out
}

/// A file a mapped check's tests reach that reads files at run time and has
/// no `reads` entry.
#[derive(Debug, Clone, Default)]
pub struct UndeclaredRead {
    pub check: String,
    pub project: String,
    pub file: String,
    /// Test files that reach it, which therefore run on every change to the project.
    pub tests: usize,
    /// A setup file the runner loads into every test reaches it: the whole suite runs.
    pub via_setup: bool,
    /// Paths it names that exist: a starting point for its entry.
    pub suggest: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn collect_undeclared_reads(
    repo: &Repo,
    tree: &Tree,
    graph: &crate::graph::Graph,
    id: &str,
    check: &Check,
    tests: &[String],
    implicit: &[String],
    map: &TestMap,
    out: &mut Vec<UndeclaredRead>,
) -> Result<()> {
    for file in &map.undeclared_reads {
        let one = [file.clone()].into();
        let every = !map.entrypoints_reaching(implicit, &one).is_empty();
        out.push(UndeclaredRead {
            check: id.to_string(),
            project: check.project.clone(),
            file: file.clone(),
            via_setup: every,
            tests: if every { tests.len() } else { map.entrypoints_reaching(tests, &one).len() },
            suggest: crate::imports::suggest_reads(repo, tree, graph, file)?,
        });
    }
    Ok(())
}

fn barrel_findings_from_map(id: &str, check: &Check, tests: &[String], map: &TestMap) -> Vec<Finding> {
    if tests.len() < 4 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (barrel, reached) in map.barrel_hotspots(tests) {
        let pct = (reached as f64 / tests.len() as f64 * 100.0).round() as usize;
        let fix = if check.symbol_map {
            "Import directly from leaf modules instead of this barrel file, or avoid `export *` / namespace imports that bypass symbol pruning".to_string()
        } else {
            format!("Enable `\"symbolMap\": true` on check \"{id}\" in ci.config.json to prune unused re-exports, or import directly from leaf modules")
        };
        out.push(Finding {
            kind: FindingKind::Imprecise,
            check: Some(id.to_string()),
            file: Some(barrel),
            test: None,
            what: format!("High-fan-out barrel file is reached by {reached} of {} test files ({pct}%), widening mapped selection", tests.len()),
            evidence: vec![format!("{reached}/{} test files transitively import this pure re-export barrel", tests.len())],
            fix,
            needs_review: !check.symbol_map,
            probability: None,
        });
    }
    out
}

fn generated_fallback_findings_from_map(
    graph: &crate::graph::Graph,
    id: &str,
    check: &Check,
    map: &TestMap,
) -> Vec<Finding> {
    let mut by_output: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (importer_file, output_path) in &map.generated_fallbacks {
        by_output
            .entry(output_path.as_str())
            .or_default()
            .insert(importer_file.as_str());
    }
    let mut out = Vec::new();
    for (output_path, importers) in by_output {
        let owner = graph.owner(output_path).unwrap_or(check.project.as_str());
        let shown: Vec<&str> = importers.iter().take(5).copied().collect();
        let more = importers.len().saturating_sub(shown.len());
        let imported_by = if more > 0 {
            format!("imported by {} (+{more} more)", shown.join(", "))
        } else {
            format!("imported by {}", shown.join(", "))
        };
        out.push(Finding {
            kind: FindingKind::Imprecise,
            check: Some(id.to_string()),
            file: Some(output_path.to_string()),
            test: None,
            what: format!("Generated output \"{output_path}\" has no `generatedSources` mapping, failing open to whole project \"{owner}\""),
            evidence: vec![
                imported_by,
                format!("matches `generated` without `generatedSources`, widening mapped selection to pkg:{owner}"),
            ],
            fix: format!("Add \"{output_path}\" to `generatedSources` in ci.config.json mapping it to the committed source globs that build it"),
            needs_review: true,
            probability: None,
        });
    }
    out
}

/// Every undeclared reader of every mapped check at `rev`.
pub fn undeclared_reads(repo: &Repo, cfg: &Config, rev: &str) -> Result<Vec<UndeclaredRead>> {
    let tree = repo.tree(rev)?;
    let graph = crate::graph::Graph::build(repo, &tree, cfg)?;
    let mut importer = Importer::new();
    let implicit_set = crate::config::globset(&crate::engine::IMPLICIT_ENTRYPOINTS.map(String::from))?;
    let mut out = Vec::new();
    for (id, c) in cfg.checks.iter().filter(|(_, c)| c.kind == Kind::Mapped) {
        let entry = crate::config::globset(&c.entrypoints)?;
        let tests: Vec<String> = tree.files.keys().filter(|p| entry.is_match(p.as_str())).cloned().collect();
        // Setup files the runner loads into every test, as the engine maps them.
        let root_prefix = graph
            .projects
            .get(&c.project)
            .map(|p| if p.root.is_empty() { String::new() } else { format!("{}/", p.root) })
            .unwrap_or_else(|| "\u{0}".into());
        let implicit: Vec<String> = tree
            .files
            .keys()
            .filter(|p| {
                (root_prefix.is_empty() || p.starts_with(&root_prefix))
                    && crate::imports::is_code(p)
                    && implicit_set.is_match(p.as_str())
                    && !entry.is_match(p.as_str())
            })
            .cloned()
            .collect();
        let all: Vec<String> = tests.iter().chain(&implicit).cloned().collect();
        let map = importer.map(repo, &tree, &graph, &MapOptions::for_check(cfg, c)?, &all)?;
        collect_undeclared_reads(repo, &tree, &graph, id, c, &tests, &implicit, &map, &mut out)?;
    }
    Ok(out)
}

/// Imprecise findings for pure re-export barrel files reached by >=80% of a
/// mapped suite's entrypoints, which widen import-map test selection.
pub fn barrel_findings(repo: &Repo, cfg: &Config, rev: &str) -> Result<Vec<Finding>> {
    let tree = repo.tree(rev)?;
    let graph = crate::graph::Graph::build(repo, &tree, cfg)?;
    let mut importer = Importer::new();
    let mut out = Vec::new();
    for (id, c) in cfg.checks.iter().filter(|(_, c)| c.kind == Kind::Mapped) {
        let entry = crate::config::globset(&c.entrypoints)?;
        let tests: Vec<String> = tree.files.keys().filter(|p| entry.is_match(p.as_str())).cloned().collect();
        if tests.len() < 4 {
            continue;
        }
        let map = importer.map(repo, &tree, &graph, &MapOptions::for_check(cfg, c)?, &tests)?;
        out.extend(barrel_findings_from_map(id, c, &tests, &map));
    }
    Ok(out)
}

fn check_dead_glob(
    out: &mut Vec<Finding>,
    tree: &Tree,
    pattern: &str,
    check: Option<&str>,
    location: &str,
    evidence: Vec<String>,
    fix: String,
) {
    match crate::config::globset(&[pattern.to_string()]) {
        Ok(gs) => {
            if !tree.files.keys().any(|p| gs.is_match(p.as_str())) {
                out.push(Finding {
                    kind: FindingKind::Structure,
                    check: check.map(str::to_string),
                    file: Some(pattern.to_string()),
                    test: None,
                    what: format!("Dead glob in {location}: \"{pattern}\" matches 0 files at HEAD"),
                    evidence,
                    fix,
                    needs_review: true,
                    probability: None,
                });
            }
        }
        Err(err) => {
            let mut ev = evidence;
            ev.push(format!("glob compile error: {err:#}"));
            out.push(Finding {
                kind: FindingKind::Structure,
                check: check.map(str::to_string),
                file: Some(pattern.to_string()),
                test: None,
                what: format!("Invalid glob in {location}: \"{pattern}\""),
                evidence: ev,
                fix,
                needs_review: true,
                probability: None,
            });
        }
    }
}

/// Structure findings for config globs that match 0 files in `tree` (at `HEAD`).
/// Skips inert `run: ["none"]` rules and uncommitted `generatedSources` output
/// keys so fresh `gate init` configs produce 0 false positives.
pub fn dead_glob_findings(tree: &Tree, cfg: &Config) -> Vec<Finding> {
    let mut out = Vec::new();

    // Non-inert path rules (`run: ["none"]` rules are defensive and skipped).
    for (i, r) in cfg.rules.iter().enumerate() {
        if r.run.iter().all(|x| x == "none") {
            continue;
        }
        let ev = if r.why.is_empty() {
            vec![format!("rule selects [{}]", r.run.join(", "))]
        } else {
            vec![format!("rule selects [{}] ({})", r.run.join(", "), r.why)]
        };
        for pat in &r.paths {
            check_dead_glob(
                &mut out,
                tree,
                pat,
                None,
                &format!("rules[{i}].paths"),
                ev.clone(),
                format!("Update or remove \"{pat}\" in `rules[{i}].paths` in ci.config.json"),
            );
        }
    }

    // `generatedSources` value globs only (never the uncommitted output key).
    for (output, sources) in &cfg.generated_sources {
        if sources.is_empty() {
            out.push(Finding {
                kind: FindingKind::Structure,
                check: None,
                file: Some(output.clone()),
                test: None,
                what: format!("Empty source list in generatedSources[\"{output}\"] fails open to the whole project"),
                evidence: vec!["an empty source list causes expand_generated to fail open to the whole owning project".into()],
                fix: format!("List the committed source globs that build \"{output}\" in `generatedSources[\"{output}\"]`, or remove the entry from ci.config.json"),
                needs_review: true,
                probability: None,
            });
            continue;
        }
        for pat in sources {
            check_dead_glob(
                &mut out,
                tree,
                pat,
                None,
                &format!("generatedSources[\"{output}\"]"),
                vec!["a 0-match source glob causes expand_generated to fail open to the whole owning project".into()],
                format!("Update or remove \"{pat}\" in `generatedSources[\"{output}\"]` in ci.config.json"),
            );
        }
    }

    // Database schema/migration globs.
    for (db, globs) in &cfg.databases {
        for pat in globs {
            check_dead_glob(
                &mut out,
                tree,
                pat,
                None,
                &format!("databases[\"{db}\"]"),
                vec![format!("changes to moved schema files will not invalidate checks depending on database \"{db}\"")],
                format!("Update or remove \"{pat}\" in `databases[\"{db}\"]` in ci.config.json"),
            );
        }
    }

    // Explicit toolchain/environment file globs.
    for pat in &cfg.env_files {
        check_dead_glob(
            &mut out,
            tree,
            pat,
            None,
            "envFiles",
            vec!["no committed file matches this envFiles pattern, so it contributes nothing to the toolchain fingerprint".into()],
            format!("Update or remove \"{pat}\" in `envFiles` in ci.config.json"),
        );
    }

    // Per-check globs.
    for (id, c) in &cfg.checks {
        if c.kind == Kind::Mapped {
            for pat in &c.entrypoints {
                check_dead_glob(
                    &mut out,
                    tree,
                    pat,
                    Some(id),
                    &format!("checks.{id}.entrypoints"),
                    vec!["a mapped check with a dead entrypoint glob may silently stop mapping moved tests".into()],
                    format!("Update or remove \"{pat}\" in `checks.{id}.entrypoints` in ci.config.json"),
                );
            }
        }
        for pat in &c.inputs {
            check_dead_glob(
                &mut out,
                tree,
                pat,
                Some(id),
                &format!("checks.{id}.inputs"),
                vec![],
                format!("Update or remove \"{pat}\" in `checks.{id}.inputs` in ci.config.json"),
            );
        }
        for pat in &c.unaffected_by {
            check_dead_glob(
                &mut out,
                tree,
                pat,
                Some(id),
                &format!("checks.{id}.unaffectedBy"),
                vec![],
                format!("Update or remove \"{pat}\" in `checks.{id}.unaffectedBy` in ci.config.json"),
            );
        }
        for (reader_pat, targets) in &c.reads {
            check_dead_glob(
                &mut out,
                tree,
                reader_pat,
                Some(id),
                &format!("checks.{id}.reads"),
                vec![],
                format!("Update or remove \"{reader_pat}\" in `checks.{id}.reads` in ci.config.json"),
            );
            // `[]` explicitly declares the reader reads nothing inside the repo and is valid.
            if !targets.is_empty() {
                for pat in targets {
                    check_dead_glob(
                        &mut out,
                        tree,
                        pat,
                        Some(id),
                        &format!("checks.{id}.reads[\"{reader_pat}\"]"),
                        vec![],
                        format!("Update or remove \"{pat}\" in `checks.{id}.reads[\"{reader_pat}\"]` in ci.config.json"),
                    );
                }
            }
        }
        for (caller_pat, targets) in &c.dynamic_imports {
            check_dead_glob(
                &mut out,
                tree,
                caller_pat,
                Some(id),
                &format!("checks.{id}.dynamicImports"),
                vec![],
                format!("Update or remove \"{caller_pat}\" in `checks.{id}.dynamicImports` in ci.config.json"),
            );
            if !targets.is_empty() {
                for pat in targets {
                    check_dead_glob(
                        &mut out,
                        tree,
                        pat,
                        Some(id),
                        &format!("checks.{id}.dynamicImports[\"{caller_pat}\"]"),
                        vec![],
                        format!("Update or remove \"{pat}\" in `checks.{id}.dynamicImports[\"{caller_pat}\"]` in ci.config.json"),
                    );
                }
            }
        }
    }

    out
}

/// Imprecise findings for over-broad `globalInvalidators` patterns and
/// `run: ["all"]` rules that match an excessive share of `tree.files`.
/// `project_count` is the number of discovered projects (`graph.projects.len()`):
/// over-broad `run: ["all"]` rules are only flagged on multi-project repos (`project_count > 1`).
pub fn hotspot_findings(tree: &Tree, cfg: &Config, project_count: usize) -> Vec<Finding> {
    let mut out = Vec::new();
    let total = tree.files.len();
    if total < 20 {
        return out;
    }

    // Over-broad `globalInvalidators`: >= 5 files AND >= 10% of tree.files.
    for pat in &cfg.global_invalidators {
        let Ok(gs) = crate::config::globset(std::slice::from_ref(pat)) else {
            continue;
        };
        let matched = tree.files.keys().filter(|p| gs.is_match(p.as_str())).count();
        if matched >= 5 && matched * 10 >= total {
            let pct = (matched as f64 / total as f64 * 100.0).round() as usize;
            out.push(Finding {
                kind: FindingKind::Imprecise,
                check: None,
                file: Some(pat.clone()),
                test: None,
                what: format!("Over-broad globalInvalidators pattern \"{pat}\" matches {matched} of {total} files ({pct}%), invalidating every check"),
                evidence: vec![format!("{matched}/{total} files at HEAD match \"{pat}\" (any edit forces all checks to run)")],
                fix: format!("Narrow \"{pat}\" in `globalInvalidators` in ci.config.json to specific root config or lockfile paths"),
                needs_review: true,
                probability: None,
            });
        }
    }

    // Over-broad `run: ["all"]` rules: >= 50% of tree.files on multi-project repos with >= 3 checks.
    if cfg.checks.len() >= 3 && project_count > 1 {
        for (i, r) in cfg.rules.iter().enumerate() {
            if !r.run.iter().any(|x| x == "all") {
                continue;
            }
            let Ok(gs) = crate::config::globset(&r.paths) else {
                continue;
            };
            let matched = tree.files.keys().filter(|p| gs.is_match(p.as_str())).count();
            if matched * 2 >= total {
                let pct = (matched as f64 / total as f64 * 100.0).round() as usize;
                let mut evidence = vec![format!("paths: [{}]", r.paths.join(", "))];
                if !r.why.is_empty() {
                    evidence.push(format!("why: {}", r.why));
                }
                out.push(Finding {
                    kind: FindingKind::Imprecise,
                    check: None,
                    file: r.paths.first().cloned(),
                    test: None,
                    what: format!("Over-broad `run: [\"all\"]` rule rules[{i}] matches {matched} of {total} files ({pct}%), forcing all checks to run"),
                    evidence,
                    fix: format!("Narrow `rules[{i}].paths` or target specific check IDs instead of `\"all\"` in ci.config.json"),
                    needs_review: true,
                    probability: None,
                });
            }
        }
    }

    out
}

/// Single-pass static repository diagnostics at `rev`: loads `Tree` and `Graph`
/// once and runs `Importer::map` once per `Kind::Mapped` check (reusing `shared`
/// when provided) to return undeclared reads, barrel hotspots, generated-output
/// fail-open hotspots, dead globs, and over-broad invalidator/rule hotspots.
pub fn repo_findings(
    repo: &Repo,
    cfg: &Config,
    rev: &str,
    shared: Option<Arc<SharedParseCache>>,
) -> Result<Vec<Finding>> {
    let tree = repo.tree(rev)?;
    let graph = crate::graph::Graph::build(repo, &tree, cfg)?;
    let mut importer = match shared {
        Some(cache) => Importer::with_shared(cache),
        None => Importer::new(),
    };
    let implicit_set = crate::config::globset(&crate::engine::IMPLICIT_ENTRYPOINTS.map(String::from))?;
    let mut undeclared = Vec::new();
    let mut out = Vec::new();

    for (id, c) in cfg.checks.iter().filter(|(_, c)| c.kind == Kind::Mapped) {
        let entry = crate::config::globset(&c.entrypoints)?;
        let tests: Vec<String> = tree.files.keys().filter(|p| entry.is_match(p.as_str())).cloned().collect();
        let root_prefix = graph
            .projects
            .get(&c.project)
            .map(|p| if p.root.is_empty() { String::new() } else { format!("{}/", p.root) })
            .unwrap_or_else(|| "\u{0}".into());
        let implicit: Vec<String> = tree
            .files
            .keys()
            .filter(|p| {
                (root_prefix.is_empty() || p.starts_with(&root_prefix))
                    && crate::imports::is_code(p)
                    && implicit_set.is_match(p.as_str())
                    && !entry.is_match(p.as_str())
            })
            .cloned()
            .collect();
        let all: Vec<String> = tests.iter().chain(&implicit).cloned().collect();
        if all.is_empty() {
            continue;
        }
        let map = importer.map(repo, &tree, &graph, &MapOptions::for_check(cfg, c)?, &all)?;
        collect_undeclared_reads(repo, &tree, &graph, id, c, &tests, &implicit, &map, &mut undeclared)?;
        out.extend(barrel_findings_from_map(id, c, &tests, &map));
        out.extend(generated_fallback_findings_from_map(&graph, id, c, &map));
    }

    out.extend(undeclared_findings(&undeclared));
    out.extend(dead_glob_findings(&tree, cfg));
    out.extend(hotspot_findings(&tree, cfg, graph.projects.len()));
    out.sort_by_key(|f| f.kind);
    Ok(out)
}

/// Structure findings for undeclared readers, most tests first: those widen the most decisions.
pub fn undeclared_findings(undeclared: &[UndeclaredRead]) -> Vec<Finding> {
    let mut out = Vec::new();
    let mut undeclared: Vec<&UndeclaredRead> = undeclared.iter().collect();
    undeclared.sort_by(|a, b| b.tests.cmp(&a.tests).then(a.file.cmp(&b.file)));
    for u in undeclared {
        let globs = if u.suggest.is_empty() { String::new() } else { format!("\"{}\"", u.suggest.join("\", \"")) };
        out.push(Finding {
            kind: FindingKind::Structure,
            check: Some(u.check.clone()),
            file: Some(u.file.clone()),
            test: None,
            what: if u.via_setup {
                format!("This file reads files at run time that no `reads` entry names, and a setup file loads it into every test, so all {} test files run on every change to {}", u.tests, u.project)
            } else {
                format!("This file reads files at run time that no `reads` entry names, so the {} test file{} reaching it run on every change to {}", u.tests, if u.tests == 1 { "" } else { "s" }, u.project)
            },
            evidence: if u.suggest.is_empty() { vec!["it names no path that exists in the repository".into()] } else { vec![format!("paths it names: {}", u.suggest.join(", "))] },
            fix: format!(
                "Add to check \"{}\" in ci.config.json: \"reads\": {{ \"{}\": [{globs}] }}, listing every repository path it reads (keep only the ones it does; [] when it reads only paths outside the repository)",
                u.check, u.file
            ),
            needs_review: true,
            probability: None,
        });
    }
    out
}

pub struct Inputs<'a> {
    pub cfg: &'a Config,
    pub results: &'a [RunResult],
    pub timings: &'a Timings,
    pub history: &'a BTreeMap<String, Hist>,
    pub report: Option<&'a Report>,
    /// Checks `gate init` would create today that the config lacks.
    pub missing: &'a [(String, serde_json::Value)],
}

/// Current UTC date as `YYYY-MM-DD` (Howard Hinnant's civil-from-days algorithm).
fn utc_today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

fn is_iso_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
}

#[derive(Default)]
struct CaseOutcomes<'a> {
    failed: Vec<&'a Case>,
    passed: bool,
    failed_shards: Vec<&'a [String]>,
    passed_shards: Vec<&'a [String]>,
}

pub fn diagnose(i: &Inputs) -> Vec<Finding> {
    diagnose_at(i, &utc_today())
}

/// Run diagnostics evaluated against an explicit `today` (`YYYY-MM-DD`) date for quarantine expiry.
pub fn diagnose_at(i: &Inputs, today: &str) -> Vec<Finding> {
    let mut out: Vec<Finding> = Vec::new();

    // Broken and flaky, from what just ran. Keyed by (check, head, hash, file, name)
    // so stale result files from different commits/hashes never mask a real regression as Flaky.
    let mut outcomes: BTreeMap<(String, String, String, String, String), CaseOutcomes> = BTreeMap::new();
    for r in i.results {
        for c in &r.cases {
            let e = outcomes
                .entry((r.check.clone(), r.head.clone(), r.hash.clone(), c.file.clone(), c.name.clone()))
                .or_default();
            match c.outcome {
                Outcome::Failed => {
                    e.failed.push(c);
                    if !r.shard_files.is_empty() {
                        e.failed_shards.push(r.shard_files.as_slice());
                    }
                }
                Outcome::Passed => {
                    e.passed = true;
                    if !r.shard_files.is_empty() {
                        e.passed_shards.push(r.shard_files.as_slice());
                    }
                }
                Outcome::Skipped => {}
            }
        }
    }
    for ((check, _head, _hash, file, name), o) in &outcomes {
        let Some(first) = o.failed.first() else { continue };
        let mut evidence: Vec<String> = first.message.lines().map(str::to_string).collect();
        if o.passed {
            let diff_shards = o
                .failed_shards
                .iter()
                .find_map(|fs| o.passed_shards.iter().find(|ps| *fs != **ps).map(|ps| (*fs, *ps)));
            if let Some((fs, ps)) = diff_shards {
                evidence.push(format!("failed with shard_files [{}], passed with shard_files [{}]", fs.join(", "), ps.join(", ")));
                out.push(Finding {
                    kind: FindingKind::Flaky,
                    check: Some(check.clone()),
                    file: Some(file.clone()),
                    test: Some(name.clone()),
                    what: "ORDER_DEPENDENT_SUSPECT: this test passed and failed on the same content under different shard_files neighborhoods".into(),
                    evidence,
                    fix: "Isolate shared state setup/teardown between tests and reproduce by running the failing shard_files sequence in order".into(),
                    needs_review: false,
                    probability: None,
                });
            } else {
                out.push(Finding {
                    kind: FindingKind::Flaky,
                    check: Some(check.clone()),
                    file: Some(file.clone()),
                    test: Some(name.clone()),
                    what: "This test failed and passed on the same content".into(),
                    evidence,
                    fix: "Do not change product code for it. Remove the test's dependence on timing, order or shared state".into(),
                    needs_review: false,
                    probability: None,
                });
            }
        } else {
            out.push(Finding {
                kind: FindingKind::Broken,
                check: Some(check.clone()),
                file: Some(file.clone()),
                test: Some(name.clone()),
                what: "This test fails".into(),
                evidence,
                fix: format!("Fix the code or the test, then run `gate check --changed` (reruns {check} only if its inputs changed)"),
                needs_review: false,
                probability: None,
            });
        }
    }
    for r in i.results.iter().filter(|r| !r.passed) {
        let has_case = out.iter().any(|f| {
            matches!(f.kind, FindingKind::Broken | FindingKind::Flaky)
                && f.test.is_some()
                && f.check.as_deref() == Some(r.check.as_str())
        });
        if !has_case {
            let hint = if i.cfg.checks.get(&r.check).is_some_and(|c| c.junit.is_empty()) { " Set the check's `junit` path to get the failing tests named here" } else { "" };
            out.push(Finding {
                kind: FindingKind::Broken,
                check: Some(r.check.clone()),
                file: None,
                test: None,
                what: format!("The check failed (shard {}) and reported no failing test", r.shard),
                evidence: [r.why.clone()].into_iter().filter(|w| !w.is_empty()).map(|w| format!("it ran because: {w}")).collect(),
                fix: format!("Reproduce with `gate check --changed` and read the command's output.{hint}"),
                needs_review: false,
                probability: None,
            });
        }
    }

    // How likely each failure is to be flaky, from the model's history.
    if let Some(model) = i.cfg.model.as_deref() {
        for r in i.results.iter().filter(|r| !r.passed) {
            let code = r.why.split([' ', ':']).next().and_then(crate::predict::parse_code);
            let effective = match code {
                Some(crate::record::Code::ShadowMode) => r.would_skip.or(r.base_reason),
                Some(crate::record::Code::RankedHighRisk | crate::record::Code::ExploreAudit) => r.base_reason.or(r.would_skip),
                Some(c) => Some(c),
                None => r.base_reason.or(r.would_skip),
            };
            let touch = effective.map(|c| match c {
                crate::record::Code::NoSemanticChange => crate::predict::Touch::Untouched,
                other => crate::predict::Touch::of(Some(other)),
            });
            let p = model.flaky.p(&r.check, touch);
            let n = model.flaky.failures.get(&r.check).copied().unwrap_or(0);
            let mut evidence = vec![format!("{n} earlier failures of {} were judged; {:.0}% of them were flaky", r.check, model.flaky.p(&r.check, None) * 100.0)];
            evidence.push(match touch {
                Some(crate::predict::Touch::Untouched) => "this change does not reach the check's inputs".into(),
                Some(crate::predict::Touch::FailOpen) => "only a fail-open reason (global invalidator or unclaimed file) required the check".into(),
                Some(crate::predict::Touch::Direct) => format!("the change reaches the check's inputs: {}", r.why),
                None => "how the change reaches the check is not known".into(),
            });
            let retry = p >= 0.5;
            out.push(Finding {
                kind: FindingKind::Flaky,
                check: Some(r.check.clone()),
                file: None,
                test: None,
                what: format!("This failure is {} likely flaky ({:.0}%)", if retry { "" } else { "not " }, p * 100.0).replace("  ", " "),
                evidence,
                fix: if retry {
                    "Retry the check once before changing code; if it fails again, treat it as broken".into()
                } else {
                    format!("Investigate: reproduce with `gate check --changed` and fix {} before retrying", r.check)
                },
                needs_review: false,
                probability: Some((p * 100.0).round() / 100.0),
            });
        }
    }

    // Slow tests from this run.
    let mut slow: Vec<(&RunResult, &Case)> = i.results.iter().flat_map(|r| r.cases.iter().map(move |c| (r, c))).filter(|(_, c)| c.seconds >= SLOW_CASE_SECONDS).collect();
    slow.sort_by(|a, b| b.1.seconds.total_cmp(&a.1.seconds));
    for (r, c) in slow.into_iter().take(5) {
        out.push(Finding {
            kind: FindingKind::Slow,
            check: Some(r.check.clone()),
            file: Some(c.file.clone()),
            test: Some(c.name.clone()),
            what: format!("This test takes {:.0} s", c.seconds),
            evidence: vec![],
            fix: "Cut the wait or the setup it repeats, or split it".into(),
            needs_review: false,
            probability: None,
        });
    }
    // Slow files from recorded timings: one heavy file caps how even shards can be.
    for (suite, files) in &i.timings.suites {
        let total: u64 = files.values().sum();
        if files.len() < 4 || total == 0 {
            continue;
        }
        for (file, ms) in files {
            let share = *ms as f64 / total as f64;
            if *ms >= SLOW_FILE_MS && share >= SLOW_FILE_SHARE {
                out.push(Finding {
                    kind: FindingKind::Slow,
                    check: Some(suite.clone()),
                    file: Some(file.clone()),
                    test: None,
                    what: format!("One test file is {:.0}% of the suite ({} s of {} s)", share * 100.0, ms / 1000, total / 1000),
                    evidence: vec![],
                    fix: "Split the file. No shard can finish faster than its slowest file".into(),
                    needs_review: false,
                    probability: None,
                });
            }
        }
    }
    // Slow checks from history.
    for (id, check) in &i.cfg.checks {
        let p50 = i.history.get(id).map(|h| h.p50_seconds).unwrap_or(0);
        let p90 = i.history.get(id).map(|h| h.p90_seconds).unwrap_or(0);
        if p50 >= SPLIT_SECONDS && check.shards <= 1 {
            // Sized on the slow runs when they are known, so those finish near the target too.
            let sized = p90.max(p50);
            out.push(Finding {
                kind: FindingKind::Slow,
                check: Some(id.clone()),
                file: None,
                test: None,
                what: format!("The check's median run is {p50} s on one shard"),
                evidence: if p90 > 0 { vec![format!("one run in ten takes {p90} s or more")] } else { vec![] },
                fix: format!("Set `shards` to {} in ci.config.json and pass GATE_SHARD/GATE_SHARDS to the runner", sized.div_ceil(SHARD_TARGET_SECONDS)),
                needs_review: true,
                probability: None,
            });
        }
    }

    // Flaky and imprecise, from history.
    if let Some(report) = i.report {
        let mut misses_by_check: BTreeMap<&str, Vec<&crate::replay::Miss>> = BTreeMap::new();
        for m in report.misses.iter().chain(&report.main_misses) {
            misses_by_check.entry(m.check.as_str()).or_default().push(m);
        }
        let mut reported_miss_checks: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for (id, s) in &report.checks {
            if s.flaky >= 3 && s.flaky * 100 >= s.commits.max(1) {
                out.push(Finding {
                    kind: FindingKind::Flaky,
                    check: Some(id.clone()),
                    file: None,
                    test: None,
                    what: format!("The check failed and then passed on the same content {} times in {} commits", s.flaky, s.commits),
                    evidence: vec![],
                    fix: "A red run of this check may not be your change: rerun once, and fix the flaky test it names".into(),
                    needs_review: false,
                    probability: None,
                });
            }
            let always = i.cfg.checks.get(id).is_some_and(|c| c.kind == Kind::Always);
            if !always && s.commits >= 50 && s.would_run * 10 >= s.commits * 9 {
                out.push(Finding {
                    kind: FindingKind::Imprecise,
                    check: Some(id.clone()),
                    file: None,
                    test: None,
                    what: format!("The check is selected on {} of {} commits", s.would_run, s.commits),
                    evidence: vec![],
                    fix: "Its inputs are too wide. Make it `kind: mapped` with test entrypoints, or narrow the rules and global invalidators that name it".into(),
                    needs_review: true,
                    probability: None,
                });
            }
            if s.misses > 0 {
                reported_miss_checks.insert(id.as_str());
                let changed: Vec<&str> = misses_by_check
                    .get(id.as_str())
                    .into_iter()
                    .flatten()
                    .flat_map(|m| m.changed.iter().map(String::as_str))
                    .take(5)
                    .collect();
                out.push(Finding {
                    kind: FindingKind::Imprecise,
                    check: Some(id.clone()),
                    file: None,
                    test: None,
                    what: "The rules skipped this check on a commit where it then failed".into(),
                    evidence: vec![format!(
                        "{} of {} failures were on commits the decision skipped{}",
                        s.misses,
                        s.failures.max(s.misses),
                        if changed.is_empty() { String::new() } else { format!(" (changed: {})", changed.join(", ")) }
                    )],
                    fix: "Add a rule, input or edge covering the changed files; keep the check in shadow mode until then".into(),
                    needs_review: true,
                    probability: None,
                });
            }
        }
        for (check, misses) in &misses_by_check {
            if reported_miss_checks.contains(check) {
                continue;
            }
            let changed: Vec<&str> = misses.iter().flat_map(|m| m.changed.iter().map(String::as_str)).take(5).collect();
            out.push(Finding {
                kind: FindingKind::Imprecise,
                check: Some((*check).to_string()),
                file: None,
                test: None,
                what: "The rules skipped this check on a commit where it then failed".into(),
                evidence: vec![format!(
                    "{} failure{} occurred on commits the decision skipped{}",
                    misses.len(),
                    if misses.len() == 1 { "" } else { "s" },
                    if changed.is_empty() { String::new() } else { format!(" (changed: {})", changed.join(", ")) }
                )],
                fix: "Add a rule, input or edge covering the changed files; keep the check in shadow mode until then".into(),
                needs_review: true,
                probability: None,
            });
        }
        // Mapped slice misses: failing test files were outside the chosen slice.
        let mut slice_by_check: BTreeMap<&str, Vec<&crate::replay::SliceMiss>> = BTreeMap::new();
        for sm in &report.slice_misses {
            slice_by_check.entry(sm.check.as_str()).or_default().push(sm);
        }
        for (check, smisses) in slice_by_check {
            let evidence: Vec<String> = smisses
                .iter()
                .take(5)
                .map(|m| {
                    let sha = &m.sha[..m.sha.len().min(8)];
                    let changed: Vec<&str> = m.changed.iter().take(5).map(String::as_str).collect();
                    format!("{sha} ({}/{} selected): failing [{}], changed [{}]", m.selected, m.files_total, m.failing.join(", "), changed.join(", "))
                })
                .collect();
            out.push(Finding {
                kind: FindingKind::Imprecise,
                check: Some(check.to_string()),
                file: smisses.first().and_then(|m| m.failing.first().cloned()),
                test: None,
                what: format!("Mapped test slice missed failing test file(s) on {} commit{}", smisses.len(), if smisses.len() == 1 { "" } else { "s" }),
                evidence,
                fix: "Add a `reads`, `inputs`, `dynamicImports`, or `alsoProjects` entry covering the missing dependency; keep the check in shadow mode until slice misses are 0".into(),
                needs_review: true,
                probability: None,
            });
        }
        // Unexplained failures on skipped checks with identical input hashes.
        let mut unexplained_by_check: BTreeMap<&str, Vec<&crate::replay::Miss>> = BTreeMap::new();
        for um in &report.unexplained {
            unexplained_by_check.entry(um.check.as_str()).or_default().push(um);
        }
        for (check, umisses) in unexplained_by_check {
            let evidence: Vec<String> = umisses
                .iter()
                .take(5)
                .map(|m| {
                    let sha = &m.sha[..m.sha.len().min(8)];
                    let changed: Vec<&str> = m.changed.iter().take(5).map(String::as_str).collect();
                    format!("{sha}: changed [{}]", changed.join(", "))
                })
                .collect();
            out.push(Finding {
                kind: FindingKind::Imprecise,
                check: Some(check.to_string()),
                file: None,
                test: None,
                what: format!("Skipped check failed on the same input hash {} time{} (possible undeclared dependency or flake)", umisses.len(), if umisses.len() == 1 { "" } else { "s" }),
                evidence,
                fix: "Verify whether the changed files affect this check via an undeclared input, env var, or external service; if so, declare it in `inputs`, `reads`, or `rules`".into(),
                needs_review: true,
                probability: None,
            });
        }
        let plan = learn::plan(i.cfg, report, u64::MAX);
        for note in plan.notes {
            let (what, fix) = note.split_once(". ").map(|(a, b)| (a.to_string(), b.to_string())).unwrap_or((note.clone(), String::new()));
            out.push(Finding { kind: FindingKind::Imprecise, check: None, file: None, test: None, what, evidence: vec![], fix, needs_review: true, probability: None });
        }
    }
    // Structure: checks that should exist, expired quarantines, and checks at the wrong stage.
    for (id, check) in i.missing {
        out.push(Finding {
            kind: FindingKind::Structure,
            check: Some(id.clone()),
            file: None,
            test: None,
            what: format!("Project {} has a script no check runs", check["project"].as_str().unwrap_or("?")),
            evidence: vec![format!("\"{id}\": {check}")],
            fix: "Run `gate init --update` to add it, then `gate generate`".into(),
            needs_review: true,
            probability: None,
        });
    }
    for (id, check) in &i.cfg.checks {
        for q in &check.quarantine {
            if let Some(exp) = &q.expires {
                if is_iso_date(exp) && is_iso_date(today) && exp.as_str() < today {
                    let mut evidence = vec![format!("why: {}", q.why)];
                    if let Some(sha) = &q.fixed_in {
                        evidence.push(format!("fixedIn: {sha}"));
                    }
                    out.push(Finding {
                        kind: FindingKind::Structure,
                        check: Some(id.clone()),
                        file: None,
                        test: Some(q.test.clone()),
                        what: format!("Quarantine entry expired on {exp} (today is {today})"),
                        evidence,
                        fix: format!("Fix the underlying flake and remove \"{}\" from `checks.{id}.quarantine` in ci.config.json, or extend its `expires` date", q.test),
                        needs_review: true,
                        probability: None,
                    });
                }
            }
        }
    }
    for (id, check) in &i.cfg.checks {
        let p50 = i.history.get(id).map(|h| h.p50_seconds).unwrap_or(0);
        if p50 == 0 || check.from > Tier::Ready {
            continue;
        }
        let fits = if p50 <= LOCAL_SECONDS && check.needs.is_empty() {
            Tier::Local
        } else if p50 <= PUSH_SECONDS {
            Tier::Push
        } else {
            Tier::Ready
        };
        if fits == check.from {
            continue;
        }
        let (what, why) = if fits < check.from {
            (format!("The check takes {p50} s but is first required at the {} tier", check.from.as_str()), "It is fast enough to give its answer earlier")
        } else {
            (format!("The check takes {p50} s and is required from the {} tier", check.from.as_str()), "It slows every push; it is still required before merge")
        };
        out.push(Finding { kind: FindingKind::Structure, check: Some(id.clone()), file: None, test: None, what, evidence: vec![], fix: format!("{why}. Set `from` to \"{}\"", fits.as_str()), needs_review: true, probability: None });
    }
    out.sort_by_key(|a| a.kind);
    out
}

pub fn text(findings: &[Finding]) -> String {
    let mut o = String::new();
    if findings.is_empty() {
        return "gate: nothing to fix\n".into();
    }
    for f in findings {
        let kind = format!("{:?}", f.kind).to_uppercase();
        let place = [f.check.as_deref(), f.file.as_deref(), f.test.as_deref()].into_iter().flatten().collect::<Vec<_>>().join(" › ");
        let _ = writeln!(o, "{kind:<9} {place}\n          {}", f.what);
        for e in &f.evidence {
            let _ = writeln!(o, "          | {e}");
        }
        let _ = writeln!(o, "          fix: {}{}", f.fix, if f.needs_review { " (config change: needs review)" } else { "" });
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::Code;
    use crate::replay::{Miss, SliceMiss};

    fn base_cfg() -> Config {
        Config::parse(r#"{
            "schema": 1,
            "checks": {
                "web:unit": { "project": "web", "command": "true", "junit": ["reports"] },
                "web:db": { "project": "web", "command": "true", "needs": ["postgres"] },
                "web:release": { "project": "web", "command": "true", "from": "release" },
                "web:main": { "project": "web", "command": "true", "from": "main" }
            }
        }"#).unwrap()
    }

    #[test]
    fn stale_results_from_different_commits_do_not_mask_regression_as_flaky() {
        let cfg = base_cfg();
        let old_pass = RunResult {
            check: "web:unit".into(),
            shard: "1/1".into(),
            head: "commit-old".into(),
            hash: "hash-old".into(),
            passed: true,
            cases: vec![Case { file: "a.test.ts".into(), name: "works".into(), seconds: 0.1, outcome: Outcome::Passed, message: String::new() }],
            ..Default::default()
        };
        let new_fail = RunResult {
            check: "web:unit".into(),
            shard: "1/1".into(),
            head: "commit-new".into(),
            hash: "hash-new".into(),
            passed: false,
            cases: vec![Case { file: "a.test.ts".into(), name: "works".into(), seconds: 0.1, outcome: Outcome::Failed, message: "boom".into() }],
            ..Default::default()
        };
        let findings = diagnose(&Inputs {
            cfg: &cfg,
            results: &[old_pass, new_fail],
            timings: &Timings::default(),
            history: &BTreeMap::new(),
            report: None,
            missing: &[],
        });
        assert!(findings.iter().any(|f| f.kind == FindingKind::Broken && f.test.as_deref() == Some("works")), "{findings:#?}");
        assert!(!findings.iter().any(|f| f.kind == FindingKind::Flaky), "{findings:#?}");
    }

    #[test]
    fn detects_order_dependent_suspect_across_different_shard_files() {
        let cfg = base_cfg();
        let fail = RunResult {
            check: "web:unit".into(),
            shard: "1/2".into(),
            head: "sha1".into(),
            hash: "h1".into(),
            passed: false,
            shard_files: vec!["polluter.test.ts".into(), "victim.test.ts".into()],
            cases: vec![Case { file: "victim.test.ts".into(), name: "reads state".into(), seconds: 0.2, outcome: Outcome::Failed, message: "dirty state".into() }],
            ..Default::default()
        };
        let pass = RunResult {
            check: "web:unit".into(),
            shard: "1/2".into(),
            head: "sha1".into(),
            hash: "h1".into(),
            passed: true,
            shard_files: vec!["victim.test.ts".into(), "clean.test.ts".into()],
            cases: vec![Case { file: "victim.test.ts".into(), name: "reads state".into(), seconds: 0.2, outcome: Outcome::Passed, message: String::new() }],
            ..Default::default()
        };
        let findings = diagnose(&Inputs {
            cfg: &cfg,
            results: &[fail, pass],
            timings: &Timings::default(),
            history: &BTreeMap::new(),
            report: None,
            missing: &[],
        });
        let od = findings.iter().find(|f| f.what.contains("ORDER_DEPENDENT_SUSPECT")).expect("ORDER_DEPENDENT_SUSPECT finding");
        assert_eq!(od.kind, FindingKind::Flaky);
        assert_eq!(od.test.as_deref(), Some("reads state"));
        assert!(od.evidence.iter().any(|e| e.contains("polluter.test.ts")), "{od:#?}");
        assert!(!findings.iter().any(|f| f.kind == FindingKind::Broken), "{findings:#?}");
    }

    #[test]
    fn preserves_underlying_touch_on_shadow_ranked_and_explore() {
        let mut samples = Vec::new();
        for i in 0..60 {
            samples.push(("web:unit".to_string(), crate::predict::Touch::Untouched, i % 10 != 0));
            samples.push(("web:unit".to_string(), crate::predict::Touch::Direct, i % 10 == 0));
        }
        let flaky = crate::predict::FlakyModel::fit(&samples);
        let text = serde_json::json!({
            "schema": 1, "featureNames": crate::predict::FEATURES, "features": ["checkRate"],
            "booster": { "base": 0.0, "trees": [] },
            "prior": 0.02, "checks": {}, "paths": {}, "flaky": flaky, "importance": {}, "trained": {}
        })
        .to_string();
        let mut cfg = base_cfg();
        cfg.model = Some(std::sync::Arc::new(crate::predict::Model::parse(text.as_bytes()).unwrap()));

        let shadow_untouched = RunResult {
            check: "web:unit".into(),
            shard: "1/1".into(),
            passed: false,
            why: "SHADOW_MODE".into(),
            would_skip: Some(Code::NotAffected),
            ..Default::default()
        };
        let ranked_direct = RunResult {
            check: "web:unit".into(),
            shard: "1/1".into(),
            passed: false,
            why: "RANKED_HIGH_RISK".into(),
            base_reason: Some(Code::ProjectChanged),
            ..Default::default()
        };
        let explore_direct = RunResult {
            check: "web:unit".into(),
            shard: "1/1".into(),
            passed: false,
            why: "EXPLORE_AUDIT".into(),
            base_reason: Some(Code::TestImportsChangedFile),
            ..Default::default()
        };

        let f_shadow = diagnose(&Inputs { cfg: &cfg, results: &[shadow_untouched], timings: &Timings::default(), history: &BTreeMap::new(), report: None, missing: &[] });
        let p_shadow = f_shadow.iter().find(|f| f.kind == FindingKind::Flaky).unwrap().probability.unwrap();
        assert!(p_shadow > 0.7, "expected high flaky probability for shadow untouched, got {p_shadow}");

        let f_ranked = diagnose(&Inputs { cfg: &cfg, results: &[ranked_direct], timings: &Timings::default(), history: &BTreeMap::new(), report: None, missing: &[] });
        let p_ranked = f_ranked.iter().find(|f| f.kind == FindingKind::Flaky).unwrap().probability.unwrap();
        assert!(p_ranked < 0.3, "expected low flaky probability for ranked direct, got {p_ranked}");

        let f_explore = diagnose(&Inputs { cfg: &cfg, results: &[explore_direct], timings: &Timings::default(), history: &BTreeMap::new(), report: None, missing: &[] });
        let p_explore = f_explore.iter().find(|f| f.kind == FindingKind::Flaky).unwrap().probability.unwrap();
        assert!(p_explore < 0.3, "expected low flaky probability for explore direct, got {p_explore}");
    }

    #[test]
    fn reports_slice_misses_and_unexplained_from_report() {
        let cfg = base_cfg();
        let mut report = Report::default();
        report.slice_misses.push(SliceMiss {
            check: "web:unit".into(),
            sha: "abcdef123456".into(),
            tier: "ready".into(),
            pull: Some("42".into()),
            failing: vec!["tests/a.test.ts".into()],
            selected: 2,
            files_total: 10,
            changed: vec!["src/env.json".into()],
        });
        report.unexplained.push(Miss {
            check: "web:db".into(),
            sha: "1234567890ab".into(),
            tier: "ready".into(),
            pull: None,
            jobs: vec!["db".into()],
            changed: vec!["config/secret.env".into()],
            changed_files: 1,
        });
        let findings = diagnose(&Inputs {
            cfg: &cfg,
            results: &[],
            timings: &Timings::default(),
            history: &BTreeMap::new(),
            report: Some(&report),
            missing: &[],
        });
        assert!(findings.iter().any(|f| f.kind == FindingKind::Imprecise && f.check.as_deref() == Some("web:unit") && f.what.contains("slice missed")), "{findings:#?}");
        assert!(findings.iter().any(|f| f.kind == FindingKind::Imprecise && f.check.as_deref() == Some("web:db") && f.what.contains("same input hash")), "{findings:#?}");
    }

    #[test]
    fn tier_recommendation_respects_service_needs_and_pinned_high_tiers() {
        let cfg = base_cfg();
        let history: BTreeMap<String, Hist> = [
            ("web:unit".to_string(), Hist { p50_seconds: 20, ..Default::default() }),
            ("web:db".to_string(), Hist { p50_seconds: 20, ..Default::default() }),
            ("web:main".to_string(), Hist { p50_seconds: 20, ..Default::default() }),
            ("web:release".to_string(), Hist { p50_seconds: 20, ..Default::default() }),
        ]
        .into();
        let findings = diagnose(&Inputs {
            cfg: &cfg,
            results: &[],
            timings: &Timings::default(),
            history: &history,
            report: None,
            missing: &[],
        });
        let find_tier = |c: &str| findings.iter().find(|f| f.kind == FindingKind::Structure && f.check.as_deref() == Some(c));
        // Plain fast check -> local
        assert!(find_tier("web:unit").unwrap().fix.contains("\"local\""));
        // Fast check with `needs: ["postgres"]` -> push, never local
        assert!(find_tier("web:db").unwrap().fix.contains("\"push\""));
        // Checks pinned at main/release are never recommended to lower
        assert!(find_tier("web:main").is_none());
        assert!(find_tier("web:release").is_none());
    }

    #[test]
    fn flags_expired_quarantine_entries_only() {
        let cfg = Config::parse(r#"{
            "schema": 1,
            "checks": {
                "web:unit": {
                    "project": "web",
                    "command": "true",
                    "quarantine": [
                        { "test": "tests/old.test.ts", "why": "issue #1", "expires": "2026-01-01" },
                        { "test": "tests/fresh.test.ts", "why": "issue #2", "expires": "2026-12-31" },
                        { "test": "tests/no_expiry.test.ts", "why": "issue #3" }
                    ]
                }
            }
        }"#).unwrap();
        let findings = diagnose_at(
            &Inputs { cfg: &cfg, results: &[], timings: &Timings::default(), history: &BTreeMap::new(), report: None, missing: &[] },
            "2026-06-15",
        );
        let expired: Vec<_> = findings.iter().filter(|f| f.what.contains("Quarantine entry expired")).collect();
        assert_eq!(expired.len(), 1, "{findings:#?}");
        assert_eq!(expired[0].test.as_deref(), Some("tests/old.test.ts"));
        assert!(expired[0].needs_review);
    }

    #[test]
    fn barrel_findings_flags_high_fan_out_reexport_barrel() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let run_git = |args: &[&str]| {
            let st = std::process::Command::new("git").args(args).current_dir(dir).status().unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        run_git(&["init", "-q", "-b", "main"]);
        run_git(&["config", "user.email", "t@example.com"]);
        run_git(&["config", "user.name", "Test"]);
        std::fs::create_dir_all(dir.join("src/tests")).unwrap();
        std::fs::write(dir.join("package.json"), r#"{"name":"app"}"#).unwrap();
        std::fs::write(dir.join("src/a.ts"), "export const a = 1;\n").unwrap();
        std::fs::write(dir.join("src/b.ts"), "export const b = 2;\n").unwrap();
        std::fs::write(dir.join("src/index.ts"), "export { a } from './a';\nexport { b } from './b';\n").unwrap();
        for i in 1..=4 {
            std::fs::write(dir.join(format!("src/tests/t{i}.test.ts")), "import { a } from '../index';\nexport const x = a;\n").unwrap();
        }
        run_git(&["add", "-A"]);
        run_git(&["commit", "-q", "-m", "init"]);

        let cfg = Config::parse(r#"{
            "schema": 1,
            "checks": {
                "app:test": {
                    "project": "app",
                    "kind": "mapped",
                    "command": "true",
                    "entrypoints": ["src/tests/*.test.ts"]
                }
            }
        }"#).unwrap();
        let repo = crate::git::Repo::open(dir).unwrap();
        let findings = barrel_findings(&repo, &cfg, "HEAD").unwrap();
        assert_eq!(findings.len(), 1, "{findings:#?}");
        assert_eq!(findings[0].kind, FindingKind::Imprecise);
        assert_eq!(findings[0].file.as_deref(), Some("src/index.ts"));
        assert!(findings[0].what.contains("4 of 4"), "{findings:#?}");
        assert!(findings[0].fix.contains("symbolMap"), "{findings:#?}");
    }

    fn tree_with(paths: &[&str]) -> Tree {
        Tree {
            oid: "test-tree".into(),
            files: paths.iter().map(|p| ((*p).to_string(), "oid".to_string())).collect(),
            overlays: BTreeMap::new(),
        }
    }

    fn dummy_finding(kind: FindingKind) -> Finding {
        Finding {
            kind,
            check: None,
            file: None,
            test: None,
            what: "test".into(),
            evidence: vec![],
            fix: "fix".into(),
            needs_review: false,
            probability: None,
        }
    }

    #[test]
    fn fail_on_parse_matches_and_should_fail() {
        assert_eq!(FailOn::parse("broken").unwrap(), FailOn::Broken);
        assert_eq!(FailOn::parse("FLAKY").unwrap(), FailOn::Flaky);
        assert_eq!(FailOn::parse("Slow").unwrap(), FailOn::Slow);
        assert_eq!(FailOn::parse("imprecise").unwrap(), FailOn::Imprecise);
        assert_eq!(FailOn::parse("Structure").unwrap(), FailOn::Structure);
        assert_eq!(FailOn::parse("  any ").unwrap(), FailOn::Any);
        assert!(FailOn::parse("warn").is_err());
        assert!(FailOn::parse("").is_err());

        assert!(FailOn::Structure.matches(FindingKind::Structure));
        assert!(!FailOn::Structure.matches(FindingKind::Imprecise));
        assert!(FailOn::Any.matches(FindingKind::Broken));
        assert!(FailOn::Any.matches(FindingKind::Structure));

        let imprecise_only = vec![dummy_finding(FindingKind::Imprecise), dummy_finding(FindingKind::Slow)];
        let with_structure = vec![dummy_finding(FindingKind::Imprecise), dummy_finding(FindingKind::Structure)];

        assert!(!should_fail(&with_structure, &[]));
        assert!(!should_fail(&[], &[FailOn::Any]));
        assert!(!should_fail(&imprecise_only, &[FailOn::Structure]));
        assert!(should_fail(&with_structure, &[FailOn::Structure]));
        assert!(FailOn::should_fail(&imprecise_only, &[FailOn::Any]));
        assert!(FailOn::should_fail(&with_structure, &[FailOn::Broken, FailOn::Structure]));
    }

    #[test]
    fn dead_glob_findings_catches_dead_globs_and_skips_inert_rules() {
        let tree = tree_with(&[
            "package.json",
            "src/app.ts",
            "src/reader.ts",
            "src/loader.ts",
            "src/tests/a.test.ts",
            "db/schema.sql",
            "docker/base.Dockerfile",
        ]);
        let cfg = Config::parse(r#"{
            "schema": 1,
            "envFiles": ["docker/*.Dockerfile", ".env.missing"],
            "databases": {
                "main": ["db/*.sql", "migrations/*.sql"]
            },
            "generatedSources": {
                "dist/schema.ts": ["db/schema.sql", "missing/gen/**"],
                "dist/empty.ts": []
            },
            "rules": [
                { "paths": ["*.md", "docs/**", ".changeset/**", ".vscode/**"], "run": ["none"], "why": "starter inert rule" },
                { "paths": ["src/**", "legacy/**"], "run": ["app:test"], "why": "active rule" }
            ],
            "checks": {
                "app:test": {
                    "project": "app",
                    "kind": "mapped",
                    "command": "true",
                    "entrypoints": ["src/tests/*.test.ts", "src/tests/*.spec.ts"],
                    "inputs": ["db/schema.sql", "fixtures/**"],
                    "unaffectedBy": ["src/app.ts", "notes/*.txt"],
                    "reads": {
                        "src/reader.ts": [],
                        "src/missing_reader.ts": ["missing/data.json"]
                    },
                    "dynamicImports": {
                        "src/loader.ts": ["src/app.ts", "plugins/**"],
                        "src/ghost_loader.ts": []
                    }
                }
            }
        }"#).unwrap();

        let findings = dead_glob_findings(&tree, &cfg);
        assert!(findings.iter().all(|f| f.kind == FindingKind::Structure && f.needs_review), "{findings:#?}");

        let files: BTreeSet<&str> = findings.iter().filter_map(|f| f.file.as_deref()).collect();
        let expected: BTreeSet<&str> = [
            "legacy/**",
            "missing/gen/**",
            "dist/empty.ts",
            "migrations/*.sql",
            ".env.missing",
            "src/tests/*.spec.ts",
            "fixtures/**",
            "notes/*.txt",
            "src/missing_reader.ts",
            "missing/data.json",
            "plugins/**",
            "src/ghost_loader.ts",
        ]
        .into_iter()
        .collect();
        assert_eq!(files, expected, "{findings:#?}");

        // Inert rule globs, uncommitted generatedSources output key, and `reads: []` must never trigger.
        assert!(!files.contains("docs/**"));
        assert!(!files.contains(".changeset/**"));
        assert!(!files.contains("dist/schema.ts"));
        assert!(!files.contains("src/reader.ts"));

        // Evidence on dead generatedSources value explicitly mentions expand_generated fail-open.
        let gen_dead = findings.iter().find(|f| f.file.as_deref() == Some("missing/gen/**")).unwrap();
        assert!(gen_dead.evidence.iter().any(|e| e.contains("expand_generated")), "{gen_dead:#?}");
        let gen_empty = findings.iter().find(|f| f.file.as_deref() == Some("dist/empty.ts")).unwrap();
        assert!(gen_empty.evidence.iter().any(|e| e.contains("expand_generated")), "{gen_empty:#?}");
    }

    #[test]
    fn dead_glob_findings_has_zero_false_positives_on_starter_config() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let run_git = |args: &[&str]| {
            let st = std::process::Command::new("git").args(args).current_dir(dir).status().unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        run_git(&["init", "-q", "-b", "main"]);
        run_git(&["config", "user.email", "t@example.com"]);
        run_git(&["config", "user.name", "Test"]);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("Cargo.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n").unwrap();
        std::fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();
        run_git(&["add", "-A"]);
        run_git(&["commit", "-q", "-m", "init"]);

        let repo = Repo::open(dir).unwrap();
        let text = crate::init::starter(&repo).unwrap();
        let cfg = Config::parse(&text).unwrap();
        let tree = repo.tree("HEAD").unwrap();
        let dead = dead_glob_findings(&tree, &cfg);
        assert!(dead.is_empty(), "expected 0 dead-glob false positives on starter config, got: {dead:#?}");
    }

    #[test]
    fn hotspot_findings_respects_file_check_and_project_thresholds() {
        // Below 20 files -> 0 findings even for wide patterns.
        let small_paths: Vec<String> = (0..10).map(|i| format!("pkg/f{i}.json")).collect();
        let small_refs: Vec<&str> = small_paths.iter().map(String::as_str).collect();
        let small_tree = tree_with(&small_refs);
        let cfg_wide = Config::parse(r#"{
            "schema": 1,
            "globalInvalidators": ["**/*.json", "package.json"],
            "rules": [{ "paths": ["src/**"], "run": ["all"], "why": "wide" }],
            "checks": {
                "a:test": { "project": "a", "command": "true" },
                "b:test": { "project": "b", "command": "true" },
                "c:test": { "project": "c", "command": "true" }
            }
        }"#).unwrap();
        assert!(hotspot_findings(&small_tree, &cfg_wide, 2).is_empty());

        // 25 files: 6 JSON + 19 TS under src/.
        let mut paths: Vec<String> = vec!["package.json".into()];
        for i in 1..6 {
            paths.push(format!("config/c{i}.json"));
        }
        for i in 0..19 {
            paths.push(format!("src/f{i}.ts"));
        }
        let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
        let tree = tree_with(&refs);

        // Single-project repo: flags `**/*.json` (6/25 = 24% >= 10% and >= 5), skips `run: ["all"]`.
        let single_proj = hotspot_findings(&tree, &cfg_wide, 1);
        assert_eq!(single_proj.len(), 1, "{single_proj:#?}");
        assert_eq!(single_proj[0].kind, FindingKind::Imprecise);
        assert_eq!(single_proj[0].file.as_deref(), Some("**/*.json"));

        // Multi-project repo with >= 3 checks: flags both `**/*.json` and `rules[0]` (`src/**`, 19/25 = 76% >= 50%).
        let multi_proj = hotspot_findings(&tree, &cfg_wide, 2);
        assert_eq!(multi_proj.len(), 2, "{multi_proj:#?}");
        assert!(multi_proj.iter().all(|f| f.kind == FindingKind::Imprecise));
        assert!(multi_proj.iter().any(|f| f.file.as_deref() == Some("**/*.json")));
        assert!(multi_proj.iter().any(|f| f.what.contains("rules[0]")));

        // Fewer than 3 checks: `run: ["all"]` is NOT flagged even when project_count > 1.
        let cfg_two_checks = Config::parse(r#"{
            "schema": 1,
            "rules": [{ "paths": ["src/**"], "run": ["all"], "why": "wide" }],
            "checks": {
                "a:test": { "project": "a", "command": "true" },
                "b:test": { "project": "b", "command": "true" }
            }
        }"#).unwrap();
        assert!(hotspot_findings(&tree, &cfg_two_checks, 2).is_empty());
    }

    #[test]
    fn repo_findings_single_pass_reports_generated_fallbacks_barrels_and_dead_globs() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let run_git = |args: &[&str]| {
            let st = std::process::Command::new("git").args(args).current_dir(dir).status().unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        run_git(&["init", "-q", "-b", "main"]);
        run_git(&["config", "user.email", "t@example.com"]);
        run_git(&["config", "user.name", "Test"]);
        std::fs::create_dir_all(dir.join("src/tests")).unwrap();
        std::fs::write(dir.join("package.json"), r#"{"name":"app"}"#).unwrap();
        std::fs::write(dir.join("src/a.ts"), "export const a = 1;\n").unwrap();
        std::fs::write(dir.join("src/b.ts"), "export const b = 2;\n").unwrap();
        std::fs::write(dir.join("src/index.ts"), "export { a } from './a';\nexport { b } from './b';\n").unwrap();
        for i in 1..=4 {
            let body = if i <= 2 {
                "import { a } from '../index';\nimport { client } from '../gen/client';\nexport const x = [a, client];\n"
            } else {
                "import { a } from '../index';\nexport const x = a;\n"
            };
            std::fs::write(dir.join(format!("src/tests/t{i}.test.ts")), body).unwrap();
        }
        run_git(&["add", "-A"]);
        run_git(&["commit", "-q", "-m", "init"]);

        let cfg = Config::parse(r#"{
            "schema": 1,
            "generated": ["src/gen/**"],
            "checks": {
                "app:test": {
                    "project": "app",
                    "kind": "mapped",
                    "command": "true",
                    "entrypoints": ["src/tests/*.test.ts"],
                    "inputs": ["missing/fixture.json"]
                }
            }
        }"#).unwrap();
        let repo = Repo::open(dir).unwrap();
        let shared = SharedParseCache::new();
        let findings = repo_findings(&repo, &cfg, "HEAD", Some(Arc::clone(&shared))).unwrap();

        assert!(shared.stats().2 > 0, "expected shared parse cache to be populated");
        // 1 barrel hotspot + 1 deduplicated generated fallback + 1 dead input glob.
        let barrels: Vec<_> = findings.iter().filter(|f| f.file.as_deref() == Some("src/index.ts")).collect();
        assert_eq!(barrels.len(), 1, "{findings:#?}");
        assert_eq!(barrels[0].kind, FindingKind::Imprecise);

        let gen_hotspots: Vec<_> = findings.iter().filter(|f| f.file.as_deref() == Some("src/gen/client")).collect();
        assert_eq!(gen_hotspots.len(), 1, "expected deduplicated generated fallback per (check, output): {findings:#?}");
        assert_eq!(gen_hotspots[0].kind, FindingKind::Imprecise);
        assert!(gen_hotspots[0].fix.contains("generatedSources"), "{gen_hotspots:#?}");
        assert!(gen_hotspots[0].evidence[0].contains("t1.test.ts") && gen_hotspots[0].evidence[0].contains("t2.test.ts"), "{gen_hotspots:#?}");

        let dead_inputs: Vec<_> = findings.iter().filter(|f| f.kind == FindingKind::Structure && f.file.as_deref() == Some("missing/fixture.json")).collect();
        assert_eq!(dead_inputs.len(), 1, "{findings:#?}");
    }
}
