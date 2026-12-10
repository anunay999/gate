//! `gate diagnose`: what is broken, flaky, slow or imprecise, each with the
//! evidence and the smallest fix. Written for an agent to act on: every
//! finding names a file, a test or a config field.

use crate::config::{Config, Kind, Tier};
use crate::learn;
use crate::record::Hist;
use crate::replay::Report;
use crate::shard::Timings;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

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

/// Every undeclared reader of every mapped check at `rev`.
pub fn undeclared_reads(repo: &crate::git::Repo, cfg: &Config, rev: &str) -> Result<Vec<UndeclaredRead>> {
    let tree = repo.tree(rev)?;
    let graph = crate::graph::Graph::build(repo, &tree, cfg)?;
    let mut importer = crate::imports::Importer::new();
    let mut out = Vec::new();
    for (id, c) in cfg.checks.iter().filter(|(_, c)| c.kind == Kind::Mapped) {
        let entry = crate::config::globset(&c.entrypoints)?;
        let tests: Vec<String> = tree.files.keys().filter(|p| entry.is_match(p.as_str())).cloned().collect();
        // Setup files the runner loads into every test, as the engine maps them.
        let root = format!("{}/", graph.projects.get(&c.project).map(|p| p.root.as_str()).unwrap_or("\u{0}"));
        let implicit_set = crate::config::globset(&crate::engine::IMPLICIT_ENTRYPOINTS.map(String::from))?;
        let implicit: Vec<String> = tree.files.keys().filter(|p| p.starts_with(&root) && crate::imports::is_code(p) && implicit_set.is_match(p.as_str()) && !entry.is_match(p.as_str())).cloned().collect();
        let all: Vec<String> = tests.iter().chain(&implicit).cloned().collect();
        let map = importer.map(repo, &tree, &graph, &crate::imports::MapOptions::for_check(cfg, c)?, &all)?;
        for file in &map.undeclared_reads {
            let one = [file.clone()].into();
            let every = !map.entrypoints_reaching(&implicit, &one).is_empty();
            out.push(UndeclaredRead {
                check: id.clone(),
                project: c.project.clone(),
                file: file.clone(),
                via_setup: every,
                tests: if every { tests.len() } else { map.entrypoints_reaching(&tests, &one).len() },
                suggest: crate::imports::suggest_reads(repo, &tree, &graph, file)?,
            });
        }
    }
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

pub fn diagnose(i: &Inputs) -> Vec<Finding> {
    let mut out: Vec<Finding> = Vec::new();

    // Broken and flaky, from what just ran.
    let mut outcomes: BTreeMap<(String, String, String), (Vec<&Case>, bool)> = BTreeMap::new();
    for r in i.results {
        for c in &r.cases {
            let e = outcomes.entry((r.check.clone(), c.file.clone(), c.name.clone())).or_default();
            match c.outcome {
                Outcome::Failed => e.0.push(c),
                Outcome::Passed => e.1 = true,
                Outcome::Skipped => {}
            }
        }
    }
    for ((check, file, name), (failed, passed)) in &outcomes {
        let Some(first) = failed.first() else { continue };
        let evidence: Vec<String> = first.message.lines().map(str::to_string).collect();
        if *passed {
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
        let has_case = out.iter().any(|f| f.kind == FindingKind::Broken && f.check.as_deref() == Some(r.check.as_str()));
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
            let touch = code.filter(|c| !matches!(c, crate::record::Code::RankedHighRisk | crate::record::Code::ShadowMode)).map(|c| crate::predict::Touch::of(Some(c)));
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
        }
        let plan = learn::plan(i.cfg, report, u64::MAX);
        for step in plan.steps.iter().filter(|s| s.why.contains("skipped")) {
            out.push(Finding { kind: FindingKind::Imprecise, check: Some(step.check.clone()), file: None, test: None, what: "The rules skipped this check on a commit where it then failed".into(), evidence: vec![step.why.clone()], fix: "Add a rule, input or edge covering the changed files; keep the check in shadow mode until then".into(), needs_review: true, probability: None });
        }
        for note in plan.notes {
            let (what, fix) = note.split_once(". ").map(|(a, b)| (a.to_string(), b.to_string())).unwrap_or((note.clone(), String::new()));
            out.push(Finding { kind: FindingKind::Imprecise, check: None, file: None, test: None, what, evidence: vec![], fix, needs_review: true, probability: None });
        }
    }
    // Structure: checks that should exist, and checks at the wrong stage.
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
        let p50 = i.history.get(id).map(|h| h.p50_seconds).unwrap_or(0);
        if p50 == 0 {
            continue;
        }
        let fits = if p50 <= LOCAL_SECONDS { Tier::Local } else if p50 <= PUSH_SECONDS { Tier::Push } else { Tier::Ready };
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
    out.sort_by(|a, b| a.kind.cmp(&b.kind));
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
