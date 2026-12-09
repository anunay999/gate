//! Replay over history: run the engine on every commit CI already tested and
//! compare its decision with what CI actually found. Every real failure the
//! decision would have skipped is a miss; every job it would have skipped is
//! a saving. This is also what shadow mode computes on live runs.

use crate::actions::{epoch, Job, Run};
use crate::config::{Config, Mode, Tier};
use crate::cost::{billed, job_family};
use crate::engine::{decide, Engine, Facts};
use crate::git::Repo;
use crate::ledger::Ledger;
use crate::record::{code_name, Code, Hist, Lookup, Record};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct Options {
    pub workflow: String,
    pub records_dir: Option<PathBuf>,
    pub threads: usize,
    pub limit: Option<usize>,
    /// Keep every commit with a failed job, and one pull request (or main commit) in N of the rest.
    /// Failure numbers stay exact; cost per pull request is measured on the sampled ones.
    pub sample: Option<u64>,
    /// Write one training row per (commit, check) here, for `gate train`.
    pub export_rows: Option<PathBuf>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Miss {
    pub check: String,
    pub sha: String,
    pub tier: String,
    pub pull: Option<String>,
    pub jobs: Vec<String>,
    pub changed: Vec<String>,
    pub changed_files: usize,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CheckStats {
    pub commits: u64,
    pub would_run: u64,
    pub failures: u64,
    pub flaky: u64,
    pub misses: u64,
    pub caught_at_push: u64,
    pub file_subset_runs: u64,
    pub minutes_before: f64,
    pub minutes_after: f64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Report {
    pub policy: String,
    pub first_run: String,
    pub last_run: String,
    pub pr_commits: u64,
    pub main_commits: u64,
    pub release_commits: u64,
    pub unavailable_commits: u64,
    pub failing_commits: u64,
    pub failures: u64,
    pub infra_failures: u64,
    pub flaky_on_same_commit: u64,
    pub flaky_on_same_hash: u64,
    /// Counted as flaky on the same hash, but the decision skipped the check: an input the map does
    /// not know about (an undeclared dependency) looks exactly like this, so each one needs a look.
    pub unexplained: Vec<Miss>,
    /// Failures on inputs that had already failed on an earlier commit: the change did not cause them.
    pub inherited_failures: u64,
    /// Main failures on a skipped check whose last change the decision would have run and CI did not.
    pub inherited_untested: u64,
    pub misses: Vec<Miss>,
    pub main_failures: u64,
    pub main_misses: Vec<Miss>,
    /// Pull request failures on commits that have a push tier (release pull requests do not).
    pub push_failures: u64,
    pub push_failures_caught: u64,
    pub push_failing_commits_caught: u64,
    pub unmapped_failing_jobs: BTreeMap<String, u64>,
    pub fallbacks: BTreeMap<String, u64>,
    pub reasons: BTreeMap<String, u64>,
    pub checks: BTreeMap<String, CheckStats>,
    pub merged_pulls: u64,
    pub pushes_per_pull: f64,
    pub minutes_per_pull_before: f64,
    pub minutes_per_pull_after: f64,
    pub usd_before: f64,
    pub usd_after: f64,
    pub signal_seconds_before_p50: u64,
    pub signal_seconds_after_p50: u64,
    pub release_minutes_before: f64,
    pub release_minutes_after: f64,
    pub decide_ms_p50: u64,
    pub decide_ms_p95: u64,
    pub decide_ms_max: u64,
    pub records_written: u64,
    pub ledger_entries: usize,
    /// Durations and failure rates as they stood after the last commit.
    pub history: BTreeMap<String, Hist>,
}

struct Unit {
    sha: String,
    base: String,
    tier: Tier,
    pull: Option<String>,
    created: i64,
    run_ids: Vec<u64>,
}

fn job_matches(pattern: &str, name: &str) -> bool {
    let last = name.rsplit(" / ").next().unwrap_or(name);
    match pattern.strip_suffix('*') {
        Some(prefix) => last.starts_with(prefix),
        None => last == pattern || job_family(name) == pattern,
    }
}

/// The first-parent tip of `branch` at time `at`.
fn tip_at(tips: &HashMap<String, Vec<(i64, String)>>, branch: &str, at: i64) -> Option<String> {
    let list = tips.get(branch)?;
    let n = list.partition_point(|(t, _)| *t <= at);
    (n > 0).then(|| list[n - 1].1.clone())
}

/// Whether a CI job belongs to a check: by a name in `ciJobs`, or because the
/// generated workflow named the job after the check.
fn claims(id: &str, check: &crate::config::Check, job: &str) -> bool {
    job_family(job) == id || check.ci_jobs.iter().any(|p| job_matches(p, job))
}

/// What CI found on one commit.
struct Found {
    /// Per check: jobs that failed and never passed, jobs that failed and passed, any pass.
    checks: BTreeMap<String, (Vec<String>, Vec<String>, bool)>,
    infra_failures: u64,
    unmapped_failing: Vec<String>,
}

fn outcomes(cfg: &Config, unit_jobs: &[&Job]) -> Found {
    let mut found = Found { checks: BTreeMap::new(), infra_failures: 0, unmapped_failing: Vec::new() };
    let mut by_name: BTreeMap<&str, (bool, bool)> = BTreeMap::new();
    for j in unit_jobs {
        let e = by_name.entry(j.name.as_str()).or_default();
        // A job that died installing dependencies says nothing about the change.
        let first_failed = j.steps.iter().find(|s| s.conclusion.as_deref() == Some("failure")).map(|s| s.name.as_str());
        let infra = first_failed.is_some_and(|n| cfg.ci_infra_steps.iter().any(|p| match p.strip_suffix('*') {
            Some(prefix) => n.starts_with(prefix),
            None => n == p,
        }));
        match j.conclusion.as_deref() {
            Some("failure") if infra => found.infra_failures += 1,
            Some("failure") => e.0 = true,
            Some("success") => e.1 = true,
            _ => {}
        }
    }
    for (name, (failed, passed)) in &by_name {
        if cfg.ci_ignore_jobs.iter().any(|p| job_matches(p, name)) {
            continue;
        }
        let owners: Vec<&String> = cfg.checks.iter().filter(|(id, c)| claims(id, c, name)).map(|(id, _)| id).collect();
        if owners.is_empty() && *failed && !*passed {
            found.unmapped_failing.push(name.to_string());
        }
        for id in owners {
            let e = found.checks.entry(id.clone()).or_default();
            if *failed && !*passed {
                e.0.push(name.to_string());
            } else if *failed {
                e.1.push(name.to_string());
            } else if *passed {
                e.2 = true;
            }
        }
    }
    found
}

/// Adds one commit's outcomes to the history later decisions read.
fn learn(cfg: &Config, found: &BTreeMap<String, (Vec<String>, Vec<String>, bool)>, unit_jobs: &[&Job], counters: &mut BTreeMap<String, (u32, u32)>, durations: &mut BTreeMap<String, Vec<u64>>) {
    for (id, (hard, _, _)) in found {
        let c = counters.entry(id.clone()).or_default();
        c.0 += 1;
        c.1 += u32::from(!hard.is_empty());
    }
    for j in unit_jobs.iter().filter(|j| j.conclusion.as_deref() == Some("success")) {
        for (id, c) in &cfg.checks {
            if claims(id, c, &j.name) {
                let v = durations.entry(id.clone()).or_default();
                let at = v.partition_point(|s| *s < j.seconds());
                v.insert(at, j.seconds());
            }
        }
    }
}

fn fnv(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn percentile(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

pub fn run(repo_dir: &Path, cfg: &Config, runs: &[Run], jobs: &[Job], opts: &Options) -> Result<Report> {
    // What would be skipped is the question, so every check is enforced here.
    let mut cfg = cfg.clone();
    cfg.mode = Mode::Enforce;
    for c in cfg.checks.values_mut() {
        c.mode = None;
    }
    let cfg = &cfg;
    let repo = Repo::open(repo_dir)?;
    let default_ref = format!("origin/{}", cfg.default_branch);
    let on_main: HashSet<String> = repo.git(&["rev-list", &default_ref])?.lines().map(str::to_string).collect();

    let mut seen_runs = HashSet::new();
    let ci_runs: Vec<&Run> = runs
        .iter()
        .filter(|r| r.name.as_deref() == Some(opts.workflow.as_str()) && seen_runs.insert(r.id))
        .filter(|r| matches!(r.conclusion.as_deref(), Some("success" | "failure")))
        .collect();
    let mut jobs_by_run: HashMap<u64, Vec<&Job>> = HashMap::new();
    let mut seen_jobs = HashSet::new();
    for j in jobs {
        if seen_jobs.insert((j.id, j.run_attempt)) {
            jobs_by_run.entry(j.run_id).or_default().push(j);
        }
    }

    // One unit per (commit, base): what a decision is made for.
    let mut units: Vec<Unit> = Vec::new();
    let mut unit_index: HashMap<(String, String), usize> = HashMap::new();
    let mut report = Report { policy: cfg.policy_hash(), ..Default::default() };
    let mut sorted_runs = ci_runs.clone();
    sorted_runs.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.id.cmp(&b.id)));
    report.first_run = sorted_runs.first().map(|r| r.created_at.clone()).unwrap_or_default();
    report.last_run = sorted_runs.last().map(|r| r.created_at.clone()).unwrap_or_default();
    let mut unavailable = BTreeSet::new();
    // Pull request heads are often fetched by id and sit on no ref, so ask the object store.
    let known: HashSet<String> = {
        let wanted: BTreeSet<&str> = sorted_runs.iter().flat_map(|r| std::iter::once(r.head_sha.as_str()).chain(r.pull_requests.iter().map(|p| p.base_sha.as_str()))).collect();
        let mut child = std::process::Command::new("git")
            .current_dir(repo_dir)
            .args(["cat-file", "--batch-check"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()?;
        let input: String = wanted.iter().map(|s| format!("{s}^{{commit}}\n")).collect();
        let mut stdin = child.stdin.take().expect("stdin is piped");
        let writer = std::thread::spawn(move || std::io::Write::write_all(&mut stdin, input.as_bytes()));
        let out = child.wait_with_output()?;
        let _ = writer.join();
        String::from_utf8_lossy(&out.stdout).lines().zip(&wanted).filter(|(l, _)| !l.ends_with("missing")).map(|(_, s)| s.to_string()).collect()
    };
    let t_setup = Instant::now();
    let mut tips: HashMap<String, Vec<(i64, String)>> = HashMap::new();
    for branch in std::iter::once(&cfg.default_branch).chain(&cfg.release_branches) {
        if let Ok(out) = repo.git(&["log", "--first-parent", "--format=%ct %H", &format!("origin/{branch}")]) {
            let mut list: Vec<(i64, String)> = out.lines().filter_map(|l| l.split_once(' ')).filter_map(|(t, h)| Some((t.parse().ok()?, h.to_string()))).collect();
            list.sort();
            tips.insert(branch.clone(), list);
        }
    }
    for r in &sorted_runs {
        if !jobs_by_run.contains_key(&r.id) {
            continue;
        }
        if unit_index.keys().any(|_| false) || !known.contains(&r.head_sha) {
            unavailable.insert(r.head_sha.clone());
            continue;
        }
        let (tier, base, pull) = if r.event == "pull_request" {
            // The API drops a run's pull request once its branch is gone, so the
            // base is the target branch's tip when the run started. Today's tip
            // already contains a merged commit and would show no change at all.
            let pr = r.pull_requests.first();
            let branch = r.head_branch.clone().unwrap_or_default();
            let release = match pr {
                Some(p) => cfg.release_branches.contains(&p.base),
                None => branch == cfg.default_branch,
            };
            let target = match pr {
                Some(p) => p.base.clone(),
                None if release => cfg.release_branches.first().cloned().unwrap_or_default(),
                None => cfg.default_branch.clone(),
            };
            let at = epoch(&r.created_at).unwrap_or(0);
            // The API reports the base branch's tip as of the fetch, not of the run, so it is not used.
            let Some(base) = tip_at(&tips, &target, at) else {
                unavailable.insert(r.head_sha.clone());
                continue;
            };
            (if release { Tier::Release } else { Tier::Ready }, base, Some(pr.map(|p| format!("#{}", p.number)).unwrap_or(branch)))
        } else if r.event == "push" && r.head_branch.as_deref() == Some(cfg.default_branch.as_str()) {
            (Tier::Main, format!("{}^", r.head_sha), None)
        } else {
            continue;
        };
        let key = (r.head_sha.clone(), base.clone());
        let i = *unit_index.entry(key).or_insert_with(|| {
            units.push(Unit { sha: r.head_sha.clone(), base: base.clone(), tier, pull, created: epoch(&r.created_at).unwrap_or(0), run_ids: vec![] });
            units.len() - 1
        });
        units[i].run_ids.push(r.id);
    }
    report.unavailable_commits = unavailable.len() as u64;
    eprintln!("gate: {} decisions to make ({} commits unavailable), setup took {:?}", units.len(), unavailable.len(), t_setup.elapsed());
    if let Some(n) = opts.limit {
        units.truncate(n);
    }
    let in_sample = |u: &Unit| match opts.sample {
        Some(n) if n > 1 => fnv(u.pull.as_deref().unwrap_or(&u.sha)) % n == 0,
        _ => true,
    };
    // Units sampled out get no decision, but their outcomes still feed the
    // history later decisions read, so a sampled replay decides as a full one does.
    let failed = |u: &Unit| u.run_ids.iter().any(|id| jobs_by_run.get(id).is_some_and(|js| js.iter().any(|j| j.conclusion.as_deref() == Some("failure"))));
    let decided: Vec<bool> = units.iter().map(|u| opts.sample.is_none() || in_sample(u) || failed(u)).collect();
    if opts.sample.is_some() {
        eprintln!("gate: sampled down to {} decisions", decided.iter().filter(|d| **d).count());
    }

    // Facts are a pure function of two trees, so they are computed in parallel.
    let todo: Vec<&Unit> = units.iter().zip(&decided).filter(|(_, d)| **d).map(|(u, _)| u).collect();
    let threads = opts.threads.max(1).min(todo.len().max(1));
    let chunk = todo.len().div_ceil(threads).max(1);
    let mut computed: Vec<Option<(Facts, u64)>> = Vec::with_capacity(todo.len());
    let results: Vec<Vec<Option<(Facts, u64)>>> = std::thread::scope(|s| {
        let handles: Vec<_> = todo
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || {
                    let repo = Repo::open(repo_dir).expect("repo opens");
                    let mut engine = Engine::new();
                    // History predates some projects; a check for one is simply not affected then.
                    engine.lenient = true;
                    part.iter()
                        .enumerate()
                        .map(|(n, u)| {
                            if n > 0 && n % 500 == 0 {
                                eprintln!("gate: a worker reached {n} of {}", part.len());
                            }
                            // Main compares with its first parent, a pull request with its merge base.
                            let diff_base = if u.tier == Tier::Main { repo.rev_parse(&u.base) } else { repo.merge_base(&u.base, &u.sha) };
                            let Ok(diff_base) = diff_base else { return None };
                            let t = Instant::now();
                            match engine.facts(&repo, cfg, &u.base, &u.sha, &diff_base) {
                                Ok(f) => Some((f, t.elapsed().as_millis() as u64)),
                                Err(e) => {
                                    eprintln!("gate: no decision for {}: {e:#}", &u.sha[..10]);
                                    None
                                }
                            }
                        })
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("worker finishes")).collect()
    });
    for part in results {
        computed.extend(part);
    }
    let mut computed = computed.into_iter();
    let facts: Vec<Option<(Facts, u64)>> = decided.iter().map(|d| if *d { computed.next().flatten() } else { None }).collect();

    // A check counts as added work only once its job existed in CI.
    let first_seen: BTreeMap<String, i64> = {
        let created: HashMap<u64, i64> = ci_runs.iter().map(|r| (r.id, epoch(&r.created_at).unwrap_or(0))).collect();
        let mut seen: BTreeMap<String, i64> = BTreeMap::new();
        for j in jobs {
            let Some(at) = created.get(&j.run_id) else { continue };
            for (id, c) in &cfg.checks {
                if claims(id, c, &j.name) {
                    let e = seen.entry(id.clone()).or_insert(*at);
                    *e = (*e).min(*at);
                }
            }
        }
        seen
    };
    let mut order: Vec<usize> = (0..units.len()).collect();
    order.sort_by_key(|i| (units[*i].created, units[*i].sha.clone()));
    // A pull request's last push runs at the ready tier; every earlier one at the push tier.
    let mut last_push: HashMap<&str, usize> = HashMap::new();
    for &i in &order {
        if let (Tier::Ready, Some(p)) = (units[i].tier, units[i].pull.as_deref()) {
            last_push.insert(p, i);
        }
    }
    let mut ledger = Ledger::empty();
    // History as it stood before each commit: (runs, failures) and sorted durations per check.
    let mut counters: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    let mut durations: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let mut decide_ms: Vec<u64> = Vec::new();
    let mut untested: BTreeSet<String> = BTreeSet::new();
    let mut hash_outcomes: HashMap<(String, String), (bool, bool)> = HashMap::new();
    // (check, hash, unit, was a miss, tier, jobs)
    let mut hard: Vec<(String, String, usize, bool, bool, Vec<String>)> = Vec::new();
    let mut by_pull: BTreeMap<String, Vec<(usize, f64, f64, f64, f64, f64, f64)>> = BTreeMap::new();
    let (mut signal_before, mut signal_after) = (Vec::new(), Vec::new());
    if let Some(dir) = &opts.records_dir {
        std::fs::create_dir_all(dir)?;
    }
    let mut rows_out = match &opts.export_rows {
        Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
        None => None,
    };

    for i in order {
        let u = &units[i];
        let unit_jobs: Vec<&Job> = u.run_ids.iter().flat_map(|id| jobs_by_run.get(id).into_iter().flatten().copied()).collect();
        let found = outcomes(cfg, &unit_jobs);
        let Some((f, facts_ms)) = &facts[i] else {
            if decided[i] {
                report.unavailable_commits += 1;
            }
            learn(cfg, &found.checks, &unit_jobs, &mut counters, &mut durations);
            continue;
        };
        let t = Instant::now();
        let lookups: BTreeMap<String, Lookup> = f
            .checks
            .iter()
            .filter(|(_, cf)| cf.reason.is_some())
            .map(|(id, cf)| (id.clone(), Lookup { hash: cf.hash.clone(), hit: ledger.has(id, &cf.hash).then(|| "ledger".to_string()) }))
            .collect();
        let history: BTreeMap<String, Hist> = cfg
            .checks
            .keys()
            .map(|id| {
                let (n, fails) = counters.get(id).copied().unwrap_or((0, 0));
                let (p50, p90) = durations.get(id).map(|v| (v[v.len() / 2], percentile(v, 0.9))).unwrap_or((0, 0));
                (id.clone(), Hist { p50_seconds: p50, p90_seconds: p90, fail_permille: if n >= 20 { fails * 1000 / n } else { 0 } })
            })
            .collect();
        report.history = history.clone();
        let full = decide(cfg, f, u.tier, "replay", &lookups, &history)?;
        let push: Option<Record> = if u.tier == Tier::Ready { Some(decide(cfg, f, Tier::Push, "replay", &lookups, &history)?) } else { None };
        decide_ms.push(facts_ms + t.elapsed().as_millis() as u64);
        if let Some(dir) = &opts.records_dir {
            std::fs::write(dir.join(format!("{}-{}.json", &u.sha[..12], u.tier.as_str())), full.to_json())?;
            report.records_written += 1;
        }
        match u.tier {
            Tier::Ready => report.pr_commits += 1,
            Tier::Main => report.main_commits += 1,
            _ => report.release_commits += 1,
        }
        for fb in &full.fallbacks {
            *report.fallbacks.entry(format!("{} {}", fb.check, fb.code)).or_default() += 1;
        }
        let runs_full: HashMap<&str, &crate::record::RunItem> = full.run.iter().map(|r| (r.check.as_str(), r)).collect();
        let runs_push: HashSet<&str> = push.iter().flat_map(|p| p.run.iter().map(|r| r.check.as_str())).collect();
        let pushed_early = u.tier == Tier::Ready && u.pull.as_deref().is_some_and(|p| last_push.get(p) != Some(&i));
        for r in &full.run {
            *report.reasons.entry(format!("run {}", code_name(r.reason.code))).or_default() += 1;
        }
        for s in &full.skipped {
            *report.reasons.entry(format!("skip {}", code_name(s.reason.code))).or_default() += 1;
        }
        let skip_code: HashMap<&str, Code> = full.skipped.iter().map(|s| (s.check.as_str(), s.reason.code)).collect();

        report.infra_failures += found.infra_failures;
        for name in &found.unmapped_failing {
            *report.unmapped_failing_jobs.entry(job_family(name)).or_default() += 1;
        }
        let outcome = &found.checks;
        let untested_before = untested.clone();
        // On main: a check the decision would run but CI's own filters skipped leaves
        // its inputs untested. A later failure with no change of its own started there.
        if u.tier == Tier::Main {
            for id in cfg.checks.keys() {
                if outcome.contains_key(id.as_str()) {
                    untested.remove(id);
                } else if runs_full.contains_key(id.as_str()) {
                    untested.insert(id.clone());
                }
            }
        }
        learn(cfg, outcome, &unit_jobs, &mut counters, &mut durations);
        for (id, (hard_jobs, flaky_jobs, passed)) in outcome {
            let stats = report.checks.entry(id.to_string()).or_default();
            let hash = f.checks[id.as_str()].hash.clone();
            let entry = hash_outcomes.entry((id.to_string(), hash.clone())).or_default();
            if !hard_jobs.is_empty() {
                entry.1 = true;
                let mut missed = skip_code.get(id.as_str()) == Some(&Code::NotAffected);
                if missed && u.tier == Tier::Main && untested_before.contains(id) {
                    report.inherited_untested += 1;
                    missed = false;
                }
                hard.push((id.to_string(), hash, i, missed, runs_push.contains(id.as_str()), hard_jobs.clone()));
                if runs_full.get(id.as_str()).is_some_and(|r| r.files.is_some()) {
                    stats.file_subset_runs += 1;
                }
            } else if !flaky_jobs.is_empty() {
                stats.flaky += 1;
                report.flaky_on_same_commit += 1;
                entry.0 = true;
                entry.1 = true;
            } else if *passed {
                entry.0 = true;
                // Only work the simulated run did lands in the ledger, as in the real gate job.
                let simulated = if pushed_early { runs_push.contains(id.as_str()) } else { runs_full.contains_key(id.as_str()) };
                if simulated {
                    ledger.remember(id, &f.checks[id.as_str()].hash);
                }
            }
        }
        if let Some(w) = rows_out.as_mut() {
            let diff = crate::predict::summarize(f.changed.iter().map(|c| c.path.clone()));
            for (id, check) in &cfg.checks {
                let cf = &f.checks[id];
                let seen = outcome.get(id.as_str());
                if cf.reason.is_none() && seen.is_none() {
                    continue;
                }
                let item = runs_full.get(id.as_str());
                let row = crate::predict::Row {
                    t: u.created,
                    sha: u.sha.clone(),
                    pull: u.pull.clone(),
                    tier: u.tier.as_str().to_string(),
                    check: id.clone(),
                    reason: item.map(|r| code_name(r.reason.code)),
                    proximity: cf.proximity,
                    deferred: item.is_some_and(|r| r.layer == crate::record::Layer::Required) && check.from > Tier::Push,
                    push: runs_push.contains(id.as_str()),
                    est_seconds: item.map(|r| r.est_seconds).unwrap_or_else(|| history.get(id).map(|h| h.p50_seconds).filter(|s| *s > 0).unwrap_or(check.estimate_seconds)),
                    hash: cf.hash.clone(),
                    outcome: seen.map(|(hard, flaky, _)| if !hard.is_empty() { "fail" } else if !flaky.is_empty() { "flaky" } else { "pass" }.to_string()),
                    files: diff.files,
                    test_files: diff.test_files,
                    keys: diff.keys.clone(),
                    hist_fail: history.get(id).map(|h| h.fail_permille).unwrap_or(0),
                };
                std::io::Write::write_all(w, (serde_json::to_string(&row)? + "\n").as_bytes())?;
            }
        }

        // Cost: the jobs CI ran, kept or dropped by the decision.
        let (mut before, mut after_full, mut after_push) = (0f64, 0f64, 0f64);
        let (mut usd_before, mut usd_full, mut usd_push) = (0f64, 0f64, 0f64);
        let run_created: HashMap<u64, i64> = ci_runs.iter().filter(|r| u.run_ids.contains(&r.id)).map(|r| (r.id, epoch(&r.created_at).unwrap_or(0))).collect();
        let (mut sig_b, mut sig_a) = (0i64, 0i64);
        let mut ran: HashSet<&str> = HashSet::new();
        for j in &unit_jobs {
            let (_, billed_s, usd) = billed(cfg, j);
            let minutes = billed_s as f64 / 60.0;
            let owners: Vec<&str> = cfg.checks.iter().filter(|(id, c)| claims(id, c, &j.name)).map(|(id, _)| id.as_str()).collect();
            // Aggregate and change-detection jobs go away; the plan and gate jobs replace them below.
            let replaced = cfg.ci_ignore_jobs.iter().any(|p| job_matches(p, &j.name));
            let keep_full = !replaced && (owners.is_empty() || owners.iter().any(|o| runs_full.contains_key(o)));
            let keep_push = !replaced && (owners.is_empty() || owners.iter().any(|o| runs_push.contains(o)));
            before += minutes;
            usd_before += usd;
            if keep_full {
                after_full += minutes;
                usd_full += usd;
            }
            if keep_push {
                after_push += minutes;
                usd_push += usd;
            }
            let done = j.completed_at.as_deref().and_then(epoch).unwrap_or(0) - run_created.get(&j.run_id).copied().unwrap_or(0);
            if done > 0 && done < 7200 {
                sig_b = sig_b.max(done);
                if keep_push {
                    sig_a = sig_a.max(done);
                }
            }
            for o in owners {
                ran.insert(o);
                let s = report.checks.entry(o.to_string()).or_default();
                s.minutes_before += minutes;
                if runs_full.contains_key(o) {
                    s.minutes_after += minutes;
                }
            }
        }
        // The generated workflow's fixed jobs (plan and gate), a billing unit each.
        {
            let (rate, unit) = cfg.runners.get("small").map(|r| (r.usd_per_minute, r.billing_unit_seconds.max(1))).unwrap_or((0.0, 60));
            let minutes = crate::generate::FIXED_JOBS as f64 * unit as f64 / 60.0;
            after_full += minutes;
            after_push += minutes;
            usd_full += minutes * rate;
            usd_push += minutes * rate;
        }
        // Work the decision adds: checks it requires that CI's filters skipped.
        for (id, item) in &runs_full {
            if !ran.contains(id) && first_seen.get(*id).is_some_and(|t| *t <= u.created) {
                let (rate, unit) = cfg.runners.get(&item.runner).map(|r| (r.usd_per_minute, r.billing_unit_seconds.max(1))).unwrap_or((0.0, 60));
                let per = item.est_seconds.div_ceil(item.shards as u64).div_ceil(unit) * unit * item.shards as u64;
                let minutes = per as f64 / 60.0;
                after_full += minutes;
                usd_full += minutes * rate;
                if runs_push.contains(id) {
                    after_push += minutes;
                    usd_push += minutes * rate;
                }
                report.checks.entry(id.to_string()).or_default().minutes_after += minutes;
            }
        }
        for id in outcome.keys() {
            let s = report.checks.entry(id.to_string()).or_default();
            s.commits += 1;
            if runs_full.contains_key(id.as_str()) {
                s.would_run += 1;
            }
        }
        match u.tier {
            Tier::Ready => {
                if let Some(n) = u.pull.clone().filter(|_| in_sample(u)) {
                    by_pull.entry(n).or_default().push((i, before, after_full, after_push, usd_before, usd_full, usd_push));
                }
                if sig_b > 0 {
                    signal_before.push(sig_b as u64);
                    signal_after.push(sig_a.max(60) as u64);
                }
            }
            Tier::Release => {
                report.release_minutes_before += before;
                report.release_minutes_after += after_full;
            }
            _ => {}
        }
    }

    // A failure whose exact inputs also passed somewhere is flaky by definition.
    let mut failed_before: HashSet<(String, String)> = HashSet::new();
    // Ready-tier commits with a counted failure, and those the push tier caught one of.
    let (mut failing, mut caught) = (BTreeSet::new(), BTreeSet::new());
    for (check, hash, i, missed, caught_push, job_names) in hard {
        let u = &units[i];
        let stats = report.checks.entry(check.clone()).or_default();
        if hash_outcomes.get(&(check.clone(), hash.clone())).is_some_and(|o| o.0) {
            stats.flaky += 1;
            report.flaky_on_same_hash += 1;
            if missed {
                report.unexplained.push(Miss {
                    check: check.clone(),
                    sha: u.sha.clone(),
                    tier: u.tier.as_str().to_string(),
                    pull: u.pull.clone(),
                    jobs: job_names,
                    changed: facts[i].as_ref().unwrap().0.changed.iter().take(8).map(|c| c.path.clone()).collect(),
                    changed_files: facts[i].as_ref().unwrap().0.changed.len(),
                });
            }
            continue;
        }
        // A skipped check has the inputs of its base. If those inputs were already
        // failing there, this commit inherited the failure and did not cause it.
        let first_failure = failed_before.insert((check.clone(), hash.clone()));
        if missed && !first_failure {
            report.inherited_failures += 1;
            continue;
        }
        let f = &facts[i].as_ref().unwrap().0;
        let miss = Miss {
            check: check.clone(),
            sha: u.sha.clone(),
            tier: u.tier.as_str().to_string(),
            pull: u.pull.clone(),
            jobs: job_names,
            changed: f.changed.iter().take(8).map(|c| c.path.clone()).collect(),
            changed_files: f.changed.len(),
        };
        stats.failures += 1;
        if u.tier == Tier::Main {
            report.main_failures += 1;
            if missed {
                stats.misses += 1;
                report.main_misses.push(miss);
            }
        } else {
            report.failures += 1;
            if u.tier == Tier::Ready {
                report.push_failures += 1;
                failing.insert(i);
                if caught_push {
                    caught.insert(i);
                }
            }
            if caught_push {
                report.push_failures_caught += 1;
                stats.caught_at_push += 1;
            }
            if missed {
                stats.misses += 1;
                report.misses.push(miss);
            }
        }
    }

    report.failing_commits = failing.len() as u64;
    report.push_failing_commits_caught = caught.len() as u64;

    // Per merged pull request: every push but the last runs the push tier,
    // the last runs the ready tier.
    let (mut pushes, mut before, mut after, mut usd_b, mut usd_a) = (0usize, 0f64, 0f64, 0f64, 0f64);
    for rows in by_pull.values() {
        let last = rows.iter().max_by_key(|r| units[r.0].created).unwrap();
        if !on_main.contains(&units[last.0].sha) {
            continue;
        }
        report.merged_pulls += 1;
        pushes += rows.len();
        for r in rows {
            before += r.1;
            usd_b += r.4;
            if r.0 == last.0 {
                after += r.2;
                usd_a += r.5;
            } else {
                after += r.3;
                usd_a += r.6;
            }
        }
    }
    if report.merged_pulls > 0 {
        let n = report.merged_pulls as f64;
        report.pushes_per_pull = pushes as f64 / n;
        report.minutes_per_pull_before = before / n;
        report.minutes_per_pull_after = after / n;
    }
    report.usd_before = usd_b;
    report.usd_after = usd_a;
    signal_before.sort();
    signal_after.sort();
    report.signal_seconds_before_p50 = percentile(&signal_before, 0.5);
    report.signal_seconds_after_p50 = percentile(&signal_after, 0.5);
    decide_ms.sort();
    report.decide_ms_p50 = percentile(&decide_ms, 0.5);
    report.decide_ms_p95 = percentile(&decide_ms, 0.95);
    report.decide_ms_max = decide_ms.last().copied().unwrap_or(0);
    report.ledger_entries = ledger.len();
    Ok(report)
}

/// Upper bound on the miss rate at 95% confidence after `n` failures with
/// `k` misses (rule of three for k = 0, Wilson otherwise).
pub fn upper_bound(k: u64, n: u64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    if k == 0 {
        return (3.0 / n as f64).min(1.0);
    }
    let (z, n, p) = (1.96f64, n as f64, k as f64 / n as f64);
    ((p + z * z / (2.0 * n) + z * ((p * (1.0 - p) + z * z / (4.0 * n)) / n).sqrt()) / (1.0 + z * z / n)).min(1.0)
}

pub fn markdown(r: &Report) -> String {
    let mut o = String::new();
    let pct = |a: u64, b: u64| if b == 0 { "n/a".to_string() } else { format!("{:.1}%", a as f64 / b as f64 * 100.0) };
    let _ = writeln!(o, "# Replay report\n");
    let _ = writeln!(o, "CI runs from {} to {}. Policy `{}`.\n", r.first_run, r.last_run, r.policy);
    let _ = writeln!(o, "| Decisions | Count |\n| --- | ---: |");
    let _ = writeln!(o, "| Pull request commits | {} |\n| Main commits | {} |\n| Release pull request commits | {} |\n| Commits not in the local clone | {} |", r.pr_commits, r.main_commits, r.release_commits, r.unavailable_commits);
    let _ = writeln!(o, "\n## Safety\n");
    let _ = writeln!(o, "| Measure | Result |\n| --- | --- |");
    let _ = writeln!(o, "| Non-flaky check failures on pull requests | {} on {} commits |", r.failures, r.failing_commits);
    let _ = writeln!(o, "| Required set (ready tier) misses | **{}** (miss rate below {:.2}% at 95% confidence) |", r.misses.len(), upper_bound(r.misses.len() as u64, r.failures) * 100.0);
    let _ = writeln!(o, "| Non-flaky failures on main | {} |", r.main_failures);
    let _ = writeln!(o, "| Main failures the required set would have skipped | **{}** |", r.main_misses.len());
    let _ = writeln!(o, "| Push tier: failures caught before ready (release pull requests have no push tier) | {} of {} ({}) |", r.push_failures_caught, r.push_failures, pct(r.push_failures_caught, r.push_failures));
    let _ = writeln!(o, "| Push tier: failing commits caught | {} of {} ({}) |", r.push_failing_commits_caught, r.failing_commits, pct(r.push_failing_commits_caught, r.failing_commits));
    let _ = writeln!(o, "| Infrastructure failures (install or setup step), not counted | {} |", r.infra_failures);
    let _ = writeln!(o, "| Flaky: failed then passed on the same commit | {} |", r.flaky_on_same_commit);
    let _ = writeln!(o, "| Flaky: failed and passed on the same input hash | {} |", r.flaky_on_same_hash);
    let _ = writeln!(o, "| Of those, on a check the decision skipped: flaky, or an input the map does not know | **{}** |", r.unexplained.len());
    let _ = writeln!(o, "| Inherited: skipped check whose inputs had already failed on an earlier commit | {} |", r.inherited_failures);
    let _ = writeln!(o, "| Inherited on main: the decision would have run the check on an earlier commit that CI skipped | {} |", r.inherited_untested);
    for (title, list) in [("Misses on pull requests", &r.misses), ("Misses on main", &r.main_misses), ("Skipped checks that failed on inputs that also passed", &r.unexplained)] {
        if !list.is_empty() {
            let _ = writeln!(o, "\n### {title}\n\n| Check | Commit | PR | Failing job | Changed files |\n| --- | --- | --- | --- | --- |");
            for m in list.iter().take(60) {
                let _ = writeln!(o, "| {} | `{}` | {} | {} | {} ({} files) |", m.check, &m.sha[..10], m.pull.clone().unwrap_or_default(), m.jobs.join(", "), m.changed.iter().take(4).map(|c| format!("`{c}`")).collect::<Vec<_>>().join(", "), m.changed_files);
            }
        }
    }
    let _ = writeln!(o, "\n## Cost and speed\n");
    let _ = writeln!(o, "| Measure | Before | After |\n| --- | ---: | ---: |");
    let _ = writeln!(o, "| Billed runner minutes per merged pull request ({} merged, {:.1} tested pushes each) | {:.1} | {:.1} ({:+.0}%) |", r.merged_pulls, r.pushes_per_pull, r.minutes_per_pull_before, r.minutes_per_pull_after, if r.minutes_per_pull_before > 0.0 { (r.minutes_per_pull_after / r.minutes_per_pull_before - 1.0) * 100.0 } else { 0.0 });
    let _ = writeln!(o, "| Cost of those pull requests | ${:.0} | ${:.0} |", r.usd_before, r.usd_after);
    let _ = writeln!(o, "| Median time to the last push-tier result | {} s | {} s |", r.signal_seconds_before_p50, r.signal_seconds_after_p50);
    let _ = writeln!(o, "| Release pull request minutes | {:.0} | {:.0} |", r.release_minutes_before, r.release_minutes_after);
    let _ = writeln!(o, "\n`gate decide` took {} ms at p50, {} ms at p95 and {} ms at most. {} decision records written; the ledger ended with {} entries.", r.decide_ms_p50, r.decide_ms_p95, r.decide_ms_max, r.records_written, r.ledger_entries);
    let _ = writeln!(o, "\n## Per check\n");
    let _ = writeln!(o, "| Check | Commits CI ran it | Decision runs it | Failures | Misses | Caught at push | Flaky | Minutes before | Minutes after | Zero-miss bound |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for (id, s) in &r.checks {
        let _ = writeln!(o, "| {id} | {} | {} | {} | {} | {} | {} | {:.0} | {:.0} | {} |", s.commits, s.would_run, s.failures, s.misses, s.caught_at_push, s.flaky, s.minutes_before, s.minutes_after, if s.failures == 0 { "no failures".to_string() } else { format!("< {:.1}%", upper_bound(s.misses, s.failures) * 100.0) });
    }
    let _ = writeln!(o, "\n## Why checks ran or were skipped\n\n| Reason | Count |\n| --- | ---: |");
    for (k, v) in &r.reasons {
        let _ = writeln!(o, "| {k} | {v} |");
    }
    if !r.fallbacks.is_empty() {
        let _ = writeln!(o, "\n## Map fallbacks\n\n| Check and cause | Decisions |\n| --- | ---: |");
        for (k, v) in &r.fallbacks {
            let _ = writeln!(o, "| {k} | {v} |");
        }
    }
    if !r.unmapped_failing_jobs.is_empty() {
        let _ = writeln!(o, "\n## Failing jobs no check claims\n\n| Job | Failures |\n| --- | ---: |");
        for (k, v) in &r.unmapped_failing_jobs {
            let _ = writeln!(o, "| {k} | {v} |");
        }
    }
    o
}
