//! Time-based shards. Durations come from JUnit reports; a shard is an explicit
//! file list, so Playwright, Jest and bun run exactly what they are handed.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use crate::actions::Job;
use crate::config::Config;
use crate::testlog::JobTests;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;
use std::path::Path;

/// EWMA mean and variance (in ms and ms^2) for a single test file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileTiming {
    pub mean_ms: u64,
    pub var_ms: u64,
    pub samples: u32,
}

impl FileTiming {
    const ALPHA: f64 = 0.3;

    /// Update EWMA mean and variance with one observed duration in milliseconds.
    /// Outliers above 5× the previous mean are clamped once `samples >= 3`.
    pub fn update(&mut self, obs_ms: u64) {
        if self.samples == 0 {
            self.mean_ms = obs_ms;
            self.var_ms = 0;
            self.samples = 1;
            return;
        }
        let clamped = if self.samples >= 3 && self.mean_ms > 0 {
            obs_ms.min(self.mean_ms.saturating_mul(5))
        } else {
            obs_ms
        };
        let prev_mean = self.mean_ms as f64;
        let prev_var = self.var_ms as f64;
        let diff = clamped as f64 - prev_mean;
        let new_mean = prev_mean + Self::ALPHA * diff;
        let new_var = (1.0 - Self::ALPHA) * (prev_var + Self::ALPHA * diff * diff);
        self.mean_ms = new_mean.max(0.0).round() as u64;
        self.var_ms = new_var.clamp(0.0, u64::MAX as f64).round() as u64;
        self.samples = self.samples.saturating_add(1);
    }

    pub fn std_dev_ms(&self) -> u64 {
        (self.var_ms as f64).sqrt() as u64
    }
}

/// Priority levels for fail-fast intra-shard ordering (Elsner et al. ISSTA 2021).
pub const PRIORITY_TEST_CHANGED: u32 = 300;
pub const PRIORITY_RECENT_FAILURE: u32 = 200;
pub const PRIORITY_DIRECT_IMPORT: u32 = 100;

/// suite -> test file -> seconds (millisecond precision, stored as integer ms).
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Timings {
    #[serde(default)]
    pub suites: BTreeMap<String, BTreeMap<String, u64>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub stats: BTreeMap<String, BTreeMap<String, FileTiming>>,
}

impl Timings {
    pub fn load(path: &Path) -> Result<Timings> {
        if !path.exists() {
            return Ok(Timings::default());
        }
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)? + "\n")?;
        Ok(())
    }

    /// Fold one JUnit report into a suite's timings via EWMA. Returns files seen.
    pub fn record_junit(&mut self, suite: &str, xml: &str) -> Result<usize> {
        let doc = roxmltree::Document::parse(xml).context("parsing JUnit XML")?;
        let mut per_file: BTreeMap<String, f64> = BTreeMap::new();
        for case in doc.descendants().filter(|n| n.has_tag_name("testcase")) {
            let file = case
                .attribute("file")
                .or_else(|| case.ancestors().find_map(|a| a.attribute("file")))
                .or_else(|| case.attribute("classname"))
                .or_else(|| case.ancestors().filter(|a| a.has_tag_name("testsuite")).find_map(|a| a.attribute("name")));
            let Some(file) = file else { continue };
            let secs: f64 = case.attribute("time").and_then(|t| t.parse().ok()).unwrap_or(0.0);
            *per_file.entry(file.to_string()).or_default() += secs;
        }
        let n = per_file.len();
        let target = self.suites.entry(suite.to_string()).or_default();
        let stats_suite = self.stats.entry(suite.to_string()).or_default();
        for (file, secs) in per_file {
            let obs_ms = (secs.max(0.0) * 1000.0).round() as u64;
            let entry = stats_suite.entry(file.clone()).or_insert_with(|| match target.get(&file).copied() {
                Some(prev_ms) => FileTiming { mean_ms: prev_ms, var_ms: 0, samples: 1 },
                None => FileTiming::default(),
            });
            entry.update(obs_ms);
            target.insert(file, entry.mean_ms);
        }
        Ok(n)
    }

    /// pytest-split reads `{ "test id": seconds }`; hand it what we have.
    pub fn pytest_durations(&self, suite: &str) -> BTreeMap<String, f64> {
        self.suites.get(suite).map(|m| m.iter().map(|(k, v)| (k.clone(), *v as f64 / 1000.0)).collect()).unwrap_or_default()
    }
}

#[derive(Debug, Serialize)]
pub struct Plan {
    /// "time" when history covered at least one file, else "count".
    pub basis: &'static str,
    pub shards: Vec<Vec<String>>,
    pub seconds: Vec<f64>,
}

/// Longest-processing-time-first: sort by duration, give each file to the
/// lightest shard. A file with no history gets the median of the known ones.
pub fn plan(files: &[String], known: &BTreeMap<String, u64>, total: usize) -> Plan {
    let total = total.max(1);
    let mut durations: Vec<u64> = files.iter().filter_map(|f| known.get(f).copied()).collect();
    durations.sort();
    let basis = if durations.is_empty() { "count" } else { "time" };
    let median = durations.get(durations.len() / 2).copied().unwrap_or(1000).max(1);
    let mut weighted: Vec<(u64, &String)> = files.iter().map(|f| (known.get(f).copied().unwrap_or(median), f)).collect();
    weighted.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
    let mut shards: Vec<Vec<String>> = vec![Vec::new(); total];
    let mut load: Vec<u64> = vec![0; total];
    for (ms, file) in weighted {
        let lightest = (0..total).min_by_key(|i| (load[*i], *i)).unwrap();
        load[lightest] += ms;
        shards[lightest].push(file.clone());
    }
    for s in &mut shards {
        s.sort();
    }
    Plan { basis, shards, seconds: load.iter().map(|ms| *ms as f64 / 1000.0).collect() }
}

/// Variance-aware LPT sharding with fail-fast intra-shard ordering.
///
/// Files are assigned longest/highest-risk first using `weight = mean + std_dev`
/// to the shard minimizing upper-confidence makespan `mu_shard + sqrt(var_sum)`.
/// Within each shard, files are ordered for fastest time-to-first-failure:
/// descending priority (`TEST_FILE_CHANGED` > recent failure > direct import),
/// then ascending duration (shortest first), then alphabetical tie-break.
pub fn plan_variance_aware(
    files: &[String],
    known: &BTreeMap<String, u64>,
    stats: Option<&BTreeMap<String, FileTiming>>,
    priorities: &HashMap<String, u32>,
    total: usize,
) -> Plan {
    let total = total.max(1);
    let file_mean = |f: &str| -> Option<u64> {
        stats.and_then(|s| s.get(f)).map(|t| t.mean_ms).or_else(|| known.get(f).copied())
    };
    let mut durations: Vec<u64> = files.iter().filter_map(|f| file_mean(f)).collect();
    durations.sort();
    let basis = if durations.is_empty() { "count" } else { "time" };
    let median = durations.get(durations.len() / 2).copied().unwrap_or(1000).max(1);

    let mut weighted: Vec<(u64, u64, u64, &String)> = files
        .iter()
        .map(|f| {
            let mean = file_mean(f).unwrap_or(median);
            let var = stats.and_then(|s| s.get(f)).map(|t| t.var_ms).unwrap_or(0);
            let std_dev = (var as f64).sqrt() as u64;
            let weight = mean.saturating_add(std_dev);
            (weight, mean, var, f)
        })
        .collect();
    weighted.sort_by(|a, b| b.0.cmp(&a.0).then(a.3.cmp(b.3)));

    let mut shards: Vec<Vec<String>> = vec![Vec::new(); total];
    let mut load_mean: Vec<u64> = vec![0; total];
    let mut load_var: Vec<f64> = vec![0.0; total];

    for (_, mean, var, file) in weighted {
        let best = (0..total)
            .min_by(|&a, &b| {
                let ucb_a = (load_mean[a].saturating_add(mean)) as f64 + (load_var[a] + var as f64).sqrt();
                let ucb_b = (load_mean[b].saturating_add(mean)) as f64 + (load_var[b] + var as f64).sqrt();
                ucb_a.total_cmp(&ucb_b).then(a.cmp(&b))
            })
            .unwrap();
        load_mean[best] = load_mean[best].saturating_add(mean);
        load_var[best] += var as f64;
        shards[best].push(file.clone());
    }

    for s in &mut shards {
        s.sort_by(|a, b| {
            let pa = priorities.get(a).copied().unwrap_or(0);
            let pb = priorities.get(b).copied().unwrap_or(0);
            let da = file_mean(a).unwrap_or(median);
            let db = file_mean(b).unwrap_or(median);
            pb.cmp(&pa).then(da.cmp(&db)).then(a.cmp(b))
        });
    }

    Plan {
        basis,
        shards,
        seconds: load_mean.iter().map(|ms| *ms as f64 / 1000.0).collect(),
    }
}

/// One observed run of a check, cut into the pieces shards could take apart.
struct Execution {
    /// Seconds every shard pays again: checkout, install, build.
    setup: f64,
    /// Seconds of each unit, scaled so they add up to the measured test time
    /// and sorted descending once in `Execution::new`.
    units: Vec<f64>,
    /// The longest unit as measured: no shard finishes before it does.
    largest: f64,
}

impl Execution {
    fn new(setup: f64, units: Vec<f64>, wall: f64) -> Execution {
        let largest = units.iter().cloned().fold(0.0, f64::max);
        let sum: f64 = units.iter().sum();
        let scale = if sum > 0.0 { wall / sum } else { 1.0 };
        let mut scaled: Vec<f64> = units.into_iter().map(|u| u * scale).collect();
        scaled.sort_by(|a, b| b.total_cmp(a));
        Execution { setup, units: scaled, largest }
    }

    /// Wall seconds of the busiest of `n` shards.
    fn wall(&self, n: usize) -> f64 {
        self.setup + busiest(&self.units, n).max(self.largest)
    }

    /// Total billed runner seconds across all `n` shards, rounding each shard
    /// up to `billing_unit` seconds.
    fn billed_seconds(&self, n: usize, billing_unit: f64) -> f64 {
        let unit = billing_unit.max(1.0);
        let loads = shard_loads(&self.units, n);
        let mut total = 0.0;
        for (i, l) in loads.into_iter().enumerate() {
            let work = if i == 0 { l.max(self.largest) } else { l };
            let secs = self.setup + work;
            if secs > 0.0 {
                total += (secs / unit).ceil() * unit;
            }
        }
        total
    }
}

/// Loads of each of `n` shards when pre-sorted descending `units` are dealt longest first.
fn shard_loads(units: &[f64], n: usize) -> Vec<f64> {
    let mut load = vec![0f64; n.max(1)];
    for &u in units {
        let i = (0..load.len()).min_by(|a, b| load[*a].total_cmp(&load[*b])).unwrap();
        load[i] += u;
    }
    load
}

/// Seconds the busiest of `n` shards takes when pre-sorted descending `units` are dealt longest first.
fn busiest(units: &[f64], n: usize) -> f64 {
    shard_loads(units, n).into_iter().fold(0.0, f64::max)
}

fn percentile(v: &mut [f64], p: usize) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    v[(v.len() * p / 100).min(v.len() - 1)]
}

const RUNNER_WORDS: &[&str] = &[
    "npm", "pnpm", "yarn", "bun", "bunx", "npx", "uv", "poetry", "hatch", "pipenv",
    "cargo", "go", "python", "python3", "node", "sh", "bash", "run", "exec", "env",
];

/// Extract the primary action/script token from one command segment (e.g. `bun run lint` -> `lint`).
fn command_part_token(part: &str) -> Option<String> {
    let mut skip_next = false;
    for raw in part.split_whitespace() {
        if skip_next {
            skip_next = false;
            continue;
        }
        if matches!(raw, "--filter" | "-p" | "--package" | "--cwd" | "-C" | "-c") {
            skip_next = true;
            continue;
        }
        if raw.starts_with('-') || raw.contains('=') {
            continue;
        }
        let lower = raw.to_ascii_lowercase();
        if RUNNER_WORDS.contains(&lower.as_str()) {
            continue;
        }
        return Some(lower);
    }
    None
}

/// Match a GitHub Actions step against the check's command segments, supporting
/// both unnamed `Run <cmd>` steps and human-named steps (e.g. `Lint`, `Run tsc`).
fn step_matches_command(step_name: &str, parts: &[&str]) -> bool {
    let trimmed = step_name.trim();
    if trimmed.is_empty() || trimmed == "Set up job" || trimmed == "Complete job" || trimmed.starts_with("Post ") {
        return false;
    }
    if parts.contains(&trimmed) {
        return true;
    }
    if let Some(run) = trimmed.strip_prefix("Run ") {
        let run_trimmed = run.trim();
        if parts.contains(&run_trimmed) {
            return true;
        }
        // Unnamed shell steps (`Run bun run build`) start with a runner/binary;
        // do not fuzzy-match a different raw command.
        if let Some(first) = run_trimmed.split_whitespace().next() {
            if RUNNER_WORDS.contains(&first.to_ascii_lowercase().as_str()) {
                return false;
            }
        }
    }
    let clean = trimmed.strip_prefix("Run ").unwrap_or(trimmed).to_ascii_lowercase();
    let step_words: Vec<&str> = clean
        .split(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']' | ',' | '/' | '·'))
        .filter(|w| !w.is_empty())
        .collect();
    for part in parts {
        let Some(tok) = command_part_token(part) else { continue };
        if tok.len() < 3 {
            continue;
        }
        if clean == tok {
            return true;
        }
        if step_words.iter().any(|w| {
            *w == tok
                || (*w == "tests" && tok == "test")
                || (*w == "test" && tok == "tests")
        }) {
            return true;
        }
    }
    false
}

/// The runs of one check as executions. With per-file rows a run's test files are the
/// units and its setup is the slowest job's time outside the test steps. Without them
/// the units are the job steps that run a part of the check's command, and every other
/// step is setup each shard pays again.
fn executions(cfg: &Config, id: &str, jobs: &[Job], tests: &HashMap<u64, JobTests>) -> (Vec<Execution>, &'static str) {
    let check = &cfg.checks[id];
    let mine: Vec<&Job> = jobs.iter().filter(|j| j.conclusion.as_deref() == Some("success") && crate::replay::claims(id, check, &j.name)).collect();
    let mut runs: BTreeMap<(u64, u32), Vec<&Job>> = BTreeMap::new();
    for j in &mine {
        runs.entry((j.run_id, j.run_attempt.unwrap_or(1))).or_default().push(j);
    }
    let with_rows: Vec<Execution> = runs
        .values()
        .filter_map(|js| {
            let rows: Vec<&JobTests> = js.iter().map(|j| tests.get(&j.id).filter(|t| !t.expired && !t.files.is_empty())).collect::<Option<_>>()?;
            let setup = js.iter().zip(&rows).map(|(j, t)| (j.seconds() as f64 - t.phase).max(0.0)).fold(0.0, f64::max);
            let units = rows.iter().flat_map(|t| t.files.iter().map(|f| f.1)).collect();
            Some(Execution::new(setup, units, rows.iter().map(|t| t.phase).sum()))
        })
        .collect();
    if !with_rows.is_empty() {
        return (with_rows, "test files");
    }
    let parts: Vec<&str> = check.command.split("&&").map(str::trim).collect();
    let steps = mine
        .iter()
        .map(|j| {
            let units: Vec<f64> = j
                .steps
                .iter()
                .filter(|s| step_matches_command(&s.name, &parts))
                .filter_map(|s| Some((crate::actions::epoch(s.completed_at.as_deref()?)? - crate::actions::epoch(s.started_at.as_deref()?)?) as f64))
                .collect();
            let sum = units.iter().sum::<f64>();
            Execution::new((j.seconds() as f64 - sum).max(0.0), units, sum)
        })
        .collect();
    (steps, "steps that run a part of its command")
}

/// Structured shard sizing advice for one check.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Advice {
    pub check: String,
    pub runs: usize,
    pub basis: &'static str,
    pub setup_p50_seconds: f64,
    pub target_seconds: f64,
    pub current_shards: u32,
    pub proposed_shards: Option<u32>,
    pub floor_p90_seconds: f64,
    pub markdown: String,
}

/// How many balanced shards bring a check's slow runs under `target` seconds, from
/// its observed runs. Assumes each shard pays the full setup again and the units are
/// dealt longest first, which is the best any split can do.
pub fn advise_check(
    cfg: &Config,
    id: &str,
    jobs: &[Job],
    tests: &HashMap<u64, JobTests>,
    target: f64,
    max: usize,
) -> Advice {
    let current_shards = cfg.checks[id].shards;
    let (runs, basis) = executions(cfg, id, jobs, tests);
    let mut o = String::new();
    if runs.is_empty() {
        let _ = writeln!(o, "{id}: no successful runs in this history");
        return Advice {
            check: id.to_string(),
            runs: 0,
            basis,
            setup_p50_seconds: 0.0,
            target_seconds: target,
            current_shards,
            proposed_shards: None,
            floor_p90_seconds: 0.0,
            markdown: o,
        };
    }
    if runs.iter().all(|r| r.units.is_empty()) {
        let _ = writeln!(o, "{id}: no per-file rows, and no job step runs a part of its command, so nothing says how the work splits");
        return Advice {
            check: id.to_string(),
            runs: runs.len(),
            basis,
            setup_p50_seconds: 0.0,
            target_seconds: target,
            current_shards,
            proposed_shards: None,
            floor_p90_seconds: 0.0,
            markdown: o,
        };
    }
    let billing_unit = cfg
        .runners
        .get(&cfg.checks[id].runner)
        .map(|r| r.billing_unit_seconds.max(1))
        .unwrap_or(60) as f64;
    let at = |n: usize| {
        let mut w: Vec<f64> = runs.iter().map(|r| r.wall(n)).collect();
        let mut b: Vec<f64> = runs.iter().map(|r| r.billed_seconds(n, billing_unit)).collect();
        (percentile(&mut w, 50), percentile(&mut w, 90), percentile(&mut b, 50))
    };
    let mut setup: Vec<f64> = runs.iter().map(|r| r.setup).collect();
    let mut largest: Vec<f64> = runs.iter().map(|r| r.setup + r.largest).collect();
    let setup = percentile(&mut setup, 50);
    let _ = writeln!(o, "## {id}\n\n{} runs, split by {basis}; setup p50 {setup:.0} s. Target: p90 under {target:.0} s.\n", runs.len());
    let _ = writeln!(o, "| Shards | p50 s | p90 s | Runner minutes vs one shard (p50) |\n| ---: | ---: | ---: | ---: |");
    let (_, _, billed_one) = at(1);
    let mut pick = None;
    for n in 1..=max.max(1) {
        let (p50, p90, billed_n) = at(n);
        let _ = writeln!(o, "| {n} | {p50:.0} | {p90:.0} | {:.2}x |", billed_n / billed_one.max(1.0));
        if pick.is_none() && p90 < target {
            pick = Some(n);
        }
    }
    let floor = percentile(&mut largest, 90);
    let _ = match pick {
        Some(n) => writeln!(o, "\nProposal: {n} shard{}.", if n == 1 { "" } else { "s" }),
        None => writeln!(o, "\nNo shard count up to {max} gets p90 under {target:.0} s: setup plus the single largest {} is {floor:.0} s at p90.", if basis == "test files" { "test file" } else { "step" }),
    };
    Advice {
        check: id.to_string(),
        runs: runs.len(),
        basis,
        setup_p50_seconds: setup,
        target_seconds: target,
        current_shards,
        proposed_shards: pick.and_then(|n| u32::try_from(n).ok()),
        floor_p90_seconds: floor,
        markdown: o,
    }
}

/// Markdown shard sizing report for one check.
pub fn advise(cfg: &Config, id: &str, jobs: &[Job], tests: &HashMap<u64, JobTests>, target: f64, max: usize) -> String {
    advise_check(cfg, id, jobs, tests, target, max).markdown
}

/// Apply shard sizing advice to `ci.config.json`, preserving JSON key order and
/// unrelated fields. Updates `checks[id]["shards"]` only when `proposed_shards`
/// is `Some(n)` and differs from `current_shards`.
pub fn apply_advice(config_text: &str, advices: &[Advice]) -> Result<String> {
    let mut root: serde_json::Value =
        serde_json::from_str(config_text).context("the config is not JSON; apply shard advice by hand")?;
    let mut changed = false;
    for advice in advices {
        let Some(proposed) = advice.proposed_shards else { continue };
        if proposed == advice.current_shards {
            continue;
        }
        let Some(check) = root
            .get_mut("checks")
            .and_then(|c| c.get_mut(&advice.check))
            .and_then(|c| c.as_object_mut())
        else {
            continue;
        };
        if proposed == 1 {
            if check.shift_remove("shards").is_some() {
                changed = true;
            }
        } else {
            let new_val = serde_json::Value::from(proposed);
            if check.get("shards") != Some(&new_val) {
                check.insert("shards".into(), new_val);
                changed = true;
            }
        }
    }
    if !changed {
        Config::parse(config_text)?;
        return Ok(config_text.to_string());
    }
    let out = serde_json::to_string_pretty(&root)? + "\n";
    Config::parse(&out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balances_by_time_not_count() {
        // The measured lanes: 172 s, 119 s and 79 s when split by file count.
        let known: BTreeMap<String, u64> =
            [("a", 90_000), ("b", 82_000), ("c", 70_000), ("d", 49_000), ("e", 40_000), ("f", 39_000)]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
        let files: Vec<String> = known.keys().cloned().collect();
        let p = plan(&files, &known, 3);
        let max = p.seconds.iter().cloned().fold(0.0, f64::max);
        let min = p.seconds.iter().cloned().fold(f64::MAX, f64::min);
        assert_eq!(p.basis, "time");
        assert!(max - min <= 12.0, "lanes {:?}", p.seconds);
        assert_eq!(p.shards.iter().map(Vec::len).sum::<usize>(), 6);
    }

    fn job(id: u64, name: &str, steps: &[(&str, i64)]) -> Job {
        let mut t = 0;
        let steps = steps
            .iter()
            .map(|(n, secs)| {
                let s = crate::actions::Step { name: n.to_string(), conclusion: Some("success".into()), started_at: Some(stamp(t)), completed_at: Some(stamp(t + secs)) };
                t += secs;
                s
            })
            .collect();
        Job { run_id: id, id, name: name.into(), conclusion: Some("success".into()), started_at: Some(stamp(0)), completed_at: Some(stamp(t)), labels: vec![], run_attempt: Some(1), head_sha: "x".into(), steps }
    }

    fn stamp(secs: i64) -> String {
        format!("2026-01-01T00:{:02}:{:02}Z", secs / 60, secs % 60)
    }

    fn cfg() -> Config {
        Config::parse(r#"{ "schema": 1, "checks": { "web:types": { "project": "web", "ciJobs": ["Web: types"], "command": "bun run lint && bun run tsc" } } }"#).unwrap()
    }

    #[test]
    fn steps_of_the_command_split_and_the_rest_is_paid_by_every_shard() {
        let jobs = [job(1, "Web: types", &[("Set up job", 10), ("Run bun run build", 20), ("Run bun run lint", 120), ("Run bun run tsc", 100)])];
        let out = advise(&cfg(), "web:types", &jobs, &HashMap::new(), 180.0, 3);
        // The build is not part of the command, so both shards pay it: 30 + 120.
        assert!(out.contains("| 1 | 250 | 250 |") && out.contains("| 2 | 150 | 150 |"), "{out}");
        assert!(out.contains("Proposal: 2 shards."), "{out}");
    }

    #[test]
    fn advise_matches_named_steps_and_accounts_for_billing_unit_rounding() {
        let jobs = [job(1, "Web: types", &[("Set up job", 10), ("Build deps", 20), ("Lint", 120), ("Typecheck (tsc)", 100)])];
        // Default 60s billing unit: 1 shard = 250s -> 300s billed; 2 shards = 150s (180s) + 130s (180s) = 360s -> 1.20x.
        let out_60 = advise(&cfg(), "web:types", &jobs, &HashMap::new(), 180.0, 2);
        assert!(out_60.contains("| 1 | 250 | 250 | 1.00x |"), "{out_60}");
        assert!(out_60.contains("| 2 | 150 | 150 | 1.20x |"), "{out_60}");

        // With 1s per-second billing: 1 shard = 250s; 2 shards = 150 + 130 = 280s -> 1.12x.
        let cfg_1s = Config::parse(r#"{
            "schema": 1,
            "runners": { "small": { "label": "ubuntu-latest", "vcpu": 2, "usdPerMinute": 0.008, "billingUnitSeconds": 1 } },
            "checks": { "web:types": { "project": "web", "ciJobs": ["Web: types"], "command": "bun run lint && bun run tsc" } }
        }"#).unwrap();
        let out_1 = advise(&cfg_1s, "web:types", &jobs, &HashMap::new(), 180.0, 2);
        assert!(out_1.contains("| 2 | 150 | 150 | 1.12x |"), "{out_1}");
    }

    #[test]
    fn no_shard_beats_the_longest_test_file() {
        // Files run side by side: 120 file seconds in a 60 s test step.
        let jobs = [job(1, "Web: types", &[("Set up job", 20), ("Run bun run lint", 60)])];
        let tests = HashMap::from([(1, JobTests { phase: 60.0, expired: false, files: vec![("a".into(), 50.0, false), ("b".into(), 30.0, false), ("c".into(), 40.0, false)] })]);
        let out = advise(&cfg(), "web:types", &jobs, &tests, 60.0, 3);
        assert!(out.contains("| 1 | 80 | 80 |") && out.contains("| 2 | 70 | 70 |"), "{out}");
        assert!(out.contains("setup plus the single largest test file is 70 s"), "{out}");
    }

    #[test]
    fn falls_back_to_count_without_history() {
        let files: Vec<String> = (0..7).map(|i| format!("t{i}")).collect();
        let p = plan(&files, &BTreeMap::new(), 3);
        assert_eq!(p.basis, "count");
        let sizes: Vec<usize> = p.shards.iter().map(Vec::len).collect();
        assert_eq!(sizes, vec![3, 2, 2]);
    }

    #[test]
    fn reads_junit_file_times() {
        let xml = r#"<testsuites><testsuite name="s" file="tests/a.test.ts"><testcase name="x" time="1.5"/><testcase name="y" time="0.5"/></testsuite><testsuite name="t"><testcase name="z" file="tests/b.test.ts" time="3"/></testsuite></testsuites>"#;
        let mut t = Timings::default();
        assert_eq!(t.record_junit("suite", xml).unwrap(), 2);
        assert_eq!(t.suites["suite"]["tests/a.test.ts"], 2000);
        assert_eq!(t.suites["suite"]["tests/b.test.ts"], 3000);
        assert_eq!(t.stats["suite"]["tests/a.test.ts"], FileTiming { mean_ms: 2000, var_ms: 0, samples: 1 });
    }

    #[test]
    fn ewma_tracks_variance_and_clamps_outliers_after_three_samples() {
        let xml = |secs: f64| format!(r#"<testsuite file="a.test.ts"><testcase name="x" time="{secs}"/></testsuite>"#);
        let mut t = Timings::default();
        // 3 steady 1000ms samples establish mean=1000, var=0, samples=3.
        for _ in 0..3 {
            t.record_junit("s", &xml(1.0)).unwrap();
        }
        let st = t.stats["s"]["a.test.ts"];
        assert_eq!(st, FileTiming { mean_ms: 1000, var_ms: 0, samples: 3 });

        // Massive 100s outlier is clamped to 5 * 1000 = 5000ms:
        // mean = 1000 + 0.3 * 4000 = 2200; var = 0.7 * (0 + 0.3 * 4000^2) = 3_360_000.
        t.record_junit("s", &xml(100.0)).unwrap();
        let st = t.stats["s"]["a.test.ts"];
        assert_eq!(st.samples, 4);
        assert_eq!(st.mean_ms, 2200);
        assert_eq!(st.var_ms, 3_360_000);
        assert_eq!(t.suites["s"]["a.test.ts"], 2200);
    }

    #[test]
    fn variance_aware_lpt_isolates_high_variance_file() {
        let files: Vec<String> = ["noisy.test.ts", "det1.test.ts", "det2.test.ts"].into_iter().map(String::from).collect();
        let known: BTreeMap<String, u64> = files.iter().map(|f| (f.clone(), 10_000)).collect();
        let stats: BTreeMap<String, FileTiming> = [
            ("noisy.test.ts".into(), FileTiming { mean_ms: 10_000, var_ms: 100_000_000, samples: 5 }), // std_dev = 10s
            ("det1.test.ts".into(), FileTiming { mean_ms: 10_000, var_ms: 0, samples: 5 }),
            ("det2.test.ts".into(), FileTiming { mean_ms: 10_000, var_ms: 0, samples: 5 }),
        ]
        .into();
        let p = plan_variance_aware(&files, &known, Some(&stats), &HashMap::new(), 2);
        // High-variance file (UCB 20s) stays alone on shard 0; the two deterministic 10s files pair on shard 1 (UCB 20s).
        assert_eq!(p.shards[0], vec!["noisy.test.ts"]);
        assert_eq!(p.shards[1], vec!["det1.test.ts", "det2.test.ts"]);
    }

    #[test]
    fn fail_fast_intra_shard_ordering_runs_priority_then_shortest_first() {
        let files: Vec<String> = ["slow_plain.test.ts", "fast_plain.test.ts", "direct.test.ts", "changed_slow.test.ts", "changed_fast.test.ts"]
            .into_iter()
            .map(String::from)
            .collect();
        let known: BTreeMap<String, u64> = [
            ("slow_plain.test.ts", 5000),
            ("fast_plain.test.ts", 500),
            ("direct.test.ts", 2000),
            ("changed_slow.test.ts", 4000),
            ("changed_fast.test.ts", 1000),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let priorities: HashMap<String, u32> = [
            ("changed_slow.test.ts".into(), PRIORITY_TEST_CHANGED),
            ("changed_fast.test.ts".into(), PRIORITY_TEST_CHANGED),
            ("direct.test.ts".into(), PRIORITY_DIRECT_IMPORT),
        ]
        .into();
        let p = plan_variance_aware(&files, &known, None, &priorities, 1);
        assert_eq!(
            p.shards[0],
            vec![
                "changed_fast.test.ts",
                "changed_slow.test.ts",
                "direct.test.ts",
                "fast_plain.test.ts",
                "slow_plain.test.ts",
            ]
        );
    }

    #[test]
    fn advise_check_returns_structured_advice_and_advise_delegates() {
        let c = cfg();
        let jobs = [job(1, "Web: types", &[("Set up job", 10), ("Run bun run build", 20), ("Run bun run lint", 120), ("Run bun run tsc", 100)])];
        let advice = advise_check(&c, "web:types", &jobs, &HashMap::new(), 180.0, 3);
        assert_eq!(advice.check, "web:types");
        assert_eq!(advice.runs, 1);
        assert_eq!(advice.basis, "steps that run a part of its command");
        assert!((advice.setup_p50_seconds - 30.0).abs() < 1e-9);
        assert!((advice.target_seconds - 180.0).abs() < 1e-9);
        assert_eq!(advice.current_shards, 1);
        assert_eq!(advice.proposed_shards, Some(2));
        assert!((advice.floor_p90_seconds - 150.0).abs() < 1e-9);
        assert_eq!(advice.markdown, advise(&c, "web:types", &jobs, &HashMap::new(), 180.0, 3));

        let json = serde_json::to_value(&advice).unwrap();
        assert_eq!(json["check"], "web:types");
        assert_eq!(json["runs"], 1);
        assert_eq!(json["setupP50Seconds"].as_f64(), Some(30.0));
        assert_eq!(json["targetSeconds"].as_f64(), Some(180.0));
        assert_eq!(json["currentShards"], 1);
        assert_eq!(json["proposedShards"], 2);
        assert_eq!(json["floorP90Seconds"].as_f64(), Some(150.0));

        let empty = advise_check(&c, "web:types", &[], &HashMap::new(), 180.0, 3);
        assert_eq!(empty.runs, 0);
        assert_eq!(empty.proposed_shards, None);
        assert_eq!(empty.markdown, advise(&c, "web:types", &[], &HashMap::new(), 180.0, 3));
    }

    #[test]
    fn apply_advice_updates_shards_preserves_key_order_and_validates() {
        let config_text = r#"{
  "schema": 1,
  "mode": "shadow",
  "checks": {
    "web:types": {
      "project": "web",
      "ciJobs": ["Web: types"],
      "command": "bun run lint && bun run tsc",
      "estimateSeconds": 250
    },
    "api:unit": {
      "project": "api",
      "command": "cargo test",
      "shards": 4
    }
  },
  "defaultBranch": "develop"
}
"#;
        let parsed = Config::parse(config_text).unwrap();
        let jobs = [job(1, "Web: types", &[("Set up job", 10), ("Run bun run build", 20), ("Run bun run lint", 120), ("Run bun run tsc", 100)])];
        let advice = advise_check(&parsed, "web:types", &jobs, &HashMap::new(), 180.0, 4);
        assert_eq!(advice.proposed_shards, Some(2));

        let updated = apply_advice(config_text, &[advice]).unwrap();
        assert!(updated.ends_with('\n'));
        let reparsed = Config::parse(&updated).unwrap();
        assert_eq!(reparsed.checks["web:types"].shards, 2);
        assert_eq!(reparsed.checks["api:unit"].shards, 4);
        assert_eq!(reparsed.default_branch, "develop");
        assert_eq!(reparsed.checks["web:types"].estimate_seconds, 250);

        let val: serde_json::Value = serde_json::from_str(&updated).unwrap();
        let root_keys: Vec<&str> = val.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(root_keys, vec!["schema", "mode", "checks", "defaultBranch"]);
        let check_keys: Vec<&str> = val["checks"].as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(check_keys, vec!["web:types", "api:unit"]);
        let web_keys: Vec<&str> = val["checks"]["web:types"].as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(web_keys, vec!["project", "ciJobs", "command", "estimateSeconds", "shards"]);
    }

    #[test]
    fn apply_advice_removes_shards_when_proposing_one_and_preserves_order() {
        let config_text = r#"{
  "schema": 1,
  "checks": {
    "web:types": {
      "project": "web",
      "shards": 3,
      "ciJobs": ["Web: types"],
      "command": "bun run lint && bun run tsc"
    }
  }
}
"#;
        let parsed = Config::parse(config_text).unwrap();
        let jobs = [job(1, "Web: types", &[("Set up job", 10), ("Run bun run lint", 40), ("Run bun run tsc", 30)])];
        let advice = advise_check(&parsed, "web:types", &jobs, &HashMap::new(), 180.0, 4);
        assert_eq!(advice.current_shards, 3);
        assert_eq!(advice.proposed_shards, Some(1));

        let updated = apply_advice(config_text, &[advice]).unwrap();
        let reparsed = Config::parse(&updated).unwrap();
        assert_eq!(reparsed.checks["web:types"].shards, 1);

        let val: serde_json::Value = serde_json::from_str(&updated).unwrap();
        let web_keys: Vec<&str> = val["checks"]["web:types"].as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(web_keys, vec!["project", "ciJobs", "command"]);
    }

    #[test]
    fn apply_advice_is_noop_when_unchanged_or_none() {
        let config_text = r#"{ "schema": 1, "checks": { "web:types": { "project": "web", "shards": 2, "ciJobs": ["Web: types"], "command": "bun run lint && bun run tsc" } } }"#;
        let parsed = Config::parse(config_text).unwrap();
        let jobs = [job(1, "Web: types", &[("Set up job", 10), ("Run bun run build", 20), ("Run bun run lint", 120), ("Run bun run tsc", 100)])];

        let same = advise_check(&parsed, "web:types", &jobs, &HashMap::new(), 180.0, 4);
        assert_eq!(same.current_shards, 2);
        assert_eq!(same.proposed_shards, Some(2));
        assert_eq!(apply_advice(config_text, &[same]).unwrap(), config_text);

        let none = advise_check(&parsed, "web:types", &jobs, &HashMap::new(), 100.0, 4);
        assert_eq!(none.proposed_shards, None);
        assert_eq!(apply_advice(config_text, &[none]).unwrap(), config_text);

        let bad = Advice {
            check: "web:types".into(),
            runs: 1,
            basis: "test files",
            setup_p50_seconds: 10.0,
            target_seconds: 60.0,
            current_shards: 2,
            proposed_shards: Some(0),
            floor_p90_seconds: 20.0,
            markdown: String::new(),
        };
        assert!(apply_advice(config_text, &[bad]).is_err());
    }
}
