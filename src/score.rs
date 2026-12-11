//! `gate score`: a replay report against the targets gate is built to hit,
//! and the delta between two reports, which is how a change is judged.

use crate::replay::{upper_bound, Report};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// What a good replay looks like. A targets file may override any of them.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct Targets {
    /// Real failures the required set would have skipped, pull requests and main together.
    pub max_misses: u64,
    /// Share of pull request failures the push tier already runs.
    pub push_catch_failures: f64,
    /// Share of failing pull request commits where the push tier runs at least one failing check.
    pub push_catch_commits: f64,
    /// Change in billed runner minutes per merged pull request, as a fraction.
    pub minutes_per_pull_change: f64,
    /// The median time to the last push-tier result must be below this.
    pub signal_seconds_p50: f64,
    /// `gate decide` at p95 must be below this.
    pub decide_seconds_p95: f64,
    /// Billed minutes a failure found only at the ready tier costs, for the
    /// cost-per-pull-request row. Unset: the report's own (a schema-2 model's).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub late_cost_minutes: Option<f64>,
}

impl Default for Targets {
    fn default() -> Self {
        Targets { max_misses: 0, push_catch_failures: 0.95, push_catch_commits: 0.99, minutes_per_pull_change: -0.5, signal_seconds_p50: 180.0, decide_seconds_p95: 10.0, late_cost_minutes: None }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Unit {
    Count,
    Percent,
    Seconds,
    Minutes,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Row {
    pub metric: String,
    pub label: String,
    pub unit: Unit,
    /// None when the report has nothing to measure it on (no failures, no merged pull request).
    pub value: Option<f64>,
    pub target: f64,
    /// `<=`, `<` or `>=`.
    pub op: String,
    pub pass: Option<bool>,
    /// value - target.
    pub gap: Option<f64>,
    /// A failing guardrail fails the command.
    pub guardrail: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Scorecard {
    pub rows: Vec<Row>,
    pub guardrail_failed: bool,
    pub decisions: u64,
    pub failures: u64,
    pub failing_commits: u64,
    pub merged_pulls: u64,
    /// Upper bound on the miss rate at 95% confidence.
    pub miss_rate_bound: f64,
}

fn ratio(a: u64, b: u64) -> Option<f64> {
    (b > 0).then(|| a as f64 / b as f64)
}

/// Billed runner minutes plus late-discovery minutes per merged pull request:
/// every failing push the push tier did not catch costs `late` more minutes.
/// One number to minimize instead of minutes and catch rate pulling apart.
pub fn cost_per_pull(r: &Report, late: f64) -> Option<f64> {
    (r.merged_pulls > 0 && r.pr_commits > 0).then(|| {
        let late_per_push = r.failing_commits.saturating_sub(r.push_failing_commits_caught) as f64 / r.pr_commits as f64;
        r.minutes_per_pull_after + late * late_per_push * r.pushes_per_pull
    })
}

fn rows(r: &Report, t: &Targets, late: Option<f64>) -> Vec<Row> {
    let decisions = r.pr_commits + r.main_commits + r.release_commits;
    let minutes = (r.minutes_per_pull_before > 0.0).then(|| r.minutes_per_pull_after / r.minutes_per_pull_before - 1.0);
    let signal = (r.signal_seconds_before_p50 > 0).then_some(r.signal_seconds_after_p50 as f64);
    let decide = (decisions > 0).then_some(r.decide_ms_p95 as f64 / 1000.0);
    let misses = (r.misses.len() + r.main_misses.len() + r.slice_misses.len()) as f64;
    [
        ("misses", "Misses (pull requests, main, and slices)", Unit::Count, Some(misses), t.max_misses as f64, "<=", true),
        ("push_catch_failures", "Push tier catches failures", Unit::Percent, ratio(r.push_failures_caught, if r.push_failures > 0 { r.push_failures } else { r.failures }), t.push_catch_failures, ">=", false),
        ("push_catch_commits", "Push tier catches failing commits", Unit::Percent, ratio(r.push_failing_commits_caught, r.failing_commits), t.push_catch_commits, ">=", false),
        ("minutes_per_pull_change", "Runner minutes per merged pull request vs history", Unit::Percent, minutes, t.minutes_per_pull_change, "<=", false),
        ("signal_seconds_p50", "Median time to first signal", Unit::Seconds, signal, t.signal_seconds_p50, "<", false),
        ("decide_seconds_p95", "Decide latency p95", Unit::Seconds, decide, t.decide_seconds_p95, "<", false),
    ]
    .into_iter()
    .chain(late.map(|l| ("cost_per_pull", "Runner plus late-discovery minutes per merged pull request", Unit::Minutes, cost_per_pull(r, l), r.minutes_per_pull_before * (1.0 + t.minutes_per_pull_change), "<=", false)))
    .map(|(metric, label, unit, value, target, op, guardrail)| {
        let pass = value.map(|v| match op {
            "<=" => v <= target,
            "<" => v < target,
            _ => v >= target,
        });
        Row { metric: metric.into(), label: label.into(), unit, value, target, op: op.into(), pass, gap: value.map(|v| v - target), guardrail }
    })
    .collect()
}

pub fn score(r: &Report, t: &Targets) -> Scorecard {
    let rows = rows(r, t, t.late_cost_minutes.or(r.late_cost_minutes));
    let misses = (r.misses.len() + r.main_misses.len() + r.slice_misses.len()) as u64;
    Scorecard {
        guardrail_failed: rows.iter().any(|x| x.guardrail && x.pass == Some(false)),
        rows,
        decisions: r.pr_commits + r.main_commits + r.release_commits,
        failures: r.failures,
        failing_commits: r.failing_commits,
        merged_pulls: r.merged_pulls,
        miss_rate_bound: upper_bound(misses, r.failures + r.main_failures),
    }
}

fn fmt(unit: Unit, v: Option<f64>) -> String {
    match (unit, v) {
        (_, None) => "n/a".into(),
        (Unit::Count, Some(v)) => format!("{v:.0}"),
        (Unit::Percent, Some(v)) => format!("{:.1}%", v * 100.0),
        (Unit::Seconds, Some(v)) if v.abs() < 10.0 => format!("{v:.2} s"),
        (Unit::Seconds, Some(v)) => format!("{v:.0} s"),
        (Unit::Minutes, Some(v)) => format!("{v:.1} min"),
    }
}

fn signed(unit: Unit, v: Option<f64>) -> String {
    match v {
        Some(v) if v >= 0.0 => format!("+{}", fmt(unit, Some(v))),
        _ => fmt(unit, v),
    }
}

pub fn table(card: &Scorecard) -> String {
    let mut o = String::new();
    let _ = writeln!(o, "| Metric | Value | Target | Result | Gap |\n| --- | ---: | ---: | --- | ---: |");
    for r in &card.rows {
        let result = match r.pass {
            Some(true) => "pass",
            Some(false) if r.guardrail => "FAIL (guardrail)",
            Some(false) => "fail",
            None => "no data",
        };
        let _ = writeln!(o, "| {} | {} | {} {} | {result} | {} |", r.label, fmt(r.unit, r.value), r.op, fmt(r.unit, Some(r.target)), signed(r.unit, r.gap));
    }
    let _ = writeln!(
        o,
        "\n{} decisions, {} failures on {} failing commits, {} merged pull requests. Miss rate below {:.2}% at 95% confidence.",
        card.decisions,
        card.failures,
        card.failing_commits,
        card.merged_pulls,
        card.miss_rate_bound * 100.0
    );
    o
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompareRow {
    pub metric: String,
    pub label: String,
    pub unit: Unit,
    pub old: Option<f64>,
    pub new: Option<f64>,
    pub delta: Option<f64>,
    /// better, worse, same or n/a.
    pub change: String,
    /// Worse on a guardrail, or worse and now off target.
    pub regression: bool,
}

pub fn compare(old: &Report, new: &Report, t: &Targets) -> Vec<CompareRow> {
    let late = t.late_cost_minutes.or(new.late_cost_minutes).or(old.late_cost_minutes);
    rows(old, t, late)
        .into_iter()
        .zip(rows(new, t, late))
        .map(|(a, b)| {
            let delta = a.value.zip(b.value).map(|(x, y)| y - x);
            let worse = delta.map(|d| if b.op == ">=" { d < 0.0 } else { d > 0.0 });
            let change = match (delta, worse) {
                (Some(d), _) if d == 0.0 => "same",
                (Some(_), Some(true)) => "worse",
                (Some(_), _) => "better",
                (None, _) => "n/a",
            };
            let regression = worse == Some(true) && (b.guardrail || b.pass == Some(false));
            CompareRow { metric: b.metric, label: b.label, unit: b.unit, old: a.value, new: b.value, delta, change: change.into(), regression }
        })
        .collect()
}

pub fn compare_table(rows: &[CompareRow]) -> String {
    let mut o = String::new();
    let _ = writeln!(o, "| Metric | Old | New | Delta | Change |\n| --- | ---: | ---: | ---: | --- |");
    for r in rows {
        let change = if r.regression { "REGRESSION".to_string() } else { r.change.clone() };
        let _ = writeln!(o, "| {} | {} | {} | {} | {change} |", r.label, fmt(r.unit, r.old), fmt(r.unit, r.new), signed(r.unit, r.delta));
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A report as `gate replay` writes it, with only the fields the score reads.
    fn report(json: &str) -> Report {
        serde_json::from_str(json).unwrap()
    }

    const GOOD: &str = r#"{
        "prCommits": 90, "mainCommits": 10, "failures": 40, "failingCommits": 20,
        "pushFailuresCaught": 39, "pushFailingCommitsCaught": 20, "mergedPulls": 30,
        "minutesPerPullBefore": 100.0, "minutesPerPullAfter": 40.0,
        "signalSecondsBeforeP50": 600, "signalSecondsAfterP50": 150, "decideMsP95": 900
    }"#;

    #[test]
    fn a_report_on_target_passes_every_row() {
        let card = score(&report(GOOD), &Targets::default());
        let by = |m: &str| card.rows.iter().find(|r| r.metric == m).unwrap().clone();
        assert!(card.rows.iter().all(|r| r.pass == Some(true)), "{}", table(&card));
        assert!(!card.guardrail_failed);
        assert_eq!(by("push_catch_failures").value, Some(39.0 / 40.0));
        assert!((by("minutes_per_pull_change").value.unwrap() + 0.6).abs() < 1e-9);
        assert!((by("minutes_per_pull_change").gap.unwrap() + 0.1).abs() < 1e-9);
        assert_eq!(by("decide_seconds_p95").value, Some(0.9));
    }

    #[test]
    fn a_miss_fails_the_guardrail_and_an_empty_report_has_no_data() {
        let mut r = report(GOOD);
        r.main_misses.push(Default::default());
        let card = score(&r, &Targets::default());
        assert!(card.guardrail_failed);
        assert!(table(&card).contains("FAIL (guardrail)"));
        // Nothing to measure is not a pass and not a failure.
        let empty = score(&Report::default(), &Targets::default());
        assert!(!empty.guardrail_failed);
        assert!(empty.rows.iter().filter(|r| r.metric != "misses").all(|r| r.pass.is_none()));
    }

    #[test]
    fn targets_can_be_overridden_in_part() {
        let t: Targets = serde_json::from_str(r#"{ "minutesPerPullChange": -0.7 }"#).unwrap();
        assert_eq!(t.push_catch_commits, 0.99);
        let card = score(&report(GOOD), &t);
        assert_eq!(card.rows.iter().find(|r| r.metric == "minutes_per_pull_change").unwrap().pass, Some(false));
        assert!(!card.guardrail_failed);
    }

    #[test]
    fn late_discoveries_cost_minutes_on_the_single_objective() {
        // 20 failing commits of 90 pushes, 15 caught at push: 5 late, each costing 30 minutes,
        // spread over 30 merged pull requests of 3 pushes each.
        let mut r = report(GOOD);
        r.push_failing_commits_caught = 15;
        r.pushes_per_pull = 3.0;
        let late = 30.0 * (5.0 / 90.0) * 3.0;
        assert!((cost_per_pull(&r, 30.0).unwrap() - (40.0 + late)).abs() < 1e-9);
        // The row appears only with a late cost, from the targets or the report.
        assert!(score(&r, &Targets::default()).rows.iter().all(|x| x.metric != "cost_per_pull"));
        r.late_cost_minutes = Some(30.0);
        let row = score(&r, &Targets::default()).rows.into_iter().find(|x| x.metric == "cost_per_pull").unwrap();
        assert!((row.value.unwrap() - (40.0 + late)).abs() < 1e-9);
        // Compared with a report decided without a model, both sides use the same late cost.
        let rows = compare(&report(GOOD), &r, &Targets::default());
        let c = rows.iter().find(|x| x.metric == "cost_per_pull").unwrap();
        assert_eq!(c.old, Some(40.0));
    }

    #[test]
    fn compare_flags_only_what_got_worse_and_off_target() {
        let old = report(GOOD);
        let mut new = report(GOOD);
        new.minutes_per_pull_after = 45.0; // worse, still on target
        new.push_failing_commits_caught = 19; // worse, now below 99%
        new.decide_ms_p95 = 500; // better
        let rows = compare(&old, &new, &Targets::default());
        let by = |m: &str| rows.iter().find(|r| r.metric == m).unwrap();
        assert_eq!((by("minutes_per_pull_change").change.as_str(), by("minutes_per_pull_change").regression), ("worse", false));
        assert_eq!((by("push_catch_commits").change.as_str(), by("push_catch_commits").regression), ("worse", true));
        assert_eq!((by("decide_seconds_p95").change.as_str(), by("decide_seconds_p95").regression), ("better", false));
        assert_eq!(by("misses").change, "same");
        // Any new miss is a regression even though the old report had none to compare.
        new.misses.push(Default::default());
        assert!(compare(&old, &new, &Targets::default()).iter().any(|r| r.metric == "misses" && r.regression));
    }
}
