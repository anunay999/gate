//! `gate diagnose` must tell an agent what to fix and what to leave alone.

use gate::config::Config;
use gate::diagnose::{diagnose, junit_cases, Finding, FindingKind, Inputs, Outcome, RunResult};
use gate::record::Hist;
use gate::replay::{CheckStats, Report};
use gate::shard::Timings;
use std::collections::BTreeMap;

const CONFIG: &str = r#"{
  "schema": 1,
  "checks": {
    "web:unit": { "project": "web", "command": "true", "junit": ["reports"] },
    "web:e2e": { "project": "web", "command": "true" }
  },
  "projects": { "web": { "root": "apps/web" } }
}"#;

const JUNIT: &str = r#"<testsuites>
  <testsuite name="cart" file="src/cart.test.ts">
    <testcase name="adds an item" time="0.02"/>
    <testcase name="applies a coupon" time="0.40">
      <failure message="expected 90 but got 100">AssertionError: expected 90 but got 100
    at cart.test.ts:14</failure>
    </testcase>
    <testcase name="syncs to the server" time="12.5">
      <flakyFailure message="socket hang up"/>
    </testcase>
    <testcase name="old browser" time="0"><skipped/></testcase>
  </testsuite>
</testsuites>"#;

fn run(results: &[RunResult], timings: &Timings, history: &BTreeMap<String, Hist>, report: Option<&Report>) -> Vec<Finding> {
    let cfg = Config::parse(CONFIG).unwrap();
    diagnose(&Inputs { cfg: &cfg, results, timings, history, report, missing: &[] })
}

fn unit_result() -> RunResult {
    RunResult { check: "web:unit".into(), shard: "1/1".into(), passed: false, cases: junit_cases(JUNIT).unwrap(), ..Default::default() }
}

#[test]
fn a_failing_test_is_broken_and_a_retried_pass_is_flaky_not_broken() {
    let cases = junit_cases(JUNIT).unwrap();
    // The retried test is both a failure and a pass; the skipped one is neither.
    assert_eq!(cases.iter().filter(|c| c.name == "syncs to the server").map(|c| c.outcome).collect::<Vec<_>>(), [Outcome::Failed, Outcome::Passed]);

    let findings = run(&[unit_result()], &Timings::default(), &BTreeMap::new(), None);
    let of = |kind| findings.iter().filter(|f| f.kind == kind).collect::<Vec<_>>();

    let broken = of(FindingKind::Broken);
    assert_eq!(broken.len(), 1, "{findings:#?}");
    assert_eq!(broken[0].test.as_deref(), Some("applies a coupon"));
    assert_eq!(broken[0].file.as_deref(), Some("src/cart.test.ts"));
    assert_eq!(broken[0].evidence[0], "expected 90 but got 100");

    let flaky = of(FindingKind::Flaky);
    assert_eq!(flaky.len(), 1);
    assert_eq!(flaky[0].test.as_deref(), Some("syncs to the server"));
    assert!(flaky[0].fix.contains("Do not change product code"));

    // The 12.5 s test is also named as slow; broken comes first so it is fixed first.
    assert_eq!(of(FindingKind::Slow)[0].test.as_deref(), Some("syncs to the server"));
    assert_eq!(findings[0].kind, FindingKind::Broken);
}

#[test]
fn a_failed_check_without_reports_still_says_how_to_get_them() {
    let failed = RunResult { check: "web:e2e".into(), shard: "2/3".into(), passed: false, why: "PROJECT_CHANGED: apps/web/a.ts".into(), ..Default::default() };
    let findings = run(&[failed], &Timings::default(), &BTreeMap::new(), None);
    assert_eq!(findings.len(), 1);
    assert_eq!(findings[0].kind, FindingKind::Broken);
    assert!(findings[0].evidence[0].contains("apps/web/a.ts"));
    assert!(findings[0].fix.contains("`junit`"));
}

#[test]
fn history_names_the_heavy_file_the_unsharded_check_and_the_flaky_or_overwide_check() {
    let mut timings = Timings::default();
    timings.suites.insert("web:unit".into(), [("a.test.ts", 40_000), ("b.test.ts", 5_000), ("c.test.ts", 5_000), ("d.test.ts", 5_000)].map(|(f, ms)| (f.to_string(), ms)).into());
    let history: BTreeMap<String, Hist> = [("web:e2e".to_string(), Hist { p50_seconds: 900, fail_permille: 0, ..Default::default() })].into();
    let mut report = Report::default();
    report.checks.insert("web:e2e".into(), CheckStats { commits: 200, would_run: 60, flaky: 9, ..Default::default() });
    report.checks.insert("web:unit".into(), CheckStats { commits: 200, would_run: 195, flaky: 1, ..Default::default() });

    let findings = run(&[], &timings, &history, Some(&report));
    let has = |kind, check: &str, needle: &str| findings.iter().any(|f| f.kind == kind && f.check.as_deref() == Some(check) && (f.what.contains(needle) || f.fix.contains(needle)));
    assert!(has(FindingKind::Slow, "web:unit", "73% of the suite"), "{findings:#?}");
    assert!(has(FindingKind::Slow, "web:e2e", "`shards` to 3"));
    assert!(has(FindingKind::Flaky, "web:e2e", "9 times in 200 commits"));
    assert!(has(FindingKind::Imprecise, "web:unit", "195 of 200 commits"));
    // One flaky run in 200 and a check selected on 30% of commits are not findings.
    assert!(!has(FindingKind::Flaky, "web:unit", ""));
    assert!(!has(FindingKind::Imprecise, "web:e2e", "commits"));
    // Config fixes are marked for review; test fixes are not.
    assert!(findings.iter().filter(|f| f.kind == FindingKind::Imprecise).all(|f| f.needs_review));
}

#[test]
fn a_check_at_the_wrong_stage_is_named_with_the_stage_it_fits() {
    // Both checks default to the ready tier.
    let history: BTreeMap<String, Hist> = [("web:unit".to_string(), Hist { p50_seconds: 25, fail_permille: 0, ..Default::default() }), ("web:e2e".to_string(), Hist { p50_seconds: 400, fail_permille: 0, ..Default::default() })].into();
    let findings = run(&[], &Timings::default(), &history, None);
    let structure: Vec<&Finding> = findings.iter().filter(|f| f.kind == FindingKind::Structure).collect();
    assert_eq!(structure.len(), 1, "{findings:#?}");
    assert_eq!(structure[0].check.as_deref(), Some("web:unit"));
    assert!(structure[0].fix.contains("\"local\""));
    assert!(structure[0].needs_review);
}

#[test]
fn shard_advice_is_sized_on_the_slow_runs_when_they_are_known() {
    let history: BTreeMap<String, Hist> = [("web:e2e".to_string(), Hist { p50_seconds: 900, p90_seconds: 1500, fail_permille: 0 })].into();
    let findings = run(&[], &Timings::default(), &history, None);
    let split = findings.iter().find(|f| f.kind == FindingKind::Slow && f.check.as_deref() == Some("web:e2e")).unwrap();
    // The median alone would say 3 shards; one run in ten would then still take 500 s.
    assert!(split.fix.contains("`shards` to 5"), "{split:#?}");
    assert!(split.evidence.iter().any(|e| e.contains("1500 s")));
}
