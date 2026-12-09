//! The learning loop: evidence may promote a check, a miss always demotes it,
//! and applying a plan changes nothing else in the config.

use gate::config::Config;
use gate::learn::{apply, plan, Action};
use gate::record::Hist;
use gate::replay::{CheckStats, Miss, Report};

const CONFIG: &str = r#"{
  "schema": 1,
  "mode": "shadow",
  "checks": {
    "web:unit": { "project": "web", "command": "true", "estimateSeconds": 100 },
    "web:e2e": { "project": "web", "command": "true", "mode": "enforce", "estimateSeconds": 600 },
    "api:test": { "project": "api", "command": "true", "estimateSeconds": 60 }
  },
  "projects": { "web": { "root": "apps/web" }, "api": { "root": "apps/api" } }
}
"#;

fn report() -> Report {
    let mut r = Report::default();
    r.checks.insert("web:unit".into(), CheckStats { failures: 300, misses: 0, ..Default::default() });
    r.checks.insert("web:e2e".into(), CheckStats { failures: 40, misses: 1, ..Default::default() });
    r.checks.insert("api:test".into(), CheckStats { failures: 299, misses: 0, ..Default::default() });
    r.misses.push(Miss { check: "web:e2e".into(), changed: vec!["infra/nginx.conf".into()], ..Default::default() });
    r.history.insert("web:unit".into(), Hist { p50_seconds: 240, fail_permille: 20, ..Default::default() });
    r.history.insert("api:test".into(), Hist { p50_seconds: 66, fail_permille: 0, ..Default::default() });
    r
}

fn action_of(steps: &[gate::learn::Step], check: &str) -> Vec<Action> {
    steps.iter().filter(|s| s.check == check).map(|s| s.action).collect()
}

#[test]
fn a_check_is_promoted_only_at_the_threshold_and_demoted_on_any_miss() {
    let cfg = Config::parse(CONFIG).unwrap();
    let p = plan(&cfg, &report(), 300);
    assert_eq!(action_of(&p.steps, "web:unit"), [Action::Promote, Action::Estimate]);
    // One failure short of the threshold is not evidence enough.
    assert_eq!(action_of(&p.steps, "api:test"), [Action::Hold]);
    // An enforced check that skipped a real failure goes back to always running,
    // and the plan names the file the rules did not cover.
    assert_eq!(action_of(&p.steps, "web:e2e"), [Action::Demote]);
    assert!(p.steps.iter().any(|s| s.check == "web:e2e" && s.why.contains("infra/nginx.conf")));
}

#[test]
fn applying_a_plan_edits_only_modes_and_estimates() {
    let cfg = Config::parse(CONFIG).unwrap();
    let text = apply(CONFIG, &plan(&cfg, &report(), 300)).unwrap();
    let after = Config::parse(&text).unwrap();
    assert_eq!(after.mode_of(&after.checks["web:unit"]), gate::config::Mode::Enforce);
    assert_eq!(after.mode_of(&after.checks["web:e2e"]), gate::config::Mode::Shadow);
    assert_eq!(after.mode_of(&after.checks["api:test"]), gate::config::Mode::Shadow);
    assert_eq!(after.checks["web:unit"].estimate_seconds, 240);
    assert_eq!(after.checks["api:test"].estimate_seconds, 60);
    // Key order survives, so the pull request shows only the learned lines.
    let order = |t: &str| ["web:unit", "web:e2e", "api:test", "projects"].map(|k| t.find(k).unwrap());
    assert!(order(&text).windows(2).all(|w| w[0] < w[1]));
    // A second pass over the same evidence has nothing left to do.
    let again = apply(&text, &plan(&after, &report(), 300)).unwrap();
    assert_eq!(again, text);
}
