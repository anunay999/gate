//! The advisory models: the tree learner, the model file, and what a model may
//! and may not change in a decision.

use gate::config::{Config, Tier};
use gate::git::Repo;
use gate::ledger::Ledger;
use gate::predict::{self, Booster, Model, Params, Row, Touch};
use gate::record::{Code, Layer};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

/// A deterministic stream of numbers in [0, 1) for synthetic data.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Rows where failure follows a rule on two of three columns, with some noise
/// and some missing values: fails when a > 0.7 and (b is missing or b < 0.3).
fn synthetic(n: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<bool>) {
    let mut r = Lcg(seed);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let a = r.next();
        let b = if r.next() < 0.2 { f64::NAN } else { r.next() };
        let c = r.next();
        let rule = a > 0.7 && (b.is_nan() || b < 0.3);
        let noisy = if r.next() < 0.03 { !rule } else { rule };
        x.push(vec![a, b, c]);
        y.push(noisy);
    }
    (x, y)
}

fn accuracy(b: &Booster, x: &[Vec<f64>], y: &[bool]) -> f64 {
    x.iter().zip(y).filter(|(r, l)| (b.prob(r) >= 0.5) == **l).count() as f64 / x.len() as f64
}

#[test]
fn the_learner_finds_a_rule_with_missing_values_in_it() {
    let (x, y) = synthetic(4000, 1);
    let w = vec![1.0; x.len()];
    let b = predict::train(&x, &y, &w, &Params::default(), None);
    let (tx, ty) = synthetic(2000, 2);
    // 3% of labels are flipped, so 97% is the ceiling.
    assert!(accuracy(&b, &tx, &ty) > 0.94, "accuracy {}", accuracy(&b, &tx, &ty));
    // The irrelevant column carries little of the gain.
    let total: f64 = b.gain.iter().sum();
    assert!(b.gain[2] / total < 0.1, "gain {:?}", b.gain);
}

#[test]
fn training_is_deterministic_for_a_seed() {
    let (x, y) = synthetic(1500, 3);
    let w = vec![1.0; x.len()];
    let p = Params { subsample: 0.7, ..Default::default() };
    let a = predict::train(&x, &y, &w, &p, None);
    let b = predict::train(&x, &y, &w, &p, None);
    assert_eq!(serde_json::to_string(&a).unwrap(), serde_json::to_string(&b).unwrap());
    let c = predict::train(&x, &y, &w, &Params { seed: 99, ..p }, None);
    assert_ne!(serde_json::to_string(&a).unwrap(), serde_json::to_string(&c).unwrap(), "the seed drives subsampling");
}

#[test]
fn validation_cuts_the_number_of_trees() {
    let (x, y) = synthetic(1500, 4);
    let (vx, vy) = synthetic(800, 5);
    let (w, vw) = (vec![1.0; x.len()], vec![1.0; vx.len()]);
    let p = Params { trees: 300, learning_rate: 0.3, ..Default::default() };
    let b = predict::train(&x, &y, &w, &p, Some((&vx, &vy, &vw)));
    assert!(b.trees.len() < 300, "{} trees", b.trees.len());
}

fn model_json(booster: &Booster, features: &[&str]) -> String {
    serde_json::json!({
        "schema": 1,
        "featureNames": predict::FEATURES,
        "features": features,
        "booster": booster,
        "prior": 0.02,
        "checks": {},
        "paths": {},
        "flaky": {},
        "importance": {},
        "trained": {},
    })
    .to_string()
}

#[test]
fn a_model_round_trips_through_json_with_identical_scores() {
    let mut r = Lcg(6);
    let n = 2000;
    let x: Vec<Vec<f64>> = (0..n).map(|_| (0..predict::FEATURES.len()).map(|_| r.next()).collect()).collect();
    let y: Vec<bool> = x.iter().map(|v| v[0] + v[6] > 1.2).collect();
    let b = predict::train(&x, &y, &vec![1.0; n], &Params::default(), None);
    let text = model_json(&b, &predict::FEATURES);
    let m = Model::parse(text.as_bytes()).unwrap();
    let again = Model::parse(m.to_json().as_bytes()).unwrap();
    for v in x.iter().take(200) {
        let arr: [f64; 13] = v.clone().try_into().unwrap();
        let p = m.prob(&arr);
        assert_eq!(p.to_bits(), again.prob(&arr).to_bits());
        assert_eq!(p.to_bits(), b.prob(v).to_bits());
    }
    assert_eq!(m.hash, Model::parse(text.as_bytes()).unwrap().hash);
}

#[test]
fn a_model_whose_columns_are_in_another_order_is_remapped_by_name() {
    // One split on proximity, written with proximity as column 0.
    let text = serde_json::json!({
        "schema": 1, "featureNames": ["proximity"], "features": ["proximity"],
        "booster": { "base": 0.0, "trees": [{ "nodes": [{ "f": 0, "t": 0.6, "m": true, "l": 1, "r": 2 }, { "v": -2.0 }, { "v": 2.0 }] }] },
        "prior": 0.02, "checks": {}, "paths": {}, "flaky": {}, "importance": {}, "trained": {}
    })
    .to_string();
    let m = Model::parse(text.as_bytes()).unwrap();
    let mut x = [f64::NAN; 13];
    x[predict::feature_index("proximity").unwrap()] = 1.0;
    assert!(m.prob(&x) > 0.85);
    x[predict::feature_index("proximity").unwrap()] = 0.2;
    assert!(m.prob(&x) < 0.15);
    let bad = text.replace("\"featureNames\": [\"proximity\"]", "\"featureNames\": [\"astrology\"]").replace("\"featureNames\":[\"proximity\"]", "\"featureNames\":[\"astrology\"]");
    assert!(Model::parse(bad.as_bytes()).is_err(), "an unknown feature must not load");
}

#[test]
fn the_sigmoid_is_accurate_without_libm() {
    for m in [-8.0, -2.5, -0.3, 0.0, 0.7, 3.0, 9.0] {
        let exact = 1.0 / (1.0 + (-m as f64).exp());
        assert!((predict::sigmoid(m) - exact).abs() < 1e-12, "{m}");
    }
}

#[test]
fn the_flaky_rate_shrinks_toward_its_parent_and_separates_touch() {
    let mut s = Vec::new();
    for i in 0..200 {
        // alpha:e2e fails flaky when the diff does not touch it, for real when it does.
        s.push(("alpha:e2e".to_string(), if i % 2 == 0 { Touch::Untouched } else { Touch::Direct }, i % 2 == 0));
    }
    s.push(("beta:unit".to_string(), Touch::Direct, true));
    let m = predict::FlakyModel::fit(&s);
    assert!(m.p("alpha:e2e", Some(Touch::Untouched)) > 0.85);
    assert!(m.p("alpha:e2e", Some(Touch::Direct)) < 0.15);
    // One flaky failure is not enough to call a check flaky.
    assert!(m.p("beta:unit", None) < 0.6);
}

#[test]
fn train_learns_from_rows_and_reports_on_a_time_split() {
    // Two invented checks over 300 commits: slow:e2e fails when its own code changed
    // (path key apps/slow) a third of the time, and almost never otherwise.
    let mut r = Lcg(8);
    let mut rows = Vec::new();
    for i in 0..300i64 {
        let own = r.next() < 0.4;
        let keys = if own { vec!["apps/slow".to_string()] } else { vec!["apps/other".to_string()] };
        let fails = if own { r.next() < 0.35 } else { r.next() < 0.02 };
        for (check, deferred, push) in [("slow:e2e", true, false), ("quick:lint", false, true)] {
            let hit = check == "slow:e2e" && fails;
            rows.push(Row {
                t: 1_000_000 + i * 600,
                sha: format!("{i:040}"),
                pull: Some(format!("#{}", i / 3)),
                tier: "ready".into(),
                check: check.into(),
                reason: Some(if own { "PROJECT_CHANGED" } else { "DEPENDENCY_CHANGED" }.into()),
                proximity: if own { 100 } else { 50 },
                deferred,
                push,
                est_seconds: if deferred { 600 } else { 60 },
                hash: format!("{check}-{i}"),
                outcome: Some(if hit { "fail" } else { "pass" }.into()),
                files: 3,
                test_files: 1,
                keys: keys.clone(),
                hist_fail: 0,
                ..Default::default()
            });
        }
    }
    let (model, eval) = gate::train::run(rows.clone(), &gate::train::Options::default()).unwrap();
    let m = eval.scorers.iter().find(|s| s.name == "model").unwrap();
    assert!(m.auc > 0.75, "auc {}", m.auc);
    assert!(model.importance.contains_key("proximity") || model.importance.contains_key("pathRateMax"), "{:?}", model.importance);
    // Same rows, same model, byte for byte.
    let (again, _) = gate::train::run(rows, &gate::train::Options::default()).unwrap();
    assert_eq!(model.to_json(), again.to_json());
    assert!(gate::train::markdown(&eval).contains("Failures caught at push"));
}

// ---------------------------------------------------------------------------
// End to end on the example monorepo.

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let target = to.join(e.file_name());
        if e.path().is_dir() {
            copy_dir(&e.path(), &target);
        } else {
            std::fs::copy(e.path(), target).unwrap();
        }
    }
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["-c", "user.name=gate", "-c", "user.email=gate@example.com", "-c", "commit.gpgsign=false"])
        .args(args)
        .output()
        .unwrap();
    assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// A model that predicts the same probability for everything.
fn constant(margin: f64) -> Arc<Model> {
    let b = Booster { base: margin, trees: vec![], gain: vec![] };
    Arc::new(Model::parse(model_json(&b, &["checkRate"]).as_bytes()).unwrap())
}

#[test]
fn a_model_changes_push_additions_but_never_removes_a_required_check() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("repo");
    copy_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/monorepo"), &dir);
    git(&dir, &["init", "-q", "-b", "main"]);
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-q", "-m", "baseline"]);
    let main = git(&dir, &["rev-parse", "HEAD"]);
    let path = dir.join("apps/web/src/search.mjs");
    std::fs::write(&path, std::fs::read_to_string(&path).unwrap().replacen("i.name.toLowerCase()", "i.name", 1)).unwrap();
    git(&dir, &["commit", "-q", "-am", "change"]);
    let head = git(&dir, &["rev-parse", "HEAD"]);
    let repo = Repo::open(&dir).unwrap();
    let base_cfg = Config::load(&dir.join("ci.config.json")).unwrap();
    let decide = |cfg: &Config, tier: Tier| gate::decide_at(&repo, cfg, &main, &head, tier, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();

    let formula = decide(&base_cfg, Tier::Push);
    let mut low = base_cfg.clone();
    low.model = Some(constant(-4.0));
    let mut high = base_cfg.clone();
    high.model = Some(constant(4.0));
    let with_low = decide(&low, Tier::Push);
    let with_high = decide(&high, Tier::Push);

    // The formula pulls the deferred suite forward; a model that thinks it will pass does not.
    let ranked = |r: &gate::record::Record| r.run.iter().filter(|i| i.layer == Layer::Ranked).map(|i| i.check.clone()).collect::<Vec<_>>();
    assert_eq!(ranked(&formula), vec!["web:integration".to_string()]);
    assert!(ranked(&with_low).is_empty());
    assert_eq!(ranked(&with_high), vec!["web:integration".to_string()]);
    assert_eq!(with_high.run.iter().find(|i| i.check == "web:integration").unwrap().reason.score, Some(0.98));

    // Whatever the model says, every check required at this tier still runs,
    // and the ready tier is untouched.
    for r in [&with_low, &with_high] {
        for item in formula.run.iter().filter(|i| i.layer == Layer::Required) {
            assert!(r.run.iter().any(|x| x.check == item.check && x.layer == Layer::Required), "{} lost", item.check);
        }
        let skipped: Vec<_> = r.skipped.iter().filter(|s| s.reason.code != Code::DeferredToTier).collect();
        let formula_skipped: Vec<_> = formula.skipped.iter().filter(|s| s.reason.code != Code::DeferredToTier).collect();
        assert_eq!(skipped, formula_skipped);
    }
    let strip = |r: &gate::record::Record| r.run.iter().map(|i| (i.check.clone(), i.layer)).collect::<Vec<_>>();
    assert_eq!(strip(&decide(&low, Tier::Ready)), strip(&decide(&base_cfg, Tier::Ready)));

    // The record names the model, the policy covers it, and the decision replays.
    assert_eq!(with_low.model.as_deref(), Some(low.model.as_ref().unwrap().hash.as_str()));
    assert_ne!(low.policy_hash(), base_cfg.policy_hash());
    assert_ne!(low.policy_hash(), high.policy_hash());
    assert_eq!(gate::replay_record(&repo, &low, &with_low).unwrap().to_json(), with_low.to_json());
    assert!(gate::replay_record(&repo, &base_cfg, &with_low).is_err(), "removing the model must refuse to replay its records");
    // No model: records look exactly as before.
    assert!(formula.model.is_none() && formula.run.iter().all(|i| i.flaky.is_none()));
}

#[test]
fn decide_reads_the_committed_model_file() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("repo");
    copy_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/monorepo"), &dir);
    git(&dir, &["init", "-q", "-b", "main"]);
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-q", "-m", "baseline"]);
    let gate_dir = dir.join(".gate");
    std::fs::create_dir_all(&gate_dir).unwrap();
    assert!(predict::load_optional(&gate_dir).is_none());
    std::fs::write(gate_dir.join("model.json"), constant(-4.0).to_json()).unwrap();
    assert!(predict::load_optional(&gate_dir).is_some());
    let out = Command::new(env!("CARGO_BIN_EXE_gate")).args(["--repo", dir.to_str().unwrap(), "decide", "--tier", "push", "--base", "HEAD", "--head", "HEAD", "--json"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let record: gate::record::Record = serde_json::from_slice(&out.stdout).unwrap();
    assert!(record.model.as_deref().is_some_and(|h| h.starts_with("sha256:")));
    // A file that does not parse is ignored: the decision falls back to the formula.
    std::fs::write(gate_dir.join("model.json"), "{ not a model").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_gate")).args(["--repo", dir.to_str().unwrap(), "decide", "--tier", "push", "--base", "HEAD", "--head", "HEAD", "--json"]).output().unwrap();
    assert!(out.status.success());
    let record: gate::record::Record = serde_json::from_slice(&out.stdout).unwrap();
    assert!(record.model.is_none());
}

#[test]
fn diagnose_says_whether_to_retry_a_failure_from_the_flaky_model() {
    let mut samples = Vec::new();
    for i in 0..60 {
        samples.push(("web:e2e".to_string(), Touch::Untouched, i % 10 != 0));
        samples.push(("web:unit".to_string(), Touch::Direct, i % 10 == 0));
    }
    let flaky = predict::FlakyModel::fit(&samples);
    let text = serde_json::json!({
        "schema": 1, "featureNames": predict::FEATURES, "features": ["checkRate"],
        "booster": { "base": 0.0, "trees": [] },
        "prior": 0.02, "checks": {}, "paths": {}, "flaky": flaky, "importance": {}, "trained": {}
    })
    .to_string();
    let mut cfg = Config::parse(r#"{"schema":1,"checks":{"web:e2e":{"command":"true"},"web:unit":{"command":"true"}}}"#).unwrap();
    cfg.model = Some(Arc::new(Model::parse(text.as_bytes()).unwrap()));
    let failed = |check: &str, why: &str| gate::diagnose::RunResult { check: check.into(), shard: "1/1".into(), passed: false, why: why.into(), ..Default::default() };
    let results = vec![failed("web:e2e", "NOT_AFFECTED"), failed("web:unit", "PROJECT_CHANGED: apps/web/src/a.ts")];
    let timings = gate::shard::Timings::default();
    let history = BTreeMap::new();
    let findings = gate::diagnose::diagnose(&gate::diagnose::Inputs { cfg: &cfg, results: &results, timings: &timings, history: &history, report: None, missing: &[] });
    let flaky: Vec<_> = findings.iter().filter(|f| f.kind == gate::diagnose::FindingKind::Flaky).collect();
    let e2e = flaky.iter().find(|f| f.check.as_deref() == Some("web:e2e")).unwrap();
    assert!(e2e.probability.unwrap() > 0.7 && e2e.fix.starts_with("Retry"), "{e2e:?}");
    let unit = flaky.iter().find(|f| f.check.as_deref() == Some("web:unit")).unwrap();
    assert!(unit.probability.unwrap() < 0.3 && unit.fix.starts_with("Investigate"), "{unit:?}");
    // Without a model there is no probability to give.
    cfg.model = None;
    let findings = gate::diagnose::diagnose(&gate::diagnose::Inputs { cfg: &cfg, results: &results, timings: &timings, history: &history, report: None, missing: &[] });
    assert!(findings.iter().all(|f| f.probability.is_none()));
}

// ---------------------------------------------------------------------------
// The evidence ranker (schema 2): evidence and the expected-cost rule.

fn schema2(margin: f64, late_cost_minutes: f64) -> Arc<Model> {
    let text = serde_json::json!({
        "schema": 2, "featureNames": predict::FEATURES2.to_vec(), "features": predict::FEATURES2.to_vec(),
        "booster": { "base": margin, "trees": [] }, "importance": {}, "trained": {},
        "lateCostMinutes": late_cost_minutes,
    });
    Arc::new(Model::parse(text.to_string().as_bytes()).unwrap())
}

#[test]
fn the_expected_cost_rule_pulls_a_check_forward_only_when_it_pays() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("repo");
    copy_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/monorepo"), &dir);
    git(&dir, &["init", "-q", "-b", "main"]);
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-q", "-m", "baseline"]);
    let main = git(&dir, &["rev-parse", "HEAD"]);
    let path = dir.join("apps/web/src/search.mjs");
    std::fs::write(&path, std::fs::read_to_string(&path).unwrap().replacen("i.name.toLowerCase()", "i.name", 1)).unwrap();
    git(&dir, &["commit", "-q", "-am", "change"]);
    let head = git(&dir, &["rev-parse", "HEAD"]);
    let repo = Repo::open(&dir).unwrap();
    let base = Config::load(&dir.join("ci.config.json")).unwrap();
    let decide = |cfg: &Config, tier: Tier| gate::decide_at(&repo, cfg, &main, &head, tier, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    let ranked = |r: &gate::record::Record| r.run.iter().filter(|i| i.layer == Layer::Ranked).map(|i| i.check.clone()).collect::<Vec<_>>();
    let with = |margin: f64, late: f64, cfg_late: Option<u64>| {
        let mut c = base.clone();
        c.model = Some(schema2(margin, late));
        c.ranking.late_cost_minutes = cfg_late;
        c
    };

    // The deferred suite bills one minute. P = 0.88 against a 10-minute late cost pays; P = 0.05 does not.
    let likely = with(2.0, 10.0, None);
    let unlikely = with(-3.0, 10.0, None);
    let push = decide(&likely, Tier::Push);
    assert_eq!(ranked(&push), vec!["web:integration".to_string()]);
    assert_eq!(push.run.iter().find(|i| i.check == "web:integration").unwrap().reason.score, Some(0.881));
    assert!(ranked(&decide(&unlikely, Tier::Push)).is_empty());
    // The config's late cost wins over the model's: at an hour, P = 0.05 pays for a minute.
    assert_eq!(ranked(&decide(&with(-3.0, 10.0, Some(60)), Tier::Push)), vec!["web:integration".to_string()]);

    // Advisory only: the required set and the ready tier do not move.
    let formula = decide(&base, Tier::Push);
    for item in formula.run.iter().filter(|i| i.layer == Layer::Required) {
        assert!(push.run.iter().any(|x| x.check == item.check && x.layer == Layer::Required), "{} lost", item.check);
    }
    let strip = |r: &gate::record::Record| r.run.iter().map(|i| (i.check.clone(), i.layer)).collect::<Vec<_>>();
    assert_eq!(strip(&decide(&likely, Tier::Ready)), strip(&decide(&base, Tier::Ready)));

    // The record carries the evidence it read and replays byte for byte from it.
    assert!(push.inputs.evidence.as_ref().is_some_and(|e| e.checks.contains_key("web:integration")));
    assert_eq!(gate::replay_record(&repo, &likely, &push).unwrap().to_json(), push.to_json());
    // Without a model the record has no evidence field at all.
    assert!(formula.inputs.evidence.is_none() && !formula.to_json().contains("evidence"));
}

fn row(t: i64, pull: &str, check: &str, push: bool, outcome: &str) -> Row {
    Row {
        t,
        sha: format!("{t:040}"),
        pull: Some(pull.into()),
        tier: "ready".into(),
        check: check.into(),
        reason: Some("PROJECT_CHANGED".into()),
        push,
        est_seconds: 600,
        hash: format!("{check}-{t}"),
        outcome: Some(outcome.into()),
        keys: vec!["apps/slow".into()],
        ..Default::default()
    }
}

#[test]
fn evidence_knows_only_what_a_decision_ran_and_only_once_it_finished() {
    use gate::risk::{ran, RiskState};
    let mut s = RiskState::default();
    let meta = predict::Meta::default();
    let keys = vec!["apps/slow".to_string()];
    let ask = |s: &mut RiskState, at: i64| {
        s.advance(at);
        s.evidence(at, Some("#1"), &meta, &keys, &[("slow:e2e".to_string(), "slow:e2e-0".to_string())]).checks["slow:e2e"].clone()
    };
    // An early push the push tier decided: it ran slow:e2e (pulled forward) and it failed.
    s.observe(&[&row(0, "#1", "slow:e2e", true, "fail")], |r| ran(r, false));
    // Not finished yet ten minutes on: nothing known.
    assert_eq!(ask(&mut s, 300).prev, None);
    let later = ask(&mut s, 700);
    assert_eq!((later.prev, later.prev_same_hash, later.pre_fail[0]), (Some(true), Some(true), 1));

    // A failure on an early push the push tier did not run teaches nothing.
    let mut quiet = RiskState::default();
    quiet.observe(&[&row(0, "#1", "slow:e2e", false, "fail")], |r| ran(r, false));
    let e = ask(&mut quiet, 10_000);
    assert_eq!((e.prev, e.pre_fail[0], e.pre_runs[3]), (None, 0, 0));
    // The last push runs the ready tier, which runs every affected check.
    quiet.observe(&[&row(20_000, "#2", "slow:e2e", false, "fail")], |r| ran(r, true));
    assert_eq!(ask(&mut quiet, 30_000).pre_fail[3], 1);
    // Outside every window the counts are gone.
    assert_eq!(ask(&mut quiet, 30_000 + 22 * 86_400).pre_fail[3], 0);
}

#[test]
fn isotonic_calibration_is_monotone_and_matches_block_rates() {
    // Raw scores that overstate: 0.2 is right 10% of the time, 0.6 is right 30%, 0.9 is right 30% too.
    let mut pts = Vec::new();
    for (raw, hits) in [(0.2, 1), (0.6, 3), (0.9, 3)] {
        for i in 0..10 {
            pts.push((raw, i < hits, 1.0));
        }
    }
    let cal = predict::fit_isotonic(&pts);
    let at = |p| predict::apply_isotonic(&cal, p);
    assert!((at(0.2) - 0.1).abs() < 1e-9);
    assert!((at(0.6) - 0.3).abs() < 1e-9 && (at(0.95) - 0.3).abs() < 1e-9);
    assert!(at(0.0) <= at(0.5) && at(0.5) <= at(1.0));
}
