//! `gate train`: fit the advisory models from replay rows and measure them on
//! a strict time split against the formula they replace.
//!
//! Features of a row are computed only from rows of earlier commits, the way
//! `decide` would have seen them; labels may look forward (a failure whose
//! exact inputs passed later is flaky), features never do.

use crate::predict::*;
use anyhow::{bail, Result};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

pub struct Options {
    /// Share of commits, by time, to train on; the rest is the held-out period.
    pub split: f64,
    pub params: Params,
    /// Also use the dynamic features (hours since the last failure, the pull
    /// request's previous result), which a plain `gate decide` cannot supply.
    pub dynamic: bool,
    /// Train the ranker on every affected check, not only on deferred ones.
    pub all_checks: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { split: 0.6, params: Params::default(), dynamic: false, all_checks: true }
    }
}

/// One labelled example with its point-in-time features.
#[derive(Clone)]
pub struct Example {
    pub unit: usize,
    pub check: String,
    pub x: [f64; 13],
    /// The check failed on this commit and its inputs never passed anywhere.
    pub fail: bool,
    /// CI saw the check fail on this commit (flaky or not).
    pub any_fail: bool,
    pub flaky: bool,
    pub deferred: bool,
    pub push: bool,
    pub ready: bool,
    pub affected: bool,
    pub touch: Touch,
    pub est_seconds: u64,
    pub hist_fail: u32,
    pub proximity: u32,
}

#[derive(Default)]
struct CheckState {
    runs: f64,
    fails: f64,
    flaky: f64,
    dec_n: f64,
    dec_k: f64,
    last_fail: Option<i64>,
    keys: HashMap<String, (f64, f64)>,
}

/// Running statistics, updated commit by commit.
#[derive(Default)]
pub struct Tracker {
    checks: BTreeMap<String, CheckState>,
    all_runs: f64,
    all_fails: f64,
    flaky_samples: Vec<(String, Touch, bool)>,
    last_pull: HashMap<(String, String), bool>,
    passed_hash: HashSet<(String, String)>,
}

/// Prior strength, in runs, of a check's rate and of a path key's rate.
const CHECK_M: f64 = 50.0;
const PATH_M: f64 = 20.0;
/// Per-run decay of the decayed rate (a half-life of about 70 runs).
const DECAY: f64 = 0.99;

impl Tracker {
    /// The per-check and per-path tables, without the history labels need.
    fn snapshot(&self) -> Tracker {
        Tracker {
            checks: self.checks.iter().map(|(k, s)| (k.clone(), CheckState { runs: s.runs, fails: s.fails, flaky: s.flaky, dec_n: s.dec_n, dec_k: s.dec_k, last_fail: s.last_fail, keys: s.keys.clone() })).collect(),
            all_runs: self.all_runs,
            all_fails: self.all_fails,
            ..Default::default()
        }
    }

    pub fn prior(&self) -> f64 {
        (self.all_fails + 1.0) / (self.all_runs + 50.0)
    }

    pub fn stats(&self, check: &str) -> Option<CheckStats> {
        let prior = self.prior();
        let s = self.checks.get(check)?;
        Some(CheckStats {
            runs: s.runs as u64,
            rate: (s.fails + CHECK_M * prior) / (s.runs + CHECK_M),
            decayed: (s.dec_k + 10.0 * prior) / (s.dec_n + 10.0),
            flaky_rate: (s.flaky + 1.0) / (s.runs + 50.0),
            flaky_given_fail: 0.0,
        })
    }

    pub fn paths(&self, check: &str) -> BTreeMap<String, f64> {
        let Some(s) = self.checks.get(check) else { return BTreeMap::new() };
        let base = self.stats(check).map(|c| c.rate).unwrap_or(self.prior());
        s.keys.iter().map(|(k, (n, f))| (k.clone(), (f + PATH_M * base) / (n + PATH_M))).collect()
    }

    fn features(&self, row: &Row, diff: &DiffSummary, dynamic: bool) -> [f64; 13] {
        let stats = self.stats(&row.check);
        let base = stats.as_ref().map(|c| c.rate).unwrap_or_else(|| self.prior());
        let mut paths: BTreeMap<String, f64> = BTreeMap::new();
        if let Some(s) = self.checks.get(&row.check) {
            for k in &diff.keys {
                if let Some((n, f)) = s.keys.get(k) {
                    paths.insert(k.clone(), (f + PATH_M * base) / (n + PATH_M));
                }
            }
        }
        let reason = row.reason.as_deref().and_then(parse_code);
        let cx = Signals {
            reason,
            proximity: row.proximity,
            recent_fail_permille: Some(row.hist_fail),
            diff,
            hours_since_fail: if dynamic { self.checks.get(&row.check).and_then(|s| s.last_fail).map(|t| ((row.t - t).max(0) / 3600) as f64) } else { None },
            prev_pull_failed: if dynamic { row.pull.as_ref().and_then(|p| self.last_pull.get(&(p.clone(), row.check.clone())).copied()) } else { None },
        };
        features(stats.as_ref(), Some(&paths), self.prior(), &cx)
    }

    fn update(&mut self, row: &Row) {
        let Some(outcome) = row.outcome.as_deref() else { return };
        let failed = outcome == "fail";
        let flaky_now = outcome == "flaky" || (failed && self.passed_hash.contains(&(row.check.clone(), row.hash.clone())));
        if outcome != "fail" {
            self.passed_hash.insert((row.check.clone(), row.hash.clone()));
        }
        let s = self.checks.entry(row.check.clone()).or_default();
        let hard = failed && !flaky_now;
        s.runs += 1.0;
        s.fails += hard as u8 as f64;
        s.flaky += flaky_now as u8 as f64;
        s.dec_n = s.dec_n * DECAY + 1.0;
        s.dec_k = s.dec_k * DECAY + hard as u8 as f64;
        if failed || outcome == "flaky" {
            s.last_fail = Some(row.t);
        }
        for k in &row.keys {
            let e = s.keys.entry(k.clone()).or_default();
            e.0 += 1.0;
            e.1 += hard as u8 as f64;
        }
        self.all_runs += 1.0;
        self.all_fails += hard as u8 as f64;
        if let Some(p) = &row.pull {
            self.last_pull.insert((p.clone(), row.check.clone()), failed || outcome == "flaky");
        }
    }
}

pub struct Dataset {
    pub examples: Vec<Example>,
    /// Commit time per unit, in time order.
    pub unit_time: Vec<i64>,
    pub ready_units: Vec<bool>,
    /// The tracker after the last commit: the tables a final model freezes.
    pub tracker: Tracker,
    /// Failures with their flaky label, in time order: (unit, check, touch, flaky).
    pub failures: Vec<(usize, String, Touch, bool)>,
}

/// Group rows into commits, walk them in time order, and emit examples whose
/// features use only earlier commits.
pub fn build(mut rows: Vec<Row>, dynamic: bool) -> Dataset {
    rows.sort_by(|a, b| a.t.cmp(&b.t).then(a.sha.cmp(&b.sha)).then(a.tier.cmp(&b.tier)).then(a.check.cmp(&b.check)));
    // A failure is flaky when the same commit or the same inputs also passed, at any time.
    let passed: HashSet<(String, String)> = rows.iter().filter(|r| matches!(r.outcome.as_deref(), Some("pass") | Some("flaky"))).map(|r| (r.check.clone(), r.hash.clone())).collect();
    let mut tracker = Tracker::default();
    let mut examples = Vec::new();
    let mut unit_time = Vec::new();
    let mut ready_units = Vec::new();
    let mut failures = Vec::new();
    let mut i = 0;
    while i < rows.len() {
        let mut j = i;
        while j < rows.len() && rows[j].t == rows[i].t && rows[j].sha == rows[i].sha && rows[j].tier == rows[i].tier {
            j += 1;
        }
        let unit = unit_time.len();
        unit_time.push(rows[i].t);
        ready_units.push(rows[i].tier == "ready");
        let diff = DiffSummary { files: rows[i].files, test_files: rows[i].test_files, doc_files: rows[i].doc_files, config_files: rows[i].config_files, ext_count: 0, keys: rows[i].keys.clone() };
        for r in &rows[i..j] {
            let Some(outcome) = r.outcome.as_deref() else { continue };
            let any_fail = outcome != "pass";
            let flaky = outcome == "flaky" || (outcome == "fail" && passed.contains(&(r.check.clone(), r.hash.clone())));
            let touch = Touch::of(r.reason.as_deref().and_then(parse_code));
            if any_fail {
                failures.push((unit, r.check.clone(), touch, flaky));
            }
            examples.push(Example {
                unit,
                check: r.check.clone(),
                x: tracker.features(r, &diff, dynamic),
                fail: any_fail && !flaky,
                any_fail,
                flaky,
                deferred: r.deferred,
                push: r.push,
                ready: r.tier == "ready",
                affected: r.reason.is_some(),
                touch,
                est_seconds: r.est_seconds,
                hist_fail: r.hist_fail,
                proximity: r.proximity,
            });
        }
        for r in &rows[i..j] {
            tracker.update(r);
        }
        i = j;
    }
    tracker.flaky_samples = failures.iter().map(|(_, c, t, f)| (c.clone(), *t, *f)).collect();
    Dataset { examples, unit_time, ready_units, tracker, failures }
}

fn used_features(dynamic: bool) -> Vec<String> {
    FEATURES.iter().filter(|f| dynamic || !DYNAMIC.contains(f)).map(|s| s.to_string()).collect()
}

fn mask(x: &[f64; 13], used: &[String]) -> Vec<f64> {
    FEATURES.iter().zip(x).map(|(f, v)| if used.iter().any(|u| u == f) { *v } else { f64::NAN }).collect()
}

fn ranker_rows(ex: &[Example], all_checks: bool) -> Vec<&Example> {
    ex.iter().filter(|e| e.ready && e.affected && (all_checks || e.deferred)).collect()
}

fn fit(rows: &[&Example], used: &[String], p: &Params, valid: Option<&[&Example]>) -> Booster {
    let x: Vec<Vec<f64>> = rows.iter().map(|e| mask(&e.x, used)).collect();
    let y: Vec<bool> = rows.iter().map(|e| e.fail).collect();
    let w = vec![1.0; rows.len()];
    match valid {
        Some(v) => {
            let vx: Vec<Vec<f64>> = v.iter().map(|e| mask(&e.x, used)).collect();
            let vy: Vec<bool> = v.iter().map(|e| e.fail).collect();
            let vw = vec![1.0; v.len()];
            train(&x, &y, &w, p, Some((&vx, &vy, &vw)))
        }
        None => train(&x, &y, &w, p, None),
    }
}

// ---------------------------------------------------------------------------
// Evaluation.

/// Area under the ROC curve (ties count half) and average precision.
pub fn auc_ap(scores: &[(f64, bool)]) -> (f64, f64) {
    let mut s: Vec<(f64, bool)> = scores.to_vec();
    s.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let pos = s.iter().filter(|x| x.1).count() as f64;
    let neg = s.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let (mut auc, mut ap, mut tp, mut fp) = (0.0, 0.0, 0.0, 0.0);
    let mut i = 0;
    while i < s.len() {
        let mut j = i;
        let (mut tp_g, mut fp_g) = (0.0, 0.0);
        while j < s.len() && s[j].0 == s[i].0 {
            if s[j].1 { tp_g += 1.0 } else { fp_g += 1.0 }
            j += 1;
        }
        auc += fp_g * (tp + tp_g / 2.0);
        tp += tp_g;
        fp += fp_g;
        if tp_g > 0.0 {
            ap += tp_g / pos * (tp / (tp + fp));
        }
        i = j;
    }
    // auc counted positives above each negative; normalise.
    (auc / (pos * neg), ap)
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CurvePoint {
    pub minutes_per_commit: f64,
    pub caught: usize,
    pub caught_share: f64,
    pub push_catch_share: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScorerEval {
    pub name: String,
    pub auc: f64,
    pub ap: f64,
    pub curve: Vec<CurvePoint>,
    /// The engine's own policy: up to one check per commit, at or above the threshold.
    pub budget_one: Vec<(u32, f64, usize)>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Eval {
    pub train_commits: usize,
    pub test_commits: usize,
    pub test_pr_commits: usize,
    pub candidates: usize,
    pub candidate_failures: usize,
    pub ready_failures: usize,
    pub caught_by_required_push: usize,
    pub all_candidates_minutes_per_commit: f64,
    pub scorers: Vec<ScorerEval>,
    pub logloss: f64,
    pub logloss_constant: f64,
    pub brier: f64,
    pub calibration: Vec<(f64, f64, usize)>,
    pub importance: Vec<(String, f64)>,
    pub flaky: Vec<FlakyEval>,
    pub trees: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FlakyEval {
    pub name: String,
    pub failures: usize,
    pub flaky: usize,
    pub auc: f64,
    pub logloss: f64,
    pub brier: f64,
    /// Accuracy of "retry once" (p >= 0.5) vs "investigate".
    pub accuracy: f64,
}

pub const BUDGETS: [f64; 7] = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0];

fn curve(cands: &[&Example], scores: &[f64], n_commits: usize, base_caught: usize, ready_failures: usize) -> Vec<CurvePoint> {
    let mut idx: Vec<usize> = (0..cands.len()).collect();
    idx.sort_by(|a, b| scores[*b].partial_cmp(&scores[*a]).unwrap().then(a.cmp(b)));
    let total_pos = cands.iter().filter(|e| e.fail).count().max(1);
    let mut out = Vec::new();
    for b in BUDGETS {
        let limit = b * n_commits as f64;
        let (mut minutes, mut caught) = (0.0, 0usize);
        for i in &idx {
            let m = cands[*i].est_seconds as f64 / 60.0;
            if minutes + m > limit {
                continue;
            }
            minutes += m;
            caught += cands[*i].fail as usize;
        }
        out.push(CurvePoint {
            minutes_per_commit: b,
            caught,
            caught_share: caught as f64 / total_pos as f64,
            push_catch_share: (base_caught + caught) as f64 / ready_failures.max(1) as f64,
        });
    }
    out
}

fn budget_one(cands: &[&Example], scores: &[u32]) -> Vec<(u32, f64, usize)> {
    let mut by_unit: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, e) in cands.iter().enumerate() {
        by_unit.entry(e.unit).or_default().push(i);
    }
    let mut out = Vec::new();
    for min in [5u32, 10, 15, 20, 30, 45, 60] {
        let (mut minutes, mut caught) = (0.0, 0);
        for list in by_unit.values() {
            let best = list.iter().max_by(|a, b| scores[**a].cmp(&scores[**b]).then(cands[**b].check.cmp(&cands[**a].check)));
            if let Some(&i) = best.filter(|i| scores[**i] >= min) {
                minutes += cands[i].est_seconds as f64 / 60.0;
                caught += cands[i].fail as usize;
            }
        }
        out.push((min, minutes, caught));
    }
    out
}

/// Train on the first `split` of commits, evaluate on the rest, then fit the
/// model to ship on everything.
pub fn run(rows: Vec<Row>, opts: &Options) -> Result<(Model, Eval)> {
    let data = build(rows, opts.dynamic);
    let n_units = data.unit_time.len();
    if n_units < 20 {
        bail!("{n_units} commits in the rows; train needs at least 20");
    }
    let cut = ((n_units as f64) * opts.split).round() as usize;
    let valid_cut = cut * 4 / 5;
    let used = used_features(opts.dynamic);
    let pool = ranker_rows(&data.examples, opts.all_checks);
    let fit_rows: Vec<&Example> = pool.iter().copied().filter(|e| e.unit < valid_cut).collect();
    let valid_rows: Vec<&Example> = pool.iter().copied().filter(|e| e.unit >= valid_cut && e.unit < cut).collect();
    if !fit_rows.iter().any(|e| e.fail) {
        bail!("no failures in the training period; nothing to learn");
    }
    let booster = fit(&fit_rows, &used, &opts.params, Some(&valid_rows));
    let trees = booster.trees.len();

    // Held-out period.
    let test: Vec<&Example> = data.examples.iter().filter(|e| e.unit >= cut && e.ready).collect();
    let test_pr_commits = (cut..n_units).filter(|u| data.ready_units[*u]).count();
    let cands: Vec<&Example> = test.iter().copied().filter(|e| e.deferred).collect();
    let ready_failures = test.iter().filter(|e| e.fail).count();
    let caught_by_required_push = test.iter().filter(|e| e.fail && e.push && !e.deferred).count();
    let candidate_failures = cands.iter().filter(|e| e.fail).count();
    let all_minutes: f64 = cands.iter().map(|e| e.est_seconds as f64 / 60.0).sum();

    let p_model: Vec<f64> = cands.iter().map(|e| booster.prob(&mask(&e.x, &used))).collect();
    let formula: Vec<u32> = cands.iter().map(|e| formula_score(e.hist_fail, e.proximity)).collect();
    let pct = |p: f64| ((p * 100.0) + 0.5).floor() as u32;
    let mut scorers = Vec::new();
    let per_min = |s: f64, e: &Example| s / (e.est_seconds.max(1) as f64 / 60.0);
    let named: Vec<(&str, Vec<f64>, Vec<u32>)> = vec![
        ("formula", formula.iter().map(|s| *s as f64).collect(), formula.clone()),
        ("formula per minute", formula.iter().zip(&cands).map(|(s, e)| per_min(*s as f64, e)).collect(), formula.clone()),
        ("model", p_model.clone(), p_model.iter().map(|p| pct(*p)).collect()),
        ("model per minute", p_model.iter().zip(&cands).map(|(p, e)| per_min(*p, e)).collect(), p_model.iter().map(|p| pct(*p)).collect()),
        ("check rate alone", cands.iter().map(|e| e.x[0]).collect(), cands.iter().map(|e| pct(e.x[0])).collect()),
        ("oracle (knows the outcome)", cands.iter().map(|e| per_min(e.fail as u8 as f64, e)).collect(), cands.iter().map(|e| if e.fail { 100 } else { 0 }).collect()),
    ];
    for (name, s, ints) in named {
        let labelled: Vec<(f64, bool)> = s.iter().zip(&cands).map(|(v, e)| (*v, e.fail)).collect();
        let (auc, ap) = auc_ap(&labelled);
        scorers.push(ScorerEval {
            name: name.to_string(),
            auc,
            ap,
            curve: curve(&cands, &s, test_pr_commits, caught_by_required_push, ready_failures),
            budget_one: budget_one(&cands, &ints),
        });
    }
    // Calibration and loss of the model on the candidates.
    let train_rate = fit_rows.iter().filter(|e| e.fail).count() as f64 / fit_rows.len() as f64;
    let n = cands.len().max(1) as f64;
    let logloss_v = cands.iter().zip(&p_model).map(|(e, p)| crate::predict::logloss(*p, e.fail)).sum::<f64>() / n;
    let logloss_c = cands.iter().map(|e| crate::predict::logloss(train_rate, e.fail)).sum::<f64>() / n;
    let brier = cands.iter().zip(&p_model).map(|(e, p)| (p - e.fail as u8 as f64).powi(2)).sum::<f64>() / n;
    let mut bins: Vec<(f64, f64, usize)> = vec![(0.0, 0.0, 0); 10];
    for (e, p) in cands.iter().zip(&p_model) {
        let b = ((p * 10.0) as usize).min(9);
        bins[b].0 += p;
        bins[b].1 += e.fail as u8 as f64;
        bins[b].2 += 1;
    }
    let calibration = bins.into_iter().filter(|b| b.2 > 0).map(|(p, y, c)| (p / c as f64, y / c as f64, c)).collect();

    // Flaky: fit on failures of the training period, judge the held-out ones.
    let flaky_train: Vec<(String, Touch, bool)> = data.failures.iter().filter(|f| f.0 < cut).map(|f| (f.1.clone(), f.2, f.3)).collect();
    let flaky_test: Vec<&(usize, String, Touch, bool)> = data.failures.iter().filter(|f| f.0 >= cut).collect();
    let fm = FlakyModel::fit(&flaky_train);
    let global = flaky_train.iter().filter(|f| f.2).count() as f64 / flaky_train.len().max(1) as f64;
    let mut flaky = Vec::new();
    let judge = |name: &str, ps: Vec<f64>| {
        let labelled: Vec<(f64, bool)> = ps.iter().zip(&flaky_test).map(|(p, f)| (*p, f.3)).collect();
        let n = labelled.len().max(1) as f64;
        FlakyEval {
            name: name.into(),
            failures: labelled.len(),
            flaky: labelled.iter().filter(|l| l.1).count(),
            auc: auc_ap(&labelled).0,
            logloss: labelled.iter().map(|(p, y)| crate::predict::logloss(*p, *y)).sum::<f64>() / n,
            brier: labelled.iter().map(|(p, y)| (p - *y as u8 as f64).powi(2)).sum::<f64>() / n,
            accuracy: labelled.iter().filter(|(p, y)| (*p >= 0.5) == *y).count() as f64 / n,
        }
    };
    flaky.push(judge("constant (training share)", flaky_test.iter().map(|_| global).collect()));
    flaky.push(judge("per check", flaky_test.iter().map(|f| fm.p(&f.1, None)).collect()));
    flaky.push(judge("per touch, then per check (shipped)", flaky_test.iter().map(|f| fm.p(&f.1, Some(f.2))).collect()));
    {
        // The tree alternative: the same evidence as features.
        let feats = |c: &str, t: Touch| vec![fm.p(c, None), t as u8 as f64];
        let x: Vec<Vec<f64>> = flaky_train.iter().map(|f| feats(&f.0, f.1)).collect();
        let y: Vec<bool> = flaky_train.iter().map(|f| f.2).collect();
        let w = vec![1.0; x.len()];
        let b = train(&x, &y, &w, &Params { trees: 60, depth: 2, ..opts.params.clone() }, None);
        flaky.push(judge("trees over (check rate, touch)", flaky_test.iter().map(|f| b.prob(&feats(&f.1, f.2))).collect()));
    }

    let importance = importance_of(&booster);

    // The model to ship: tables and trees from every commit.
    let all_rows: Vec<&Example> = pool.clone();
    let final_params = Params { trees: trees.max(1), ..opts.params.clone() };
    let final_booster = fit(&all_rows, &used, &final_params, None);
    let names: Vec<String> = FEATURES.iter().map(|s| s.to_string()).collect();
    let mut checks = BTreeMap::new();
    let mut paths = BTreeMap::new();
    let flaky_all = FlakyModel::fit(&data.tracker.flaky_samples);
    for c in data.tracker.checks.keys() {
        let mut s = data.tracker.stats(c).unwrap_or_default();
        s.flaky_given_fail = round6(flaky_all.p(c, None));
        s.rate = round6(s.rate);
        s.decayed = round6(s.decayed);
        s.flaky_rate = round6(s.flaky_rate);
        checks.insert(c.clone(), s);
        // Keys seen too rarely carry nothing beyond the check's own rate.
        let keyed: BTreeMap<String, f64> = data.tracker.paths(c).into_iter().filter(|(k, _)| data.tracker.checks[c].keys.get(k).is_some_and(|(n, _)| *n >= 5.0)).map(|(k, v)| (k, round6(v))).collect();
        if !keyed.is_empty() {
            paths.insert(c.clone(), keyed);
        }
    }
    let model = Model::parse(
        serde_json::to_string(&serde_json::json!({
            "schema": 1,
            "featureNames": names,
            "features": used,
            "booster": final_booster,
            "prior": round6(data.tracker.prior()),
            "checks": checks,
            "paths": paths,
            "flaky": flaky_all,
            "importance": importance_of(&final_booster).into_iter().collect::<BTreeMap<_, _>>(),
            "trained": TrainInfo {
                rows: all_rows.len(),
                positives: all_rows.iter().filter(|e| e.fail).count(),
                from: data.unit_time.first().copied().unwrap_or(0),
                to: data.unit_time.last().copied().unwrap_or(0),
                params: Some(final_params),
                window_days: None,
                half_life_days: None,
            },
        }))?
        .as_bytes(),
    )?;
    let eval = Eval {
        train_commits: cut,
        test_commits: n_units - cut,
        test_pr_commits,
        candidates: cands.len(),
        candidate_failures,
        ready_failures,
        caught_by_required_push,
        all_candidates_minutes_per_commit: all_minutes / test_pr_commits.max(1) as f64,
        scorers,
        logloss: logloss_v,
        logloss_constant: logloss_c,
        brier,
        calibration,
        importance,
        flaky,
        trees,
    };
    Ok((model, eval))
}

fn importance_of(b: &Booster) -> Vec<(String, f64)> {
    let total: f64 = b.gain.iter().sum::<f64>().max(1e-12);
    let mut v: Vec<(String, f64)> = FEATURES.iter().zip(&b.gain).filter(|(_, g)| **g > 0.0).map(|(f, g)| (f.to_string(), round6(g / total))).collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    v
}

pub fn markdown(e: &Eval) -> String {
    let mut o = String::new();
    let pct = |v: f64| if v.is_nan() { "n/a".into() } else { format!("{:.1}%", v * 100.0) };
    let _ = writeln!(o, "# Ranking model: held-out evaluation\n");
    let _ = writeln!(o, "Trained on the first {} commits by time, evaluated on the next {} ({} pull request commits). {} trees.\n", e.train_commits, e.test_commits, e.test_pr_commits, e.trees);
    let _ = writeln!(o, "| Held-out period | Count |\n| --- | ---: |");
    let _ = writeln!(o, "| Non-flaky failures on pull request commits | {} |", e.ready_failures);
    let _ = writeln!(o, "| Already caught at push (checks required there) | {} ({}) |", e.caught_by_required_push, pct(e.caught_by_required_push as f64 / e.ready_failures.max(1) as f64));
    let _ = writeln!(o, "| Deferred candidates (required at ready, not at push) | {} with {} failures |", e.candidates, e.candidate_failures);
    let _ = writeln!(o, "| Minutes to pull every candidate forward, per commit | {:.1} |", e.all_candidates_minutes_per_commit);
    let _ = writeln!(o, "\n## Failures caught at push for a budget of extra minutes per commit\n");
    let _ = writeln!(o, "Each cell: deferred failures caught (share of deferred failures) / share of all pull request failures caught at push.\n");
    let mut head = "| Scorer | AUC | PR-AUC |".to_string();
    let mut sep = "| --- | ---: | ---: |".to_string();
    for b in BUDGETS {
        head.push_str(&format!(" {b} min |"));
        sep.push_str(" ---: |");
    }
    let _ = writeln!(o, "{head}\n{sep}");
    for s in &e.scorers {
        let mut line = format!("| {} | {:.3} | {:.3} |", s.name, s.auc, s.ap);
        for c in &s.curve {
            line.push_str(&format!(" {} ({}) / {} |", c.caught, pct(c.caught_share), pct(c.push_catch_share)));
        }
        let _ = writeln!(o, "{line}");
    }
    let _ = writeln!(o, "\n## The engine's policy: at most one check per commit at or above a score\n");
    let _ = writeln!(o, "| Scorer | Min score | Extra minutes per commit | Deferred failures caught |\n| --- | ---: | ---: | ---: |");
    for s in e.scorers.iter().filter(|s| !s.name.contains("per minute")) {
        for (min, minutes, caught) in &s.budget_one {
            let _ = writeln!(o, "| {} | {} | {:.2} | {} |", s.name, min, minutes / e.test_pr_commits.max(1) as f64, caught);
        }
    }
    let _ = writeln!(o, "\n## Calibration of the model on the candidates\n");
    let _ = writeln!(o, "Log loss {:.4} (constant training rate: {:.4}); Brier {:.4}.\n", e.logloss, e.logloss_constant, e.brier);
    let _ = writeln!(o, "| Mean predicted | Observed | Rows |\n| ---: | ---: | ---: |");
    for (p, y, n) in &e.calibration {
        let _ = writeln!(o, "| {} | {} | {} |", pct(*p), pct(*y), n);
    }
    let _ = writeln!(o, "\n## Feature importance (share of split gain)\n\n| Feature | Share |\n| --- | ---: |");
    for (f, g) in &e.importance {
        let _ = writeln!(o, "| {f} | {} |", pct(*g));
    }
    let _ = writeln!(o, "\n## Flaky failures: P(flaky | failed), held-out failures\n");
    let _ = writeln!(o, "| Estimator | Failures | Flaky | AUC | Log loss | Brier | Accuracy at 0.5 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
    for f in &e.flaky {
        let _ = writeln!(o, "| {} | {} | {} | {:.3} | {:.4} | {:.4} | {} |", f.name, f.failures, f.flaky, f.auc, f.logloss, f.brier, pct(f.accuracy));
    }
    o
}

pub fn read_rows(path: &std::path::Path) -> Result<Vec<Row>> {
    let text = std::fs::read_to_string(path)?;
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| Ok(serde_json::from_str(l)?)).collect()
}

// ---------------------------------------------------------------------------
// The evidence ranker (model schema 2): evidence features, a short rolling
// training window, calibrated probabilities and the expected-cost rule.

const DAY: i64 = 86_400;

#[derive(Clone)]
pub struct Options2 {
    pub split: f64,
    pub params: Params,
    /// Train on transitions (the commit newly breaks the check) instead of
    /// failures. Off by default: the failure label ranked transitions better too.
    pub transitions: bool,
    /// Train only on the last N days before the held-out period.
    pub window_days: Option<i64>,
    /// Minimum positive training labels required before expanding the window
    /// (0 disables adaptive expansion).
    pub min_positives: usize,
    /// Maximum window length (in days) that adaptive expansion may reach.
    pub max_window_days: i64,
    /// Exponential recency decay half-life in days (`None` or <= 0 disables decay).
    pub recency_half_life_days: Option<f64>,
    /// Keep this share of negative rows (weighted back up).
    pub neg_rate: f64,
    /// Features left out (by name).
    pub drop: Vec<String>,
    /// Run the ablations too.
    pub ablations: bool,
    /// Counts from every CI result rather than only those a gate decision ran
    /// (evaluation only: a served model cannot know them).
    pub all_results: bool,
    /// Train on the deferred candidates only, not on every affected check.
    pub deferred_only: bool,
    /// Exclude the most recent N days before the training cutoff from training
    /// labels (Google TAP 2025: gives intermittent flakes time to resolve).
    pub label_lag_days: i64,
}

impl Default for Options2 {
    fn default() -> Self {
        Options2 {
            split: 0.6,
            params: Params::default(),
            transitions: false,
            window_days: Some(30),
            min_positives: 20,
            max_window_days: 90,
            recency_half_life_days: Some(14.0),
            neg_rate: 1.0,
            drop: Vec::new(),
            ablations: false,
            all_results: false,
            deferred_only: true,
            label_lag_days: 0,
        }
    }
}

/// One labelled (commit, check) row with both feature vectors.
pub struct Example2 {
    pub unit: usize,
    pub check: String,
    pub x: Vec<f64>,
    pub x1: [f64; 13],
    /// `x1` with the tables frozen where the dataset was frozen, as a served schema-1 model reads them.
    pub x1f: [f64; 13],
    pub fail: bool,
    pub trans: bool,
    pub deferred: bool,
    pub push: bool,
    pub ready: bool,
    pub affected: bool,
    pub minutes: f64,
    pub hist_fail: u32,
    pub proximity: u32,
}

pub struct Dataset2 {
    pub examples: Vec<Example2>,
    pub unit_time: Vec<i64>,
    pub ready_units: Vec<bool>,
    /// Billed minutes of the full (ready) decision and of the push decision, per ready unit.
    pub unit_minutes: Vec<(f64, f64)>,
    pub failures: Vec<(usize, String, Touch, bool)>,
    pub state: crate::risk::RiskState,
    /// Every CI result to the end: the tables a shipped model freezes.
    pub tracker: Tracker,
    /// The tables as they stood at the freeze point.
    pub frozen: Option<Tracker>,
}

fn minutes_of(r: &Row) -> f64 {
    (if r.billed > 0 { r.billed } else { r.est_seconds }) as f64 / 60.0
}

/// Walk commits in time order. Features read only results gate had seen before
/// the commit (see `risk`); labels may look forward.
/// `freeze`: from this unit on, the frozen history features come from the
/// tracker as it stood there (a model trained before it cannot know later results).
pub fn build2(mut rows: Vec<Row>, all_results: bool, freeze: Option<usize>) -> Dataset2 {
    rows.sort_by(|a, b| a.t.cmp(&b.t).then(a.sha.cmp(&b.sha)).then(a.tier.cmp(&b.tier)).then(a.check.cmp(&b.check)));
    let mut frozen: Option<Tracker> = None;
    let passed: HashSet<(String, String)> = rows.iter().filter(|r| matches!(r.outcome.as_deref(), Some("pass") | Some("flaky"))).map(|r| (r.check.clone(), r.hash.clone())).collect();
    // The last unit of each pull request runs the ready tier; earlier ones the push tier.
    let mut last_of_pull: HashMap<String, (i64, String)> = HashMap::new();
    for r in rows.iter().filter(|r| r.tier == "ready") {
        if let Some(p) = &r.pull {
            last_of_pull.insert(p.clone(), (r.t, r.sha.clone()));
        }
    }
    let mut old = Tracker::default();
    let mut state = crate::risk::RiskState::default();
    state.all_results = all_results;
    // Ground truth for the transition label: main's latest result per check, and inputs that already failed.
    let mut main_broken: HashMap<String, bool> = HashMap::new();
    let mut failed_inputs: HashSet<(String, String)> = HashSet::new();
    let mut d = Dataset2 { examples: Vec::new(), unit_time: Vec::new(), ready_units: Vec::new(), unit_minutes: Vec::new(), failures: Vec::new(), state: Default::default(), tracker: Tracker::default(), frozen: None };
    let mut i = 0;
    while i < rows.len() {
        let mut j = i;
        while j < rows.len() && rows[j].t == rows[i].t && rows[j].sha == rows[i].sha && rows[j].tier == rows[i].tier {
            j += 1;
        }
        let unit = d.unit_time.len();
        if freeze == Some(unit) {
            frozen = Some(old.snapshot());
        }
        let r0 = &rows[i];
        d.unit_time.push(r0.t);
        d.ready_units.push(r0.tier == "ready");
        let last_push = r0.tier != "ready" || r0.pull.as_ref().is_none_or(|p| last_of_pull.get(p) == Some(&(r0.t, r0.sha.clone())));
        let full: f64 = rows[i..j].iter().filter(|r| r.reason.is_some()).map(minutes_of).sum();
        let push: f64 = rows[i..j].iter().filter(|r| r.push).map(minutes_of).sum();
        d.unit_minutes.push((full, push));
        let diff = DiffSummary { files: r0.files, test_files: r0.test_files, doc_files: r0.doc_files, config_files: r0.config_files, ext_count: 0, keys: r0.keys.clone() };
        let affected_count = rows[i..j].iter().filter(|r| r.reason.is_some()).count() as u32;
        state.advance(r0.t);
        let meta = crate::predict::Meta { author: r0.author, tokens: r0.tokens.clone(), lines: r0.lines };
        let cands: Vec<(String, String)> = rows[i..j].iter().filter(|r| r.reason.is_some()).map(|r| (r.check.clone(), r.hash.clone())).collect();
        let ev = state.evidence(r0.t, r0.pull.as_deref().filter(|_| r0.tier == "ready"), &meta, &r0.keys, &cands);
        for r in &rows[i..j] {
            let Some(outcome) = r.outcome.as_deref() else { continue };
            let any_fail = outcome != "pass";
            let flaky = outcome == "flaky" || (outcome == "fail" && passed.contains(&(r.check.clone(), r.hash.clone())));
            let fail = any_fail && !flaky;
            let touch = Touch::of(r.reason.as_deref().and_then(parse_code));
            if any_fail {
                d.failures.push((unit, r.check.clone(), touch, flaky));
            }
            let inherited = failed_inputs.contains(&(r.check.clone(), r.hash.clone()));
            let trans = fail && !inherited && !main_broken.get(&r.check).copied().unwrap_or(false);
            let reason = r.reason.as_deref().and_then(parse_code);
            let x1 = old.features(r, &diff, false);
            let h = frozen.as_ref().map(|f| f.features(r, &diff, false)).unwrap_or(x1);
            let mut x1f = h;
            x1f[3] = x1[3];
            let x = features2(
                Some(&ev),
                &r.check,
                &Signals2 {
                    reason,
                    proximity: r.proximity,
                    recent_fail_permille: Some(r.hist_fail),
                    diff: &diff,
                    billed_seconds: if r.billed > 0 { r.billed } else { r.est_seconds },
                    hist: [h[0], h[1], h[4], h[5]],
                    affected_checks: Some(affected_count),
                    slice_ratio: None,
                    min_graph_hops: None,
                },
            );
            d.examples.push(Example2 {
                unit,
                check: r.check.clone(),
                x,
                x1,
                x1f,
                fail,
                trans,
                deferred: r.deferred,
                push: r.push,
                ready: r.tier == "ready",
                affected: r.reason.is_some(),
                minutes: minutes_of(r),
                hist_fail: r.hist_fail,
                proximity: r.proximity,
            });
        }
        for r in &rows[i..j] {
            old.update(r);
            let Some(outcome) = r.outcome.as_deref() else { continue };
            let flaky = outcome == "flaky" || (outcome == "fail" && passed.contains(&(r.check.clone(), r.hash.clone())));
            if outcome == "fail" && !flaky {
                failed_inputs.insert((r.check.clone(), r.hash.clone()));
            }
            if r.tier == "main" && !flaky {
                main_broken.insert(r.check.clone(), outcome == "fail");
            }
        }
        let refs: Vec<&Row> = rows[i..j].iter().collect();
        state.observe(&refs, |r| crate::risk::ran(r, last_push));
        i = j;
    }
    d.state = state;
    d.tracker = old;
    d.frozen = frozen;
    d
}

fn mask2(x: &[f64], drop: &[String]) -> Vec<f64> {
    FEATURES2.iter().zip(x).map(|(f, v)| if drop.iter().any(|d| d == f) { f64::NAN } else { *v }).collect()
}

/// A fitted, calibrated booster and what it was fitted on.
pub struct Fitted {
    pub booster: Booster,
    pub calibration: Vec<[f64; 2]>,
    pub rows: usize,
    pub positives: usize,
}

impl Fitted {
    pub fn raw(&self, e: &Example2, drop: &[String]) -> f64 {
        self.booster.prob(&mask2(&e.x, drop))
    }
    pub fn prob(&self, e: &Example2, drop: &[String]) -> f64 {
        apply_isotonic(&self.calibration, self.raw(e, drop))
    }
}

/// Deterministic exponential recency weight `2^(-age_days / half_life_days)`
/// using `predict::det_exp`. Returns `1.0` when `half_life_days` is `None` or
/// non-positive.
pub fn recency_weight(age_days: f64, half_life_days: Option<f64>) -> f64 {
    match half_life_days {
        Some(hl) if hl.is_finite() && hl > 0.0 => {
            let age = if age_days.is_finite() { age_days.max(0.0) } else { 0.0 };
            crate::predict::det_exp(-age * std::f64::consts::LN_2 / hl)
        }
        _ => 1.0,
    }
}

/// Fit on units in [from, valid), early-stop on the first half of [valid, to),
/// and fit Venn-ABERS / tied-x isotonic calibration on the disjoint second half
/// so early-stopping selection never leaks optimism into calibration.
fn fit2(d: &Dataset2, o: &Options2, from: usize, valid: usize, to: usize) -> Fitted {
    let label = |e: &Example2| if o.transitions { e.trans } else { e.fail };
    let to_eff = if o.label_lag_days > 0 && to > from + 2 {
        let end_t = d.unit_time[to - 1] - o.label_lag_days * DAY;
        let lagged = d.unit_time[from..to].partition_point(|t| *t <= end_t) + from;
        if lagged > valid { lagged } else { to }
    } else {
        to
    };
    let pool: Vec<&Example2> = d.examples.iter().filter(|e| e.ready && e.affected && (e.deferred || !o.deferred_only)).collect();
    let keep = |e: &Example2| label(e) || o.neg_rate >= 1.0 || (crate::predict::fnv32(&format!("{}:{}", e.unit, e.check)) as f64 / u32::MAX as f64) < o.neg_rate;
    let fit: Vec<&Example2> = pool.iter().copied().filter(|e| e.unit >= from && e.unit < valid && keep(e)).collect();
    // Split [valid, to_eff) into disjoint early-stopping [valid, cal_cut) and calibration [cal_cut, to_eff)
    let span = to_eff.saturating_sub(valid);
    let cal_cut = if span >= 4 { valid + span / 2 } else { valid };
    let val: Vec<&Example2> = pool.iter().copied().filter(|e| e.unit >= valid && e.unit < cal_cut).collect();
    let cal: Vec<&Example2> = pool.iter().copied().filter(|e| e.unit >= cal_cut && e.unit < to_eff).collect();
    let w_neg = 1.0 / o.neg_rate.clamp(1e-3, 1.0);
    let t_ref = d.unit_time.get(valid.saturating_sub(1)).copied().unwrap_or(0);
    let x: Vec<Vec<f64>> = fit.iter().map(|e| mask2(&e.x, &o.drop)).collect();
    let y: Vec<bool> = fit.iter().map(|e| label(e)).collect();
    let w: Vec<f64> = fit
        .iter()
        .zip(&y)
        .map(|(e, &l)| {
            let age_days = (t_ref - d.unit_time[e.unit]).max(0) as f64 / DAY as f64;
            let decay = recency_weight(age_days, o.recency_half_life_days);
            decay * if l { 1.0 } else { w_neg }
        })
        .collect();
    let vx: Vec<Vec<f64>> = val.iter().map(|e| mask2(&e.x, &o.drop)).collect();
    let vy: Vec<bool> = val.iter().map(|e| label(e)).collect();
    let vw = vec![1.0; val.len()];
    let booster = if val.is_empty() { train(&x, &y, &w, &o.params, None) } else { train(&x, &y, &w, &o.params, Some((&vx, &vy, &vw))) };
    let cal_rows = if cal.is_empty() { &val } else { &cal };
    let points: Vec<(f64, bool, f64)> = cal_rows.iter().map(|e| (booster.prob(&mask2(&e.x, &o.drop)), label(e), 1.0)).collect();
    let calibration = crate::predict::fit_venn_abers(&points);
    Fitted { booster, calibration, rows: fit.len(), positives: y.iter().filter(|l| **l).count() }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Point {
    /// Extra billed minutes per push decision.
    pub minutes: f64,
    pub caught: usize,
    /// Share of all pull request failures caught at push (required plus pulled).
    pub catch: f64,
    /// Share of transitions caught at push.
    pub catch_trans: f64,
    /// Extra minutes plus the late cost of every failing push whose failures all came late, per push.
    pub total: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Scorer2 {
    pub name: String,
    pub auc: f64,
    pub ap: f64,
    pub auc_trans: f64,
    pub budget: Vec<Point>,
    /// Expected-cost rule points (P x L > minutes) for each L in `LATE`, calibrated models only.
    pub rule: Vec<(f64, Point)>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Ablation {
    pub name: String,
    pub auc: f64,
    pub ap: f64,
    pub at1: f64,
    pub at2: f64,
    pub at5: f64,
    pub rule_minutes: f64,
    pub rule_catch: f64,
    pub rule_total: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Eval2 {
    pub train_from_day: f64,
    pub effective_window_days: f64,
    pub window_expanded: bool,
    /// Unix time of the first held-out commit (for `gate replay --holdout-from`).
    pub holdout_from: i64,
    pub test_pushes: usize,
    pub candidates: usize,
    pub failures: usize,
    pub transitions: usize,
    pub caught_by_required: usize,
    pub failing_pushes: usize,
    pub late_cost_minutes: f64,
    pub ready_minutes: f64,
    pub push_minutes: f64,
    pub fit_rows: usize,
    pub fit_positives: usize,
    pub trees: usize,
    pub scorers: Vec<Scorer2>,
    /// (mean raw, mean calibrated, observed label rate, rows) per decile of calibrated P.
    pub calibration: Vec<(f64, f64, f64, usize)>,
    pub logloss_raw: f64,
    pub logloss_cal: f64,
    pub brier_cal: f64,
    pub importance: Vec<(String, f64)>,
    pub ablations: Vec<Ablation>,
}

pub const BUDGETS2: [f64; 9] = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 20.0];
pub const LATE: [f64; 8] = [5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0];

struct TestSet<'a> {
    cands: Vec<&'a Example2>,
    pushes: usize,
    failures: usize,
    transitions: usize,
    required: usize,
    required_trans: usize,
    /// unit -> already caught by a required push check.
    unit_caught: HashMap<usize, bool>,
}

fn test_set(d: &Dataset2, cut: usize) -> TestSet<'_> {
    let test: Vec<&Example2> = d.examples.iter().filter(|e| e.unit >= cut && e.ready).collect();
    let mut unit_caught: HashMap<usize, bool> = HashMap::new();
    for e in test.iter().filter(|e| e.fail) {
        *unit_caught.entry(e.unit).or_default() |= e.push && !e.deferred;
    }
    TestSet {
        cands: test.iter().copied().filter(|e| e.deferred).collect(),
        pushes: (cut..d.unit_time.len()).filter(|u| d.ready_units[*u]).count(),
        failures: test.iter().filter(|e| e.fail).count(),
        transitions: test.iter().filter(|e| e.trans).count(),
        required: test.iter().filter(|e| e.fail && e.push && !e.deferred).count(),
        required_trans: test.iter().filter(|e| e.trans && e.push && !e.deferred).count(),
        unit_caught,
    }
}

/// What pulling `chosen` candidates forward buys on the test set.
fn point(t: &TestSet, chosen: &[bool], late: f64) -> Point {
    let (mut minutes, mut caught, mut caught_trans) = (0.0, 0, 0);
    let mut units = t.unit_caught.clone();
    for (e, c) in t.cands.iter().zip(chosen) {
        if *c {
            minutes += e.minutes;
            caught += e.fail as usize;
            caught_trans += e.trans as usize;
            if e.fail {
                units.insert(e.unit, true);
            }
        }
    }
    let late_pushes = units.values().filter(|c| !**c).count();
    let n = t.pushes.max(1) as f64;
    Point {
        minutes: minutes / n,
        caught,
        catch: (t.required + caught) as f64 / t.failures.max(1) as f64,
        catch_trans: (t.required_trans + caught_trans) as f64 / t.transitions.max(1) as f64,
        total: (minutes + late * late_pushes as f64) / n,
    }
}

/// Highest score per minute first, until the budget of minutes per push is spent.
fn by_budget(t: &TestSet, score: &[f64], budget: f64, late: f64) -> Point {
    let mut idx: Vec<usize> = (0..t.cands.len()).collect();
    let per = |i: usize| score[i] / t.cands[i].minutes.max(1.0 / 60.0);
    idx.sort_by(|a, b| per(*b).partial_cmp(&per(*a)).unwrap().then(a.cmp(b)));
    let limit = budget * t.pushes as f64;
    let mut chosen = vec![false; t.cands.len()];
    let mut spent = 0.0;
    for i in idx {
        if spent + t.cands[i].minutes > limit {
            continue;
        }
        spent += t.cands[i].minutes;
        chosen[i] = true;
    }
    point(t, &chosen, late)
}

fn by_rule(t: &TestSet, p: &[f64], late: f64, charge: f64) -> Point {
    let chosen: Vec<bool> = t.cands.iter().zip(p).map(|(e, p)| p * late > e.minutes).collect();
    point(t, &chosen, charge)
}

fn scorer(t: &TestSet, name: &str, s: &[f64], calibrated: bool, late: f64) -> Scorer2 {
    let (auc, ap) = auc_ap(&s.iter().zip(&t.cands).map(|(v, e)| (*v, e.fail)).collect::<Vec<_>>());
    let (auc_trans, _) = auc_ap(&s.iter().zip(&t.cands).map(|(v, e)| (*v, e.trans)).collect::<Vec<_>>());
    Scorer2 {
        name: name.into(),
        auc,
        ap,
        auc_trans,
        budget: BUDGETS2.iter().map(|b| by_budget(t, s, *b, late)).collect(),
        rule: if calibrated { LATE.iter().chain(std::iter::once(&late)).map(|l| (*l, by_rule(t, s, *l, late))).collect() } else { Vec::new() },
    }
}

/// The billed minutes a late discovery costs: the mean full (ready) decision
/// plus the mean push decision, over pull request commits before `cut`.
fn late_cost(d: &Dataset2, cut: usize) -> (f64, f64, f64) {
    let ready: Vec<&(f64, f64)> = (0..cut).filter(|u| d.ready_units[*u]).map(|u| &d.unit_minutes[u]).collect();
    let n = ready.len().max(1) as f64;
    let full = ready.iter().map(|m| m.0).sum::<f64>() / n;
    let push = ready.iter().map(|m| m.1).sum::<f64>() / n;
    ((full + push).round(), full, push)
}

fn window_start(d: &Dataset2, ref_unit: usize, days: Option<i64>) -> usize {
    match (days, d.unit_time.get(ref_unit)) {
        (Some(w), Some(&t)) if w > 0 => d.unit_time[..=ref_unit].partition_point(|u| *u < t.saturating_sub(w.saturating_mul(DAY))),
        _ => 0,
    }
}

/// Strictly backward-looking adaptive sliding window start over `[0, end_exclusive)`.
/// Returns `(from_unit, effective_window_days, window_expanded, chosen_window_days)`.
fn adaptive_window(d: &Dataset2, end_exclusive: usize, o: &Options2) -> (usize, f64, bool, Option<i64>) {
    if end_exclusive == 0 || d.unit_time.is_empty() {
        return (0, 0.0, false, o.window_days.filter(|&w| w > 0));
    }
    let end = end_exclusive.min(d.unit_time.len());
    let ref_unit = end - 1;
    let Some(w) = o.window_days.filter(|&w| w > 0) else {
        let eff = (d.unit_time[ref_unit] - d.unit_time[0]).max(0) as f64 / DAY as f64;
        return (0, eff, false, None);
    };
    let count_positives = |from: usize| -> usize {
        let valid = end - (end - from) / 5;
        d.examples
            .iter()
            .filter(|e| {
                e.unit >= from
                    && e.unit < valid
                    && e.ready
                    && e.affected
                    && (e.deferred || !o.deferred_only)
                    && if o.transitions { e.trans } else { e.fail }
            })
            .count()
    };
    let mut from = window_start(d, ref_unit, Some(w));
    let mut chosen = w;
    let mut expanded = false;
    let mut positives = count_positives(from);
    if o.min_positives > 0 && positives < o.min_positives && o.max_window_days > w && from > 0 {
        let mut steps: Vec<i64> = [45, 60, 90].into_iter().filter(|&s| s > w && s <= o.max_window_days).collect();
        if steps.last().copied() != Some(o.max_window_days) {
            steps.push(o.max_window_days);
        }
        for step in steps {
            let cand_from = window_start(d, ref_unit, Some(step));
            if cand_from < from {
                from = cand_from;
                chosen = step;
                expanded = true;
                positives = count_positives(from);
                if positives >= o.min_positives || from == 0 {
                    break;
                }
            }
        }
    }
    let eff = (d.unit_time[ref_unit] - d.unit_time[from]).max(0) as f64 / DAY as f64;
    (from, eff, expanded, Some(chosen))
}

/// Strictly backward-looking adaptive sliding window start over `[0, end_exclusive)`.
/// Returns `(from_unit, effective_window_days, window_expanded)`.
pub fn adaptive_window_start(d: &Dataset2, end_exclusive: usize, o: &Options2) -> (usize, f64, bool) {
    let (from, eff, expanded, _) = adaptive_window(d, end_exclusive, o);
    (from, eff, expanded)
}

fn ablate(d: &Dataset2, t: &TestSet, o: &Options2, cut: usize, late: f64, name: &str) -> Ablation {
    let (from, _, _) = adaptive_window_start(d, cut, o);
    let valid = cut - (cut - from) / 5;
    let f = fit2(d, o, from, valid, cut);
    let p: Vec<f64> = t.cands.iter().map(|e| f.prob(e, &o.drop)).collect();
    let s = scorer(t, name, &p, true, late);
    let rule = &s.rule.last().unwrap().1;
    Ablation { name: name.into(), auc: s.auc, ap: s.ap, at1: s.budget[2].catch, at2: s.budget[3].catch, at5: s.budget[5].catch, rule_minutes: rule.minutes, rule_catch: rule.catch, rule_total: rule.total }
}

/// Train on the window before the held-out period, calibrate on its last fifth,
/// report on the held-out period against the formula, the schema-1 model and
/// the oracle; then fit the model to ship the same way on the latest window.
/// Returns the model to ship, the model the evaluation measured, the evaluation and the state after every row.
pub fn run2(rows: Vec<Row>, o: &Options2) -> Result<(Model, Model, Eval2, crate::risk::RiskState)> {
    let units = {
        let mut k: Vec<(i64, &str, &str)> = rows.iter().map(|r| (r.t, r.sha.as_str(), r.tier.as_str())).collect();
        k.sort();
        k.dedup();
        k.len()
    };
    let cut = ((units as f64) * o.split).round() as usize;
    let d = build2(rows.clone(), o.all_results, Some(cut));
    let n = d.unit_time.len();
    if n < 20 {
        bail!("{n} commits in the rows; train needs at least 20");
    }
    if cut == 0 || cut >= n {
        bail!("split {:.2} leaves an empty training or held-out period ({n} commits)", o.split);
    }
    let (from, effective_window_days, window_expanded, chosen_eval) = adaptive_window(&d, cut, o);
    let valid = cut - (cut - from) / 5;
    let f = fit2(&d, o, from, valid, cut);
    if f.positives == 0 {
        bail!("no positives in the training window; nothing to learn");
    }
    let (late, ready_minutes, push_minutes) = late_cost(&d, cut);
    let t = test_set(&d, cut);

    // The schema-1 model, as `run` fits it: failure label, static features, every commit before the split.
    let used1: Vec<String> = FEATURES.iter().filter(|f| !DYNAMIC.contains(f)).map(|s| s.to_string()).collect();
    let pool1: Vec<&Example2> = d.examples.iter().filter(|e| e.ready && e.affected).collect();
    let fit1: Vec<&Example2> = pool1.iter().copied().filter(|e| e.unit < cut * 4 / 5).collect();
    let val1: Vec<&Example2> = pool1.iter().copied().filter(|e| e.unit >= cut * 4 / 5 && e.unit < cut).collect();
    let xs = |v: &[&Example2]| v.iter().map(|e| mask(&e.x1, &used1)).collect::<Vec<_>>();
    let ys = |v: &[&Example2]| v.iter().map(|e| e.fail).collect::<Vec<_>>();
    let b1 = train(&xs(&fit1), &ys(&fit1), &vec![1.0; fit1.len()], &o.params, Some((&xs(&val1), &ys(&val1), &vec![1.0; val1.len()])));

    let p_new: Vec<f64> = t.cands.iter().map(|e| f.prob(e, &o.drop)).collect();
    let raw_new: Vec<f64> = t.cands.iter().map(|e| f.raw(e, &o.drop)).collect();
    let p_old: Vec<f64> = t.cands.iter().map(|e| b1.prob(&mask(&e.x1f, &used1))).collect();
    let p_old_live: Vec<f64> = t.cands.iter().map(|e| b1.prob(&mask(&e.x1, &used1))).collect();
    let formula: Vec<f64> = t.cands.iter().map(|e| formula_score(e.hist_fail, e.proximity) as f64).collect();
    let oracle: Vec<f64> = t.cands.iter().map(|e| e.fail as u8 as f64).collect();
    let scorers = vec![
        scorer(&t, "formula", &formula, false, late),
        scorer(&t, "failure model (schema 1, tables frozen as served)", &p_old, false, late),
        scorer(&t, "failure model (schema 1, tables updated from every CI result: not servable)", &p_old_live, false, late),
        scorer(&t, "evidence model (schema 2)", &p_new, true, late),
        scorer(&t, "oracle", &oracle, false, late),
    ];

    let label = |e: &Example2| if o.transitions { e.trans } else { e.fail };
    let nn = t.cands.len().max(1) as f64;
    let logloss_raw = t.cands.iter().zip(&raw_new).map(|(e, p)| crate::predict::logloss(*p, label(e))).sum::<f64>() / nn;
    let logloss_cal = t.cands.iter().zip(&p_new).map(|(e, p)| crate::predict::logloss(*p, label(e))).sum::<f64>() / nn;
    let brier_cal = t.cands.iter().zip(&p_new).map(|(e, p)| (p - label(e) as u8 as f64).powi(2)).sum::<f64>() / nn;
    let mut order: Vec<usize> = (0..t.cands.len()).collect();
    order.sort_by(|a, b| p_new[*a].partial_cmp(&p_new[*b]).unwrap().then(a.cmp(b)));
    let calibration = order
        .chunks(order.len().div_ceil(10).max(1))
        .map(|c| {
            let k = c.len() as f64;
            (c.iter().map(|i| raw_new[*i]).sum::<f64>() / k, c.iter().map(|i| p_new[*i]).sum::<f64>() / k, c.iter().filter(|i| label(t.cands[**i])).count() as f64 / k, c.len())
        })
        .collect();

    let mut ablations = Vec::new();
    if o.ablations {
        let base = |f: &dyn Fn(&mut Options2)| {
            let mut x = o.clone();
            x.ablations = false;
            x.all_results = false;
            f(&mut x);
            x
        };
        let mut specs: Vec<(String, Options2)> = Vec::new();
        specs.push(("shipped settings".into(), base(&|_| {})));
        specs.push((
            if o.deferred_only { "trained on every affected check" } else { "trained on deferred checks only" }.into(),
            base(&|x| x.deferred_only = !x.deferred_only),
        ));
        specs.push((
            if o.transitions { "failure label instead" } else { "transition label instead" }.into(),
            base(&|x| x.transitions = !x.transitions),
        ));
        for w in [Some(7), Some(14), Some(30), Some(60), Some(90), None] {
            if w != o.window_days {
                specs.push((
                    format!("training window {}", w.map(|w| format!("{w} days")).unwrap_or("all".into())),
                    base(&|x| {
                        x.window_days = w;
                        x.min_positives = 0;
                    }),
                ));
            }
        }
        for r in [0.3, 0.1] {
            specs.push((format!("negatives kept {:.0}%", r * 100.0), base(&|x| x.neg_rate = r)));
        }
        for (g, names) in GROUPS2 {
            specs.push((format!("without {g}"), base(&|x| x.drop.extend(names.iter().map(|s| s.to_string())))));
        }
        for (g, names) in GROUPS2 {
            let only: Vec<String> = FEATURES2.iter().filter(|f| !names.contains(f)).map(|s| s.to_string()).collect();
            specs.push((format!("only {g}"), base(&|x| x.drop = only.clone())));
        }
        // Run independent ablation fits in parallel while preserving deterministic output order.
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).min(specs.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: std::sync::Mutex<Vec<(usize, Ablation)>> = std::sync::Mutex::new(Vec::with_capacity(specs.len()));
        std::thread::scope(|s| {
            for _ in 0..threads {
                let (specs, d, t, next, results) = (&specs, &d, &t, &next, &results);
                s.spawn(move || loop {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let Some((name, opt)) = specs.get(idx) else { break };
                    let ab = ablate(d, t, opt, cut, late, name);
                    results.lock().unwrap().push((idx, ab));
                });
            }
        });
        let mut ordered = results.into_inner().unwrap();
        ordered.sort_by_key(|(idx, _)| *idx);
        ablations.extend(ordered.into_iter().map(|(_, a)| a));
        {
            let d_all = build2(rows.clone(), true, Some(cut));
            let t_all = test_set(&d_all, cut);
            ablations.push(ablate(&d_all, &t_all, &base(&|_| {}), cut, late, "counts from every CI result (not servable)"));
        }
    }
    let eval = Eval2 {
        holdout_from: d.unit_time[cut],
        train_from_day: (d.unit_time[from] - d.unit_time[0]) as f64 / DAY as f64,
        effective_window_days,
        window_expanded,
        test_pushes: t.pushes,
        candidates: t.cands.len(),
        failures: t.failures,
        transitions: t.transitions,
        caught_by_required: t.required,
        failing_pushes: t.unit_caught.len(),
        late_cost_minutes: late,
        ready_minutes,
        push_minutes,
        fit_rows: f.rows,
        fit_positives: f.positives,
        trees: f.booster.trees.len(),
        scorers,
        calibration,
        logloss_raw,
        logloss_cal,
        brier_cal,
        importance: importance2(&f.booster),
        ablations,
    };

    // The model to ship: the same recipe on the latest window, calibrated on its last fifth.
    let (from_all, _, _, chosen_all) = adaptive_window(&d, n, o);
    let valid_all = n - (n - from_all) / 5;
    let ship_opts = Options2 { params: Params { trees: f.booster.trees.len().max(1), ..o.params.clone() }, ablations: false, all_results: false, ..o.clone() };
    let ship = fit2(&d, &ship_opts, from_all, valid_all, n);
    let model = assemble(&d, o, ship, &d.tracker, late_cost(&d, n).0, (from_all, n - 1), chosen_all)?;
    // The model the evaluation measured, for a replay whose held-out period it never saw.
    let measured = assemble(&d, o, f, d.frozen.as_ref().unwrap_or(&d.tracker), late, (from, cut - 1), chosen_eval)?;
    Ok((model, measured, eval, d.state))
}

fn assemble(
    d: &Dataset2,
    o: &Options2,
    f: Fitted,
    tables: &Tracker,
    late: f64,
    span: (usize, usize),
    window_days: Option<i64>,
) -> Result<Model> {
    let used: Vec<String> = FEATURES2.iter().filter(|f| !o.drop.iter().any(|d| d == *f)).map(|s| s.to_string()).collect();
    let flaky = FlakyModel::fit(&d.failures.iter().filter(|x| x.0 <= span.1).map(|x| (x.1.clone(), x.2, x.3)).collect::<Vec<_>>());
    let mut booster = f.booster;
    booster.gain = booster.gain.iter().map(|g| round6(*g)).collect();
    let (prior, checks, paths) = frozen_tables(tables, &flaky);
    let half_life_days = o.recency_half_life_days.filter(|hl| hl.is_finite() && *hl > 0.0);
    Model::parse(
        serde_json::to_string(&serde_json::json!({
            "schema": 2,
            "prior": prior,
            "checks": checks,
            "paths": paths,
            "featureNames": FEATURES2.to_vec(),
            "features": used,
            "flaky": flaky,
            "importance": importance2(&booster).into_iter().collect::<BTreeMap<_, _>>(),
            "trained": TrainInfo {
                rows: f.rows,
                positives: f.positives,
                from: d.unit_time[span.0],
                to: d.unit_time[span.1],
                params: Some(Params { trees: booster.trees.len(), ..o.params.clone() }),
                window_days,
                half_life_days,
            },
            "booster": booster,
            "calibration": f.calibration,
            "lateCostMinutes": late,
            "label": if o.transitions { "transition" } else { "failure" },
        }))?
        .as_bytes(),
    )
}

/// The schema-1 tables (check rates, path key rates) as the tracker holds them.
fn frozen_tables(tr: &Tracker, flaky: &FlakyModel) -> (f64, BTreeMap<String, CheckStats>, BTreeMap<String, BTreeMap<String, f64>>) {
    let mut checks = BTreeMap::new();
    let mut paths = BTreeMap::new();
    for c in tr.checks.keys() {
        let mut s = tr.stats(c).unwrap_or_default();
        s.flaky_given_fail = round6(flaky.p(c, None));
        s.rate = round6(s.rate);
        s.decayed = round6(s.decayed);
        s.flaky_rate = round6(s.flaky_rate);
        checks.insert(c.clone(), s);
        let keyed: BTreeMap<String, f64> = tr.paths(c).into_iter().filter(|(k, _)| tr.checks[c].keys.get(k).is_some_and(|(n, _)| *n >= 5.0)).map(|(k, v)| (k, round6(v))).collect();
        if !keyed.is_empty() {
            paths.insert(c.clone(), keyed);
        }
    }
    (round6(tr.prior()), checks, paths)
}

fn importance2(b: &Booster) -> Vec<(String, f64)> {
    let total: f64 = b.gain.iter().sum::<f64>().max(1e-12);
    let mut v: Vec<(String, f64)> = FEATURES2.iter().zip(&b.gain).filter(|(_, g)| **g > 0.0).map(|(f, g)| (f.to_string(), round6(g / total))).collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    v
}

pub fn markdown2(e: &Eval2) -> String {
    let mut o = String::new();
    let pct = |v: f64| if v.is_nan() { "n/a".into() } else { format!("{:.1}%", v * 100.0) };
    let _ = writeln!(o, "# Evidence ranker (schema 2): held-out evaluation\n");
    let expanded = if e.window_expanded { " (expanded)" } else { "" };
    let _ = writeln!(
        o,
        "Trained from day {:.1} (window {:.1} days{expanded}) on {} rows ({} positive), {} trees; calibrated on the last fifth of the training period.\n",
        e.train_from_day, e.effective_window_days, e.fit_rows, e.fit_positives, e.trees
    );
    let _ = writeln!(o, "| Held-out period | Count |\n| --- | ---: |");
    let _ = writeln!(o, "| First held-out commit (unix time, for `gate replay --holdout-from`) | {} |", e.holdout_from);
    let _ = writeln!(o, "| Effective training window | {:.1} days{} |", e.effective_window_days, if e.window_expanded { " (expanded)" } else { "" });
    let _ = writeln!(o, "| Push decisions (pull request commits) | {} |", e.test_pushes);
    let _ = writeln!(o, "| Non-flaky pull request failures | {} ({} transitions) |", e.failures, e.transitions);
    let _ = writeln!(o, "| Caught by checks required at push | {} ({}) |", e.caught_by_required, pct(e.caught_by_required as f64 / e.failures.max(1) as f64));
    let _ = writeln!(o, "| Pushes with a failure | {} |", e.failing_pushes);
    let _ = writeln!(o, "| Deferred candidates | {} |", e.candidates);
    let _ = writeln!(o, "| Late cost from history (ready run {:.1} + push run {:.1}) | {:.0} min |", e.ready_minutes, e.push_minutes, e.late_cost_minutes);
    let _ = writeln!(o, "\n## Share of pull request failures caught at push, by extra billed minutes per push\n");
    let _ = writeln!(o, "Ordered by score per minute; each cell is catch share / total cost per push (extra minutes plus {:.0} min for each failing push caught only at ready).\n", e.late_cost_minutes);
    let mut head = "| Scorer | AUC | PR-AUC | AUC (transitions) |".to_string();
    let mut sep = "| --- | ---: | ---: | ---: |".to_string();
    for b in BUDGETS2 {
        head.push_str(&format!(" {b} min |"));
        sep.push_str(" ---: |");
    }
    let _ = writeln!(o, "{head}\n{sep}");
    for s in &e.scorers {
        let mut line = format!("| {} | {:.3} | {:.3} | {:.3} |", s.name, s.auc, s.ap, s.auc_trans);
        for p in &s.budget {
            line.push_str(&format!(" {} / {:.2} |", pct(p.catch), p.total));
        }
        let _ = writeln!(o, "{line}");
    }
    let _ = writeln!(o, "\n## Expected-cost rule: pull forward when P x late cost > minutes\n");
    let _ = writeln!(o, "| Scorer | Late cost (min) | Extra minutes per push | Catch | Transitions caught | Total cost per push |\n| --- | ---: | ---: | ---: | ---: | ---: |");
    for s in e.scorers.iter().filter(|s| !s.rule.is_empty()) {
        for (l, p) in &s.rule {
            let _ = writeln!(o, "| {} | {:.0} | {:.2} | {} | {} | {:.2} |", s.name, l, p.minutes, pct(p.catch), pct(p.catch_trans), p.total);
        }
    }
    let _ = writeln!(o, "\n## Calibration on the held-out candidates\n");
    let _ = writeln!(o, "Log loss {:.4} raw, {:.4} calibrated; Brier {:.4}.\n", e.logloss_raw, e.logloss_cal, e.brier_cal);
    let _ = writeln!(o, "| Decile | Mean raw | Mean calibrated | Observed | Rows |\n| ---: | ---: | ---: | ---: | ---: |");
    for (i, (r, c, y, n)) in e.calibration.iter().enumerate() {
        let _ = writeln!(o, "| {} | {} | {} | {} | {} |", i + 1, pct(*r), pct(*c), pct(*y), n);
    }
    let _ = writeln!(o, "\n## Feature importance (share of split gain)\n\n| Feature | Share |\n| --- | ---: |");
    for (f, g) in &e.importance {
        let _ = writeln!(o, "| {f} | {} |", pct(*g));
    }
    if !e.ablations.is_empty() {
        let _ = writeln!(o, "\n## Ablations (same split; rule at the late cost from history)\n");
        let _ = writeln!(o, "| Variant | AUC | PR-AUC | Catch at 1 min | at 2 min | at 5 min | Rule minutes | Rule catch | Rule total cost |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
        for a in &e.ablations {
            let _ = writeln!(o, "| {} | {:.3} | {:.3} | {} | {} | {} | {:.2} | {} | {:.2} |", a.name, a.auc, a.ap, pct(a.at1), pct(a.at2), pct(a.at5), a.rule_minutes, pct(a.rule_catch), a.rule_total);
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_dataset(days: usize, per_day: usize, fail_at: impl Fn(usize, usize) -> bool) -> Dataset2 {
        let mut examples = Vec::new();
        let mut unit_time = Vec::new();
        let mut ready_units = Vec::new();
        let mut unit_minutes = Vec::new();
        let step = DAY / per_day as i64;
        for day in 0..days {
            for slot in 0..per_day {
                let unit = unit_time.len();
                let t = 1_700_000_000 + (day as i64) * DAY + (slot as i64) * step;
                unit_time.push(t);
                ready_units.push(true);
                unit_minutes.push((10.0, 2.0));
                let fail = fail_at(day, slot);
                examples.push(Example2 {
                    unit,
                    check: "web:e2e".into(),
                    x: vec![0.0; FEATURES2.len()],
                    x1: [0.0; 13],
                    x1f: [0.0; 13],
                    fail,
                    trans: fail,
                    deferred: true,
                    push: false,
                    ready: true,
                    affected: true,
                    minutes: 5.0,
                    hist_fail: 0,
                    proximity: 100,
                });
            }
        }
        Dataset2 {
            examples,
            unit_time,
            ready_units,
            unit_minutes,
            failures: Vec::new(),
            state: Default::default(),
            tracker: Tracker::default(),
            frozen: None,
        }
    }

    #[test]
    fn recency_weight_follows_half_life_and_disables_cleanly() {
        assert_eq!(recency_weight(0.0, Some(14.0)), 1.0);
        assert_eq!(recency_weight(-5.0, Some(14.0)), 1.0);
        assert!((recency_weight(14.0, Some(14.0)) - 0.5).abs() < 1e-12);
        assert!((recency_weight(28.0, Some(14.0)) - 0.25).abs() < 1e-12);
        assert!(recency_weight(10.0, Some(14.0)) > recency_weight(20.0, Some(14.0)));
        assert_eq!(recency_weight(30.0, None), 1.0);
        assert_eq!(recency_weight(30.0, Some(0.0)), 1.0);
        assert_eq!(recency_weight(30.0, Some(-7.0)), 1.0);
    }

    #[test]
    fn adaptive_window_keeps_30d_when_positives_meet_floor() {
        // 90 days, 2 commits/day; every commit fails so 30d easily has >= 20 positives.
        let d = synthetic_dataset(90, 2, |_, _| true);
        let o = Options2::default();
        let (from, eff, expanded) = adaptive_window_start(&d, 150, &o);
        assert!(!expanded);
        assert!(from > 0);
        assert!((29.0..=30.0 + 1e-9).contains(&eff), "eff={eff}");
    }

    #[test]
    fn adaptive_window_expands_on_sparse_recent_positives_with_zero_leakage() {
        // 90 days, 2 commits/day (cut = 150 -> Day 75):
        // Only 2 failures in Days 45..75, 25 failures in Days 15..45.
        let mut d = synthetic_dataset(90, 2, |day, slot| {
            if (45..75).contains(&day) {
                (day == 50 || day == 60) && slot == 0
            } else if (15..45).contains(&day) {
                slot == 0
            } else {
                false
            }
        });
        let o = Options2::default();
        let (from, eff, expanded) = adaptive_window_start(&d, 150, &o);
        assert!(expanded);
        assert!(eff > 30.0 && eff <= 60.5, "eff={eff}");
        assert!(from < 90);

        // Zero leakage: mutating held-out [150, 180) timestamps and labels must not change the window.
        for u in 150..d.unit_time.len() {
            d.unit_time[u] += 365 * DAY;
        }
        for e in &mut d.examples {
            if e.unit >= 150 {
                e.fail = true;
                e.trans = true;
            }
        }
        assert_eq!(adaptive_window_start(&d, 150, &o), (from, eff, expanded));

        // Disabling expansion via min_positives = 0 keeps the 30d window.
        let fixed = Options2 { min_positives: 0, ..o.clone() };
        let (_, eff_fixed, exp_fixed) = adaptive_window_start(&d, 150, &fixed);
        assert!(!exp_fixed);
        assert!(eff_fixed <= 30.0 + 1e-9);

        // Unbounded window_days = None starts at 0 and does not report expansion.
        let unbounded = Options2 { window_days: None, ..o };
        let (from_all, _, exp_all) = adaptive_window_start(&d, 150, &unbounded);
        assert_eq!(from_all, 0);
        assert!(!exp_all);
    }
}
