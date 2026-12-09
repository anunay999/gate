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
        let paths = self.paths(&row.check);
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
        let diff = DiffSummary { files: rows[i].files, test_files: rows[i].test_files, keys: rows[i].keys.clone() };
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

fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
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
