//! Advisory predictions: how likely a check is to fail on this diff, and how
//! likely a failure is to be flaky.
//!
//! Nothing here can remove work. The failure score only orders the checks the
//! push tier may pull forward (`engine::decide` applies it), and the flaky
//! score only words a `gate diagnose` finding. A trained model is a committed
//! file: its hash is part of the policy hash and is named in every record, so a
//! decision made with it replays byte for byte.

use crate::engine::{CheckFacts, Facts};
use crate::record::{Code, Hist};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const MODEL_FILE: &str = "model.json";

// ---------------------------------------------------------------------------
// Training rows: what `gate replay --export-rows` writes, one per (commit, check).

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Row {
    /// Unix time the commit's first CI run started.
    pub t: i64,
    pub sha: String,
    pub pull: Option<String>,
    pub tier: String,
    pub check: String,
    /// The reason code that required the check at this tier, if any.
    pub reason: Option<String>,
    pub proximity: u32,
    /// Required here, but from a tier later than push: a candidate for ranking.
    pub deferred: bool,
    /// The push decision runs it (required at push, or ranked forward).
    pub push: bool,
    pub est_seconds: u64,
    pub hash: String,
    /// What CI found on this commit: "fail", "flaky" (failed and passed on it) or "pass".
    pub outcome: Option<String>,
    pub files: usize,
    pub test_files: usize,
    /// Path keys (see `path_key`) of the changed files.
    pub keys: Vec<String>,
    /// The check's recent failure rate as the decision saw it.
    pub hist_fail: u32,
}

/// The coarse location of a changed file: its first two directories, or "."
/// for a file at the root. Fine enough to tell projects apart, coarse enough
/// to have history.
pub fn path_key(path: &str) -> String {
    let mut parts = path.split('/');
    let first = parts.next().unwrap_or("");
    let rest: Vec<&str> = parts.collect();
    match rest.len() {
        0 => ".".into(),
        1 => first.to_string(),
        _ => format!("{first}/{}", rest[0]),
    }
}

pub fn is_test_path(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    path.split('/').any(|seg| matches!(seg, "test" | "tests" | "__tests__" | "e2e" | "spec"))
        || name.contains(".test.")
        || name.contains(".spec.")
        || (name.starts_with("test_") && name.ends_with(".py"))
        || name.ends_with("_test.py")
        || name == "conftest.py"
}

/// Changed-file summary shared by the export and the decide-time features.
pub struct DiffSummary {
    pub files: usize,
    pub test_files: usize,
    pub keys: Vec<String>,
}

pub fn summarize(paths: impl IntoIterator<Item = String>) -> DiffSummary {
    let (mut files, mut test_files) = (0, 0);
    let mut keys = BTreeSet::new();
    for p in paths {
        files += 1;
        test_files += is_test_path(&p) as usize;
        keys.insert(path_key(&p));
    }
    DiffSummary { files, test_files, keys: keys.into_iter().collect() }
}

// ---------------------------------------------------------------------------
// Features. Every one is computable when `decide` runs, from the diff, the
// check's facts, the recorded history and the tables frozen in the model.

/// Feature names, in the order the vectors hold them. A model lists the subset it uses.
pub const FEATURES: [&str; 13] = [
    "checkRate",     // non-flaky failure rate of the check, smoothed
    "checkDecayed",  // the same with older runs decayed
    "checkFlakyRate", // share of the check's runs that failed and then passed
    "recentFail",    // the recent failure rate the decision recorded (history)
    "pathRateMax",   // highest smoothed failure rate of this check when a changed path key changed
    "pathRateMean",  // mean of the same over the changed path keys
    "proximity",     // 1 own code, 0.8 database, 0.5 dependency or rule, 0.2 global
    "reason",        // the reason code that required it, as an ordinal
    "logFiles",      // log2(1 + changed files)
    "pathKeys",      // changed path keys (projects or top-level paths)
    "testShare",     // share of changed files that are tests
    "hoursSinceFail", // dynamic: hours since the check last failed
    "prevPullFailed", // dynamic: the previous commit of the same pull request failed it
];

/// Features that need state a plain `gate decide` does not have (a clock, the
/// pull request's earlier results). Models are trained without them unless asked.
pub const DYNAMIC: [&str; 2] = ["hoursSinceFail", "prevPullFailed"];

pub fn feature_index(name: &str) -> Option<usize> {
    FEATURES.iter().position(|f| *f == name)
}

pub fn reason_ordinal(code: Code) -> Option<f64> {
    use Code::*;
    Some(match code {
        GlobalInvalidator => 0.0,
        UnclaimedFile => 1.0,
        RuleMatch => 2.0,
        DatabaseChanged => 3.0,
        DeclaredInputChanged => 4.0,
        Always => 5.0,
        ProjectChanged => 6.0,
        DependencyChanged => 7.0,
        DeclaredEdge => 8.0,
        TestFileChanged => 9.0,
        TestImportsChangedFile => 10.0,
        UnmappedFileInScope => 11.0,
        MapFallback => 12.0,
        _ => return None,
    })
}

pub fn parse_code(s: &str) -> Option<Code> {
    serde_json::from_value(serde_json::Value::String(s.to_string())).ok()
}

/// Frozen per-check statistics a model carries.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct CheckStats {
    pub runs: u64,
    pub rate: f64,
    pub decayed: f64,
    pub flaky_rate: f64,
    /// P(a failure of this check is flaky), smoothed.
    pub flaky_given_fail: f64,
}

/// Inputs to the feature vector that do not come from the model's tables.
pub struct Signals<'a> {
    pub reason: Option<Code>,
    pub proximity: u32,
    pub recent_fail_permille: Option<u32>,
    pub diff: &'a DiffSummary,
    pub hours_since_fail: Option<f64>,
    pub prev_pull_failed: Option<bool>,
}

const MISSING: f64 = f64::NAN;

/// The full feature vector for one (check, diff).
pub fn features(stats: Option<&CheckStats>, paths: Option<&BTreeMap<String, f64>>, prior: f64, cx: &Signals) -> [f64; 13] {
    let rate = stats.map(|s| s.rate).unwrap_or(prior);
    let (mut max, mut sum, mut n) = (MISSING, 0.0, 0usize);
    for k in &cx.diff.keys {
        let r = paths.and_then(|p| p.get(k)).copied().unwrap_or(rate);
        max = if max.is_nan() || r > max { r } else { max };
        sum += r;
        n += 1;
    }
    [
        rate,
        stats.map(|s| s.decayed).unwrap_or(rate),
        stats.map(|s| s.flaky_rate).unwrap_or(MISSING),
        cx.recent_fail_permille.map(|p| p.min(1000) as f64 / 1000.0).unwrap_or(MISSING),
        max,
        if n > 0 { sum / n as f64 } else { MISSING },
        cx.proximity as f64 / 100.0,
        cx.reason.and_then(reason_ordinal).unwrap_or(MISSING),
        log2_1p(cx.diff.files as f64),
        cx.diff.keys.len() as f64,
        if cx.diff.files > 0 { cx.diff.test_files as f64 / cx.diff.files as f64 } else { 0.0 },
        cx.hours_since_fail.unwrap_or(MISSING),
        cx.prev_pull_failed.map(|b| b as u8 as f64).unwrap_or(MISSING),
    ]
}

/// log2(1 + x) for whole numbers, from comparisons only, so every platform
/// gets the same bits.
fn log2_1p(x: f64) -> f64 {
    let mut v = 1.0 + x;
    let mut e = 0.0;
    while v >= 2.0 {
        v /= 2.0;
        e += 1.0;
    }
    e + (v - 1.0)
}

/// exp(x) from additions and multiplications only (range reduction plus a
/// Taylor series), so a score never depends on the platform's libm.
fn det_exp(x: f64) -> f64 {
    let x = x.clamp(-40.0, 40.0);
    // e^x = (e^(x/2^k))^(2^k)
    let k = 8;
    let mut y = x / 256.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for i in 1..12 {
        term *= y / i as f64;
        sum += term;
    }
    y = sum;
    for _ in 0..k {
        y *= y;
    }
    y
}

pub fn sigmoid(m: f64) -> f64 {
    1.0 / (1.0 + det_exp(-m))
}

// ---------------------------------------------------------------------------
// Gradient-boosted trees: logistic loss, shallow trees, binned splits.

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Params {
    pub trees: usize,
    pub depth: usize,
    pub learning_rate: f64,
    pub lambda: f64,
    pub min_child_weight: f64,
    pub bins: usize,
    pub subsample: f64,
    pub seed: u64,
}

impl Default for Params {
    fn default() -> Self {
        Params { trees: 200, depth: 3, learning_rate: 0.1, lambda: 1.0, min_child_weight: 2.0, bins: 32, subsample: 0.8, seed: 7 }
    }
}

/// A node: a split when `feature` is set, a leaf otherwise.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Node {
    #[serde(rename = "f", default, skip_serializing_if = "Option::is_none")]
    pub feature: Option<usize>,
    /// Go left when value <= threshold.
    #[serde(rename = "t", default)]
    pub threshold: f64,
    /// Where a missing value goes.
    #[serde(rename = "m", default)]
    pub missing_left: bool,
    #[serde(rename = "l", default)]
    pub left: usize,
    #[serde(rename = "r", default)]
    pub right: usize,
    #[serde(rename = "v", default)]
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Tree {
    pub nodes: Vec<Node>,
}

impl Tree {
    pub fn eval(&self, x: &[f64]) -> f64 {
        let mut i = 0;
        loop {
            let n = &self.nodes[i];
            let Some(f) = n.feature else { return n.value };
            let v = x[f];
            let left = if v.is_nan() { n.missing_left } else { v <= n.threshold };
            i = if left { n.left } else { n.right };
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Booster {
    pub base: f64,
    pub trees: Vec<Tree>,
    /// Total split gain per feature column.
    #[serde(default)]
    pub gain: Vec<f64>,
}

impl Booster {
    pub fn margin(&self, x: &[f64]) -> f64 {
        self.trees.iter().fold(self.base, |m, t| m + t.eval(x))
    }
    pub fn prob(&self, x: &[f64]) -> f64 {
        sigmoid(self.margin(x))
    }
}

/// A small deterministic generator (xorshift64*), for row subsampling.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

const NO_BIN: u8 = u8::MAX;

/// Train on rows `x` (one vector per row) with labels and weights. When
/// `valid` is given, the number of trees is cut back to the best validation
/// log loss. Deterministic: the same inputs and seed give the same model.
pub fn train(x: &[Vec<f64>], y: &[bool], w: &[f64], p: &Params, valid: Option<(&[Vec<f64>], &[bool], &[f64])>) -> Booster {
    let n = x.len();
    let nf = x.first().map(|r| r.len()).unwrap_or(0);
    // Bin edges per feature from quantiles of the non-missing values.
    let mut edges: Vec<Vec<f64>> = Vec::with_capacity(nf);
    for f in 0..nf {
        let mut vals: Vec<f64> = x.iter().map(|r| r[f]).filter(|v| !v.is_nan()).collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        vals.dedup();
        let e: Vec<f64> = if vals.len() <= p.bins.min(250) {
            vals
        } else {
            let mut e: Vec<f64> = (1..p.bins).map(|j| vals[j * (vals.len() - 1) / p.bins]).collect();
            e.dedup();
            e
        };
        edges.push(e);
    }
    let bins: Vec<Vec<u8>> = x
        .iter()
        .map(|r| (0..nf).map(|f| if r[f].is_nan() { NO_BIN } else { edges[f].partition_point(|e| *e < r[f]) as u8 }).collect())
        .collect();
    let (wsum, psum) = y.iter().zip(w).fold((0.0, 0.0), |(a, b), (l, wi)| (a + wi, b + if *l { *wi } else { 0.0 }));
    let mean = ((psum + 0.5) / (wsum + 1.0)).clamp(1e-6, 1.0 - 1e-6);
    let base = (mean / (1.0 - mean)).ln();
    let mut model = Booster { base, trees: Vec::new(), gain: vec![0.0; nf] };
    let mut margin = vec![base; n];
    let mut vmargin: Vec<f64> = valid.map(|(vx, _, _)| vec![base; vx.len()]).unwrap_or_default();
    let mut best = (f64::INFINITY, 0usize);
    let mut rng = Rng(p.seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let mut gains_at: Vec<Vec<f64>> = Vec::new();
    for _ in 0..p.trees {
        let mut g = vec![0.0; n];
        let mut h = vec![0.0; n];
        for i in 0..n {
            let pr = sigmoid(margin[i]);
            g[i] = (pr - if y[i] { 1.0 } else { 0.0 }) * w[i];
            h[i] = (pr * (1.0 - pr)).max(1e-12) * w[i];
        }
        let rows: Vec<usize> = (0..n).filter(|_| p.subsample >= 1.0 || rng.next() < p.subsample).collect();
        let mut tree = Tree { nodes: Vec::new() };
        let mut tree_gain = vec![0.0; nf];
        grow(&mut tree, &rows, 0, &bins, &edges, &g, &h, p, &mut tree_gain);
        for i in 0..n {
            margin[i] += tree.eval(&x[i]);
        }
        model.trees.push(tree);
        gains_at.push(tree_gain);
        if let Some((vx, vy, vw)) = valid {
            let t = model.trees.last().unwrap();
            let mut loss = 0.0;
            let mut ws = 0.0;
            for i in 0..vx.len() {
                vmargin[i] += t.eval(&vx[i]);
                loss += vw[i] * logloss(sigmoid(vmargin[i]), vy[i]);
                ws += vw[i];
            }
            let loss = loss / ws.max(1e-12);
            if loss < best.0 - 1e-9 {
                best = (loss, model.trees.len());
            }
        }
    }
    if valid.is_some() {
        model.trees.truncate(best.1.max(1));
        gains_at.truncate(best.1.max(1));
    }
    for tg in gains_at {
        for (a, b) in model.gain.iter_mut().zip(tg) {
            *a += b;
        }
    }
    model
}

pub fn logloss(p: f64, y: bool) -> f64 {
    let p = p.clamp(1e-9, 1.0 - 1e-9);
    -(if y { p.ln() } else { (1.0 - p).ln() })
}

#[allow(clippy::too_many_arguments)]
fn grow(tree: &mut Tree, rows: &[usize], depth: usize, bins: &[Vec<u8>], edges: &[Vec<f64>], g: &[f64], h: &[f64], p: &Params, gain_out: &mut [f64]) -> usize {
    let id = tree.nodes.len();
    let (gs, hs) = rows.iter().fold((0.0, 0.0), |(a, b), i| (a + g[*i], b + h[*i]));
    tree.nodes.push(Node { feature: None, threshold: 0.0, missing_left: false, left: 0, right: 0, value: -gs / (hs + p.lambda) * p.learning_rate });
    if depth >= p.depth || hs < 2.0 * p.min_child_weight {
        return id;
    }
    let parent = gs * gs / (hs + p.lambda);
    // (gain, feature, bin, missing_left)
    let mut best: Option<(f64, usize, usize, bool)> = None;
    for (f, e) in edges.iter().enumerate() {
        let nb = e.len() + 1;
        let mut hg = vec![0.0; nb];
        let mut hh = vec![0.0; nb];
        let (mut mg, mut mh) = (0.0, 0.0);
        for &i in rows {
            let b = bins[i][f];
            if b == NO_BIN {
                mg += g[i];
                mh += h[i];
            } else {
                hg[b as usize] += g[i];
                hh[b as usize] += h[i];
            }
        }
        let (mut lg, mut lh) = (0.0, 0.0);
        for b in 0..nb.saturating_sub(1) {
            lg += hg[b];
            lh += hh[b];
            for miss_left in [true, false] {
                let (gl, hl) = if miss_left { (lg + mg, lh + mh) } else { (lg, lh) };
                let (gr, hr) = (gs - gl, hs - hl);
                if hl < p.min_child_weight || hr < p.min_child_weight {
                    continue;
                }
                let gain = gl * gl / (hl + p.lambda) + gr * gr / (hr + p.lambda) - parent;
                if gain > 1e-9 && best.is_none_or(|bb| gain > bb.0) {
                    best = Some((gain, f, b, miss_left));
                }
            }
        }
    }
    let Some((gain, f, b, miss_left)) = best else { return id };
    gain_out[f] += gain;
    let (l, r): (Vec<usize>, Vec<usize>) = rows.iter().partition(|i| {
        let v = bins[**i][f];
        if v == NO_BIN { miss_left } else { (v as usize) <= b }
    });
    let left = grow(tree, &l, depth + 1, bins, edges, g, h, p, gain_out);
    let right = grow(tree, &r, depth + 1, bins, edges, g, h, p, gain_out);
    let node = &mut tree.nodes[id];
    node.feature = Some(f);
    node.threshold = edges[f][b];
    node.missing_left = miss_left;
    node.left = left;
    node.right = right;
    node.value = 0.0;
    id
}

// ---------------------------------------------------------------------------
// Flaky failures: P(a failure of this check is flaky).

/// How the diff relates to the check whose failure is being judged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Touch {
    /// No reason required the check: the diff does not reach its inputs.
    Untouched,
    /// Only a fail-open reason required it (global invalidator, unclaimed file).
    FailOpen,
    /// A rule, database, input, project or import reason required it.
    Direct,
}

impl Touch {
    pub fn of(code: Option<Code>) -> Touch {
        match code {
            None | Some(Code::NotAffected | Code::LedgerHit | Code::CacheHit | Code::DeferredToTier) => Touch::Untouched,
            Some(Code::GlobalInvalidator | Code::UnclaimedFile) => Touch::FailOpen,
            Some(_) => Touch::Direct,
        }
    }
    fn key(self) -> &'static str {
        match self {
            Touch::Untouched => "untouched",
            Touch::FailOpen => "failOpen",
            Touch::Direct => "direct",
        }
    }
}

/// Smoothed Bayesian rates: per touch over all checks, then per (check, touch)
/// shrunk toward its touch's rate. How the diff relates to a check says more
/// about a failure than which check it is, so touch is the upper level. The
/// per-check rate (shrunk toward the overall rate) is kept for evidence.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct FlakyModel {
    pub prior: f64,
    /// check -> P(flaky | it failed).
    pub checks: BTreeMap<String, f64>,
    /// touch -> P(flaky | a check failed with this touch), over all checks.
    pub by_touch: BTreeMap<String, f64>,
    /// check -> touch -> P(flaky | it failed with this touch).
    pub touch: BTreeMap<String, BTreeMap<String, f64>>,
    /// Failures each estimate rests on, for the evidence line.
    pub failures: BTreeMap<String, u64>,
}

/// Prior strength, in failures, of each shrinkage level.
const FLAKY_M: f64 = 10.0;

#[derive(Default, Clone, Copy)]
struct Count {
    n: f64,
    k: f64,
}
impl Count {
    fn add(&mut self, hit: bool) {
        self.n += 1.0;
        self.k += hit as u8 as f64;
    }
    fn rate(&self, prior: f64, m: f64) -> f64 {
        (self.k + m * prior) / (self.n + m)
    }
}

impl FlakyModel {
    pub fn fit(samples: &[(String, Touch, bool)]) -> FlakyModel {
        let mut all = Count::default();
        let mut by_check: BTreeMap<&str, Count> = BTreeMap::new();
        let mut by_touch: BTreeMap<(&str, Touch), Count> = BTreeMap::new();
        let mut touch_all: BTreeMap<Touch, Count> = BTreeMap::new();
        for (c, t, flaky) in samples {
            all.add(*flaky);
            by_check.entry(c).or_default().add(*flaky);
            by_touch.entry((c, *t)).or_default().add(*flaky);
            touch_all.entry(*t).or_default().add(*flaky);
        }
        let prior = all.rate(0.5, 2.0);
        let mut m = FlakyModel { prior, ..Default::default() };
        for (c, n) in &by_check {
            let r = n.rate(prior, FLAKY_M);
            m.checks.insert(c.to_string(), r);
            m.failures.insert(c.to_string(), n.n as u64);
        }
        for (t, n) in &touch_all {
            m.by_touch.insert(t.key().to_string(), n.rate(prior, FLAKY_M));
        }
        for ((c, t), n) in &by_touch {
            let r = n.rate(m.by_touch[t.key()], FLAKY_M);
            m.touch.entry(c.to_string()).or_default().insert(t.key().to_string(), r);
        }
        m
    }

    /// P(a failure of `check` is flaky), given how the diff touched it.
    pub fn p(&self, check: &str, touch: Option<Touch>) -> f64 {
        let base = self.checks.get(check).copied().unwrap_or(self.prior);
        match touch {
            Some(t) => self.touch.get(check).and_then(|m| m.get(t.key())).or_else(|| self.by_touch.get(t.key())).copied().unwrap_or(base),
            None => base,
        }
    }
}

// ---------------------------------------------------------------------------
// The model file.

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct TrainInfo {
    pub rows: usize,
    pub positives: usize,
    pub from: i64,
    pub to: i64,
    pub params: Option<Params>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Model {
    pub schema: u32,
    /// The columns the trees index, by name.
    pub feature_names: Vec<String>,
    /// The columns the model was trained with; the others are always missing.
    pub features: Vec<String>,
    pub booster: Booster,
    /// Failure rate over all checks, the fallback for a check with no history.
    pub prior: f64,
    pub checks: BTreeMap<String, CheckStats>,
    /// check -> path key -> smoothed failure rate when that key changed.
    pub paths: BTreeMap<String, BTreeMap<String, f64>>,
    pub flaky: FlakyModel,
    /// Share of total split gain per feature.
    pub importance: BTreeMap<String, f64>,
    pub trained: TrainInfo,
    /// sha256 of the file's bytes; named in every record decided with it.
    #[serde(skip)]
    pub hash: String,
    #[serde(skip)]
    mask: Vec<bool>,
}

impl Model {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("model serializes") + "\n"
    }

    pub fn parse(bytes: &[u8]) -> Result<Model> {
        let mut m: Model = serde_json::from_slice(bytes).context("model.json is not a gate model")?;
        if m.schema != 1 {
            bail!("unsupported model schema {} (this engine reads 1)", m.schema);
        }
        // Trees index columns by position in `feature_names`; map them onto this engine's order.
        let remap: Vec<usize> = m
            .feature_names
            .iter()
            .map(|n| feature_index(n).with_context(|| format!("the model uses feature '{n}', which this engine does not compute")))
            .collect::<Result<_>>()?;
        for t in &mut m.booster.trees {
            for n in &mut t.nodes {
                if let Some(f) = n.feature {
                    n.feature = Some(*remap.get(f).context("a tree names a feature column the model does not list")?);
                }
            }
        }
        for f in &m.features {
            feature_index(f).with_context(|| format!("unknown feature '{f}'"))?;
        }
        m.feature_names = FEATURES.iter().map(|s| s.to_string()).collect();
        m.mask = FEATURES.iter().map(|f| m.features.iter().any(|g| g == f)).collect();
        m.hash = format!("sha256:{:x}", Sha256::digest(bytes));
        Ok(m)
    }

    pub fn load(path: &Path) -> Result<Model> {
        Model::parse(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?).with_context(|| format!("in {}", path.display()))
    }

    /// P(check fails) for a feature vector in `FEATURES` order.
    pub fn prob(&self, x: &[f64; 13]) -> f64 {
        let mut v = *x;
        for (i, keep) in self.mask.iter().enumerate() {
            if !keep {
                v[i] = MISSING;
            }
        }
        self.booster.prob(&v)
    }

    pub fn features_for(&self, check: &str, cx: &Signals) -> [f64; 13] {
        features(self.checks.get(check), self.paths.get(check), self.prior, cx)
    }
}

/// `.gate/model.json`, if present. A file that does not load is reported and
/// ignored: the engine falls back to the formula, and the policy hash says so.
pub fn load_optional(gate_dir: &Path) -> Option<Model> {
    let path = gate_dir.join(MODEL_FILE);
    if !path.exists() {
        return None;
    }
    match Model::load(&path) {
        Ok(m) => Some(m),
        Err(e) => {
            eprintln!("gate: ignoring {}: {e:#}; ranking uses the formula", path.display());
            None
        }
    }
}

// ---------------------------------------------------------------------------
// The two advisory functions `decide` calls.

/// The fixed formula, used when no model is present: 0-100.
pub fn formula_score(fail_permille: u32, proximity: u32) -> u32 {
    (fail_permille.min(1000) * 60 / 1000) + proximity * 40 / 100
}

/// Ranking score of one deferred check for this diff, 0-100. With a model it
/// is P(the check fails) in percent; without, the formula.
pub fn rank_score(cfg: &crate::config::Config, facts: &Facts, id: &str, hist: Option<Hist>, f: &CheckFacts) -> u32 {
    let Some(model) = cfg.model.as_deref() else {
        return formula_score(hist.map(|h| h.fail_permille).unwrap_or(0), f.proximity);
    };
    let diff = summarize(facts.changed.iter().map(|c| c.path.clone()));
    let cx = Signals {
        reason: f.reason.as_ref().map(|r| r.code),
        proximity: f.proximity,
        recent_fail_permille: hist.map(|h| h.fail_permille),
        diff: &diff,
        hours_since_fail: None,
        prev_pull_failed: None,
    };
    let p = model.prob(&model.features_for(id, &cx));
    // Rounded through integers so the record holds the same digits everywhere.
    ((p * 100.0) + 0.5).floor().clamp(0.0, 100.0) as u32
}

/// P(a failure of this check would be flaky), in hundredths, when a model is present.
pub fn flaky_if_fails(cfg: &crate::config::Config, id: &str, f: &CheckFacts) -> Option<f64> {
    let model = cfg.model.as_deref()?;
    let p = model.flaky.p(id, Some(Touch::of(f.reason.as_ref().map(|r| r.code))));
    Some(((p * 100.0) + 0.5).floor() / 100.0)
}
