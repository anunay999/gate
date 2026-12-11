//! Evidence for the evidence ranker: what gate itself has seen of each
//! check's recent results, and what this pull request has shown so far.
//!
//! The state only learns what a gate decision ran. A pull request push that
//! the push tier decided teaches the results of the checks that push ran,
//! nothing else; a result becomes visible when the check would have finished
//! (its start plus its estimated duration). `gate train` walks the exported
//! rows through this state and `gate replay` walks the same rows, so training
//! and serving see the same numbers. A decision records the `Evidence` it read,
//! so `gate decide --replay` reproduces it without the state.

use crate::predict::{Meta, Row};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const RISK_FILE: &str = "risk.json";

/// `risk.json` beside the model, if present and readable. Without it a
/// schema-2 model reads empty evidence (every count zero, nothing known).
pub fn load_optional(path: &std::path::Path) -> Option<RiskState> {
    let text = std::fs::read_to_string(path).ok()?;
    match serde_json::from_str(&text) {
        Ok(s) => Some(s),
        Err(e) => {
            eprintln!("gate: ignoring {}: {e}", path.display());
            None
        }
    }
}

const DAY: i64 = 86_400;
/// The windows the counts cover, in days.
pub const WINDOWS: [i64; 4] = [1, 3, 7, 21];
const HORIZON: i64 = 21 * DAY;
/// Prior strength, in runs, of a path key's transition rate.
const KEY_M: u64 = 20;

/// One result gate has seen: bit 0 a non-flaky failure, bit 1 a transition.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
struct Seen {
    t: i64,
    f: u8,
}

impl Seen {
    fn hard(&self) -> bool {
        self.f & 1 != 0
    }
    fn trans(&self) -> bool {
        self.f & 2 != 0
    }
}

/// A result that is not visible yet.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct Pending {
    visible: i64,
    seq: u64,
    check: String,
    main: bool,
    outcome: String,
    hash: u64,
    keys: Vec<String>,
    pull: Option<String>,
    author: u32,
    tokens: Vec<u32>,
    /// A gate decision ran it (see `ran`).
    known: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
struct PullState {
    /// Decisions made for this pull request so far.
    pushes: u32,
    /// A check gate ran failed (not flaky) at an earlier push.
    failing: bool,
    /// check -> (failed, input hash) at the latest push that ran it.
    checks: BTreeMap<String, (bool, u64)>,
}

/// Running state, updated commit by commit. Serializable, so a trained state
/// can sit next to the model for live decisions.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct RiskState {
    now: i64,
    seq: u64,
    pending: Vec<Pending>,
    /// Pull request results per check, and per check and path key / top-level directory.
    pre: BTreeMap<String, VecDeque<Seen>>,
    main: BTreeMap<String, VecDeque<Seen>>,
    keys: BTreeMap<String, VecDeque<Seen>>,
    tops: BTreeMap<String, VecDeque<Seen>>,
    /// check -> (runs, transitions, failures) on pull requests, all time.
    totals: BTreeMap<String, (u64, u64, u64)>,
    /// check -> decayed (results, failures), in millionths of a result.
    decay: BTreeMap<String, (u64, u64)>,
    /// Learn every result CI produced for the counts, not only those a gate
    /// decision ran. The pull request's own history stays restricted. For
    /// measuring what the restriction costs; never set for a served model.
    pub all_results: bool,
    all: (u64, u64),
    /// check -> the latest main result was a failure.
    main_broken: BTreeMap<String, bool>,
    last_trans: BTreeMap<String, i64>,
    failed_hash: BTreeSet<u64>,
    passed_hash: BTreeSet<u64>,
    pulls: BTreeMap<String, PullState>,
    /// bucket -> (runs, transitions).
    authors: BTreeMap<u32, (u64, u64)>,
    tokens: BTreeMap<u32, (u64, u64)>,
}

/// Counts for one check, as a decision read them.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct CheckEvidence {
    /// Pull request failures, transitions and main failures in each window of `WINDOWS`.
    pub pre_fail: [u32; 4],
    pub pre_trans: [u32; 4],
    pub main_fail: [u32; 4],
    pub pre_runs: [u32; 4],
    pub total_runs: u32,
    pub total_trans: u32,
    pub total_fails: u32,
    /// Failure rate over the check's results with older ones decayed (half-life
    /// about 70 results), in thousandths.
    pub decayed: u32,
    /// Highest smoothed failure rate of a changed path key over 21 days, in thousandths.
    pub key_fail_rate: u32,
    /// Over the changed path keys: transitions in 7 and 21 days, failures and runs in 21.
    pub key_trans7: u32,
    pub key_trans21: u32,
    pub key_fail21: u32,
    pub key_runs21: u32,
    /// Highest smoothed transition rate of a changed path key, in thousandths.
    pub key_rate: u32,
    /// Most transitions in 21 days under one changed top-level directory.
    pub top_trans21: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub main_broken: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hours_since_trans: Option<u32>,
    /// This pull request: the latest result gate saw for the check, and that
    /// result when the inputs were the same as now.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prev: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prev_same_hash: Option<bool>,
}

/// What a decision read from the state, recorded in `inputs.evidence`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct Evidence {
    pub at: i64,
    pub meta: Meta,
    /// Earlier decisions of this pull request, and whether one of them saw a failure.
    pub pushes: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pull_failing: Option<bool>,
    /// Smoothed transition rates of the author bucket and the most telling
    /// message token, in thousandths.
    pub author_rate: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_rate: Option<u32>,
    pub checks: BTreeMap<String, CheckEvidence>,
}

fn h64(a: &str, b: &str) -> u64 {
    let f = |h: u64, s: &str| s.bytes().fold(h, |h, x| (h ^ x as u64).wrapping_mul(0x100000001b3));
    f(f(0xcbf29ce484222325, a) ^ 0xff, b)
}

/// Pull requests are kept by a hash of their id, so the state names no branch.
fn pull_key(p: &str) -> String {
    format!("{:016x}", h64("pull", p))
}

fn top(key: &str) -> &str {
    key.split('/').next().unwrap_or(key)
}

fn joined(a: &str, b: &str) -> String {
    format!("{a}\u{1f}{b}")
}

/// Smoothed rate in thousandths, integers only.
fn rate(k: u64, n: u64, prior: u64, m: u64) -> u32 {
    ((k * 1000 + m * prior) / (n + m)) as u32
}

fn count(q: Option<&VecDeque<Seen>>, since: i64, pick: impl Fn(&Seen) -> bool) -> u32 {
    q.map(|q| q.iter().rev().take_while(|s| s.t > since).filter(|s| pick(s)).count() as u32).unwrap_or(0)
}

/// Whether a row's result is one a gate decision would have produced: the push
/// decision's checks on an early push, the full decision's on the last push and on main.
pub fn ran(row: &Row, last_push: bool) -> bool {
    if row.tier == "ready" && !last_push {
        row.push
    } else {
        row.reason.is_some()
    }
}

/// Count `[1d, 3d, 7d, 21d]` windows in ONE reverse pass over a `VecDeque<Seen>`
/// instead of scanning the queue 4–8 separate times.
fn count_windows(q: Option<&VecDeque<Seen>>, at: i64) -> ([u32; 4], [u32; 4], [u32; 4]) {
    let mut runs = [0u32; 4];
    let mut hard = [0u32; 4];
    let mut trans = [0u32; 4];
    let Some(q) = q else {
        return (runs, hard, trans);
    };
    let cutoffs = [at - WINDOWS[0] * DAY, at - WINDOWS[1] * DAY, at - WINDOWS[2] * DAY, at - WINDOWS[3] * DAY];
    for s in q.iter().rev() {
        if s.t <= cutoffs[3] {
            break;
        }
        let h = s.hard() as u32;
        let tr = s.trans() as u32;
        for i in 0..4 {
            if s.t > cutoffs[i] {
                runs[i] += 1;
                hard[i] += h;
                trans[i] += tr;
            }
        }
    }
    (runs, hard, trans)
}

fn count_key_windows(q: Option<&VecDeque<Seen>>, at: i64) -> (u32, u32, u32, u32) {
    let Some(q) = q else {
        return (0, 0, 0, 0);
    };
    let c7 = at - 7 * DAY;
    let c21 = at - HORIZON;
    let (mut t7, mut t21, mut f21, mut n21) = (0u32, 0u32, 0u32, 0u32);
    for s in q.iter().rev() {
        if s.t <= c21 {
            break;
        }
        n21 += 1;
        if s.hard() {
            f21 += 1;
        }
        if s.trans() {
            t21 += 1;
            if s.t > c7 {
                t7 += 1;
            }
        }
    }
    (t7, t21, f21, n21)
}

const MAX_HASH_HISTORY: usize = 50_000;
const MAX_PULL_HISTORY: usize = 5_000;

impl RiskState {
    fn prior(&self) -> u64 {
        // Prior strength 100 runs at 25 permille (2.5%) instead of +5 (0.05 permille).
        ((self.all.1 * 1000 + 2500) / (self.all.0 + 100)).max(1)
    }

    /// Move the clock to `at` and take in every result visible by then.
    pub fn advance(&mut self, at: i64) {
        if at < self.now {
            return;
        }
        self.now = at;
        if !self.pending.is_empty() {
            self.pending.sort_by(|a, b| a.visible.cmp(&b.visible).then(a.seq.cmp(&b.seq)));
            let n = self.pending.partition_point(|p| p.visible <= at);
            let ready: Vec<Pending> = self.pending.drain(..n).collect();
            for p in ready {
                self.take(p);
            }
        }
        let since = at - HORIZON;
        for map in [&mut self.pre, &mut self.main, &mut self.keys, &mut self.tops] {
            for q in map.values_mut() {
                while q.front().is_some_and(|s| s.t <= since) {
                    q.pop_front();
                }
            }
            map.retain(|_, q| !q.is_empty());
        }
        // Keep serialized risk.json bounded over long histories.
        if self.passed_hash.len() > MAX_HASH_HISTORY {
            let excess = self.passed_hash.len() - MAX_HASH_HISTORY / 2;
            let drop: Vec<u64> = self.passed_hash.iter().take(excess).copied().collect();
            for h in drop {
                self.passed_hash.remove(&h);
            }
        }
        if self.failed_hash.len() > MAX_HASH_HISTORY {
            let excess = self.failed_hash.len() - MAX_HASH_HISTORY / 2;
            let drop: Vec<u64> = self.failed_hash.iter().take(excess).copied().collect();
            for h in drop {
                self.failed_hash.remove(&h);
            }
        }
        if self.pulls.len() > MAX_PULL_HISTORY {
            let excess = self.pulls.len() - MAX_PULL_HISTORY / 2;
            let drop: Vec<String> = self.pulls.keys().take(excess).cloned().collect();
            for k in drop {
                self.pulls.remove(&k);
            }
        }
    }

    /// Incrementally record a live CI outcome into `.gate/risk.json` so live
    /// serving stays fresh instead of evicting all 21-day windows after training.
    #[allow(clippy::too_many_arguments)]
    pub fn record_live(&mut self, at: i64, check: &str, hash: &str, passed: bool, is_main: bool, pull: Option<&str>, keys: Vec<String>, meta: &Meta) {
        self.advance(at);
        self.seq += 1;
        let p = Pending {
            visible: at,
            seq: self.seq,
            check: check.to_string(),
            main: is_main,
            outcome: if passed { "pass".into() } else { "fail".into() },
            hash: h64(check, hash),
            keys,
            pull: pull.map(str::to_string),
            author: meta.author,
            tokens: meta.tokens.clone(),
            known: true,
        };
        if let Some(pr) = pull.filter(|_| !is_main) {
            self.pulls.entry(pull_key(pr)).or_default().pushes += 1;
        }
        self.take(p);
    }

    fn take(&mut self, p: Pending) {
        let failed = p.outcome == "fail";
        let flaky = p.outcome == "flaky" || (failed && self.passed_hash.contains(&p.hash));
        let hard = failed && !flaky;
        if !failed {
            self.passed_hash.insert(p.hash);
        }
        let inherited = hard && !self.failed_hash.insert(p.hash);
        let broken = self.main_broken.get(&p.check).copied().unwrap_or(false);
        let trans = hard && !inherited && !broken;
        let seen = Seen { t: p.visible, f: hard as u8 | (trans as u8) << 1 };
        if p.main {
            self.main.entry(p.check.clone()).or_default().push_back(seen);
            if !flaky {
                self.main_broken.insert(p.check.clone(), hard);
            }
            return;
        }
        self.pre.entry(p.check.clone()).or_default().push_back(seen);
        let tot = self.totals.entry(p.check.clone()).or_default();
        tot.0 += 1;
        tot.1 += trans as u64;
        tot.2 += hard as u64;
        // Integer decay by 99/100 per result, so every platform agrees.
        let dc = self.decay.entry(p.check.clone()).or_default();
        dc.0 = dc.0 * 99 / 100 + 1_000_000;
        dc.1 = dc.1 * 99 / 100 + hard as u64 * 1_000_000;
        self.all.0 += 1;
        self.all.1 += trans as u64;
        if trans {
            self.last_trans.insert(p.check.clone(), p.visible);
        }
        let mut tops = BTreeSet::new();
        for k in &p.keys {
            self.keys.entry(joined(&p.check, k)).or_default().push_back(seen);
            tops.insert(top(k).to_string());
        }
        for t in tops {
            self.tops.entry(joined(&p.check, &t)).or_default().push_back(seen);
        }
        let a = self.authors.entry(p.author).or_default();
        a.0 += 1;
        a.1 += trans as u64;
        for t in &p.tokens {
            let e = self.tokens.entry(*t).or_default();
            e.0 += 1;
            e.1 += trans as u64;
        }
        if let Some(pull) = p.pull.as_ref().filter(|_| p.known) {
            let s = self.pulls.entry(pull_key(pull)).or_default();
            if !flaky {
                s.checks.insert(p.check.clone(), (hard, p.hash));
            }
            s.failing |= hard;
        }
    }

    /// Learn from one commit's rows, after its decision. `ran` says which
    /// results a gate decision would have produced (see `ran`).
    pub fn observe(&mut self, rows: &[&Row], ran: impl Fn(&Row) -> bool) {
        let Some(first) = rows.first() else { return };
        if let (Some(pull), "ready") = (&first.pull, first.tier.as_str()) {
            self.pulls.entry(pull_key(pull)).or_default().pushes += 1;
        }
        for r in rows {
            let Some(outcome) = &r.outcome else { continue };
            let known = ran(r);
            if !known && !self.all_results {
                continue;
            }
            self.seq += 1;
            self.pending.push(Pending {
                visible: r.t + r.est_seconds as i64,
                seq: self.seq,
                check: r.check.clone(),
                main: r.tier == "main",
                outcome: outcome.clone(),
                hash: h64(&r.check, &r.hash),
                keys: r.keys.clone(),
                pull: r.pull.clone().filter(|_| r.tier == "ready"),
                author: r.author,
                tokens: r.tokens.clone(),
                known,
            });
        }
    }

    /// The evidence for a decision at `at` (call `advance(at)` first).
    /// `checks` are (check, input hash) of the candidates.
    pub fn evidence(&self, at: i64, pull: Option<&str>, meta: &Meta, keys: &[String], checks: &[(String, String)]) -> Evidence {
        let prior = self.prior();
        let ps = pull.and_then(|p| self.pulls.get(&pull_key(p)));
        let au = self.authors.get(&meta.author).copied().unwrap_or_default();
        let token_rate = meta.tokens.iter().filter_map(|t| self.tokens.get(t)).filter(|c| c.0 >= 20).map(|c| rate(c.1, c.0, prior, 50)).max();
        let mut ev = Evidence {
            at,
            meta: meta.clone(),
            pushes: ps.map(|p| p.pushes).unwrap_or(0),
            pull_failing: ps.filter(|p| p.pushes > 0).map(|p| p.failing),
            author_rate: rate(au.1, au.0, prior, 50),
            token_rate,
            checks: BTreeMap::new(),
        };
        let tops: BTreeSet<&str> = keys.iter().map(|k| top(k)).collect();
        for (check, hash) in checks {
            let (pre_runs, pre_fail, pre_trans) = count_windows(self.pre.get(check), at);
            let (_, main_fail, _) = count_windows(self.main.get(check), at);
            let mut c = CheckEvidence {
                pre_fail,
                pre_trans,
                main_fail,
                pre_runs,
                ..Default::default()
            };
            let tot = self.totals.get(check).copied().unwrap_or_default();
            c.total_runs = tot.0 as u32;
            c.total_trans = tot.1 as u32;
            c.total_fails = tot.2 as u32;
            let dc = self.decay.get(check).copied().unwrap_or_default();
            c.decayed = ((dc.1 / 1000 + 10 * prior) * 1000 / (dc.0 / 1000 + 10_000)) as u32;
            let check_rate = rate(tot.1, tot.0, prior, 50) as u64;
            let fail_rate = rate(tot.2, tot.0, prior, 50) as u64;
            for k in keys {
                let (t7, t21, f21, n21) = count_key_windows(self.keys.get(&joined(check, k)), at);
                c.key_trans7 += t7;
                c.key_trans21 += t21;
                c.key_fail21 += f21;
                c.key_runs21 += n21;
                c.key_rate = c.key_rate.max(rate(t21 as u64, n21 as u64, check_rate, KEY_M));
                c.key_fail_rate = c.key_fail_rate.max(rate(f21 as u64, n21 as u64, fail_rate, KEY_M));
            }
            if keys.is_empty() {
                c.key_rate = check_rate as u32;
                c.key_fail_rate = fail_rate as u32;
            }
            for t in &tops {
                c.top_trans21 = c.top_trans21.max(count(self.tops.get(&joined(check, t)), at - HORIZON, Seen::trans));
            }
            c.main_broken = self.main_broken.get(check).copied();
            c.hours_since_trans = self.last_trans.get(check).filter(|t| at - **t < HORIZON).map(|t| ((at - t).max(0) / 3600) as u32);
            if let Some(p) = ps.and_then(|p| p.checks.get(check)) {
                c.prev = Some(p.0);
                c.prev_same_hash = (p.1 == h64(check, hash)).then_some(p.0);
            }
            ev.checks.insert(check.clone(), c);
        }
        ev
    }
}
