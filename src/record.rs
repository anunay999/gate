//! The decision record: one JSON document per commit and tier that says what
//! runs, what is skipped, and why. Every field is ordered and every map is
//! sorted, so equal decisions serialize to equal bytes.

use crate::config::Tier;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The fixed list of reason codes. A record never carries free-form reasons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Code {
    // Why a check is in the required set.
    GlobalInvalidator,
    UnclaimedFile,
    RuleMatch,
    DatabaseChanged,
    DeclaredInputChanged,
    Always,
    ProjectChanged,
    DependencyChanged,
    DeclaredEdge,
    TestFileChanged,
    TestImportsChangedFile,
    UnmappedFileInScope,
    MapFallback,
    // Why a check runs although Layer 1 does not require it here.
    RankedHighRisk,
    ShadowMode,
    // Why a check is skipped.
    NotAffected,
    LedgerHit,
    CacheHit,
    DeferredToTier,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Reason {
    pub code: Code,
    /// Up to five example files; `more` counts the rest.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub more: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<Tier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<String>,
    /// Ranked items only: 0.00 to 1.00.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl Reason {
    pub fn new(code: Code) -> Reason {
        Reason { code, files: vec![], more: 0, detail: None, tier: None, hash: None, score: None }
    }
    pub fn files(code: Code, all: &[String]) -> Reason {
        let mut r = Reason::new(code);
        r.files = all.iter().take(5).cloned().collect();
        r.more = all.len().saturating_sub(5);
        r
    }
    pub fn detail(mut self, d: impl Into<String>) -> Reason {
        self.detail = Some(d.into());
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Layer {
    Required,
    Ranked,
    Shadow,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunItem {
    pub check: String,
    #[serde(rename = "where")]
    pub place: String,
    pub runner: String,
    pub shards: u32,
    pub layer: Layer,
    pub reason: Reason,
    pub hash: String,
    /// Mapped checks: the test files to run. Absent means the whole suite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files_total: Option<usize>,
    /// Shadow items: what an enforcing decision would have done instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub would_skip: Option<Reason>,
    pub est_seconds: u64,
    /// Advisory, with a model only: P(a failure of this item would be flaky).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flaky: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkipItem {
    pub check: String,
    pub reason: Reason,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Fallback {
    pub check: String,
    /// UNRESOLVED_IMPORT, DYNAMIC_IMPORT or NO_ENTRYPOINTS.
    pub code: String,
    pub examples: Vec<String>,
    pub count: usize,
}

/// One recorded cache or ledger answer. Replays use these, not a live lookup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Lookup {
    pub hash: String,
    /// "ledger", "cache" or absent for a miss.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hit: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct Hist {
    /// Median duration of the whole check, in seconds.
    #[serde(default)]
    pub p50_seconds: u64,
    /// Share of recent non-flaky runs that failed, in thousandths.
    #[serde(default)]
    pub fail_permille: u32,
    /// 90th percentile duration, in seconds; 0 when unknown.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub p90_seconds: u64,
}

fn is_zero_u64(n: &u64) -> bool {
    *n == 0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Inputs {
    pub base: String,
    pub head: String,
    pub merge_base: String,
    pub tree: String,
    pub tier: Tier,
    pub event: String,
    pub changed_files: usize,
    pub lookups: BTreeMap<String, Lookup>,
    pub history: BTreeMap<String, Hist>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Estimate {
    pub runner_minutes: u64,
    pub wall_seconds: u64,
    pub usd: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Record {
    pub schema: u32,
    pub policy: String,
    pub model: Option<String>,
    pub inputs: Inputs,
    pub run: Vec<RunItem>,
    pub skipped: Vec<SkipItem>,
    pub fallbacks: Vec<Fallback>,
    pub estimate: Estimate,
}

impl Record {
    pub fn to_json(&self) -> String {
        let mut s = serde_json::to_string_pretty(self).expect("record serializes");
        s.push('\n');
        s
    }

    pub fn summary(&self) -> String {
        let mut out = format!(
            "gate: tier {} · {} changed files · {} run, {} skipped · ~{} runner min, ~{}s wall, ~${:.2}\n",
            self.inputs.tier.as_str(),
            self.inputs.changed_files,
            self.run.len(),
            self.skipped.len(),
            self.estimate.runner_minutes,
            self.estimate.wall_seconds,
            self.estimate.usd
        );
        for r in &self.run {
            let files = match (&r.files, r.files_total) {
                (Some(f), Some(t)) => format!(" [{} of {} test files]", f.len(), t),
                _ => String::new(),
            };
            out.push_str(&format!("  run   {:<40} {}{}\n", r.check, describe(&r.reason), files));
        }
        let mut by_code: BTreeMap<Code, usize> = BTreeMap::new();
        for s in &self.skipped {
            *by_code.entry(s.reason.code).or_default() += 1;
        }
        for (code, n) in by_code {
            out.push_str(&format!("  skip  {n} × {}\n", code_name(code)));
        }
        for f in &self.fallbacks {
            out.push_str(&format!("  fallback {} {} ({}): {}\n", f.check, f.code, f.count, f.examples.join(", ")));
        }
        out
    }
}

pub fn code_name(code: Code) -> String {
    serde_json::to_value(code).unwrap().as_str().unwrap().to_string()
}

pub fn describe(r: &Reason) -> String {
    let mut s = code_name(r.code);
    if let Some(d) = &r.detail {
        s.push_str(&format!(" ({d})"));
    }
    if let Some(t) = r.tier {
        s.push_str(&format!(" -> {}", t.as_str()));
    }
    if let Some(score) = r.score {
        s.push_str(&format!(" score {score:.2}"));
    }
    if !r.files.is_empty() {
        s.push_str(&format!(": {}", r.files.join(", ")));
        if r.more > 0 {
            s.push_str(&format!(" +{} more", r.more));
        }
    }
    s
}
