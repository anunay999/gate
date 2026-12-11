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
    /// Mapped checks: a file a test declares it reads (`reads`) changed.
    TestReadsChangedFile,
    /// Mapped checks: a test reads files it does not declare, so it runs
    /// whenever the check's project changes.
    UndeclaredFileRead,
    UnmappedFileInScope,
    MapFallback,
    // Why a check runs although Layer 1 does not require it here.
    RankedHighRisk,
    ExploreAudit,
    ShadowMode,
    QuarantinedNonBlocking,
    // Why a check is skipped.
    NotAffected,
    NoSemanticChange,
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
    /// For RankedHighRisk / ExploreAudit items: the underlying Layer 1 reason code
    /// so diagnostics preserve exact Touch context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_reason: Option<Code>,
    pub hash: String,
    /// Mapped partial slices: distinct content hash for the selected slice so a
    /// partial slice never stamps the full-suite hash into the ledger.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_hash: Option<String>,
    /// Mapped checks: the test files to run. Absent means the whole suite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub files_total: Option<usize>,
    /// With `files`: why each test file was selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_reasons: Option<BTreeMap<String, Code>>,
    /// Shadow items: what an enforcing decision would have done instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub would_skip: Option<Reason>,
    /// Quarantined test files/cases in this check (non-blocking visibility).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quarantined: Vec<String>,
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
    /// What a schema-2 model read about recent results (see `risk::Evidence`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<crate::risk::Evidence>,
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

    /// The decision for people: what runs and why in plain words, the code for grepping.
    pub fn summary(&self, color: bool) -> String {
        let st = Style(color);
        let width = self.run.iter().map(|r| r.check.len()).chain(self.skipped.iter().map(|s| s.check.len())).max().unwrap_or(0);
        let files = if self.inputs.changed_files == 1 { "file" } else { "files" };
        let mut out = format!(
            "\n  {}  {} · {} {files} changed · {} · {}\n        {}\n\n",
            st.accent("gate"),
            st.bold(self.inputs.tier.as_str()),
            self.inputs.changed_files,
            st.accent(&format!("{} run", self.run.len())),
            format!("{} skipped", self.skipped.len()),
            st.dim(&if self.run.is_empty() {
                "nothing to run".to_string()
            } else {
                format!("~{} runner min · ~{}s wall · ~${:.2}", self.estimate.runner_minutes, self.estimate.wall_seconds, self.estimate.usd)
            }),
        );
        for r in &self.run {
            let mut why = phrase(&r.reason);
            if let (Some(f), Some(t)) = (&r.files, r.files_total) {
                why.push_str(&format!(" · {} of {t} test files", f.len()));
            }
            out.push_str(&format!("  {} {:<width$}  {why}  {}\n", st.accent("●"), r.check, st.dim(&code_name(r.reason.code))));
        }
        // ponytail: one line per skipped check; group by reason if repos with hundreds of checks find it long.
        for s in &self.skipped {
            out.push_str(&format!("  {} {}\n", st.dim("○"), st.dim(&format!("{:<width$}  {}", s.check, phrase(&s.reason)))));
        }
        for f in &self.fallbacks {
            out.push_str(&format!("  {} {}  {} ({}): {}\n", st.warn("!"), f.check, f.code, f.count, f.examples.join(", ")));
        }
        out.push_str(&format!("\n  {}  gate decide --explain <check>\n\n", st.dim("why?")));
        out
    }
}

/// ANSI styling that is a no-op when color is off.
#[derive(Clone, Copy)]
pub struct Style(pub bool);

impl Style {
    fn paint(self, code: &str, s: &str) -> String {
        if self.0 { format!("\x1b[{code}m{s}\x1b[0m") } else { s.to_string() }
    }
    pub fn accent(self, s: &str) -> String { self.paint("1;38;5;208", s) }
    pub fn bold(self, s: &str) -> String { self.paint("1", s) }
    pub fn dim(self, s: &str) -> String { self.paint("2", s) }
    pub fn ok(self, s: &str) -> String { self.paint("32", s) }
    pub fn fail(self, s: &str) -> String { self.paint("1;31", s) }
    pub fn warn(self, s: &str) -> String { self.paint("33", s) }
}

/// The reason in plain words, for people. `describe` keeps the exact form.
pub fn phrase(r: &Reason) -> String {
    let files = match r.files.as_slice() {
        [] => String::new(),
        [f, ..] if r.files.len() + r.more > 1 => format!("{f} +{} more", r.files.len() + r.more - 1),
        [f, ..] => f.clone(),
    };
    let detail = r.detail.clone().unwrap_or_default();
    match r.code {
        Code::GlobalInvalidator => format!("global file changed: {files}"),
        Code::UnclaimedFile => format!("no rule or project owns {files}, so it runs"),
        Code::RuleMatch if !detail.is_empty() => format!("rule ({detail}): {files}"),
        Code::RuleMatch => format!("a path rule names it: {files}"),
        Code::DatabaseChanged => format!("database schema changed: {files}"),
        Code::DeclaredInputChanged => format!("declared input changed: {files}"),
        Code::Always => "always runs".into(),
        Code::ProjectChanged => format!("project changed: {files}"),
        Code::DependencyChanged => format!("a dependency changed: {files}"),
        Code::DeclaredEdge => detail.replace(" -> ", " → "),
        Code::TestFileChanged => format!("test file changed: {files}"),
        Code::TestImportsChangedFile => format!("its tests import {files}"),
        Code::TestReadsChangedFile => format!("its tests read {files}"),
        Code::UndeclaredFileRead if !detail.is_empty() => format!("{detail}: {files}"),
        Code::UndeclaredFileRead => format!("a test reads undeclared files: {files}"),
        Code::UnmappedFileInScope => format!("non-code file next to its tests: {files}"),
        Code::MapFallback => "import map incomplete, so the whole suite runs".into(),
        Code::RankedHighRisk => format!("pulled forward: likely to fail (score {:.2})", r.score.unwrap_or_default()),
        Code::ExploreAudit => "pulled forward: deterministic exploration audit".into(),
        Code::ShadowMode => "shadow mode: not enforced yet".into(),
        Code::QuarantinedNonBlocking => "quarantined: runs non-blockingly".into(),
        Code::NotAffected => "not affected".into(),
        Code::NoSemanticChange => "no semantic code change (comments/formatting/types only)".into(),
        Code::LedgerHit => "already passed with this exact content".into(),
        Code::CacheHit => "cache hit".into(),
        Code::DeferredToTier => format!("waits for the {} stage", r.tier.map(|t| t.as_str()).unwrap_or("later")),
    }
}

impl Record {
    /// Markdown decision card for `$GITHUB_STEP_SUMMARY`.
    pub fn github_summary(&self) -> String {
        use std::fmt::Write as _;
        let mut o = String::new();
        let _ = writeln!(
            o,
            "### gate decision (`{}` · {} changed files)\n",
            self.inputs.tier.as_str(),
            self.inputs.changed_files
        );
        let _ = writeln!(
            o,
            "**{} run** · **{} skipped** · ~{} runner min · ~{}s wall · ~${:.2}\n",
            self.run.len(),
            self.skipped.len(),
            self.estimate.runner_minutes,
            self.estimate.wall_seconds,
            self.estimate.usd
        );
        if !self.run.is_empty() || !self.skipped.is_empty() {
            let _ = writeln!(o, "| Status | Check | Code | Details |\n| --- | --- | --- | --- |");
            for r in &self.run {
                let mut why = phrase(&r.reason);
                if let (Some(f), Some(t)) = (&r.files, r.files_total) {
                    why.push_str(&format!(" ({}/{} test files)", f.len(), t));
                }
                if r.shards > 1 {
                    why.push_str(&format!(" · {} shards", r.shards));
                }
                let _ = writeln!(o, "| Run | `{}` | `{}` | {} |", r.check, code_name(r.reason.code), why);
            }
            for s in &self.skipped {
                let _ = writeln!(o, "| Skip | `{}` | `{}` | {} |", s.check, code_name(s.reason.code), phrase(&s.reason));
            }
        }
        if !self.fallbacks.is_empty() {
            let _ = writeln!(o, "\n**Fallbacks (fail-open):**");
            for f in &self.fallbacks {
                let _ = writeln!(o, "- `{}`: `{}` ({}) — {}", f.check, f.code, f.count, f.examples.join(", "));
            }
        }
        o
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
