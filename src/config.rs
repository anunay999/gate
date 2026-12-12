//! `ci.config.json`: the one declarative description of projects, checks and
//! tier rules. Its canonical JSON is hashed into the policy id every decision
//! record names, so a decision can always be traced to the exact rules behind it.

use anyhow::{bail, Context, Result};
use globset::{GlobBuilder, GlobSet, GlobSetBuilder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const ENGINE: &str = "gate/0.5";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tier {
    Local,
    Push,
    Ready,
    Main,
    Release,
    Deploy,
}

impl Tier {
    pub fn parse(s: &str) -> Result<Tier> {
        Ok(match s {
            "local" => Tier::Local,
            "push" => Tier::Push,
            "ready" => Tier::Ready,
            "main" => Tier::Main,
            "release" => Tier::Release,
            "deploy" => Tier::Deploy,
            _ => bail!("unknown tier '{s}' (local, push, ready, main, release, deploy)"),
        })
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Tier::Local => "local",
            Tier::Push => "push",
            Tier::Ready => "ready",
            Tier::Main => "main",
            Tier::Release => "release",
            Tier::Deploy => "deploy",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Affected when the project, or any project it depends on, changed.
    #[default]
    Project,
    /// Affected when a file in the transitive imports of its entrypoints
    /// changed, or a declared non-code input did.
    Mapped,
    /// Runs on every decision.
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// The decision is authoritative: an unaffected check is skipped.
    Enforce,
    /// The check always runs; the record says what would have been skipped.
    #[default]
    Shadow,
}

/// An explicit, code-reviewed quarantine entry for a flaky test file or case.
/// Quarantined tests still execute in a non-blocking lane so regressions and
/// recovery remain observable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct QuarantineEntry {
    /// Test file path or test case name.
    pub test: String,
    /// Reason and tracking issue.
    pub why: String,
    /// Optional commit SHA where a fix landed: PRs whose merge-base predates
    /// this commit stay in a grace window instead of re-triggering alerts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_in: Option<String>,
    /// Optional expiry date (YYYY-MM-DD) after which `gate diagnose` flags it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires: Option<String>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_u32(n: &u32) -> bool {
    *n == 0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Check {
    /// The project the check belongs to. Empty for checks only rules select.
    #[serde(default)]
    pub project: String,
    #[serde(default)]
    pub kind: Kind,
    pub command: String,
    /// Mapped checks: globs of test entrypoints.
    #[serde(default)]
    pub entrypoints: Vec<String>,
    /// Non-code inputs no import graph sees (fixtures, SQL, env files, snapshots).
    #[serde(default)]
    pub inputs: Vec<String>,
    /// Mapped checks: files inside the scope that provably cannot affect the suite.
    #[serde(default)]
    pub unaffected_by: Vec<String>,
    /// Mapped checks: more projects whose files the suite loads from source.
    #[serde(default)]
    pub also_projects: Vec<String>,
    /// Mapped checks: files with a computed import (a glob) -> the files they may load.
    #[serde(default)]
    pub dynamic_imports: BTreeMap<String, Vec<String>>,
    /// Mapped checks: files that read files or list directories at run time (a
    /// glob) -> the files they may read. An empty list declares that nothing
    /// they read can change a result. A reader with no entry makes every test
    /// that reaches it run whenever the check's project changes.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub reads: BTreeMap<String, Vec<String>>,
    /// Services the job needs (postgres, redis, browser).
    #[serde(default)]
    pub needs: Vec<String>,
    /// Databases whose schema or migrations invalidate this check.
    #[serde(default)]
    pub databases: Vec<String>,
    /// Earliest tier where the check is required. Fast checks say "push" or "local".
    #[serde(default = "default_from")]
    pub from: Tier,
    #[serde(default = "default_runner")]
    pub runner: String,
    #[serde(default = "one")]
    pub shards: u32,
    #[serde(default = "sixty")]
    pub estimate_seconds: u64,
    #[serde(default)]
    pub mode: Option<Mode>,
    /// Names this check's job had in hand-written CI, for replay and shadow.
    #[serde(default)]
    pub ci_jobs: Vec<String>,
    /// JUnit reports the command writes (files or directories). `gate run`
    /// reads them to name failing and slow tests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub junit: Vec<String>,
    /// Timings file key and test file glob, for time-based shards.
    #[serde(default)]
    pub shard_files: Vec<String>,
    /// Opt-in semantic content hashing (comments/whitespace/docstrings ignored
    /// for code files; fails open to raw blob hashes on parse uncertainty).
    #[serde(default, skip_serializing_if = "is_false")]
    pub semantic_hash: bool,
    /// Opt-in static symbol & barrel-file refinement for mapped suites (HyRTS/NameRTS).
    #[serde(default, skip_serializing_if = "is_false")]
    pub symbol_map: bool,
    /// Explicit, reviewed quarantine entries (run non-blockingly, never silently skipped).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quarantine: Vec<QuarantineEntry>,
}

fn default_from() -> Tier {
    Tier::Ready
}
fn default_runner() -> String {
    "small".into()
}
fn one() -> u32 {
    1
}
fn sixty() -> u64 {
    60
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProjectDecl {
    pub root: String,
    /// "ts", "python", "rust", or "go".
    #[serde(default)]
    pub lang: Option<String>,
    #[serde(default)]
    pub deps: Vec<String>,
    /// Python import roots, relative to the repo.
    #[serde(default)]
    pub python_roots: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Edge {
    pub from: String,
    pub to: String,
    pub why: String,
}

/// A path rule: files matching `paths` select `run` ("all", "none" or check ids).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Rule {
    pub paths: Vec<String>,
    pub run: Vec<String>,
    pub why: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Runner {
    pub label: String,
    pub vcpu: u32,
    pub usd_per_minute: f64,
    /// 60 where the vendor rounds each job up to a minute, 1 for per-second billing.
    #[serde(default = "sixty")]
    pub billing_unit_seconds: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Ranking {
    /// How many deferred heavy checks the push tier may pull forward.
    #[serde(default)]
    pub push_budget: u32,
    /// Lowest score (0-100) worth pulling forward.
    #[serde(default = "default_min_score")]
    pub min_score: u32,
    /// Estimated runner minutes the pulled-forward checks may bill in all. Unset: no limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub push_minutes: Option<u64>,
    /// With a schema-2 model: billed minutes a failure found only at the ready
    /// tier costs. Unset: the model's value, derived from history by `gate train`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub late_cost_minutes: Option<u64>,
    /// Deterministic exploration rate in permille (e.g. 50 = 5%) to run deferred
    /// checks at push and prevent selective-feedback bias in RiskState.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub explore_permille: u32,
}
fn default_min_score() -> u32 {
    50
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RequiredCheck {
    /// The name branch protection requires.
    pub name: String,
    /// Check ids, or prefixes ending in `*`, this gate covers. Empty covers all.
    #[serde(default)]
    pub checks: Vec<String>,
}

/// How CI persists the ledger across runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum LedgerBackend {
    /// GitHub Actions cache (default) with snapshot artifact bundling.
    #[default]
    Cache,
    /// Orphan git ref (`refs/gate/ledger`) with commutative union-merge for
    /// cross-PR and merge_group ledger hits with zero external infra.
    GitRef,
}

fn is_default_ledger_backend(b: &LedgerBackend) -> bool {
    *b == LedgerBackend::Cache
}

/// Configuration for the opt-in self-maintaining CI workflow
/// (`.github/workflows/gate-maintain.yml` via `gate generate --maintain`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MaintainConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_maintain_schedule")]
    pub schedule: String,
    #[serde(default = "default_maintain_window_days")]
    pub window_days: u64,
    #[serde(default = "default_maintain_workflow")]
    pub workflow: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prove_checks: Vec<String>,
    #[serde(default = "default_prove_mutants")]
    pub prove_mutants: usize,
    #[serde(default = "default_max_escapes")]
    pub max_escapes_per_year: f64,
    #[serde(default = "default_maintain_branch")]
    pub branch: String,
}

fn default_maintain_schedule() -> String {
    "0 6 * * 1".into()
}
fn default_maintain_window_days() -> u64 {
    30
}
fn default_maintain_workflow() -> String {
    "gate".into()
}
fn default_prove_mutants() -> usize {
    20
}
fn default_max_escapes() -> f64 {
    0.5
}
fn default_maintain_branch() -> String {
    "gate/maintain".into()
}

impl Default for MaintainConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            schedule: default_maintain_schedule(),
            window_days: default_maintain_window_days(),
            workflow: default_maintain_workflow(),
            prove_checks: Vec::new(),
            prove_mutants: default_prove_mutants(),
            max_escapes_per_year: default_max_escapes(),
            branch: default_maintain_branch(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Config {
    pub schema: u32,
    #[serde(default = "default_branch")]
    pub default_branch: String,
    #[serde(default)]
    pub release_branches: Vec<String>,
    /// Workspace globs to discover projects from when the root manifest has none.
    #[serde(default)]
    pub workspaces: Vec<String>,
    #[serde(default)]
    pub projects: BTreeMap<String, ProjectDecl>,
    /// Edges no import graph sees, such as a TypeScript app calling a Python service.
    #[serde(default)]
    pub edges: Vec<Edge>,
    /// Files whose change makes every map unreliable: everything runs.
    #[serde(default)]
    pub global_invalidators: Vec<String>,
    /// Explicit environment/toolchain files whose content is folded into every
    /// check's content hash and whose modification invalidates all checks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env_files: Vec<String>,
    #[serde(default)]
    pub rules: Vec<Rule>,
    /// Database name -> schema and migration globs.
    #[serde(default)]
    pub databases: BTreeMap<String, Vec<String>>,
    pub checks: BTreeMap<String, Check>,
    #[serde(default)]
    pub runners: BTreeMap<String, Runner>,
    #[serde(default)]
    pub ranking: Ranking,
    /// Default enforcement mode for checks that do not set their own.
    #[serde(default)]
    pub mode: Mode,
    #[serde(default)]
    pub required_checks: Vec<RequiredCheck>,
    /// Label that moves a pull request to the ready tier.
    #[serde(default = "default_label")]
    pub ready_label: String,
    /// Build outputs that are not committed. A test that imports one depends
    /// on the whole project that owns the path.
    #[serde(default)]
    pub generated: Vec<String>,
    /// Build output (a glob) -> the committed files it is built from. An import
    /// of a matching output follows those files instead of the whole project.
    /// If any listed pattern matches no file, the whole project is used.
    #[serde(default)]
    pub generated_sources: BTreeMap<String, Vec<String>>,
    /// Step names whose failure is infrastructure, not a test result.
    #[serde(default)]
    pub ci_infra_steps: Vec<String>,
    /// Job names in hand-written CI that only aggregate others; replay ignores them.
    #[serde(default)]
    pub ci_ignore_jobs: Vec<String>,
    /// Shell lines every CI job runs before its check (install, shared builds).
    #[serde(default)]
    pub setup: Vec<String>,
    /// Service containers by need name, in GitHub Actions `services` shape.
    #[serde(default, serialize_with = "sorted_services")]
    pub services: BTreeMap<String, serde_json::Value>,
    /// How CI gets the gate binary: `uses <action>@<ref>`, or a shell command.
    #[serde(default = "default_install")]
    pub install: String,
    /// How CI persists `.gate/ledger.jsonl` (`cache` or `git-ref`).
    #[serde(default, skip_serializing_if = "is_default_ledger_backend")]
    pub ledger_backend: LedgerBackend,
    /// Optional duration threshold (seconds): short checks sharing a runner &
    /// service profile are bin-packed into batched CI jobs to avoid runner-boot
    /// and 1-minute billing rounding overhead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_seconds: Option<u64>,
    /// Evaluate `ci.config.json` from the base branch on pull requests so PRs
    /// cannot weaken the rules judging them.
    #[serde(default, skip_serializing_if = "is_false")]
    pub base_config: bool,
    /// Optional configuration for the scheduled self-maintenance CI workflow.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maintain: Option<MaintainConfig>,
    /// The trained ranking model (`.gate/model.json`), when one is committed.
    /// Not part of the config text; its file hash is part of the policy hash.
    #[serde(skip)]
    pub model: Option<std::sync::Arc<crate::predict::Model>>,
    /// The results gate has seen (`.gate/risk.json`), which a schema-2 model
    /// reads through the evidence a decision records. Not part of the policy.
    #[serde(skip)]
    pub risk: Option<std::sync::Arc<crate::risk::RiskState>>,
}

fn default_branch() -> String {
    "main".into()
}
fn default_label() -> String {
    "ready".into()
}
fn default_install() -> String {
    "uses anunay999/gate@main".into()
}

pub const CONFIG_FILES: [&str; 2] = ["ci.config.json", "ci.config.ts"];

impl Config {
    pub fn load(path: &Path) -> Result<Config> {
        let text = if path.extension().and_then(|e| e.to_str()) == Some("ts") {
            eval_ts(path)?
        } else {
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?
        };
        Config::parse(&text).with_context(|| format!("in {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Config> {
        let cfg: Config = serde_json::from_str(text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        if self.schema != 1 {
            bail!("unsupported config schema {} (this engine reads 1)", self.schema);
        }
        for (id, c) in &self.checks {
            if c.kind == Kind::Mapped && c.entrypoints.is_empty() {
                bail!("check '{id}' is mapped but lists no entrypoints");
            }
            if c.kind == Kind::Mapped && c.project.is_empty() {
                bail!("check '{id}' is mapped but names no project");
            }
            if c.shards == 0 {
                bail!("check '{id}' has zero shards");
            }
            if !self.runners.is_empty() && !self.runners.contains_key(&c.runner) {
                bail!("check '{id}' names runner '{}', which is not in runners", c.runner);
            }
            for db in &c.databases {
                if !self.databases.contains_key(db) {
                    bail!("check '{id}' names database '{db}', which is not in databases");
                }
            }
        }
        for r in &self.rules {
            for target in &r.run {
                if target != "all" && target != "none" && !self.checks.contains_key(target) {
                    bail!("rule for {:?} names unknown check '{target}'", r.paths);
                }
            }
        }
        Ok(())
    }

    /// sha256 of the engine version, the canonical config and the model's hash
    /// if there is one. Field order is fixed by the struct and every map is
    /// sorted, so equal rules hash equal.
    pub fn policy_hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(ENGINE.as_bytes());
        h.update(b"\n");
        h.update(serde_json::to_vec(self).expect("config serializes"));
        if let Some(m) = &self.model {
            h.update(b"\nmodel ");
            h.update(m.hash.as_bytes());
        }
        format!("sha256:{:x}", h.finalize())
    }

    pub fn mode_of(&self, check: &Check) -> Mode {
        check.mode.unwrap_or(self.mode)
    }

    pub fn needs_profiles(&self) -> BTreeSet<Vec<String>> {
        self.checks
            .values()
            .map(|c| {
                let mut n = c.needs.clone();
                n.sort();
                n
            })
            .collect()
    }
}

/// `ci.config.ts` is evaluated once to JSON by bun or node; the engine itself
/// only ever sees the JSON, which is what gets hashed.
fn eval_ts(path: &Path) -> Result<String> {
    let abs = std::fs::canonicalize(path)?;
    let script = format!(
        "import(process.argv[1]).then(m => console.log(JSON.stringify(m.default ?? m)))"
    );
    for (bin, args) in [("bun", vec!["-e"]), ("node", vec!["--experimental-strip-types", "-e"])] {
        let out = std::process::Command::new(bin).args(&args).arg(&script).arg(&abs).output();
        if let Ok(out) = out {
            if out.status.success() {
                return Ok(String::from_utf8_lossy(&out.stdout).to_string());
            }
        }
    }
    bail!("could not evaluate {} with bun or node; commit ci.config.json instead", path.display())
}

pub fn globset(patterns: &[String]) -> Result<GlobSet> {
    let mut b = GlobSetBuilder::new();
    for p in patterns {
        b.add(
            GlobBuilder::new(p)
                .literal_separator(true)
                .build()
                .with_context(|| format!("bad glob '{p}'"))?,
        );
    }
    Ok(b.build()?)
}

/// Service definitions are free-form JSON. Their keys are written sorted, so
/// the policy hash does not depend on the order they were typed in.
fn sorted_services<S: serde::Serializer>(v: &BTreeMap<String, serde_json::Value>, s: S) -> Result<S::Ok, S::Error> {
    fn sort(v: &serde_json::Value) -> serde_json::Value {
        match v {
            serde_json::Value::Object(m) => {
                let mut keys: Vec<&String> = m.keys().collect();
                keys.sort();
                serde_json::Value::Object(keys.into_iter().map(|k| (k.clone(), sort(&m[k]))).collect())
            }
            serde_json::Value::Array(a) => serde_json::Value::Array(a.iter().map(sort).collect()),
            other => other.clone(),
        }
    }
    s.collect_map(v.iter().map(|(k, v)| (k, sort(v))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v05_engine_and_optional_fields_are_backwards_compatible() {
        assert_eq!(ENGINE, "gate/0.5");
        let cfg = Config::parse(r#"{"schema":1,"checks":{}}"#).unwrap();
        assert!(cfg.env_files.is_empty());
        assert!(cfg.maintain.is_none());
        let serialized = serde_json::to_string(&cfg).unwrap();
        assert!(!serialized.contains("envFiles"));
        assert!(!serialized.contains("maintain"));
    }

    #[test]
    fn maintain_config_defaults_and_env_files_parse() {
        let def = MaintainConfig::default();
        assert!(!def.enabled);
        assert_eq!(def.schedule, "0 6 * * 1");
        assert_eq!(def.window_days, 30);
        assert_eq!(def.workflow, "gate");
        assert!(def.prove_checks.is_empty());
        assert_eq!(def.prove_mutants, 20);
        assert_eq!(def.max_escapes_per_year, 0.5);
        assert_eq!(def.branch, "gate/maintain");

        let cfg = Config::parse(
            r#"{
                "schema": 1,
                "envFiles": ["docker/base.Dockerfile", ".env.ci"],
                "maintain": { "enabled": true, "proveChecks": ["api:test"] },
                "checks": {}
            }"#,
        )
        .unwrap();
        assert_eq!(cfg.env_files, vec!["docker/base.Dockerfile", ".env.ci"]);
        let m = cfg.maintain.as_ref().unwrap();
        assert!(m.enabled);
        assert_eq!(m.schedule, "0 6 * * 1");
        assert_eq!(m.window_days, 30);
        assert_eq!(m.workflow, "gate");
        assert_eq!(m.prove_checks, vec!["api:test"]);
        assert_eq!(m.prove_mutants, 20);
        assert_eq!(m.max_escapes_per_year, 0.5);
        assert_eq!(m.branch, "gate/maintain");
    }
}

