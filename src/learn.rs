//! `gate learn`: turn measured outcomes into the next, safer or cheaper config.
//!
//! The loop is evidence in, proposal out. Nothing here changes what a commit
//! must run on its own: a promotion to enforce is written to the config only
//! with `--apply`, and the config is reviewed like any other change. What does
//! update without review is advisory state (durations, failure rates), which
//! can reorder and size work but never remove it.

use crate::actions::epoch;
use crate::config::{Config, Kind, Mode};
use crate::record::Hist;
use crate::replay::{anytime_upper_bound, bernoulli_ecusum, Miss, Report, SliceMiss};
use anyhow::{Context, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Minimum own failures required before Empirical Bayes pooling across same-kind
/// sibling checks can contribute borrowed zero-miss evidence.
const MIN_OWN_FOR_POOLING: u64 = 25;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Action {
    /// Enough failures with no miss: the check may start skipping.
    Promote,
    /// A miss on an enforced check: back to running always.
    Demote,
    /// Not enough evidence yet, or a miss to fix first.
    Hold,
    /// The recorded duration moved away from the config's estimate.
    Estimate,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PromotePolicy {
    /// Promote after a fixed number of non-flaky failures with zero misses.
    Fixed(u64),
    /// Promote once the anytime-valid upper bound on miss rate guarantees fewer
    /// than `max_escapes_per_year` expected escapes/year, with at least
    /// `min_failures` own failures and zero misses.
    RiskBudget {
        max_escapes_per_year: f64,
        min_failures: u64,
    },
}

#[derive(Debug, Clone)]
pub struct PlanOptions {
    pub policy: PromotePolicy,
    /// Enable conservative Empirical Bayes Beta-Binomial pooling across sibling
    /// checks of the same `Kind` when every sibling has zero misses.
    pub pool_by_kind: bool,
    /// Family-wise significance level (Bonferroni-adjusted across checks).
    pub alpha: f64,
}

impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            policy: PromotePolicy::Fixed(300),
            pool_by_kind: false,
            alpha: 0.05,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Step {
    pub check: String,
    pub action: Action,
    pub why: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimate_seconds: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Plan {
    pub policy: String,
    pub window: [String; 2],
    pub promote_after: u64,
    pub steps: Vec<Step>,
    pub notes: Vec<String>,
    #[serde(skip)]
    pub history: BTreeMap<String, Hist>,
}

fn kind_index(kind: Kind) -> usize {
    match kind {
        Kind::Project => 0,
        Kind::Mapped => 1,
        Kind::Always => 2,
    }
}

fn kind_label(kind: Kind) -> &'static str {
    match kind {
        Kind::Project => "project",
        Kind::Mapped => "mapped",
        Kind::Always => "always",
    }
}

/// Duration of the replay window in years (falls back to 1.0 when timestamps are
/// missing or degenerate).
fn window_years(first_run: &str, last_run: &str) -> f64 {
    const SECS_PER_YEAR: f64 = 365.25 * 86_400.0;
    match (epoch(first_run), epoch(last_run)) {
        (Some(a), Some(b)) if b > a => ((b - a) as f64 / SECS_PER_YEAR).max(1.0 / 365.25),
        _ => 1.0,
    }
}

/// Build a deterministic Bernoulli stream of length `total.min(10_000)` with
/// `hits` evenly spaced `true` entries matching the observed event rate.
fn spread_stream(hits: usize, total: usize) -> Vec<bool> {
    if total == 0 {
        return Vec::new();
    }
    const MAX_LEN: usize = 10_000;
    let (h, n) = if total > MAX_LEN {
        let scaled = ((hits as f64 / total as f64) * MAX_LEN as f64).round() as usize;
        (scaled.min(MAX_LEN), MAX_LEN)
    } else {
        (hits.min(total), total)
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(((i + 1) * h) / n > (i * h) / n);
    }
    out
}

pub fn plan(cfg: &Config, report: &Report, promote_after: u64) -> Plan {
    plan_with_options(
        cfg,
        report,
        &PlanOptions {
            policy: PromotePolicy::Fixed(promote_after),
            pool_by_kind: false,
            alpha: 0.05,
        },
    )
}

pub fn plan_with_options(cfg: &Config, report: &Report, opts: &PlanOptions) -> Plan {
    let mut steps = Vec::new();
    let alpha = opts.alpha.clamp(1e-12, 0.5);
    let alpha_adj = (alpha / cfg.checks.len().max(1) as f64).clamp(1e-12, 0.5);
    let years = window_years(&report.first_run, &report.last_run);

    let mut slice_misses_by_check: BTreeMap<&str, Vec<&SliceMiss>> = BTreeMap::new();
    for m in &report.slice_misses {
        slice_misses_by_check.entry(m.check.as_str()).or_default().push(m);
    }
    let mut unexplained_by_check: BTreeMap<&str, Vec<&Miss>> = BTreeMap::new();
    for m in &report.unexplained {
        unexplained_by_check.entry(m.check.as_str()).or_default().push(m);
    }

    // Sibling statistics by check Kind for Empirical Bayes Beta-Binomial pooling.
    let mut kind_zero_misses = [true; 3];
    let mut kind_total_failures = [0u64; 3];
    let mut kind_count = [0usize; 3];
    for (id, check) in &cfg.checks {
        let ki = kind_index(check.kind);
        let stats = report.checks.get(id).cloned().unwrap_or_default();
        let sm_count = slice_misses_by_check.get(id.as_str()).map_or(0, Vec::len);
        kind_count[ki] += 1;
        kind_total_failures[ki] = kind_total_failures[ki].saturating_add(stats.failures);
        if stats.misses > 0 || sm_count > 0 {
            kind_zero_misses[ki] = false;
        }
    }

    for (id, check) in &cfg.checks {
        let stats = report.checks.get(id).cloned().unwrap_or_default();
        let mode = cfg.mode_of(check);
        let slice_misses = slice_misses_by_check.get(id.as_str()).map(Vec::as_slice).unwrap_or(&[]);
        let unexplained = unexplained_by_check.get(id.as_str()).map(Vec::as_slice).unwrap_or(&[]);
        let slice_miss_count = slice_misses.len() as u64;

        if stats.misses > 0 || slice_miss_count > 0 {
            let check_files: Vec<&str> = report
                .misses
                .iter()
                .chain(&report.main_misses)
                .filter(|m| &m.check == id)
                .flat_map(|m| m.changed.iter().map(String::as_str))
                .take(5)
                .collect();
            let slice_failing: Vec<&str> = slice_misses
                .iter()
                .flat_map(|m| m.failing.iter().map(String::as_str))
                .take(5)
                .collect();
            let slice_changed: Vec<&str> = slice_misses
                .iter()
                .flat_map(|m| m.changed.iter().map(String::as_str))
                .take(5)
                .collect();

            let why = if stats.misses > 0 && slice_miss_count == 0 {
                format!(
                    "{} of {} failures were on commits the decision skipped (changed: {}). Add a rule, input or edge that covers them",
                    stats.misses,
                    stats.failures,
                    check_files.join(", ")
                )
            } else if stats.misses == 0 {
                format!(
                    "{slice_miss_count} failure(s) occurred in test files skipped by the selected slice (missed tests: {}; changed: {}). Declare undeclared reads, dynamic imports, or widen inputs",
                    slice_failing.join(", "),
                    slice_changed.join(", ")
                )
            } else {
                format!(
                    "{} of {} failures were on commits the decision skipped (changed: {}) and {slice_miss_count} slice miss(es) skipped failing tests ({}; changed: {}). Add a rule, input or edge that covers them",
                    stats.misses,
                    stats.failures,
                    check_files.join(", "),
                    slice_failing.join(", "),
                    slice_changed.join(", ")
                )
            };
            steps.push(Step {
                check: id.clone(),
                action: if mode == Mode::Enforce { Action::Demote } else { Action::Hold },
                why,
                estimate_seconds: None,
            });
        } else if mode == Mode::Shadow && !unexplained.is_empty() {
            let files: Vec<&str> = unexplained
                .iter()
                .flat_map(|m| m.changed.iter().map(String::as_str))
                .take(5)
                .collect();
            let changed_suffix = if files.is_empty() {
                String::new()
            } else {
                format!(" (changed: {})", files.join(", "))
            };
            steps.push(Step {
                check: id.clone(),
                action: Action::Hold,
                why: format!(
                    "{} unexplained skipped failure(s){changed_suffix}: investigate unexplained failures before promotion (may be an undeclared input rather than flake)",
                    unexplained.len()
                ),
                estimate_seconds: None,
            });
        } else if mode == Mode::Shadow {
            let ki = kind_index(check.kind);
            let borrowed = if opts.pool_by_kind
                && kind_zero_misses[ki]
                && stats.failures >= MIN_OWN_FOR_POOLING
                && kind_count[ki] > 1
            {
                let sibling_failures = kind_total_failures[ki].saturating_sub(stats.failures);
                // Conservative Empirical Bayes Beta(1, n_own + 0.5 * n_siblings) pooling.
                (sibling_failures as f64 * 0.5).floor() as u64
            } else {
                0
            };
            let effective_n = stats.failures.saturating_add(borrowed);
            let bound = anytime_upper_bound(0, effective_n, alpha_adj);
            let bound_pct = bound * 100.0;

            match opts.policy {
                PromotePolicy::Fixed(promote_after) => {
                    if effective_n >= promote_after {
                        let why = if borrowed > 0 {
                            format!(
                                "{} own failures (+{borrowed} pooled from {} siblings), 0 misses: miss rate below {bound_pct:.2}% at {:.0}% family-wise confidence",
                                stats.failures,
                                kind_label(check.kind),
                                (1.0 - alpha) * 100.0
                            )
                        } else {
                            format!(
                                "{} failures, 0 misses: miss rate below {bound_pct:.2}% at {:.0}% family-wise confidence",
                                stats.failures,
                                (1.0 - alpha) * 100.0
                            )
                        };
                        steps.push(Step {
                            check: id.clone(),
                            action: Action::Promote,
                            why,
                            estimate_seconds: None,
                        });
                    } else {
                        steps.push(Step {
                            check: id.clone(),
                            action: Action::Hold,
                            why: format!("{effective_n} of the {promote_after} failures needed, 0 misses so far"),
                            estimate_seconds: None,
                        });
                    }
                }
                PromotePolicy::RiskBudget { max_escapes_per_year, min_failures } => {
                    let annual_failures = (stats.failures as f64 / years).max(1.0);
                    let p0 = (max_escapes_per_year / annual_failures).clamp(0.005, 0.15);
                    if stats.failures >= min_failures && bound <= p0 {
                        let pool_note = if borrowed > 0 {
                            format!(" (+{borrowed} pooled from {} siblings)", kind_label(check.kind))
                        } else {
                            String::new()
                        };
                        steps.push(Step {
                            check: id.clone(),
                            action: Action::Promote,
                            why: format!(
                                "{} failures{pool_note}, 0 misses: anytime miss rate bound {bound_pct:.2}% <= risk budget {:.2}% ({max_escapes_per_year:.2} escapes/yr at {:.1} failures/yr)",
                                stats.failures,
                                p0 * 100.0,
                                annual_failures
                            ),
                            estimate_seconds: None,
                        });
                    } else if stats.failures < min_failures {
                        steps.push(Step {
                            check: id.clone(),
                            action: Action::Hold,
                            why: format!(
                                "{} of the {min_failures} minimum failures needed for risk budget (0 misses so far)",
                                stats.failures
                            ),
                            estimate_seconds: None,
                        });
                    } else {
                        steps.push(Step {
                            check: id.clone(),
                            action: Action::Hold,
                            why: format!(
                                "{} failures, 0 misses: anytime miss rate bound {bound_pct:.2}% still exceeds risk budget {:.2}%",
                                stats.failures,
                                p0 * 100.0
                            ),
                            estimate_seconds: None,
                        });
                    }
                }
            }
        }

        if let Some(h) = report.history.get(id).filter(|h| h.p50_seconds > 0) {
            let (new, old) = (h.p50_seconds, check.estimate_seconds.max(1));
            if new.abs_diff(old) * 4 > old {
                steps.push(Step {
                    check: id.clone(),
                    action: Action::Estimate,
                    why: format!("median run is {new}s, the config says {old}s"),
                    estimate_seconds: Some(new),
                });
            }
        }
    }

    let mut notes = Vec::new();
    let top = |m: &BTreeMap<String, u64>| {
        let mut v: Vec<(&String, &u64)> = m.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        v.into_iter().take(5).map(|(k, n)| format!("{k} ({n})")).collect::<Vec<_>>().join(", ")
    };
    let (reads, imports): (BTreeMap<String, u64>, BTreeMap<String, u64>) = report
        .fallbacks
        .iter()
        .map(|(k, v)| (k.clone(), *v))
        .partition(|(k, _)| k.ends_with(" UNDECLARED_READ"));
    if !imports.is_empty() {
        notes.push(format!(
            "Import-map fallbacks widened these checks to their whole project: {}. Declare the import in `dynamicImports` or `generated` to narrow them",
            top(&imports)
        ));
    }
    if !reads.is_empty() {
        notes.push(format!(
            "Tests that read files they do not declare ran on every change to their project: {}. `gate diagnose` names each file and the `reads` entry that narrows it",
            top(&reads)
        ));
    }
    if !report.unmapped_failing_jobs.is_empty() {
        notes.push(format!(
            "Failing CI jobs no check claims: {}. Name them in a check's `ciJobs`, or in `ciIgnoreJobs`",
            top(&report.unmapped_failing_jobs)
        ));
    }
    let decisions = (report.pr_commits + report.main_commits + report.release_commits).max(1);
    for (code, hint) in [
        ("run UNCLAIMED_FILE", "Add a rule for the paths"),
        ("run GLOBAL_INVALIDATOR", "Check that each global invalidator really affects every check"),
    ] {
        let n = report.reasons.get(code).copied().unwrap_or(0) / cfg.checks.len().max(1) as u64;
        if n * 20 > decisions {
            notes.push(format!(
                "About {n} of {decisions} decisions ran everything because of {}. {hint}",
                code.trim_start_matches("run ")
            ));
        }
    }

    // e-CUSUM change-point drift detection on fallback and unexplained rates.
    let n_decisions = (report.pr_commits + report.main_commits + report.release_commits)
        .max(report.checks.values().map(|c| c.commits).max().unwrap_or(0));
    let total_fallbacks: u64 = report.fallbacks.values().sum();
    if n_decisions > 0 && total_fallbacks > 0 {
        let fb_stream = spread_stream(total_fallbacks.min(n_decisions) as usize, n_decisions as usize);
        if let Some((idx, peak)) = bernoulli_ecusum(&fb_stream, 0.02, 0.10, 20.0) {
            notes.push(format!(
                "DRIFT: fallback rate exceeded baseline ({total_fallbacks} fallbacks across {n_decisions} decisions; e-CUSUM triggered at step {idx}, peak e={peak:.1}). Audit dynamic imports and undeclared reads"
            ));
        }
    }
    let unexp_count = report.unexplained.len() as u64;
    if unexp_count > 0 {
        let total_fail_events = (report.failures + report.main_failures + unexp_count)
            .max(report.checks.values().map(|c| c.failures).sum::<u64>() + unexp_count);
        let unexp_stream = spread_stream(unexp_count as usize, total_fail_events.max(unexp_count) as usize);
        if let Some((idx, peak)) = bernoulli_ecusum(&unexp_stream, 0.01, 0.08, 20.0) {
            notes.push(format!(
                "DRIFT: unexplained skipped-failure rate exceeded baseline ({unexp_count} unexplained across {total_fail_events} failure events; e-CUSUM triggered at step {idx}, peak e={peak:.1}). Investigate missing inputs or cross-project edges"
            ));
        }
    }

    let promote_after = match opts.policy {
        PromotePolicy::Fixed(n) => n,
        PromotePolicy::RiskBudget { min_failures, .. } => min_failures,
    };
    Plan {
        policy: report.policy.clone(),
        window: [report.first_run.clone(), report.last_run.clone()],
        promote_after,
        steps,
        notes,
        history: report.history.clone(),
    }
}

/// The config with the plan's promotions, demotions and estimates written in.
/// Key order is kept, so the diff shows only what changed.
pub fn apply(config_text: &str, plan: &Plan) -> Result<String> {
    let mut root: serde_json::Value = serde_json::from_str(config_text).context("the config is not JSON; apply the plan by hand")?;
    for step in &plan.steps {
        let Some(check) = root.get_mut("checks").and_then(|c| c.get_mut(&step.check)).and_then(|c| c.as_object_mut()) else { continue };
        match step.action {
            Action::Promote => drop(check.insert("mode".into(), "enforce".into())),
            Action::Demote => drop(check.insert("mode".into(), "shadow".into())),
            Action::Estimate => drop(check.insert("estimateSeconds".into(), step.estimate_seconds.unwrap_or(0).into())),
            Action::Hold => {}
        }
    }
    let text = serde_json::to_string_pretty(&root)? + "\n";
    Config::parse(&text)?;
    Ok(text)
}

pub fn markdown(plan: &Plan) -> String {
    let mut o = String::new();
    let _ = writeln!(o, "# What gate learned\n\nFrom CI runs {} to {}. A check is promoted after {} non-flaky failures with no miss.\n", plan.window[0], plan.window[1], plan.promote_after);
    for (action, title) in [(Action::Demote, "Demote to shadow (applied first: these skipped a real failure)"), (Action::Promote, "Promote to enforce"), (Action::Estimate, "Update duration estimates"), (Action::Hold, "Hold")] {
        let rows: Vec<&Step> = plan.steps.iter().filter(|s| s.action == action).collect();
        if rows.is_empty() {
            continue;
        }
        let _ = writeln!(o, "## {title}\n\n| Check | Why |\n| --- | --- |");
        for s in rows {
            let _ = writeln!(o, "| {} | {} |", s.check, s.why);
        }
        let _ = writeln!(o);
    }
    if !plan.notes.is_empty() {
        let _ = writeln!(o, "## Where precision is being lost\n");
        for n in &plan.notes {
            let _ = writeln!(o, "- {n}.");
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::CheckStats;

    fn parse_cfg(json: &str) -> Config {
        Config::parse(json).expect("valid config")
    }

    fn actions(plan: &Plan, check: &str) -> Vec<Action> {
        plan.steps.iter().filter(|s| s.check == check).map(|s| s.action).collect()
    }

    #[test]
    fn slice_miss_demotes_enforced_check_and_holds_shadow_check() {
        let cfg = parse_cfg(
            r#"{
              "schema": 1,
              "mode": "shadow",
              "checks": {
                "web:enforced": { "project": "web", "kind": "mapped", "entrypoints": ["apps/web/**/*.test.ts"], "command": "true", "mode": "enforce" },
                "web:shadow":   { "project": "web", "kind": "mapped", "entrypoints": ["apps/web/**/*.test.ts"], "command": "true", "mode": "shadow" }
              },
              "projects": { "web": { "root": "apps/web" } }
            }"#,
        );
        let mut r = Report::default();
        r.checks.insert("web:enforced".into(), CheckStats { failures: 50, misses: 0, ..Default::default() });
        r.checks.insert("web:shadow".into(), CheckStats { failures: 400, misses: 0, ..Default::default() });
        r.slice_misses.push(SliceMiss {
            check: "web:enforced".into(),
            failing: vec!["apps/web/cart.test.ts".into()],
            changed: vec!["apps/web/prices.json".into()],
            ..Default::default()
        });
        r.slice_misses.push(SliceMiss {
            check: "web:shadow".into(),
            failing: vec!["apps/web/auth.test.ts".into()],
            changed: vec!["apps/web/roles.yaml".into()],
            ..Default::default()
        });

        let p = plan(&cfg, &r, 300);
        assert_eq!(actions(&p, "web:enforced"), [Action::Demote]);
        let demote_step = p.steps.iter().find(|s| s.check == "web:enforced").unwrap();
        assert!(demote_step.why.contains("apps/web/cart.test.ts"), "{}", demote_step.why);
        assert!(demote_step.why.contains("apps/web/prices.json"), "{}", demote_step.why);

        assert_eq!(actions(&p, "web:shadow"), [Action::Hold]);
        let hold_step = p.steps.iter().find(|s| s.check == "web:shadow").unwrap();
        assert!(hold_step.why.contains("apps/web/auth.test.ts"), "{}", hold_step.why);
        assert!(hold_step.why.contains("apps/web/roles.yaml"), "{}", hold_step.why);
    }

    #[test]
    fn unexplained_skipped_failure_blocks_promotion() {
        let cfg = parse_cfg(
            r#"{
              "schema": 1,
              "mode": "shadow",
              "checks": {
                "api:test": { "project": "api", "command": "true" }
              },
              "projects": { "api": { "root": "apps/api" } }
            }"#,
        );
        let mut r = Report::default();
        r.checks.insert("api:test".into(), CheckStats { failures: 500, misses: 0, ..Default::default() });
        r.unexplained.push(Miss {
            check: "api:test".into(),
            changed: vec!["config/env.toml".into()],
            ..Default::default()
        });

        let p = plan(&cfg, &r, 300);
        assert_eq!(actions(&p, "api:test"), [Action::Hold]);
        let step = p.steps.iter().find(|s| s.check == "api:test").unwrap();
        assert!(step.why.contains("unexplained"), "{}", step.why);
        assert!(step.why.contains("config/env.toml"), "{}", step.why);
    }

    #[test]
    fn risk_budget_promotes_low_failure_check_without_waiting_for_300_failures() {
        let cfg = parse_cfg(
            r#"{
              "schema": 1,
              "mode": "shadow",
              "checks": {
                "billing:test": { "project": "billing", "command": "true" }
              },
              "projects": { "billing": { "root": "pkgs/billing" } }
            }"#,
        );
        // 1-year window with 30 failures => annual_failures = 30.
        // With max_escapes_per_year = 3.0 => p0 = (3.0 / 30.0) = 0.10.
        // anytime_upper_bound(0, 30, 0.05) = 1 - 0.05^(1/30) = 0.0950 <= 0.10 => Promote!
        let mut r = Report {
            first_run: "2025-01-01T00:00:00Z".into(),
            last_run: "2026-01-01T00:00:00Z".into(),
            ..Default::default()
        };
        r.checks.insert("billing:test".into(), CheckStats { failures: 30, misses: 0, ..Default::default() });

        // Fixed(300) would hold at 30 failures.
        assert_eq!(actions(&plan(&cfg, &r, 300), "billing:test"), [Action::Hold]);

        let opts = PlanOptions {
            policy: PromotePolicy::RiskBudget { max_escapes_per_year: 3.0, min_failures: 25 },
            pool_by_kind: false,
            alpha: 0.05,
        };
        let p = plan_with_options(&cfg, &r, &opts);
        assert_eq!(actions(&p, "billing:test"), [Action::Promote]);

        // Below min_failures must still hold even if bound would pass.
        let strict_min = PlanOptions {
            policy: PromotePolicy::RiskBudget { max_escapes_per_year: 5.0, min_failures: 40 },
            pool_by_kind: false,
            alpha: 0.05,
        };
        assert_eq!(actions(&plan_with_options(&cfg, &r, &strict_min), "billing:test"), [Action::Hold]);
    }

    #[test]
    fn empirical_bayes_pooling_requires_zero_sibling_misses_and_min_own_failures() {
        let cfg = parse_cfg(
            r#"{
              "schema": 1,
              "mode": "shadow",
              "checks": {
                "a:test": { "project": "a", "command": "true" },
                "b:test": { "project": "b", "command": "true" },
                "c:test": { "project": "c", "command": "true" }
              },
              "projects": {
                "a": { "root": "pkgs/a" },
                "b": { "root": "pkgs/b" },
                "c": { "root": "pkgs/c" }
              }
            }"#,
        );
        let mut r = Report {
            first_run: "2025-01-01T00:00:00Z".into(),
            last_run: "2026-01-01T00:00:00Z".into(),
            ..Default::default()
        };
        // Sibling a has 300 failures, b has 30 (above min_own=25), c has 20 (below min_own=25).
        r.checks.insert("a:test".into(), CheckStats { failures: 300, misses: 0, ..Default::default() });
        r.checks.insert("b:test".into(), CheckStats { failures: 30, misses: 0, ..Default::default() });
        r.checks.insert("c:test".into(), CheckStats { failures: 20, misses: 0, ..Default::default() });

        let opts = PlanOptions {
            policy: PromotePolicy::RiskBudget { max_escapes_per_year: 1.0, min_failures: 25 },
            pool_by_kind: true,
            alpha: 0.05,
        };
        let p = plan_with_options(&cfg, &r, &opts);
        // Without pooling, b (30 failures) has bound(0, 30, 0.05/3) = 12.8% > p0 = 3.33%.
        // With pooling, b borrows 0.5 * (300 + 20) = 160 => effective_n = 190 => bound = 2.13% <= 3.33% => Promote!
        assert_eq!(actions(&p, "b:test"), [Action::Promote], "{:#?}", p.steps);
        // c has only 20 own failures (< 25 min_own), so it MUST Hold even with pooling.
        assert_eq!(actions(&p, "c:test"), [Action::Hold], "{:#?}", p.steps);

        // If ANY sibling of the same kind has a miss, pooling is disabled for all siblings!
        r.checks.get_mut("a:test").unwrap().misses = 1;
        r.misses.push(Miss { check: "a:test".into(), changed: vec!["pkgs/a/x.ts".into()], ..Default::default() });
        let p_after_miss = plan_with_options(&cfg, &r, &opts);
        assert_eq!(actions(&p_after_miss, "b:test"), [Action::Hold], "{:#?}", p_after_miss.steps);
    }

    #[test]
    fn ecusum_drift_emits_drift_note_on_elevated_fallbacks_or_unexplained() {
        let cfg = parse_cfg(
            r#"{
              "schema": 1,
              "mode": "shadow",
              "checks": { "web:test": { "project": "web", "command": "true" } },
              "projects": { "web": { "root": "apps/web" } }
            }"#,
        );
        // Low fallback rate (1/100 = 1% < baseline 2%) => no DRIFT note.
        let mut quiet = Report { pr_commits: 100, ..Default::default() };
        quiet.fallbacks.insert("web:test UNDECLARED_READ".into(), 1);
        let p_quiet = plan(&cfg, &quiet, 300);
        assert!(!p_quiet.notes.iter().any(|n| n.starts_with("DRIFT")), "{:?}", p_quiet.notes);

        // High fallback rate (25/100 = 25%) => triggers DRIFT note.
        let mut loud_fb = Report { pr_commits: 100, ..Default::default() };
        loud_fb.fallbacks.insert("web:test UNDECLARED_READ".into(), 25);
        let p_fb = plan(&cfg, &loud_fb, 300);
        assert!(p_fb.notes.iter().any(|n| n.starts_with("DRIFT") && n.contains("fallback")), "{:?}", p_fb.notes);

        // Elevated unexplained skipped-failure rate (5 of 40) => triggers DRIFT note.
        let mut loud_unexp = Report { failures: 35, ..Default::default() };
        for i in 0..5 {
            loud_unexp.unexplained.push(Miss { check: "web:test".into(), sha: format!("sha{i}"), ..Default::default() });
        }
        let p_unexp = plan(&cfg, &loud_unexp, 300);
        assert!(p_unexp.notes.iter().any(|n| n.starts_with("DRIFT") && n.contains("unexplained")), "{:?}", p_unexp.notes);
    }
}

