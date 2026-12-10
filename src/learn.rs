//! `gate learn`: turn measured outcomes into the next, safer or cheaper config.
//!
//! The loop is evidence in, proposal out. Nothing here changes what a commit
//! must run on its own: a promotion to enforce is written to the config only
//! with `--apply`, and the config is reviewed like any other change. What does
//! update without review is advisory state (durations, failure rates), which
//! can reorder and size work but never remove it.

use crate::config::{Config, Mode};
use crate::record::Hist;
use crate::replay::{upper_bound, Report};
use anyhow::{Context, Result};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Write as _;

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

pub fn plan(cfg: &Config, report: &Report, promote_after: u64) -> Plan {
    let mut steps = Vec::new();
    for (id, check) in &cfg.checks {
        let stats = report.checks.get(id).cloned().unwrap_or_default();
        let mode = cfg.mode_of(check);
        let bound = upper_bound(stats.misses, stats.failures) * 100.0;
        if stats.misses > 0 {
            let files: Vec<&str> = report.misses.iter().chain(&report.main_misses).filter(|m| &m.check == id).flat_map(|m| m.changed.iter().map(String::as_str)).take(5).collect();
            let why = format!("{} of {} failures were on commits the decision skipped (changed: {}). Add a rule, input or edge that covers them", stats.misses, stats.failures, files.join(", "));
            steps.push(Step { check: id.clone(), action: if mode == Mode::Enforce { Action::Demote } else { Action::Hold }, why, estimate_seconds: None });
        } else if mode == Mode::Shadow && stats.failures >= promote_after {
            steps.push(Step { check: id.clone(), action: Action::Promote, why: format!("{} failures, 0 misses: miss rate below {bound:.2}% at 95% confidence", stats.failures), estimate_seconds: None });
        } else if mode == Mode::Shadow {
            steps.push(Step { check: id.clone(), action: Action::Hold, why: format!("{} of the {promote_after} failures needed, 0 misses so far", stats.failures), estimate_seconds: None });
        }
        if let Some(h) = report.history.get(id).filter(|h| h.p50_seconds > 0) {
            let (new, old) = (h.p50_seconds, check.estimate_seconds.max(1));
            if new.abs_diff(old) * 4 > old {
                steps.push(Step { check: id.clone(), action: Action::Estimate, why: format!("median run is {new}s, the config says {old}s"), estimate_seconds: Some(new) });
            }
        }
    }
    let mut notes = Vec::new();
    let top = |m: &BTreeMap<String, u64>| {
        let mut v: Vec<(&String, &u64)> = m.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        v.into_iter().take(5).map(|(k, n)| format!("{k} ({n})")).collect::<Vec<_>>().join(", ")
    };
    let (reads, imports): (BTreeMap<String, u64>, BTreeMap<String, u64>) = report.fallbacks.iter().map(|(k, v)| (k.clone(), *v)).partition(|(k, _)| k.ends_with(" UNDECLARED_READ"));
    if !imports.is_empty() {
        notes.push(format!("Import-map fallbacks widened these checks to their whole project: {}. Declare the import in `dynamicImports` or `generated` to narrow them", top(&imports)));
    }
    if !reads.is_empty() {
        notes.push(format!("Tests that read files they do not declare ran on every change to their project: {}. `gate diagnose` names each file and the `reads` entry that narrows it", top(&reads)));
    }
    if !report.unmapped_failing_jobs.is_empty() {
        notes.push(format!("Failing CI jobs no check claims: {}. Name them in a check's `ciJobs`, or in `ciIgnoreJobs`", top(&report.unmapped_failing_jobs)));
    }
    let decisions = (report.pr_commits + report.main_commits + report.release_commits).max(1);
    for (code, hint) in [("run UNCLAIMED_FILE", "Add a rule for the paths"), ("run GLOBAL_INVALIDATOR", "Check that each global invalidator really affects every check")] {
        let n = report.reasons.get(code).copied().unwrap_or(0) / cfg.checks.len().max(1) as u64;
        if n * 20 > decisions {
            notes.push(format!("About {n} of {decisions} decisions ran everything because of {}. {hint}", code.trim_start_matches("run ")));
        }
    }
    Plan { policy: report.policy.clone(), window: [report.first_run.clone(), report.last_run.clone()], promote_after, steps, notes, history: report.history.clone() }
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
