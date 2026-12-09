//! The cost report: runner minutes and dollars by workflow, job, step, event
//! and branch, from a price table with a rate and a billing unit per runner.

use crate::actions::{epoch, Job, Run};
use crate::config::Config;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

#[derive(Default, Clone, Copy)]
struct Bucket {
    jobs: u64,
    seconds: u64,
    billed_seconds: u64,
    usd: f64,
}

impl Bucket {
    fn add(&mut self, seconds: u64, billed: u64, usd: f64) {
        self.jobs += 1;
        self.seconds += seconds;
        self.billed_seconds += billed;
        self.usd += usd;
    }
}

/// (usd per minute, billing unit seconds, vcpu) for a job's runner labels.
pub fn price(cfg: &Config, labels: &[String]) -> (f64, u64, u32) {
    for r in cfg.runners.values() {
        if labels.iter().any(|l| *l == r.label) {
            return (r.usd_per_minute, r.billing_unit_seconds.max(1), r.vcpu);
        }
    }
    // An unknown label is priced as the cheapest runner, and reported.
    cfg.runners
        .values()
        .min_by(|a, b| a.usd_per_minute.total_cmp(&b.usd_per_minute))
        .map(|r| (r.usd_per_minute, r.billing_unit_seconds.max(1), r.vcpu))
        .unwrap_or((0.0, 60, 2))
}

pub fn billed(cfg: &Config, job: &Job) -> (u64, u64, f64) {
    let secs = job.seconds();
    let (rate, unit, _) = price(cfg, &job.labels);
    let billed = if secs == 0 { 0 } else { secs.div_ceil(unit) * unit };
    (secs, billed, billed as f64 / 60.0 * rate)
}

/// Strip a matrix suffix and a reusable-workflow prefix so shards group.
pub fn job_family(name: &str) -> String {
    let base = name.rsplit(" / ").next().unwrap_or(name);
    match base.rfind(" (") {
        Some(i) if base.ends_with(')') => base[..i].to_string(),
        _ => base.to_string(),
    }
}

fn table(title: &str, rows: &BTreeMap<String, Bucket>, total_usd: f64, limit: usize, out: &mut String) {
    let mut v: Vec<(&String, &Bucket)> = rows.iter().collect();
    v.sort_by(|a, b| b.1.usd.total_cmp(&a.1.usd).then(a.0.cmp(b.0)));
    let _ = writeln!(out, "\n### {title}\n\n| {title} | Jobs | Used min | Billed min | USD | Share |\n| --- | ---: | ---: | ---: | ---: | ---: |");
    for (name, b) in v.into_iter().take(limit) {
        let share = if total_usd > 0.0 { b.usd / total_usd * 100.0 } else { 0.0 };
        let _ = writeln!(out, "| {name} | {} | {} | {} | {:.2} | {share:.1}% |", b.jobs, b.seconds / 60, b.billed_seconds / 60, b.usd);
    }
}

pub fn report(cfg: &Config, runs: &[Run], jobs: &[Job]) -> String {
    let run_by_id: HashMap<u64, &Run> = runs.iter().map(|r| (r.id, r)).collect();
    let mut total = Bucket::default();
    let (mut by_workflow, mut by_job, mut by_event, mut by_branch, mut by_step, mut by_runner) =
        (BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    let mut short = Bucket::default();
    let mut unknown_labels: BTreeMap<String, u64> = BTreeMap::new();
    // (workflow, job, sha) -> billed usd of each successful run of it.
    let mut same_commit: HashMap<(String, String, String), Vec<f64>> = HashMap::new();
    let mut release = Bucket::default();
    let (mut first, mut last) = (i64::MAX, 0i64);

    for job in jobs {
        let Some(run) = run_by_id.get(&job.run_id) else { continue };
        let (secs, billed_s, usd) = billed(cfg, job);
        if secs == 0 {
            continue;
        }
        if let Some(t) = epoch(&run.created_at) {
            first = first.min(t);
            last = last.max(t);
        }
        let workflow = run.name.clone().unwrap_or_default();
        let (_, unit, _) = price(cfg, &job.labels);
        if !cfg.runners.values().any(|r| job.labels.contains(&r.label)) {
            *unknown_labels.entry(job.labels.join(",")).or_default() += 1;
        }
        total.add(secs, billed_s, usd);
        by_workflow.entry(workflow.clone()).or_insert_with(Bucket::default).add(secs, billed_s, usd);
        by_job.entry(format!("{workflow} · {}", job_family(&job.name))).or_insert_with(Bucket::default).add(secs, billed_s, usd);
        by_event.entry(run.event.clone()).or_insert_with(Bucket::default).add(secs, billed_s, usd);
        by_runner.entry(job.labels.join(",")).or_insert_with(Bucket::default).add(secs, billed_s, usd);
        let is_release = run.event == "pull_request" && run.pull_requests.iter().any(|p| cfg.release_branches.contains(&p.base));
        let branch = if is_release {
            "release pull request".to_string()
        } else if run.event == "pull_request" {
            "pull request".to_string()
        } else {
            run.head_branch.clone().unwrap_or_default()
        };
        by_branch.entry(branch).or_insert_with(Bucket::default).add(secs, billed_s, usd);
        if is_release {
            release.add(secs, billed_s, usd);
        }
        if secs < unit {
            short.add(secs, billed_s, usd);
        }
        if job.conclusion.as_deref() == Some("success") {
            same_commit.entry((workflow.clone(), job.name.clone(), job.head_sha.clone())).or_default().push(usd);
        }
        let rate = usd / (billed_s.max(1) as f64);
        for st in &job.steps {
            if let (Some(a), Some(b)) = (st.started_at.as_deref().and_then(epoch), st.completed_at.as_deref().and_then(epoch)) {
                let s = (b - a).max(0) as u64;
                by_step.entry(format!("{} · {}", job_family(&job.name), st.name)).or_insert_with(Bucket::default).add(s, s, s as f64 * rate);
            }
        }
    }
    let mut dup = Bucket::default();
    for costs in same_commit.values().filter(|c| c.len() > 1) {
        let keep = costs.iter().cloned().fold(0.0, f64::max);
        dup.jobs += costs.len() as u64 - 1;
        dup.usd += costs.iter().sum::<f64>() - keep;
    }
    let days = if last > first { (last - first) as f64 / 86400.0 } else { 0.0 };
    let mut out = String::new();
    let _ = writeln!(out, "# CI cost report\n");
    let _ = writeln!(
        out,
        "{} jobs over {:.1} days: {} runner minutes used, {} billed, ${:.2} (${:.0} a 30-day month at this rate).",
        total.jobs,
        days,
        total.seconds / 60,
        total.billed_seconds / 60,
        total.usd,
        if days > 0.0 { total.usd / days * 30.0 } else { 0.0 }
    );
    let _ = writeln!(out, "\n## Waste the engine removes\n");
    let _ = writeln!(out, "| Finding | Jobs | USD |\n| --- | ---: | ---: |");
    let _ = writeln!(out, "| Same job passed more than once on the same commit | {} | {:.2} |", dup.jobs, dup.usd);
    let _ = writeln!(out, "| Jobs on release pull requests (commits already tested on main) | {} | {:.2} |", release.jobs, release.usd);
    let _ = writeln!(out, "| Jobs shorter than their billing unit (billed {} min for {} min of work) | {} | {:.2} |", short.billed_seconds / 60, short.seconds / 60, short.jobs, short.usd);
    let _ = writeln!(out, "\n## Where the money goes");
    table("Workflow", &by_workflow, total.usd, 15, &mut out);
    table("Event", &by_event, total.usd, 10, &mut out);
    table("Branch", &by_branch, total.usd, 6, &mut out);
    table("Runner", &by_runner, total.usd, 10, &mut out);
    table("Job", &by_job, total.usd, 30, &mut out);
    table("Step", &by_step, total.usd, 25, &mut out);
    if !unknown_labels.is_empty() {
        let _ = writeln!(out, "\nRunner labels missing from the price table, priced at the cheapest rate: {}.", unknown_labels.iter().map(|(l, n)| format!("`{l}` ({n} jobs)")).collect::<Vec<_>>().join(", "));
    }
    out
}
