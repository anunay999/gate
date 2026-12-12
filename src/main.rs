use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use gate::config::{Config, Tier, CONFIG_FILES};
use gate::record::{describe, Layer, Record, Style};
use gate::{actions, cost, generate, git::Repo, ledger::Ledger, replay, shard};
use std::collections::{BTreeMap, HashSet};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Parser)]
#[command(name = "gate", version, about = "Decides what CI must run for a commit, and why.")]
struct Cli {
    /// Repository to decide for.
    #[arg(long, global = true, default_value = ".")]
    repo: PathBuf,
    /// Config file. Defaults to ci.config.json, then ci.config.ts, in the repo.
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Model file. Defaults to .gate/model.json; the results state (risk.json) is read beside it.
    #[arg(long, global = true)]
    model: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print the short operating guide for coding agents.
    Guide,
    /// List what is broken, flaky, slow or imprecise, with evidence and a fix for each.
    Diagnose {
        /// Results of `gate run` (default .gate/results; in CI, the downloaded artifacts).
        #[arg(long)]
        results: Option<PathBuf>,
        /// Extra JUnit reports as CHECK=PATH, for runs made outside `gate run`.
        #[arg(long)]
        junit: Vec<String>,
        /// A replay report, for flaky and imprecise findings from history.
        #[arg(long)]
        report: Option<PathBuf>,
        #[arg(long)]
        json: bool,
        /// Exit 1 if any finding matches these kinds (comma-separated: broken, flaky, slow, imprecise, structure, any).
        #[arg(long, value_delimiter = ',')]
        fail_on: Vec<String>,
    },
    /// Turn a replay report into the next config: promote checks that earned
    /// it, demote any that missed, refresh durations and failure rates.
    Learn {
        /// The JSON report `gate replay --out` wrote next to its markdown.
        #[arg(long)]
        report: PathBuf,
        /// Non-flaky failures with no miss a check needs before it may skip (for --policy fixed).
        #[arg(long, default_value_t = 300)]
        promote_after: u64,
        /// Promotion policy: fixed (default) or risk-budget.
        #[arg(long, default_value = "fixed")]
        policy: String,
        /// With --policy risk-budget: maximum expected escaped failures per year.
        #[arg(long, default_value_t = 0.5)]
        max_escapes_per_year: f64,
        /// With --policy risk-budget: minimum non-flaky failures before promotion.
        #[arg(long, default_value_t = 25)]
        min_failures: u64,
        /// Pool zero-miss evidence across sibling checks of the same kind (Empirical Bayes).
        #[arg(long)]
        pool_by_kind: bool,
        /// Write promotions, demotions and estimates into ci.config.json.
        #[arg(long)]
        apply: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Train the advisory ranking and flaky models from `gate replay --export-rows`
    /// rows, report them on a time split, and write .gate/model.json.
    Train {
        /// Rows from `gate replay --export-rows`.
        #[arg(long)]
        rows: PathBuf,
        /// Where the model goes (default .gate/model.json).
        #[arg(long)]
        out: Option<PathBuf>,
        /// The held-out evaluation, as markdown (a .json copy is written beside it).
        #[arg(long)]
        report: Option<PathBuf>,
        /// Share of commits, by time, to train on before evaluating on the rest.
        #[arg(long, default_value_t = 0.6)]
        split: f64,
        /// Evaluate with features `gate decide` cannot supply yet (time since the last failure, the pull request's previous result). Implies --eval-only.
        #[arg(long)]
        dynamic: bool,
        /// Train only on deferred checks instead of every affected check.
        #[arg(long)]
        deferred_only: bool,
        #[arg(long, default_value_t = 200)]
        trees: usize,
        #[arg(long, default_value_t = 3)]
        depth: usize,
        /// Evaluate only; do not write the model.
        #[arg(long)]
        eval_only: bool,
        /// 2 (default): the evidence ranker with evidence features and the
        /// expected-cost rule. 1: the failure ranker with static features.
        #[arg(long, default_value_t = 2)]
        schema: u32,
        /// Schema 2: train on transitions instead of failures.
        #[arg(long)]
        transition_label: bool,
        /// Schema 2: days of history before the held-out period to train on (0: all).
        #[arg(long, default_value_t = 30)]
        window_days: i64,
        /// Schema 2: minimum positive training labels required before expanding the window (0: disable).
        #[arg(long, default_value_t = 20)]
        min_positives: usize,
        /// Schema 2: maximum days adaptive window expansion may reach.
        #[arg(long, default_value_t = 90)]
        max_window_days: i64,
        /// Schema 2: exponential recency decay half-life in days (<= 0: disable decay).
        #[arg(long, default_value_t = 14.0)]
        half_life_days: f64,
        /// Schema 2: days of trailing label-lag purge before the held-out split (0: none).
        #[arg(long, default_value_t = 0)]
        label_lag_days: i64,
        /// Schema 2: share of negative rows kept (weighted back up).
        #[arg(long, default_value_t = 1.0)]
        neg_rate: f64,
        /// Schema 2: features to leave out, comma-separated.
        #[arg(long, value_delimiter = ',')]
        drop: Vec<String>,
        /// Schema 2: also report ablations (label, window, sampling, feature groups).
        #[arg(long)]
        ablations: bool,
        /// Schema 2: write the model the evaluation measured (trained before the
        /// held-out period) instead of the one fitted on the latest window, to
        /// replay it on a period it never saw (`gate replay --holdout-from`).
        #[arg(long)]
        measured_model: bool,
        /// Schema 2, evaluation only: count every CI result, not only those a gate decision ran.
        #[arg(long)]
        all_results: bool,
        /// Schema 2: train on every affected check, not only the deferred candidates.
        #[arg(long)]
        all_checks: bool,
        #[arg(long, default_value_t = 0.1)]
        learning_rate: f64,
        #[arg(long, default_value_t = 2.0)]
        min_child_weight: f64,
    },
    /// Write a starter ci.config.json from the repo's workspaces and scripts.
    Init {
        /// Overwrite an existing ci.config.json.
        #[arg(long)]
        force: bool,
        /// Keep the config and add checks for scripts and projects it does not cover yet.
        #[arg(long)]
        update: bool,
        /// Print the starter config JSON to stdout without writing any files.
        #[arg(long)]
        stdout: bool,
    },
    /// Decide what runs for a change and write the decision record.
    Decide {
        #[arg(long)]
        base: Option<String>,
        /// A commit, or WORKTREE for uncommitted changes.
        #[arg(long)]
        head: Option<String>,
        /// local, push, ready, main, release, or auto (from the GitHub event).
        #[arg(long, default_value = "auto")]
        tier: String,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Print the record as JSON instead of the summary.
        #[arg(long)]
        json: bool,
        /// Write job matrices to $GITHUB_OUTPUT (and summary to $GITHUB_STEP_SUMMARY).
        #[arg(long)]
        github: bool,
        /// Load ci.config.json from the base commit so a PR cannot weaken its own policy.
        #[arg(long)]
        base_config: bool,
        /// Recompute a record from its inputs and compare byte for byte.
        #[arg(long)]
        replay: Option<PathBuf>,
        /// Say why one check ran or was skipped.
        #[arg(long)]
        explain: Option<String>,
    },
    /// Run locally what CI will run for the current diff.
    Check {
        /// Decide from uncommitted changes too.
        #[arg(long)]
        changed: bool,
        #[arg(long, default_value = "ready")]
        tier: String,
        #[arg(long)]
        base: Option<String>,
        /// Print the commands without running them.
        #[arg(long)]
        dry_run: bool,
        /// Number of checks to run in parallel locally.
        #[arg(short = 'j', long, default_value_t = 1)]
        jobs: usize,
    },
    /// Run one check (or a batch of checks) of a decision record (used by the generated workflow).
    Run {
        #[arg(long)]
        record: PathBuf,
        #[arg(long)]
        check: Option<String>,
        /// Comma-separated check IDs to run sequentially in one job.
        #[arg(long)]
        batch: Option<String>,
        /// "2/3" for the second of three shards.
        #[arg(long, default_value = "1/1")]
        shard: String,
    },
    /// The gate: pass only when the record matches the head and all it requires passed.
    Verify {
        #[arg(long)]
        artifacts: PathBuf,
        #[arg(long)]
        head: String,
        /// Required check name; limits the gate to the checks it covers.
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        write_ledger: bool,
        #[arg(long)]
        no_fail: bool,
        /// Append the decision summary card to $GITHUB_STEP_SUMMARY when set.
        #[arg(long)]
        summary: bool,
    },
    /// Write .github/workflows/gate.yml from the config, or check it for drift.
    Generate {
        #[arg(long)]
        check: bool,
        /// Also generate or check .github/workflows/gate-maintain.yml.
        #[arg(long)]
        maintain: bool,
    },
    /// Install the pre-push hook (or Claude Code Stop hook with --claude) that runs the local tier.
    Hook {
        #[arg(long)]
        uninstall: bool,
        /// Install or uninstall the Claude Code Stop hook at .claude/hooks/gate-check.sh.
        #[arg(long)]
        claude: bool,
    },
    /// Time-based shards.
    Shard {
        #[command(subcommand)]
        cmd: ShardCmd,
    },
    /// Inspect, compact, sync, or add to the ledger of (check, input hash) that passed.
    Ledger {
        #[command(subcommand)]
        cmd: LedgerCmd,
    },
    /// Fetch GitHub Actions history (resumable; token from GH_TOKEN or GITHUB_TOKEN, else anonymous).
    Fetch {
        /// owner/name
        #[arg(long)]
        github_repo: String,
        /// Only this workflow's runs, all with their jobs: a file name (ci.yml), id or name.
        #[arg(long)]
        workflow: Option<String>,
        /// YYYY-MM-DD or YYYY-MM-DDTHH:MM:SSZ.
        #[arg(long)]
        since: String,
        /// Defaults to now.
        #[arg(long)]
        until: Option<String>,
        #[arg(long, default_value_t = 24)]
        window_hours: i64,
        /// Without --workflow: workflows (by name) whose jobs to fetch too.
        #[arg(long = "jobs-for")]
        jobs_for: Vec<String>,
        /// Also download the logs of jobs with this name (a glob; repeatable) and
        /// write per-test-file timings and outcomes to tests.jsonl.
        #[arg(long = "logs-for")]
        logs_for: Vec<String>,
        /// With --logs-for: every failed job, and all jobs of one run in N of the rest.
        #[arg(long, default_value_t = 1)]
        logs_sample: u64,
        /// With --logs-for: downloads at once.
        #[arg(long, default_value_t = 3)]
        logs_parallel: usize,
        /// With --logs-for: skip fetching runs and jobs, read the logs only.
        #[arg(long)]
        logs_only: bool,
        #[arg(long)]
        out: PathBuf,
    },
    /// Score a replay report against targets, or compare two reports.
    Score {
        /// The JSON report `gate replay --out` wrote.
        report: Option<PathBuf>,
        /// Print the delta per metric between two reports: OLD NEW.
        #[arg(long, num_args = 2, value_names = ["OLD", "NEW"])]
        compare: Option<Vec<PathBuf>>,
        /// A JSON file overriding some or all default targets.
        #[arg(long)]
        targets: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Attribute runner minutes and dollars from fetched history.
    Cost {
        #[arg(long)]
        history: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Replay the engine over fetched history and report misses and savings.
    Replay {
        #[arg(long)]
        history: PathBuf,
        #[arg(long, default_value = "CI")]
        workflow: String,
        /// Write every decision record here.
        #[arg(long)]
        records: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        threads: Option<usize>,
        /// Keep every failing commit and one pull request in N of the rest: a fast, close estimate.
        #[arg(long)]
        sample: Option<u64>,
        /// Also write one training row per (commit, check) to this JSONL file, for `gate train`.
        #[arg(long)]
        export_rows: Option<PathBuf>,
        /// Also report the push tier and cost from this unix time on (e.g. a model's held-out period).
        #[arg(long)]
        holdout_from: Option<i64>,
    },
    /// Replay every record in a directory and require byte-identical output.
    Records {
        dir: PathBuf,
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Show the file -> test map of a mapped check: what it reaches and what it cannot resolve.
    Map {
        check: String,
        #[arg(long)]
        rev: Option<String>,
        /// Print every file the tests reach.
        #[arg(long)]
        files: bool,
    },
    /// Print the project graph, or compare affected projects with Turborepo.
    Graph {
        #[arg(long)]
        rev: Option<String>,
        /// Compare with `turbo query affected` between this base and --rev.
        #[arg(long)]
        verify_turbo: Option<String>,
    },
    /// Actively prove selection soundness for a check via deterministic mutation testing.
    Prove {
        check: String,
        #[arg(long, alias = "mutate", default_value_t = 20)]
        max_mutants: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
        #[arg(long)]
        json: bool,
    },
    /// Trace runtime file reads of a check to suggest `reads` entries for ci.config.json.
    Trace {
        check: String,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum ShardCmd {
    /// Fold JUnit reports into .gate/timings.json.
    Record {
        #[arg(long)]
        suite: String,
        junit: Vec<PathBuf>,
    },
    /// Print the files of one shard, one per line (or all shards as JSON).
    Plan {
        #[arg(long)]
        suite: String,
        #[arg(long)]
        total: usize,
        /// 1-based shard to print. Omit for the whole plan as JSON.
        #[arg(long)]
        index: Option<usize>,
        /// Ordering strategy: variance (default) or alpha (plain LPT + alphabetical).
        #[arg(long, default_value = "variance")]
        sort: String,
        /// Test files; read from stdin when omitted.
        files: Vec<String>,
    },
    /// Propose a shard count for a check from its observed runs: per-file rows
    /// from `gate fetch --logs-for` when there are any, else its job steps.
    Advise {
        /// The history directory `gate fetch` wrote.
        #[arg(long)]
        history: PathBuf,
        /// Check ID(s) to advise; omit to advise every check in the config.
        #[arg(long)]
        check: Vec<String>,
        /// Seconds a run should take at p90.
        #[arg(long, default_value_t = 180)]
        target: u64,
        #[arg(long, default_value_t = 6)]
        max: usize,
        /// Write proposed shard counts to ci.config.json and regenerate workflows.
        #[arg(long)]
        apply: bool,
    },
    /// Write a pytest-split durations file from the timings.
    Pytest {
        #[arg(long)]
        suite: String,
        #[arg(long, default_value = ".test_durations")]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum LedgerCmd {
    Has { check: String, hash: String },
    Add { check: String, hash: String },
    Count,
    /// Deduplicate and optionally prune ledger entries older than `--max-age-days`.
    Compact {
        #[arg(long)]
        max_age_days: Option<u64>,
    },
    /// Sync `.gate/ledger.jsonl` with an orphan git ref (`refs/gate/ledger`).
    SyncRef {
        #[arg(long, default_value = "refs/gate/ledger")]
        git_ref: String,
        #[arg(long)]
        pull: bool,
        #[arg(long)]
        push: bool,
    },
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("gate: {e:#}");
        std::process::exit(2);
    }
}

/// The config, with `.gate/model.json` attached when it is there.
fn load_config(cli: &Cli) -> Result<Config> {
    let mut cfg = load_config_text(cli)?;
    let path = cli.model.clone().unwrap_or_else(|| gate_dir(cli).join(gate::predict::MODEL_FILE));
    cfg.model = gate::predict::load_optional_file(&path).map(std::sync::Arc::new);
    if cfg.model.as_ref().is_some_and(|m| m.schema == 2) {
        cfg.risk = gate::risk::load_optional(&path.with_file_name(gate::risk::RISK_FILE)).map(std::sync::Arc::new);
    }
    Ok(cfg)
}

fn load_config_text(cli: &Cli) -> Result<Config> {
    if let Some(p) = &cli.config {
        return Config::load(p);
    }
    for name in CONFIG_FILES {
        let p = cli.repo.join(name);
        if p.exists() {
            return Config::load(&p);
        }
    }
    bail!("no ci.config.json or ci.config.ts in {}; pass --config", cli.repo.display())
}

fn gate_dir(cli: &Cli) -> PathBuf {
    cli.repo.join(".gate")
}

/// Tier, base and head from the GitHub event, for `--tier auto`.
fn from_github(cfg: &Config) -> Result<(Tier, String, String, String)> {
    let event = std::env::var("GITHUB_EVENT_NAME").context("--tier auto needs GITHUB_EVENT_NAME; pass --tier, --base and --head outside GitHub Actions")?;
    let payload: serde_json::Value = std::env::var("GITHUB_EVENT_PATH")
        .ok()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let s = |v: &serde_json::Value| v.as_str().unwrap_or("").to_string();
    Ok(match event.as_str() {
        "pull_request" | "pull_request_target" => {
            let pr = &payload["pull_request"];
            if std::env::var_os("GATE_PULL").is_none() {
                let pull_num = pr["number"]
                    .as_u64()
                    .or_else(|| payload["number"].as_u64())
                    .map(|n| n.to_string())
                    .or_else(|| pr["number"].as_str().filter(|v| !v.is_empty()).map(str::to_string));
                if let Some(num) = pull_num {
                    std::env::set_var("GATE_PULL", num);
                }
            }
            let labelled = pr["labels"].as_array().is_some_and(|l| l.iter().any(|x| x["name"].as_str() == Some(cfg.ready_label.as_str())));
            let tier = if cfg.release_branches.contains(&s(&pr["base"]["ref"])) {
                Tier::Release
            } else if pr["draft"].as_bool() == Some(true) && !labelled {
                Tier::Push
            } else {
                // Fail open to Ready when `draft` is false, absent, or labelled ready.
                Tier::Ready
            };
            (tier, s(&pr["base"]["sha"]), s(&pr["head"]["sha"]), event)
        }
        "merge_group" => {
            let mg = &payload["merge_group"];
            let base_ref = s(&mg["base_ref"]);
            let branch = base_ref.strip_prefix("refs/heads/").unwrap_or(&base_ref);
            let tier = if !branch.is_empty() && cfg.release_branches.iter().any(|b| b == branch) {
                Tier::Release
            } else {
                Tier::Ready
            };
            (tier, s(&mg["base_sha"]), s(&mg["head_sha"]), event)
        }
        _ => {
            let head = std::env::var("GITHUB_SHA").ok().filter(|v| !v.is_empty()).unwrap_or_else(|| "HEAD".into());
            let before = s(&payload["before"]);
            let base = if !before.is_empty() && !before.bytes().all(|b| b == b'0') {
                before
            } else {
                format!("{head}^")
            };
            let payload_ref = s(&payload["ref"]);
            let ref_name = if !payload_ref.is_empty() {
                payload_ref.strip_prefix("refs/heads/").unwrap_or(&payload_ref).to_string()
            } else {
                std::env::var("GITHUB_REF_NAME").unwrap_or_default()
            };
            let tier = if !ref_name.is_empty() && cfg.release_branches.iter().any(|b| b == &ref_name) {
                Tier::Release
            } else {
                Tier::Main
            };
            (tier, base, head, event)
        }
    })
}

fn find_record(artifacts: &Path) -> Option<PathBuf> {
    [artifacts.join("gate-decision/decision.json"), artifacts.join("decision.json")].into_iter().find(|p| p.exists())
}

fn sanitize_slug(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect()
}

fn result_path(dir: &Path, check: &str, shard: &str) -> PathBuf {
    let slug = sanitize_slug(&format!("{check}-{shard}"));
    dir.join(format!("{slug}.json"))
}

fn ledger_hash_for(item: &gate::record::RunItem) -> Option<&str> {
    if item.files.is_some() {
        item.slice_hash.as_deref()
    } else {
        Some(item.slice_hash.as_deref().unwrap_or(item.hash.as_str()))
    }
}

fn append_github_summary(record: &Record) -> Result<()> {
    if let Ok(path) = std::env::var("GITHUB_STEP_SUMMARY") {
        if !path.is_empty() {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .with_context(|| format!("opening GITHUB_STEP_SUMMARY at {path}"))?;
            f.write_all(record.github_summary().as_bytes())?;
        }
    }
    Ok(())
}

fn parse_batch_checks(batch: &str) -> Result<Vec<String>> {
    let trimmed = batch.trim();
    if trimmed.starts_with('[') {
        let items: Vec<String> = serde_json::from_str(trimmed).context("parsing --batch JSON array")?;
        return Ok(items.into_iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect());
    }
    Ok(trimmed.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
}

fn sh(repo: &Path, command: &str, env: &[(&str, String)]) -> Result<i32> {
    let mut c = Command::new("sh");
    c.arg("-c").arg(command).current_dir(repo);
    for (k, v) in env {
        c.env(k, v);
    }
    Ok(c.status().with_context(|| format!("running `{command}`"))?.code().unwrap_or(1))
}

fn real_main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.cmd {
        Cmd::Diagnose { results, junit, report, json, fail_on } => {
            let parsed_fail_on: Vec<gate::diagnose::FailOn> = fail_on
                .iter()
                .map(|s| gate::diagnose::FailOn::parse(s))
                .collect::<Result<Vec<_>>>()?;
            let cfg = load_config(&cli)?;
            let dir = results.clone().unwrap_or_else(|| gate_dir(&cli).join("results"));
            let mut found: Vec<gate::diagnose::RunResult> = Vec::new();
            let mut stack = vec![dir];
            while let Some(d) = stack.pop() {
                let mut entries: Vec<PathBuf> = std::fs::read_dir(&d).into_iter().flatten().flatten().map(|e| e.path()).collect();
                entries.sort();
                for p in entries {
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.extension().is_some_and(|e| e == "json") {
                        if let Ok(r) = serde_json::from_str::<gate::diagnose::RunResult>(&std::fs::read_to_string(&p)?) {
                            found.extend((!r.check.is_empty()).then_some(r));
                        }
                    }
                }
            }
            for spec in junit {
                let (check, path) = spec.split_once('=').context("--junit is CHECK=PATH")?;
                let mut cases = Vec::new();
                for f in gate::diagnose::junit_files(&cli.repo, &[path.to_string()]) {
                    cases.extend(gate::diagnose::junit_cases(&std::fs::read_to_string(&f)?)?);
                }
                let passed = !cases.iter().any(|c| c.outcome == gate::diagnose::Outcome::Failed);
                found.push(gate::diagnose::RunResult { check: check.to_string(), shard: "1/1".into(), passed, cases, ..Default::default() });
            }
            let timings = shard::Timings::load(&gate_dir(&cli).join("timings.json"))?;
            let history = gate::load_history(&gate_dir(&cli).join("history.json"))?;
            let report: Option<replay::Report> = match report {
                Some(p) => Some(serde_json::from_str(&std::fs::read_to_string(p)?)?),
                None => None,
            };
            let (missing, repo_extra) = match Repo::open(&cli.repo) {
                Ok(r) => {
                    let cache_path = r.dir().join(".gate/parse-cache.json");
                    let shared = gate::imports::SharedParseCache::open_shared(&r, &cache_path);
                    let missing = gate::init::missing(&r, &cfg).unwrap_or_default();
                    let extra = gate::diagnose::repo_findings(&r, &cfg, "HEAD", Some(Arc::clone(&shared))).unwrap_or_default();
                    let _ = shared.save_shared(&r, &cache_path);
                    (missing, extra)
                }
                Err(_) => (Vec::new(), Vec::new()),
            };
            let mut findings = gate::diagnose::diagnose(&gate::diagnose::Inputs { cfg: &cfg, results: &found, timings: &timings, history: &history, report: report.as_ref(), missing: &missing });
            findings.extend(repo_extra);
            findings.sort_by_key(|f| f.kind);
            if *json {
                println!("{}", serde_json::to_string_pretty(&findings)?);
            } else {
                print!("{}", gate::diagnose::text(&findings));
            }
            if gate::diagnose::should_fail(&findings, &parsed_fail_on) {
                std::process::exit(1);
            }
            Ok(())
        }
        Cmd::Guide => {
            print!("{}", include_str!("../docs/AGENTS.md"));
            Ok(())
        }
        Cmd::Learn { report, promote_after, policy, max_escapes_per_year, min_failures, pool_by_kind, apply, out } => {
            let cfg = load_config(&cli)?;
            let report: replay::Report = serde_json::from_str(&std::fs::read_to_string(report)?)?;
            let promote_policy = match policy.as_str() {
                "fixed" => gate::learn::PromotePolicy::Fixed(*promote_after),
                "risk-budget" => gate::learn::PromotePolicy::RiskBudget {
                    max_escapes_per_year: *max_escapes_per_year,
                    min_failures: *min_failures,
                },
                other => bail!("unknown --policy '{other}' (expected 'fixed' or 'risk-budget')"),
            };
            let opts = gate::learn::PlanOptions {
                policy: promote_policy,
                pool_by_kind: *pool_by_kind,
                ..Default::default()
            };
            let plan = gate::learn::plan_with_options(&cfg, &report, &opts);
            let dir = gate_dir(&cli);
            std::fs::create_dir_all(&dir)?;
            // Advisory state: it sizes and orders work, and every decision records what it used.
            std::fs::write(dir.join("history.json"), serde_json::to_string_pretty(&plan.history)? + "\n")?;
            let mut applied = false;
            if *apply {
                let path = cli.repo.join("ci.config.json");
                let before = std::fs::read_to_string(&path).context("--apply edits ci.config.json")?;
                let after = gate::learn::apply(&before, &plan)?;
                applied = after != before;
                if applied {
                    std::fs::write(&path, &after)?;
                    let cfg = Config::parse(&after)?;
                    std::fs::write(cli.repo.join(generate::WORKFLOW_PATH), generate::workflow(&cfg))?;
                }
            }
            let mut entry = serde_json::to_value(&plan)?;
            entry["applied"] = applied.into();
            let mut journal = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("journal.jsonl"))?;
            std::io::Write::write_all(&mut journal, (serde_json::to_string(&entry)? + "\n").as_bytes())?;
            let md = gate::learn::markdown(&plan);
            match out {
                Some(p) => std::fs::write(p, &md)?,
                None => print!("{md}"),
            }
            let count = |a| plan.steps.iter().filter(|s| s.action == a).count();
            eprintln!(
                "gate: {} to promote, {} to demote, {} estimates, {} held · history and journal updated in .gate/{}",
                count(gate::learn::Action::Promote),
                count(gate::learn::Action::Demote),
                count(gate::learn::Action::Estimate),
                count(gate::learn::Action::Hold),
                if applied { " · ci.config.json rewritten: open a pull request" } else if *apply { " · nothing to change" } else { " · rerun with --apply to write the config" }
            );
            Ok(())
        }
        Cmd::Train { rows, out, report, split, dynamic, deferred_only, trees, depth, eval_only, schema, transition_label, window_days, min_positives, max_window_days, half_life_days, label_lag_days, neg_rate, drop, ablations, all_checks, all_results, learning_rate, min_child_weight, measured_model } if *schema == 2 => {
            let rows = gate::train::read_rows(rows)?;
            let opts = gate::train::Options2 {
                split: *split,
                params: gate::predict::Params { trees: *trees, depth: *depth, learning_rate: *learning_rate, min_child_weight: *min_child_weight, ..Default::default() },
                transitions: *transition_label,
                window_days: (*window_days > 0).then_some(*window_days),
                min_positives: *min_positives,
                max_window_days: *max_window_days,
                recency_half_life_days: (*half_life_days > 0.0).then_some(*half_life_days),
                label_lag_days: *label_lag_days,
                neg_rate: *neg_rate,
                drop: drop.clone(),
                ablations: *ablations,
                all_results: *all_results,
                deferred_only: !*all_checks,
            };
            let _ = (dynamic, deferred_only);
            let (shipped, measured, eval, state) = gate::train::run2(rows, &opts)?;
            let model = if *measured_model { measured } else { shipped };
            let md = gate::train::markdown2(&eval);
            match report {
                Some(p) => {
                    std::fs::write(p, &md)?;
                    std::fs::write(p.with_extension("json"), serde_json::to_string_pretty(&eval)? + "\n")?;
                }
                None => print!("{md}"),
            }
            if !*eval_only && !*all_results {
                let path = out.clone().or_else(|| cli.model.clone()).unwrap_or_else(|| gate_dir(&cli).join(gate::predict::MODEL_FILE));
                if let Some(dir) = path.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                let text = model.to_json();
                std::fs::write(&path, &text)?;
                let risk = path.with_file_name(gate::risk::RISK_FILE);
                std::fs::write(&risk, serde_json::to_string(&state)? + "\n")?;
                let hash = gate::predict::Model::parse(text.as_bytes())?.hash;
                eprintln!("gate: wrote {} ({hash}) and {}; commit the model: decisions name it and its hash is part of the policy", path.display(), risk.display());
            }
            Ok(())
        }
        Cmd::Train { rows, out, report, split, dynamic, deferred_only, trees, depth, eval_only, .. } => {
            let rows = gate::train::read_rows(rows)?;
            let opts = gate::train::Options {
                split: *split,
                params: gate::predict::Params { trees: *trees, depth: *depth, ..Default::default() },
                dynamic: *dynamic,
                all_checks: !*deferred_only,
            };
            let (model, eval) = gate::train::run(rows, &opts)?;
            let md = gate::train::markdown(&eval);
            match report {
                Some(p) => {
                    std::fs::write(p, &md)?;
                    std::fs::write(p.with_extension("json"), serde_json::to_string_pretty(&eval)? + "\n")?;
                }
                None => print!("{md}"),
            }
            // A dynamic model would be served without its dynamic features: report it, never ship it.
            if *dynamic && !*eval_only {
                eprintln!("gate: --dynamic models are for evaluation only (decide cannot supply those features yet); not writing a model");
            }
            if !*eval_only && !*dynamic {
                let path = out.clone().unwrap_or_else(|| gate_dir(&cli).join(gate::predict::MODEL_FILE));
                if let Some(dir) = path.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                let text = model.to_json();
                std::fs::write(&path, &text)?;
                let hash = gate::predict::Model::parse(text.as_bytes())?.hash;
                eprintln!("gate: wrote {} ({hash}); commit it: decisions name it and its hash is part of the policy", path.display());
            }
            Ok(())
        }
        Cmd::Init { force, update, stdout } => {
            if *stdout {
                let repo = Repo::open(&cli.repo)?;
                let text = gate::init::starter(&repo)?;
                print!("{text}");
                return Ok(());
            }
            let path = cli.repo.join("ci.config.json");
            if *update {
                let cfg = load_config(&cli)?;
                let repo = Repo::open(&cli.repo)?;
                if let Ok(tree) = repo.tree("HEAD") {
                    if let Some(warn) = gate::init::codeowners_warning(&tree, &repo) {
                        eprintln!("gate: note: {warn}");
                    }
                }
                let missing = gate::init::missing(&repo, &cfg)?;
                if missing.is_empty() {
                    println!("gate: every project script already has a check");
                    return Ok(());
                }
                let text = gate::init::add_missing(&std::fs::read_to_string(&path).context("--update edits ci.config.json")?, &missing)?;
                std::fs::write(&path, &text)?;
                std::fs::write(cli.repo.join(generate::WORKFLOW_PATH), generate::workflow(&Config::parse(&text)?))?;
                for (id, _) in &missing {
                    println!("gate: added {id}");
                }
                println!("gate: ci.config.json and the workflow are updated; open a pull request");
                return Ok(());
            }
            if path.exists() && !force {
                bail!("ci.config.json already exists; pass --force to replace it");
            }
            let text = gate::init::starter(&Repo::open(&cli.repo)?)?;
            std::fs::write(&path, &text)?;
            let cfg = Config::parse(&text)?;
            let workflow = cli.repo.join(generate::WORKFLOW_PATH);
            std::fs::create_dir_all(workflow.parent().unwrap())?;
            std::fs::write(&workflow, generate::workflow(&cfg))?;
            // .gate/ is gate's memory. The learned history and the journal are
            // committed; ledger, records and results are per machine.
            std::fs::create_dir_all(gate_dir(&cli))?;
            std::fs::write(gate_dir(&cli).join(".gitignore"), "*\n!.gitignore\n!history.json\n!journal.jsonl\n!model.json\n")?;
            println!("gate: wrote ci.config.json ({} checks, shadow mode) and {}", cfg.checks.len(), generate::WORKFLOW_PATH);
            println!("  next: gate decide --tier ready      see what a change would run, and why");
            println!("        gate check --changed          run exactly that locally");
            println!("        gate hook                     run the local tier before every push");
            println!("        gate guide                    the operating guide for coding agents");
            println!("        commit ci.config.json, the workflow and .gate/; `gate learn` promotes a check once shadow shows no misses");
            Ok(())
        }
        Cmd::Decide { base, head, tier, out, json, github, base_config, replay, explain } => {
            let head_cfg = load_config(&cli)?;
            let repo = Repo::open(&cli.repo)?;
            if let Some(path) = replay {
                let text = std::fs::read_to_string(path)?;
                let record: Record = serde_json::from_str(&text)?;
                let again = gate::replay_record(&repo, &head_cfg, &record)?.to_json();
                if again != text {
                    bail!("replay of {} differs from the record", path.display());
                }
                println!("gate: replay of {} is byte-identical", path.display());
                return Ok(());
            }
            let from_gh = tier == "auto" && base.is_none();
            let (mut resolved_tier, base_ref, head_ref, event) = if from_gh {
                from_github(&head_cfg)?
            } else {
                let t = if tier == "auto" { Tier::Ready } else { Tier::parse(tier)? };
                let h = head.clone().unwrap_or_else(|| "HEAD".into());
                let default_base = if t == Tier::Main { format!("{h}^") } else { format!("origin/{}", head_cfg.default_branch) };
                (t, base.clone().unwrap_or(default_base), h, "manual".to_string())
            };
            let head_sha = if head_ref == "WORKTREE" { head_ref } else { repo.rev_parse(&head_ref)? };
            let base_sha = repo.rev_parse(&base_ref)?;
            let is_pr = event == "pull_request" || event == "pull_request_target";
            let cfg = if *base_config || (head_cfg.base_config && is_pr) {
                let raw = repo
                    .git_bytes(&["show", &format!("{base_sha}:ci.config.json")])
                    .with_context(|| format!("--base-config: loading ci.config.json from base commit {base_sha}"))?;
                let text = String::from_utf8(raw).context("--base-config: base ci.config.json is not valid UTF-8")?;
                let mut base_cfg = Config::parse(&text).with_context(|| format!("--base-config: parsing {base_sha}:ci.config.json"))?;
                base_cfg.model = head_cfg.model.clone();
                base_cfg.risk = head_cfg.risk.clone();
                if from_gh {
                    if let Ok((base_tier, _, _, _)) = from_github(&base_cfg) {
                        resolved_tier = base_tier;
                    }
                }
                base_cfg
            } else {
                head_cfg
            };
            let ledger = Ledger::open_shared(&repo, &gate_dir(&cli).join("ledger.jsonl"))?;
            let history = gate::load_history(&gate_dir(&cli).join("history.json"))?;
            let record = gate::decide_at(&repo, &cfg, &base_sha, &head_sha, resolved_tier, &event, &ledger, &history)?;
            if let Some(out) = out {
                if let Some(dir) = out.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                std::fs::write(out, record.to_json())?;
            }
            if let Some(check) = explain {
                if let Some(r) = record.run.iter().find(|r| &r.check == check) {
                    println!("{check} runs: {}", describe(&r.reason));
                    if let Some(w) = &r.would_skip {
                        println!("  enforcing would skip it: {}", describe(w));
                    }
                    if let Some(f) = &r.files {
                        println!("  only these test files: {}", f.join(" "));
                    }
                } else if let Some(s) = record.skipped.iter().find(|s| &s.check == check) {
                    println!("{check} is skipped: {}", describe(&s.reason));
                } else {
                    bail!("no check named '{check}' in the config");
                }
                return Ok(());
            }
            if *json {
                print!("{}", record.to_json());
            } else {
                eprint!("{}", record.summary(color()));
            }
            if *github {
                write_github_output(&cfg, &record)?;
                append_github_summary(&record)?;
            }
            Ok(())
        }
        Cmd::Check { changed, tier, base, dry_run, jobs } => {
            let cfg = load_config(&cli)?;
            let repo = Repo::open(&cli.repo)?;
            let tier = Tier::parse(tier)?;
            let base = repo.rev_parse(&base.clone().unwrap_or_else(|| format!("origin/{}", cfg.default_branch)))?;
            let head = if *changed { "WORKTREE".to_string() } else { repo.rev_parse("HEAD")? };
            let mut ledger = Ledger::open_shared(&repo, &gate_dir(&cli).join("ledger.jsonl"))?;
            let history = gate::load_history(&gate_dir(&cli).join("history.json"))?;
            let record = gate::decide_at(&repo, &cfg, &base, &head, tier, "local", &ledger, &history)?;
            let st = Style(color());
            eprint!("{}", record.summary(st.0));
            if *dry_run {
                for item in &record.run {
                    let command = &cfg.checks[&item.check].command;
                    let files = item.files.clone().unwrap_or_default().join(" ");
                    println!("{command}{}", if files.is_empty() { String::new() } else { format!("  # GATE_FILES={files}") });
                }
                return Ok(());
            }
            let mut failed = Vec::new();
            let worker_count = (*jobs).max(1).min(record.run.len().max(1));
            if worker_count <= 1 || record.run.len() <= 1 {
                for item in &record.run {
                    let command = &cfg.checks[&item.check].command;
                    let files = item.files.clone().unwrap_or_default().join(" ");
                    eprintln!("  {} {}  {}", st.accent("▶"), st.bold(&item.check), st.dim(command));
                    let started = std::time::Instant::now();
                    let code = sh(&cli.repo, command, &[("GATE_FILES", files)])?;
                    let took = format!("{:.1}s", started.elapsed().as_secs_f64());
                    if code == 0 {
                        // The same inputs in CI (and sibling git worktrees) are now a ledger hit.
                        if let Some(h) = ledger_hash_for(item) {
                            ledger.add_shared(&repo, &item.check, h, "local")?;
                        }
                        eprintln!("  {} {}  {}\n", st.ok("✓"), item.check, st.dim(&format!("passed in {took}")));
                    } else {
                        eprintln!("  {} {}  {}", st.fail("✗"), st.bold(&item.check), st.fail(&format!("failed after {took}")));
                        eprintln!("      {}  {command}\n      {}  gate decide --explain {}\n", st.dim("rerun"), st.dim("why  "), item.check);
                        failed.push(item.check.clone());
                    }
                }
            } else {
                let next = AtomicUsize::new(0);
                let outcomes: Mutex<Vec<(usize, Result<i32>, f64)>> = Mutex::new(Vec::with_capacity(record.run.len()));
                let print_lock = Mutex::new(());
                std::thread::scope(|s| {
                    for _ in 0..worker_count {
                        s.spawn(|| loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            let Some(item) = record.run.get(idx) else { break };
                            let command = &cfg.checks[&item.check].command;
                            let files = item.files.clone().unwrap_or_default().join(" ");
                            {
                                let _g = print_lock.lock().unwrap();
                                eprintln!("  {} {}  {}", st.accent("▶"), st.bold(&item.check), st.dim(command));
                            }
                            let started = std::time::Instant::now();
                            let code = sh(&cli.repo, command, &[("GATE_FILES", files)]);
                            let elapsed = started.elapsed().as_secs_f64();
                            {
                                let _g = print_lock.lock().unwrap();
                                let took = format!("{elapsed:.1}s");
                                match &code {
                                    Ok(0) => eprintln!("  {} {}  {}\n", st.ok("✓"), item.check, st.dim(&format!("passed in {took}"))),
                                    Ok(_) => {
                                        eprintln!("  {} {}  {}", st.fail("✗"), st.bold(&item.check), st.fail(&format!("failed after {took}")));
                                        eprintln!("      {}  {command}\n      {}  gate decide --explain {}\n", st.dim("rerun"), st.dim("why  "), item.check);
                                    }
                                    Err(e) => eprintln!("  {} {}  {}\n", st.fail("✗"), st.bold(&item.check), st.fail(&format!("error: {e:#}"))),
                                }
                            }
                            outcomes.lock().unwrap().push((idx, code, elapsed));
                        });
                    }
                });
                let mut results = outcomes.into_inner().unwrap();
                results.sort_by_key(|(idx, _, _)| *idx);
                for (idx, code, _) in results {
                    let item = &record.run[idx];
                    match code? {
                        0 => {
                            if let Some(h) = ledger_hash_for(item) {
                                ledger.add_shared(&repo, &item.check, h, "local")?;
                            }
                        }
                        _ => failed.push(item.check.clone()),
                    }
                }
            }
            let n = record.run.len();
            let checks = if n == 1 { "check" } else { "checks" };
            if !failed.is_empty() {
                eprintln!("  {} {}\n", st.fail("✗"), st.fail(&format!("{} of {n} {checks} failed: {}", failed.len(), failed.join(", "))));
                std::process::exit(2);
            }
            let done = if n == 0 { "nothing to run".to_string() } else { format!("{n} {checks} passed") };
            eprintln!("  {} {}\n", st.ok("✓"), st.ok(&done));
            Ok(())
        }
        Cmd::Run { record, check, batch, shard: shard_arg } => {
            let cfg = load_config(&cli)?;
            let rec: Record = serde_json::from_str(&std::fs::read_to_string(record)?)?;
            let (index, total) = shard_arg.split_once('/').context("--shard is INDEX/TOTAL")?;
            let check_ids: Vec<String> = match (check.as_deref().filter(|s| !s.trim().is_empty()), batch.as_deref().filter(|s| !s.trim().is_empty())) {
                (Some(_), Some(_)) => bail!("pass either --check or --batch, not both"),
                (Some(c), None) => vec![c.to_string()],
                (None, Some(b)) => {
                    let ids = parse_batch_checks(b)?;
                    if ids.is_empty() {
                        bail!("--batch listed no checks");
                    }
                    ids
                }
                (None, None) => bail!("pass --check <id> or --batch <id1,id2,...>"),
            };
            let dir = gate_dir(&cli).join("results");
            std::fs::create_dir_all(&dir)?;
            let mut any_failed = false;
            for check_id in &check_ids {
                let item = rec.run.iter().find(|r| &r.check == check_id).with_context(|| format!("the decision record does not run '{check_id}'"))?;
                let check_cfg = cfg.checks.get(check_id).with_context(|| format!("no check named '{check_id}' in the config"))?;
                let command = &check_cfg.command;
                let files = item.files.clone().unwrap_or_default().join(" ");
                let env = [("GATE_FILES", files), ("GATE_SHARD", index.to_string()), ("GATE_SHARDS", total.to_string())];
                let started = std::time::Instant::now();
                let code = sh(&cli.repo, command, &env)?;
                // Passing tests are kept only for their time; a result stays small.
                let mut cases = Vec::new();
                for f in gate::diagnose::junit_files(&cli.repo, &check_cfg.junit) {
                    if let Ok(found) = std::fs::read_to_string(&f).map_err(anyhow::Error::from).and_then(|x| gate::diagnose::junit_cases(&x)) {
                        cases.extend(found.into_iter().filter(|c| c.outcome == gate::diagnose::Outcome::Failed || c.seconds >= 1.0));
                    }
                }
                let result = gate::diagnose::RunResult {
                    check: check_id.clone(),
                    shard: shard_arg.clone(),
                    hash: item.slice_hash.clone().unwrap_or_else(|| item.hash.clone()),
                    head: rec.inputs.head.clone(),
                    passed: code == 0,
                    seconds: started.elapsed().as_secs(),
                    why: describe(&item.reason),
                    base_reason: item.base_reason,
                    would_skip: item.would_skip.as_ref().map(|r| r.code),
                    shard_files: item.files.clone().unwrap_or_default(),
                    cases,
                };
                std::fs::write(result_path(&dir, check_id, shard_arg), serde_json::to_string(&result)? + "\n")?;
                if code != 0 {
                    any_failed = true;
                    eprintln!("gate: FAIL {check_id} shard {shard_arg} (exit {code}) · reproduce: gate check --changed · why it ran: {}", describe(&item.reason));
                    let findings = gate::diagnose::diagnose(&gate::diagnose::Inputs { cfg: &cfg, results: std::slice::from_ref(&result), timings: &shard::Timings::default(), history: &BTreeMap::new(), report: None, missing: &[] });
                    eprint!("{}", gate::diagnose::text(&findings));
                    eprintln!("gate: for the full list as JSON: gate diagnose --json");
                }
            }
            if any_failed {
                std::process::exit(1);
            }
            Ok(())
        }
        Cmd::Verify { artifacts, head, name, write_ledger, no_fail, summary } => {
            let cfg = load_config(&cli)?;
            let (problems, waiting) = verify(&cli, &cfg, artifacts, head, name.as_deref(), *write_ledger, *no_fail, *summary)?;
            if problems.is_empty() && waiting.is_empty() {
                println!("gate: {} · every required check passed or was a verified hit", name.as_deref().unwrap_or("all checks"));
                return Ok(());
            }
            for p in problems.iter().chain(&waiting) {
                eprintln!("gate: {p}");
            }
            if *no_fail {
                return Ok(());
            }
            // 3: nothing failed, the record only waits for the ready tier (a draft).
            std::process::exit(if problems.is_empty() { 3 } else { 1 });
        }
        Cmd::Generate { check, maintain } => {
            let cfg = load_config(&cli)?;
            let want = generate::workflow(&cfg);
            let path = cli.repo.join(generate::WORKFLOW_PATH);
            let with_maintain = *maintain || cfg.maintain.as_ref().is_some_and(|m| m.enabled);
            let maintain_path = cli.repo.join(generate::MAINTAIN_WORKFLOW_PATH);
            if *check {
                let have = std::fs::read_to_string(&path).unwrap_or_default();
                if have != want {
                    bail!("{} is out of date with the config; run `gate generate` and commit the result", generate::WORKFLOW_PATH);
                }
                println!("gate: {} matches the config", generate::WORKFLOW_PATH);
                if with_maintain {
                    let want_m = generate::maintain_workflow(&cfg);
                    let have_m = std::fs::read_to_string(&maintain_path).unwrap_or_default();
                    if have_m != want_m {
                        let flag = if cfg.maintain.as_ref().is_some_and(|m| m.enabled) { "" } else { " --maintain" };
                        bail!("{} is out of date with the config; run `gate generate{flag}` and commit the result", generate::MAINTAIN_WORKFLOW_PATH);
                    }
                    println!("gate: {} matches the config", generate::MAINTAIN_WORKFLOW_PATH);
                }
            } else {
                std::fs::create_dir_all(path.parent().unwrap())?;
                std::fs::write(&path, want)?;
                println!("gate: wrote {}", generate::WORKFLOW_PATH);
                if with_maintain {
                    std::fs::create_dir_all(maintain_path.parent().unwrap())?;
                    std::fs::write(&maintain_path, generate::maintain_workflow(&cfg))?;
                    println!("gate: wrote {}", generate::MAINTAIN_WORKFLOW_PATH);
                }
            }
            Ok(())
        }
        Cmd::Hook { uninstall, claude } => {
            let path = if *claude {
                cli.repo.join(".claude/hooks/gate-check.sh")
            } else {
                let repo = Repo::open(&cli.repo)?;
                let hooks = PathBuf::from(repo.git(&["rev-parse", "--git-path", "hooks"])?);
                let hooks = if hooks.is_absolute() { hooks } else { cli.repo.join(hooks) };
                hooks.join("pre-push")
            };
            if *uninstall {
                let _ = std::fs::remove_file(&path);
                println!("gate: removed {}", path.display());
                return Ok(());
            }
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let script = if *claude {
                "#!/bin/sh\n# Installed by `gate hook --claude`. Claude Code Stop hook: runs the local tier; passes land in the shared ledger.\nexec gate check --changed --tier local\n"
            } else {
                "#!/bin/sh\n# Installed by `gate hook`. Runs the local tier; passes land in the ledger.\nexec gate check --changed --tier local\n"
            };
            std::fs::write(&path, script)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))?;
            }
            println!("gate: installed {}", path.display());
            if *claude {
                println!("  register it in .claude/settings.json under hooks.Stop -> command: \".claude/hooks/gate-check.sh\"");
            }
            Ok(())
        }
        Cmd::Shard { cmd } => {
            let path = gate_dir(&cli).join("timings.json");
            let mut timings = shard::Timings::load(&path)?;
            match cmd {
                ShardCmd::Record { suite, junit } => {
                    let mut n = 0;
                    for f in junit {
                        n += timings.record_junit(suite, &std::fs::read_to_string(f)?)?;
                    }
                    timings.save(&path)?;
                    println!("gate: recorded {n} files for {suite}");
                }
                ShardCmd::Plan { suite, total, index, sort, files } => {
                    let files: Vec<String> = if files.is_empty() {
                        std::io::read_to_string(std::io::stdin())?.split_whitespace().map(str::to_string).collect()
                    } else {
                        files.clone()
                    };
                    let empty = BTreeMap::new();
                    let known = timings.suites.get(suite).unwrap_or(&empty);
                    let plan = match sort.as_str() {
                        "alpha" => shard::plan(&files, known, *total),
                        "variance" => shard::plan_variance_aware(&files, known, timings.stats.get(suite), &Default::default(), *total),
                        other => bail!("unknown --sort '{other}' (expected 'variance' or 'alpha')"),
                    };
                    match index {
                        Some(i) if *i >= 1 && *i <= plan.shards.len() => println!("{}", plan.shards[*i - 1].join("\n")),
                        Some(i) => bail!("shard {i} is outside 1..={total}"),
                        None => println!("{}", serde_json::to_string_pretty(&plan)?),
                    }
                }
                ShardCmd::Advise { history, check, target, max, apply } => {
                    let cfg = load_config(&cli)?;
                    let jobs: Vec<gate::actions::Job> = gate::actions::read_jsonl(&history.join("jobs.jsonl"))?;
                    let tests = gate::testlog::load(&history.join("tests.jsonl"))?;
                    let ids: Vec<String> = if check.is_empty() {
                        cfg.checks.keys().cloned().collect()
                    } else {
                        for id in check {
                            if !cfg.checks.contains_key(id) {
                                bail!("no check {id} in the config");
                            }
                        }
                        check.clone()
                    };
                    let mut advices = Vec::with_capacity(ids.len());
                    for id in &ids {
                        let advice = shard::advise_check(&cfg, id, &jobs, &tests, *target as f64, *max);
                        println!("{}", advice.markdown);
                        advices.push(advice);
                    }
                    if *apply {
                        let cfg_path = cli.config.clone().unwrap_or_else(|| cli.repo.join("ci.config.json"));
                        let before = std::fs::read_to_string(&cfg_path).context("--apply edits ci.config.json")?;
                        let after = shard::apply_advice(&before, &advices)?;
                        if after != before {
                            std::fs::write(&cfg_path, &after)?;
                            let updated = Config::parse(&after)?;
                            let wf_path = cli.repo.join(generate::WORKFLOW_PATH);
                            if let Some(dir) = wf_path.parent() {
                                std::fs::create_dir_all(dir)?;
                            }
                            std::fs::write(&wf_path, generate::workflow(&updated))?;
                            if updated.maintain.as_ref().is_some_and(|m| m.enabled) {
                                let m_path = cli.repo.join(generate::MAINTAIN_WORKFLOW_PATH);
                                if let Some(dir) = m_path.parent() {
                                    std::fs::create_dir_all(dir)?;
                                }
                                std::fs::write(&m_path, generate::maintain_workflow(&updated))?;
                            }
                            eprintln!("gate: updated shards in {} and regenerated workflow", cfg_path.display());
                        } else {
                            eprintln!("gate: shard advice made no changes to {}", cfg_path.display());
                        }
                    }
                }
                ShardCmd::Pytest { suite, out } => {
                    std::fs::write(out, serde_json::to_string_pretty(&timings.pytest_durations(suite))? + "\n")?;
                    println!("gate: wrote {}", out.display());
                }
            }
            Ok(())
        }
        Cmd::Ledger { cmd } => {
            let ledger_path = gate_dir(&cli).join("ledger.jsonl");
            let mut ledger = Ledger::open(&ledger_path)?;
            match cmd {
                LedgerCmd::Has { check, hash } => {
                    if !ledger.has(check, hash) {
                        std::process::exit(1);
                    }
                }
                LedgerCmd::Add { check, hash } => ledger.add(check, hash, "manual")?,
                LedgerCmd::Count => println!("{}", ledger.len()),
                LedgerCmd::Compact { max_age_days } => {
                    let kept = ledger.compact(*max_age_days)?;
                    println!("gate: compacted ledger ({kept} entries kept)");
                }
                LedgerCmd::SyncRef { git_ref, pull, push } => {
                    let repo = Repo::open(&cli.repo)?;
                    let do_pull = *pull || !*push;
                    if do_pull {
                        let mut added = 0usize;
                        if repo.git(&["fetch", "--no-tags", "origin", git_ref]).is_ok() {
                            added += ledger.load_git_ref(&repo, "FETCH_HEAD")?;
                        }
                        added += ledger.load_git_ref(&repo, git_ref)?;
                        ledger.save_to(&ledger_path)?;
                        println!("gate: pulled {git_ref} ({added} new entries, {} total)", ledger.len());
                    }
                    if *push {
                        let has_origin = repo.git(&["remote", "get-url", "origin"]).is_ok();
                        let mut last_err = None;
                        for attempt in 0..3 {
                            if has_origin && repo.git(&["fetch", "--no-tags", "origin", &format!("+{git_ref}:{git_ref}")]).is_ok() {
                                let _ = ledger.load_git_ref(&repo, git_ref);
                            }
                            let commit = ledger.save_git_ref(&repo, git_ref)?;
                            if !has_origin {
                                println!("gate: saved ledger to {git_ref} ({commit}, {} entries)", ledger.len());
                                last_err = None;
                                break;
                            }
                            match repo.git(&["push", "origin", &format!("{git_ref}:{git_ref}")]) {
                                Ok(_) => {
                                    println!("gate: pushed ledger to {git_ref} ({commit}, {} entries)", ledger.len());
                                    last_err = None;
                                    break;
                                }
                                Err(e) => {
                                    last_err = Some(e);
                                    if attempt < 2 {
                                        std::thread::sleep(std::time::Duration::from_millis(200 * (attempt as u64 + 1)));
                                    }
                                }
                            }
                        }
                        if let Some(e) = last_err {
                            return Err(e).with_context(|| format!("pushing ledger ref {git_ref}"));
                        }
                    }
                }
            }
            Ok(())
        }
        Cmd::Fetch { github_repo, workflow, since, until, window_hours, jobs_for, logs_for, logs_sample, logs_parallel, logs_only, out } => {
            let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
            let token = env("GH_TOKEN").or_else(|| env("GITHUB_TOKEN"));
            if token.is_none() {
                eprintln!("gate: no GH_TOKEN or GITHUB_TOKEN; fetching anonymously (60 requests an hour, resumable)");
            }
            let api = actions::Api { base: env("GITHUB_API_URL").unwrap_or_else(|| "https://api.github.com".into()), token };
            if !*logs_only {
                actions::fetch(&api, github_repo, workflow.as_deref(), since, until.as_deref(), *window_hours, jobs_for, out)?;
            }
            if !logs_for.is_empty() {
                actions::fetch_logs(&api, github_repo, out, logs_for, *logs_sample, *logs_parallel)?;
            }
            Ok(())
        }
        Cmd::Score { report, compare, targets, json } => {
            let read = |p: &PathBuf| -> Result<replay::Report> { serde_json::from_str(&std::fs::read_to_string(p)?).with_context(|| format!("reading {}", p.display())) };
            let targets: gate::score::Targets = match targets {
                Some(p) => serde_json::from_str(&std::fs::read_to_string(p)?).context("reading --targets")?,
                None => Default::default(),
            };
            let failed = if let Some([old, new]) = compare.as_deref() {
                let rows = gate::score::compare(&read(old)?, &read(new)?, &targets);
                if *json {
                    println!("{}", serde_json::to_string_pretty(&rows)?);
                } else {
                    print!("{}", gate::score::compare_table(&rows));
                }
                rows.iter().any(|r| r.regression)
            } else {
                let path = report.as_ref().context("pass a report, or --compare OLD NEW")?;
                let card = gate::score::score(&read(path)?, &targets);
                if *json {
                    println!("{}", serde_json::to_string_pretty(&card)?);
                } else {
                    print!("{}", gate::score::table(&card));
                }
                card.guardrail_failed
            };
            if failed {
                std::process::exit(1);
            }
            Ok(())
        }
        Cmd::Cost { history, out } => {
            let cfg = load_config(&cli)?;
            let runs: Vec<actions::Run> = actions::read_jsonl(&history.join("runs.jsonl"))?;
            let jobs: Vec<actions::Job> = actions::read_jsonl(&history.join("jobs.jsonl"))?;
            let text = cost::report(&cfg, &runs, &jobs);
            match out {
                Some(p) => std::fs::write(p, &text)?,
                None => print!("{text}"),
            }
            Ok(())
        }
        Cmd::Replay { history, workflow, records, out, limit, threads, sample, export_rows, holdout_from } => {
            let cfg = load_config(&cli)?;
            let runs: Vec<actions::Run> = actions::read_jsonl(&history.join("runs.jsonl"))?;
            let jobs: Vec<actions::Job> = actions::read_jsonl(&history.join("jobs.jsonl"))?;
            let opts = replay::Options {
                workflow: workflow.clone(),
                records_dir: records.clone(),
                threads: threads.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)),
                limit: *limit,
                sample: *sample,
                export_rows: export_rows.clone(),
                tests: gate::testlog::load(&history.join("tests.jsonl"))?,
                holdout_from: *holdout_from,
            };
            let report = replay::run(&cli.repo, &cfg, &runs, &jobs, &opts)?;
            let md = replay::markdown(&report);
            match out {
                Some(p) => {
                    std::fs::write(p, &md)?;
                    std::fs::write(p.with_extension("json"), serde_json::to_string_pretty(&report)? + "\n")?;
                }
                None => print!("{md}"),
            }
            Ok(())
        }
        Cmd::Records { dir, limit } => {
            let cfg = load_config(&cli)?;
            let mut cfg_enforced = cfg.clone();
            cfg_enforced.mode = gate::config::Mode::Enforce;
            cfg_enforced.checks.values_mut().for_each(|c| c.mode = None);
            // Validate repository upfront before spawning worker threads.
            let root_repo = Repo::open(&cli.repo)?;
            let cache_path = root_repo.dir().join(".gate/parse-cache.json");
            let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
            paths.sort();
            if let Some(n) = limit {
                paths.truncate(*n);
            }
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(paths.len().max(1));
            let shared = gate::imports::SharedParseCache::open_shared(&root_repo, &cache_path);
            let cfg_policy = cfg.policy_hash();
            let next = AtomicUsize::new(0);
            let same = AtomicUsize::new(0);
            let different: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let repo = match Repo::open(&cli.repo) {
                            Ok(r) => r,
                            Err(e) => {
                                different.lock().unwrap().push((usize::MAX, format!("opening repo: {e:#}")));
                                return;
                            }
                        };
                        let mut engine = gate::engine::Engine::with_shared_cache(Arc::clone(&shared));
                        engine.lenient = true;
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            let Some(p) = paths.get(idx) else { break };
                            let res = (|| -> Result<bool> {
                                let text = std::fs::read_to_string(p)?;
                                let record: Record = serde_json::from_str(&text)?;
                                // Replay records were decided with every check enforced.
                                let policy = if record.policy == cfg_policy { &cfg } else { &cfg_enforced };
                                let again = gate::replay_record_with_engine(&mut engine, &repo, policy, &record)?;
                                Ok(again.to_json() == text)
                            })();
                            match res {
                                Ok(true) => {
                                    same.fetch_add(1, Ordering::Relaxed);
                                }
                                Ok(false) => {
                                    different.lock().unwrap().push((idx, p.display().to_string()));
                                }
                                Err(e) => {
                                    different.lock().unwrap().push((idx, format!("{}: {e:#}", p.display())));
                                }
                            }
                        }
                    });
                }
            });
            let _ = shared.save_shared(&root_repo, &cache_path);
            let same = same.load(Ordering::Relaxed);
            let mut different = different.into_inner().unwrap();
            different.sort_by_key(|(idx, _)| *idx);
            println!("gate: {same} of {} records replayed byte-identical", paths.len());
            if !different.is_empty() {
                for (_, d) in different.iter().take(20) {
                    eprintln!("gate: differs: {d}");
                }
                std::process::exit(1);
            }
            Ok(())
        }
        Cmd::Map { check, rev, files } => {
            let cfg = load_config(&cli)?;
            let repo = Repo::open(&cli.repo)?;
            let tree = repo.tree(rev.as_deref().unwrap_or("HEAD"))?;
            let graph = gate::graph::Graph::build(&repo, &tree, &cfg)?;
            let c = cfg.checks.get(check).with_context(|| format!("no check named '{check}'"))?;
            let entry = gate::config::globset(&c.entrypoints)?;
            let entrypoints: Vec<String> = tree.files.keys().filter(|p| entry.is_match(p.as_str())).cloned().collect();
            let opts = gate::imports::MapOptions::for_check(&cfg, c)?;
            let map = gate::imports::Importer::new().map(&repo, &tree, &graph, &opts, &entrypoints)?;
            println!("{} entrypoints reach {} files and {} whole packages", entrypoints.len(), map.files.len(), map.packages.len());
            println!("packages: {}", map.packages.iter().cloned().collect::<Vec<_>>().join(", "));
            println!("unresolved imports ({}):", map.unresolved.len());
            map.unresolved.iter().for_each(|u| println!("  {u}"));
            println!("files with a dynamic import ({}):", map.dynamic.len());
            map.dynamic.iter().for_each(|u| println!("  {u}"));
            println!("files that read files no `reads` entry names ({}); the tests reaching them always run:", map.undeclared_reads.len());
            for u in &map.undeclared_reads {
                println!("  {u} ({} tests)", map.entrypoints_reaching(&entrypoints, &[u.clone()].into()).len());
            }
            if *files {
                map.files.iter().for_each(|f| println!("{f}"));
            }
            Ok(())
        }
        Cmd::Graph { rev, verify_turbo } => {
            let cfg = load_config(&cli)?;
            let repo = Repo::open(&cli.repo)?;
            let rev = rev.clone().unwrap_or_else(|| "HEAD".into());
            let tree = repo.tree(&rev)?;
            let graph = gate::graph::Graph::build(&repo, &tree, &cfg)?;
            if let Some(base) = verify_turbo {
                let ours: std::collections::BTreeSet<String> = {
                    let changed = repo.diff(base, &rev)?;
                    let direct: std::collections::BTreeSet<String> = changed.iter().filter_map(|c| graph.owner(&c.path).map(str::to_string)).collect();
                    graph.projects.keys().filter(|p| graph.closure(p).iter().any(|d| direct.contains(d))).cloned().collect()
                };
                let Some(theirs) = gate::graph::turbo_affected(&repo, base, &rev) else { bail!("turbo is not installed here") };
                let missing: Vec<&String> = theirs.iter().filter(|t| graph.projects.contains_key(*t) && !ours.contains(*t)).collect();
                println!("gate: {} affected here, {} per turbo, {} turbo-only: {:?}", ours.len(), theirs.len(), missing.len(), missing);
                if !missing.is_empty() {
                    std::process::exit(1);
                }
                return Ok(());
            }
            for p in graph.projects.values() {
                println!("{} ({}) -> {}", p.name, p.root, p.deps.iter().cloned().collect::<Vec<_>>().join(", "));
            }
            Ok(())
        }
        Cmd::Prove { check, max_mutants, seed, json } => {
            let cfg = load_config(&cli)?;
            let opts = gate::prove::ProveOptions {
                check: check.clone(),
                max_mutants: *max_mutants,
                seed: *seed,
            };
            let report = gate::prove::prove(&cli.repo, &cfg, &opts)?;
            if *json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", gate::prove::markdown(&report));
            }
            if !report.escaped.is_empty() {
                std::process::exit(1);
            }
            Ok(())
        }
        Cmd::Trace { check, json } => {
            let cfg = load_config(&cli)?;
            let report = gate::trace::trace_check(&cli.repo, &cfg, check)?;
            if *json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", gate::trace::markdown(&report));
            }
            Ok(())
        }
    }
}

const MAX_GITHUB_MATRIX: usize = 256;

fn format_batch_name(checks: &[String]) -> String {
    if checks.len() <= 4 {
        format!("batch: {}", checks.join(", "))
    } else {
        format!("batch: {}, +{} more", checks[..3].join(", "), checks.len() - 3)
    }
}

fn make_single_entry(check: &str, shard_idx: u32, shards_total: u32, label: &str) -> serde_json::Value {
    let name = if shards_total > 1 { format!("{check} ({shard_idx}/{shards_total})") } else { check.to_string() };
    let slug = sanitize_slug(&format!("{check}-{shard_idx}"));
    serde_json::json!({
        "check": check,
        "name": name,
        "shard": format!("{shard_idx}/{shards_total}"),
        "runs_on": label,
        "slug": slug,
    })
}

fn make_batch_entry(checks: &[String], shard: &str, label: &str, batch_idx: usize) -> serde_json::Value {
    let batch = checks.join(",");
    let name = format_batch_name(checks);
    let first = checks.first().map(|c| sanitize_slug(c)).unwrap_or_default();
    let mut slug = format!("batch-{batch_idx}-{first}");
    if slug.len() > 64 {
        slug.truncate(64);
    }
    serde_json::json!({
        "batch": batch,
        "check": "",
        "name": name,
        "shard": shard,
        "runs_on": label,
        "slug": slug,
    })
}

fn compact_matrix_to_cap(profile_slug: &str, rows: Vec<serde_json::Value>, batch_counter: &mut usize) -> Result<Vec<serde_json::Value>> {
    if rows.len() <= MAX_GITHUB_MATRIX {
        return Ok(rows);
    }
    // Group rows by (runs_on, shard) so batched jobs keep identical runner & shard arguments.
    let mut groups: BTreeMap<(String, String), Vec<Vec<String>>> = BTreeMap::new();
    for row in rows {
        let label = row["runs_on"].as_str().unwrap_or("ubuntu-latest").to_string();
        let shard = row["shard"].as_str().unwrap_or("1/1").to_string();
        let checks: Vec<String> = if let Some(b) = row["batch"].as_str().filter(|s| !s.is_empty()) {
            b.split(',').map(str::to_string).collect()
        } else if let Some(c) = row["check"].as_str().filter(|s| !s.is_empty()) {
            vec![c.to_string()]
        } else {
            continue;
        };
        groups.entry((label, shard)).or_default().push(checks);
    }
    if groups.len() > MAX_GITHUB_MATRIX {
        bail!(
            "matrix for profile '{profile_slug}' has {} distinct (runner, shard) groups, exceeding GitHub Actions' {MAX_GITHUB_MATRIX}-job limit",
            groups.len()
        );
    }
    let mut budgets: BTreeMap<(String, String), usize> = groups.iter().map(|(k, v)| (k.clone(), v.len())).collect();
    let mut total: usize = budgets.values().sum();
    while total > MAX_GITHUB_MATRIX {
        let Some((best_key, _)) = budgets
            .iter()
            .filter(|(_, &b)| b > 1)
            .max_by(|(k1, b1), (k2, b2)| b1.cmp(b2).then_with(|| k2.cmp(k1)))
            .map(|(k, &b)| (k.clone(), b))
        else {
            break;
        };
        *budgets.get_mut(&best_key).unwrap() -= 1;
        total -= 1;
    }
    let mut out = Vec::with_capacity(total);
    for ((label, shard), entries) in groups {
        let budget = budgets[&(label.clone(), shard.clone())];
        let mut bins: Vec<Vec<String>> = vec![Vec::new(); budget];
        for (i, checks) in entries.into_iter().enumerate() {
            bins[i % budget].extend(checks);
        }
        let (idx, total_shards) = shard
            .split_once('/')
            .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
            .unwrap_or((1, 1));
        for mut checks in bins {
            checks.sort();
            checks.dedup();
            if checks.len() == 1 {
                out.push(make_single_entry(&checks[0], idx, total_shards, &label));
            } else if !checks.is_empty() {
                *batch_counter += 1;
                out.push(make_batch_entry(&checks, &shard, &label, *batch_counter));
            }
        }
    }
    Ok(out)
}

fn write_github_output(cfg: &Config, record: &Record) -> Result<()> {
    let mut items_by_profile: BTreeMap<String, Vec<&gate::record::RunItem>> = cfg.needs_profiles().iter().map(|p| (generate::profile_slug(p), vec![])).collect();
    for item in &record.run {
        let check = &cfg.checks[&item.check];
        items_by_profile.entry(generate::profile_slug(&check.needs)).or_default().push(item);
    }
    let mut text = format!("tier={}\n", record.inputs.tier.as_str());
    for (profile_slug, items) in items_by_profile {
        let mut rows: Vec<serde_json::Value> = Vec::new();
        let mut batch_counter = 0usize;
        if let Some(thresh) = cfg.batch_seconds {
            let mut batchable_by_runner: BTreeMap<String, Vec<&gate::record::RunItem>> = BTreeMap::new();
            for item in items {
                let label = cfg.runners.get(&item.runner).map(|r| r.label.clone()).unwrap_or_else(|| "ubuntu-latest".into());
                if item.shards == 1 && item.est_seconds <= thresh {
                    batchable_by_runner.entry(label).or_default().push(item);
                } else {
                    for shard in 1..=item.shards {
                        rows.push(make_single_entry(&item.check, shard, item.shards, &label));
                    }
                }
            }
            for (label, mut group) in batchable_by_runner {
                // First-fit decreasing bin packing into <= thresh second bins.
                group.sort_by(|a, b| b.est_seconds.cmp(&a.est_seconds).then_with(|| a.check.cmp(&b.check)));
                let mut bins: Vec<(u64, Vec<String>)> = Vec::new();
                for item in group {
                    if let Some((sum, checks)) = bins.iter_mut().find(|(sum, _)| sum.saturating_add(item.est_seconds) <= thresh) {
                        *sum = sum.saturating_add(item.est_seconds);
                        checks.push(item.check.clone());
                    } else {
                        bins.push((item.est_seconds, vec![item.check.clone()]));
                    }
                }
                for (_, mut checks) in bins {
                    checks.sort();
                    if checks.len() == 1 {
                        rows.push(make_single_entry(&checks[0], 1, 1, &label));
                    } else {
                        batch_counter += 1;
                        rows.push(make_batch_entry(&checks, "1/1", &label, batch_counter));
                    }
                }
            }
        } else {
            for item in items {
                let label = cfg.runners.get(&item.runner).map(|r| r.label.clone()).unwrap_or_else(|| "ubuntu-latest".into());
                for shard in 1..=item.shards {
                    rows.push(make_single_entry(&item.check, shard, item.shards, &label));
                }
            }
        }
        let rows = compact_matrix_to_cap(&profile_slug, rows, &mut batch_counter)?;
        text.push_str(&format!("{profile_slug}={}\n", serde_json::to_string(&rows)?));
    }
    match std::env::var("GITHUB_OUTPUT") {
        Ok(path) => {
            use std::io::Write;
            std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(text.as_bytes())?;
        }
        Err(_) => print!("{text}"),
    }
    Ok(())
}

fn valid_shard_index(shard: &str, expected_total: u32) -> Option<u32> {
    let (idx, total) = shard.split_once('/')?;
    let idx: u32 = idx.parse().ok()?;
    let total: u32 = total.parse().ok()?;
    if total == expected_total && idx >= 1 && idx <= expected_total {
        Some(idx)
    } else {
        None
    }
}

/// What keeps the gate closed: problems, and what only waits for the ready
/// tier (a draft's record). Both empty means it may open.
#[allow(clippy::too_many_arguments)]
fn verify(cli: &Cli, cfg: &Config, artifacts: &Path, head: &str, name: Option<&str>, write_ledger: bool, no_fail: bool, summary: bool) -> Result<(Vec<String>, Vec<String>)> {
    let Some(path) = find_record(artifacts) else {
        return Ok((vec![format!("no decision record for {head}: the plan job did not finish, so nothing is proven")], Vec::new()));
    };
    let record: Record = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    if summary {
        append_github_summary(&record)?;
    }
    let mut problems = Vec::new();
    let mut waiting = Vec::new();
    if record.inputs.head != head {
        problems.push(format!("the decision record is for {}, not for the head {head}", record.inputs.head));
    }
    if record.policy != cfg.policy_hash() {
        problems.push("the decision record was made under a different policy than this commit's config".to_string());
    }
    if !no_fail && record.inputs.tier < Tier::Ready {
        waiting.push(format!(
            "decision record tier is '{}', below 'ready' (draft/push runs cannot satisfy required checks)",
            record.inputs.tier.as_str()
        ));
    }
    let covered = |check: &str| -> bool {
        let Some(n) = name else { return true };
        match cfg.required_checks.iter().find(|r| r.name == n) {
            Some(r) if !r.checks.is_empty() => r.checks.iter().any(|p| match p.strip_suffix('*') {
                Some(prefix) => check.starts_with(prefix),
                None => p == check,
            }),
            _ => true,
        }
    };
    // Every result file under the artifacts directory, by check.
    let mut results: BTreeMap<String, Vec<serde_json::Value>> = BTreeMap::new();
    let mut stack = vec![artifacts.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir)?.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "json") {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(&p)?) {
                    if let Some(c) = v["check"].as_str() {
                        results.entry(c.to_string()).or_default().push(v.clone());
                    }
                }
            }
        }
    }
    let mut ledger = Ledger::open(&gate_dir(cli).join("ledger.jsonl"))?;
    for item in record.run.iter().filter(|i| covered(&i.check)) {
        let rows = results.get(&item.check).cloned().unwrap_or_default();
        let mut passed_shards: HashSet<u32> = HashSet::new();
        for r in &rows {
            let hash_ok = r["hash"].as_str().is_some_and(|h| h == item.hash.as_str() || item.slice_hash.as_deref() == Some(h));
            if r["passed"] == true && hash_ok && r["head"] == record.inputs.head.as_str() {
                if let Some(idx) = r["shard"].as_str().and_then(|s| valid_shard_index(s, item.shards)) {
                    passed_shards.insert(idx);
                }
            }
        }
        let good = passed_shards.len();
        if good == item.shards as usize && rows.iter().all(|r| r["passed"] == true) {
            if write_ledger {
                if let Some(h) = ledger_hash_for(item) {
                    ledger.add(&item.check, h, &record.inputs.head)?;
                }
            }
        } else if item.layer == Layer::Ranked {
            // Ranked work is early signal; the ready tier still requires it.
            problems.push(format!("{} failed early (ranked): fix before ready", item.check));
        } else {
            problems.push(format!("{} did not pass ({} of {} distinct shards reported a pass)", item.check, good, item.shards));
        }
    }
    // Merge any ledger snapshot bundled inside the plan artifacts before checking LedgerHit
    // so cache eviction or concurrent runs between plan and verify cannot cause false failures.
    for snap in [artifacts.join("gate-decision/ledger.jsonl"), artifacts.join("ledger.jsonl")] {
        let _ = ledger.merge_from(&snap);
    }
    for skip in record.skipped.iter().filter(|s| covered(&s.check)) {
        if skip.reason.code == gate::record::Code::DeferredToTier && !no_fail {
            let list = if record.inputs.tier < Tier::Ready { &mut waiting } else { &mut problems };
            list.push(format!(
                "{} was deferred to tier '{}' and has not run",
                skip.check,
                skip.reason.tier.map(|t| t.as_str()).unwrap_or("later")
            ));
        }
        if skip.reason.code == gate::record::Code::LedgerHit {
            let hash = skip.reason.hash.clone().unwrap_or_default();
            if !ledger.has(&skip.check, &hash) {
                problems.push(format!("{} was skipped as a ledger hit, but the ledger has no pass for {}", skip.check, &hash[..hash.len().min(12)]));
            }
        }
    }
    Ok((problems, waiting))
}

/// Color only for a person at a terminal; NO_COLOR turns it off.
fn color() -> bool {
    std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}
