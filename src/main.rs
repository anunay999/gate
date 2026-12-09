use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use gate::config::{Config, Tier, CONFIG_FILES};
use gate::record::{describe, Layer, Record, Style};
use std::io::IsTerminal;
use gate::{actions, cost, generate, git::Repo, ledger::Ledger, replay, shard};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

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
    },
    /// Turn a replay report into the next config: promote checks that earned
    /// it, demote any that missed, refresh durations and failure rates.
    Learn {
        /// The JSON report `gate replay --out` wrote next to its markdown.
        #[arg(long)]
        report: PathBuf,
        /// Non-flaky failures with no miss a check needs before it may skip.
        #[arg(long, default_value_t = 300)]
        promote_after: u64,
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
        #[arg(long, default_value_t = 21)]
        window_days: i64,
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
        /// Write job matrices to $GITHUB_OUTPUT.
        #[arg(long)]
        github: bool,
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
    },
    /// Run one check of a decision record (used by the generated workflow).
    Run {
        #[arg(long)]
        record: PathBuf,
        #[arg(long)]
        check: String,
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
    },
    /// Write .github/workflows/gate.yml from the config, or check it for drift.
    Generate {
        #[arg(long)]
        check: bool,
    },
    /// Install the pre-push hook that runs the local tier.
    Hook {
        #[arg(long)]
        uninstall: bool,
    },
    /// Time-based shards.
    Shard {
        #[command(subcommand)]
        cmd: ShardCmd,
    },
    /// Inspect or add to the ledger of (check, input hash) that passed.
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
        /// Test files; read from stdin when omitted.
        files: Vec<String>,
    },
    /// Propose a shard count for a check from its observed runs: per-file rows
    /// from `gate fetch --logs-for` when there are any, else its job steps.
    Advise {
        /// The history directory `gate fetch` wrote.
        #[arg(long)]
        history: PathBuf,
        #[arg(long)]
        check: Vec<String>,
        /// Seconds a run should take at p90.
        #[arg(long, default_value_t = 180)]
        target: u64,
        #[arg(long, default_value_t = 6)]
        max: usize,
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
            let labelled = pr["labels"].as_array().is_some_and(|l| l.iter().any(|x| x["name"].as_str() == Some(cfg.ready_label.as_str())));
            let tier = if cfg.release_branches.contains(&s(&pr["base"]["ref"])) {
                Tier::Release
            } else if pr["draft"].as_bool() == Some(false) || labelled {
                Tier::Ready
            } else {
                Tier::Push
            };
            (tier, s(&pr["base"]["sha"]), s(&pr["head"]["sha"]), event)
        }
        "merge_group" => (Tier::Ready, s(&payload["merge_group"]["base_sha"]), s(&payload["merge_group"]["head_sha"]), event),
        _ => {
            let head = std::env::var("GITHUB_SHA").unwrap_or_else(|_| "HEAD".into());
            (Tier::Main, format!("{head}^"), head, event)
        }
    })
}

fn find_record(artifacts: &Path) -> Option<PathBuf> {
    [artifacts.join("gate-decision/decision.json"), artifacts.join("decision.json")].into_iter().find(|p| p.exists())
}

fn result_path(dir: &Path, check: &str, shard: &str) -> PathBuf {
    let slug: String = format!("{check}-{shard}").chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    dir.join(format!("{slug}.json"))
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
        Cmd::Diagnose { results, junit, report, json } => {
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
            let missing = Repo::open(&cli.repo).and_then(|r| gate::init::missing(&r, &cfg)).unwrap_or_default();
            let undeclared = Repo::open(&cli.repo).and_then(|r| gate::diagnose::undeclared_reads(&r, &cfg, "HEAD")).unwrap_or_default();
            let mut findings = gate::diagnose::diagnose(&gate::diagnose::Inputs { cfg: &cfg, results: &found, timings: &timings, history: &history, report: report.as_ref(), missing: &missing });
            findings.extend(gate::diagnose::undeclared_findings(&undeclared));
            findings.sort_by_key(|f| f.kind);
            if *json {
                println!("{}", serde_json::to_string_pretty(&findings)?);
            } else {
                print!("{}", gate::diagnose::text(&findings));
            }
            Ok(())
        }
        Cmd::Guide => {
            print!("{}", include_str!("../docs/AGENTS.md"));
            Ok(())
        }
        Cmd::Learn { report, promote_after, apply, out } => {
            let cfg = load_config(&cli)?;
            let report: replay::Report = serde_json::from_str(&std::fs::read_to_string(report)?)?;
            let plan = gate::learn::plan(&cfg, &report, *promote_after);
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
        Cmd::Train { rows, out, report, split, dynamic, deferred_only, trees, depth, eval_only, schema, transition_label, window_days, neg_rate, drop, ablations, all_checks, all_results, learning_rate, min_child_weight, measured_model } if *schema == 2 => {
            let rows = gate::train::read_rows(rows)?;
            let opts = gate::train::Options2 {
                split: *split,
                params: gate::predict::Params { trees: *trees, depth: *depth, learning_rate: *learning_rate, min_child_weight: *min_child_weight, ..Default::default() },
                transitions: *transition_label,
                window_days: (*window_days > 0).then_some(*window_days),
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
        Cmd::Init { force, update } => {
            let path = cli.repo.join("ci.config.json");
            if *update {
                let cfg = load_config(&cli)?;
                let missing = gate::init::missing(&Repo::open(&cli.repo)?, &cfg)?;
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
        Cmd::Decide { base, head, tier, out, json, github, replay, explain } => {
            let cfg = load_config(&cli)?;
            let repo = Repo::open(&cli.repo)?;
            if let Some(path) = replay {
                let text = std::fs::read_to_string(path)?;
                let record: Record = serde_json::from_str(&text)?;
                let again = gate::replay_record(&repo, &cfg, &record)?.to_json();
                if again != text {
                    bail!("replay of {} differs from the record", path.display());
                }
                println!("gate: replay of {} is byte-identical", path.display());
                return Ok(());
            }
            let (tier, base, head, event) = if tier == "auto" && base.is_none() {
                from_github(&cfg)?
            } else {
                let tier = if tier == "auto" { Tier::Ready } else { Tier::parse(tier)? };
                let head = head.clone().unwrap_or_else(|| "HEAD".into());
                let default_base = if tier == Tier::Main { format!("{head}^") } else { format!("origin/{}", cfg.default_branch) };
                (tier, base.clone().unwrap_or(default_base), head, "manual".to_string())
            };
            let head = if head == "WORKTREE" { head } else { repo.rev_parse(&head)? };
            let base = repo.rev_parse(&base)?;
            let ledger = Ledger::open(&gate_dir(&cli).join("ledger.jsonl"))?;
            let history = gate::load_history(&gate_dir(&cli).join("history.json"))?;
            let record = gate::decide_at(&repo, &cfg, &base, &head, tier, &event, &ledger, &history)?;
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
            }
            Ok(())
        }
        Cmd::Check { changed, tier, base, dry_run } => {
            let cfg = load_config(&cli)?;
            let repo = Repo::open(&cli.repo)?;
            let tier = Tier::parse(tier)?;
            let base = repo.rev_parse(&base.clone().unwrap_or_else(|| format!("origin/{}", cfg.default_branch)))?;
            let head = if *changed { "WORKTREE".to_string() } else { repo.rev_parse("HEAD")? };
            let mut ledger = Ledger::open(&gate_dir(&cli).join("ledger.jsonl"))?;
            let history = gate::load_history(&gate_dir(&cli).join("history.json"))?;
            let record = gate::decide_at(&repo, &cfg, &base, &head, tier, "local", &ledger, &history)?;
            let st = Style(color());
            eprint!("{}", record.summary(st.0));
            let mut failed = Vec::new();
            for item in &record.run {
                let command = &cfg.checks[&item.check].command;
                let files = item.files.clone().unwrap_or_default().join(" ");
                if *dry_run {
                    println!("{command}{}", if files.is_empty() { String::new() } else { format!("  # GATE_FILES={files}") });
                    continue;
                }
                eprintln!("  {} {}  {}", st.accent("▶"), st.bold(&item.check), st.dim(command));
                let started = std::time::Instant::now();
                let code = sh(&cli.repo, command, &[("GATE_FILES", files)])?;
                let took = format!("{:.1}s", started.elapsed().as_secs_f64());
                if code == 0 {
                    // The same inputs in CI are now a ledger hit.
                    ledger.add(&item.check, &item.hash, "local")?;
                    eprintln!("  {} {}  {}\n", st.ok("✓"), item.check, st.dim(&format!("passed in {took}")));
                } else {
                    eprintln!("  {} {}  {}", st.fail("✗"), st.bold(&item.check), st.fail(&format!("failed after {took}")));
                    eprintln!("      {}  {command}\n      {}  gate decide --explain {}\n", st.dim("rerun"), st.dim("why  "), item.check);
                    failed.push(item.check.clone());
                }
            }
            if *dry_run {
                return Ok(());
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
        Cmd::Run { record, check, shard: shard_arg } => {
            let cfg = load_config(&cli)?;
            let rec: Record = serde_json::from_str(&std::fs::read_to_string(record)?)?;
            let item = rec.run.iter().find(|r| &r.check == check).with_context(|| format!("the decision record does not run '{check}'"))?;
            let command = &cfg.checks[check].command;
            let (index, total) = shard_arg.split_once('/').context("--shard is INDEX/TOTAL")?;
            let files = item.files.clone().unwrap_or_default().join(" ");
            let env = [("GATE_FILES", files), ("GATE_SHARD", index.to_string()), ("GATE_SHARDS", total.to_string())];
            let started = std::time::Instant::now();
            let code = sh(&cli.repo, command, &env)?;
            let dir = gate_dir(&cli).join("results");
            std::fs::create_dir_all(&dir)?;
            // Passing tests are kept only for their time; a result stays small.
            let mut cases = Vec::new();
            for f in gate::diagnose::junit_files(&cli.repo, &cfg.checks[check].junit) {
                if let Ok(found) = std::fs::read_to_string(&f).map_err(anyhow::Error::from).and_then(|x| gate::diagnose::junit_cases(&x)) {
                    cases.extend(found.into_iter().filter(|c| c.outcome == gate::diagnose::Outcome::Failed || c.seconds >= 1.0));
                }
            }
            let result = gate::diagnose::RunResult {
                check: check.clone(),
                shard: shard_arg.clone(),
                hash: item.hash.clone(),
                head: rec.inputs.head.clone(),
                passed: code == 0,
                seconds: started.elapsed().as_secs(),
                why: describe(&item.reason),
                cases,
            };
            std::fs::write(result_path(&dir, check, shard_arg), serde_json::to_string(&result)? + "\n")?;
            if code != 0 {
                eprintln!("gate: FAIL {check} shard {shard_arg} (exit {code}) · reproduce: gate check --changed · why it ran: {}", describe(&item.reason));
                let findings = gate::diagnose::diagnose(&gate::diagnose::Inputs { cfg: &cfg, results: std::slice::from_ref(&result), timings: &shard::Timings::default(), history: &BTreeMap::new(), report: None, missing: &[] });
                eprint!("{}", gate::diagnose::text(&findings));
                eprintln!("gate: for the full list as JSON: gate diagnose --json");
                std::process::exit(1);
            }
            Ok(())
        }
        Cmd::Verify { artifacts, head, name, write_ledger, no_fail } => {
            let cfg = load_config(&cli)?;
            let problems = verify(&cli, &cfg, artifacts, head, name.as_deref(), *write_ledger)?;
            if problems.is_empty() {
                println!("gate: {} · every required check passed or was a verified hit", name.as_deref().unwrap_or("all checks"));
                return Ok(());
            }
            for p in &problems {
                eprintln!("gate: {p}");
            }
            if *no_fail {
                return Ok(());
            }
            std::process::exit(1);
        }
        Cmd::Generate { check } => {
            let cfg = load_config(&cli)?;
            let want = generate::workflow(&cfg);
            let path = cli.repo.join(generate::WORKFLOW_PATH);
            if *check {
                let have = std::fs::read_to_string(&path).unwrap_or_default();
                if have != want {
                    bail!("{} is out of date with the config; run `gate generate` and commit the result", generate::WORKFLOW_PATH);
                }
                println!("gate: {} matches the config", generate::WORKFLOW_PATH);
            } else {
                std::fs::create_dir_all(path.parent().unwrap())?;
                std::fs::write(&path, want)?;
                println!("gate: wrote {}", generate::WORKFLOW_PATH);
            }
            Ok(())
        }
        Cmd::Hook { uninstall } => {
            let repo = Repo::open(&cli.repo)?;
            let hooks = PathBuf::from(repo.git(&["rev-parse", "--git-path", "hooks"])?);
            let hooks = if hooks.is_absolute() { hooks } else { cli.repo.join(hooks) };
            let path = hooks.join("pre-push");
            if *uninstall {
                let _ = std::fs::remove_file(&path);
                println!("gate: removed {}", path.display());
                return Ok(());
            }
            std::fs::create_dir_all(&hooks)?;
            std::fs::write(&path, "#!/bin/sh\n# Installed by `gate hook`. Runs the local tier; passes land in the ledger.\nexec gate check --changed --tier local\n")?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))?;
            }
            println!("gate: installed {}", path.display());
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
                ShardCmd::Plan { suite, total, index, files } => {
                    let files: Vec<String> = if files.is_empty() {
                        std::io::read_to_string(std::io::stdin())?.split_whitespace().map(str::to_string).collect()
                    } else {
                        files.clone()
                    };
                    let empty = BTreeMap::new();
                    let plan = shard::plan(&files, timings.suites.get(suite).unwrap_or(&empty), *total);
                    match index {
                        Some(i) if *i >= 1 && *i <= plan.shards.len() => println!("{}", plan.shards[*i - 1].join("\n")),
                        Some(i) => bail!("shard {i} is outside 1..={total}"),
                        None => println!("{}", serde_json::to_string_pretty(&plan)?),
                    }
                }
                ShardCmd::Advise { history, check, target, max } => {
                    let cfg = load_config(&cli)?;
                    let jobs: Vec<gate::actions::Job> = gate::actions::read_jsonl(&history.join("jobs.jsonl"))?;
                    let tests = gate::testlog::load(&history.join("tests.jsonl"))?;
                    for id in check {
                        if !cfg.checks.contains_key(id) {
                            bail!("no check {id} in the config");
                        }
                        println!("{}", shard::advise(&cfg, id, &jobs, &tests, *target as f64, *max));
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
            let mut ledger = Ledger::open(&gate_dir(&cli).join("ledger.jsonl"))?;
            match cmd {
                LedgerCmd::Has { check, hash } => {
                    if !ledger.has(check, hash) {
                        std::process::exit(1);
                    }
                }
                LedgerCmd::Add { check, hash } => ledger.add(check, hash, "manual")?,
                LedgerCmd::Count => println!("{}", ledger.len()),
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
            let repo = Repo::open(&cli.repo)?;
            let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
            paths.sort();
            if let Some(n) = limit {
                paths.truncate(*n);
            }
            let (mut same, mut different) = (0, Vec::new());
            for p in &paths {
                let text = std::fs::read_to_string(p)?;
                let record: Record = serde_json::from_str(&text)?;
                // Replay records were decided with every check enforced.
                let policy = if record.policy == cfg.policy_hash() { &cfg } else { &cfg_enforced };
                match gate::replay_record(&repo, policy, &record) {
                    Ok(again) if again.to_json() == text => same += 1,
                    Ok(_) => different.push(p.display().to_string()),
                    Err(e) => different.push(format!("{}: {e:#}", p.display())),
                }
            }
            println!("gate: {same} of {} records replayed byte-identical", paths.len());
            if !different.is_empty() {
                for d in different.iter().take(20) {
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
    }
}

fn write_github_output(cfg: &Config, record: &Record) -> Result<()> {
    let mut by_profile: BTreeMap<String, Vec<serde_json::Value>> = cfg.needs_profiles().iter().map(|p| (generate::profile_slug(p), vec![])).collect();
    for item in &record.run {
        let check = &cfg.checks[&item.check];
        let label = cfg.runners.get(&item.runner).map(|r| r.label.clone()).unwrap_or_else(|| "ubuntu-latest".into());
        for shard in 1..=item.shards {
            let name = if item.shards > 1 { format!("{} ({shard}/{})", item.check, item.shards) } else { item.check.clone() };
            let slug: String = format!("{}-{shard}", item.check).chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
            by_profile.entry(generate::profile_slug(&check.needs)).or_default().push(serde_json::json!({
                "check": item.check, "name": name, "shard": format!("{shard}/{}", item.shards), "runs_on": label, "slug": slug,
            }));
        }
    }
    let mut text = format!("tier={}\n", record.inputs.tier.as_str());
    for (slug, rows) in by_profile {
        text.push_str(&format!("{slug}={}\n", serde_json::to_string(&rows)?));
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

/// Problems that keep the gate closed. Empty means it may open.
fn verify(cli: &Cli, cfg: &Config, artifacts: &Path, head: &str, name: Option<&str>, write_ledger: bool) -> Result<Vec<String>> {
    let Some(path) = find_record(artifacts) else {
        return Ok(vec![format!("no decision record for {head}: the plan job did not finish, so nothing is proven")]);
    };
    let record: Record = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    let mut problems = Vec::new();
    if record.inputs.head != head {
        problems.push(format!("the decision record is for {}, not for the head {head}", record.inputs.head));
    }
    if record.policy != cfg.policy_hash() {
        problems.push("the decision record was made under a different policy than this commit's config".to_string());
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
        let good = rows.iter().filter(|r| r["passed"] == true && r["hash"] == item.hash.as_str() && r["head"] == record.inputs.head.as_str()).count();
        if good >= item.shards as usize && rows.iter().all(|r| r["passed"] == true) {
            if write_ledger {
                ledger.add(&item.check, &item.hash, &record.inputs.head)?;
            }
        } else if item.layer == Layer::Ranked {
            // Ranked work is early signal; the ready tier still requires it.
            problems.push(format!("{} failed early (ranked): fix before ready", item.check));
        } else {
            problems.push(format!("{} did not pass ({} of {} shards reported a pass)", item.check, good, item.shards));
        }
    }
    for skip in record.skipped.iter().filter(|s| covered(&s.check)) {
        if skip.reason.code == gate::record::Code::LedgerHit {
            let hash = skip.reason.hash.clone().unwrap_or_default();
            if !ledger.has(&skip.check, &hash) {
                problems.push(format!("{} was skipped as a ledger hit, but the ledger has no pass for {}", skip.check, &hash[..hash.len().min(12)]));
            }
        }
    }
    Ok(problems)
}

/// Color only for a person at a terminal; NO_COLOR turns it off.
fn color() -> bool {
    std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}
