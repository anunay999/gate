//! Replay over a small invented history in a copy of the example monorepo.

use gate::actions::{Job, PullRef, Run};
use gate::config::Config;
use gate::replay::{self, Options};
use std::path::Path;
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"])
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let dest = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &dest);
        } else {
            std::fs::copy(e.path(), dest).unwrap();
        }
    }
}

struct History {
    _tmp: tempfile::TempDir,
    dir: std::path::PathBuf,
    cfg: Config,
    runs: Vec<Run>,
    jobs: Vec<Job>,
}

/// One pull request per entry: (target branch, web:unit failed, number of the file it adds).
fn history(prs: &[(&str, bool, u64)], release: &[&str]) -> History {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("repo");
    copy_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/monorepo"), &dir);
    git(&dir, &["init", "-q", "-b", "main"]);
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-q", "-m", "baseline"]);
    let main = git(&dir, &["rev-parse", "HEAD"]);
    git(&dir, &["update-ref", "refs/remotes/origin/main", &main]);
    let mut cfg = Config::load(&dir.join("ci.config.json")).unwrap();
    for b in release {
        git(&dir, &["update-ref", &format!("refs/remotes/origin/{b}"), &main]);
        cfg.release_branches.push(b.to_string());
    }
    let (mut runs, mut jobs) = (Vec::new(), Vec::new());
    for (k, (target, failed, file)) in prs.iter().enumerate() {
        let k = k as u64;
        git(&dir, &["checkout", "-q", "-B", &format!("pr{k}"), &main]);
        std::fs::write(dir.join(format!("apps/web/src/note{file}.mjs")), format!("export const n = {file};\n")).unwrap();
        git(&dir, &["add", "-A"]);
        git(&dir, &["commit", "-q", "-m", &format!("change {k}")]);
        let sha = git(&dir, &["rev-parse", "HEAD"]);
        let conclusion = Some(if *failed { "failure" } else { "success" }.to_string());
        let at = format!("2099-01-01T{:02}:{:02}:00Z", k / 60, k % 60);
        runs.push(Run {
            id: k + 1,
            name: Some("CI".into()),
            event: "pull_request".into(),
            conclusion: conclusion.clone(),
            head_sha: sha.clone(),
            head_branch: Some(format!("pr{k}")),
            run_attempt: Some(1),
            created_at: at.clone(),
            pull_requests: vec![PullRef { number: k + 1, base: target.to_string(), base_sha: String::new(), head_ref: String::new() }],
        });
        jobs.push(Job {
            run_id: k + 1,
            id: 1000 + k,
            name: "web:unit".into(),
            conclusion,
            started_at: Some(at.clone()),
            completed_at: Some(at),
            labels: vec![],
            run_attempt: Some(1),
            head_sha: sha,
            steps: vec![],
        });
    }
    History { _tmp: tmp, dir, cfg, runs, jobs }
}

fn replay(h: &History, sample: Option<u64>) -> replay::Report {
    let opts = Options { workflow: "CI".into(), records_dir: None, threads: 1, limit: None, sample, export_rows: None, tests: Default::default(), holdout_from: None };
    replay::run(&h.dir, &h.cfg, &h.runs, &h.jobs, &opts).unwrap()
}

#[test]
fn a_sampled_replay_decides_with_the_history_a_full_one_has() {
    // Sixty pull requests; web:unit fails on every fourth one and on the last.
    let prs: Vec<(&str, bool, u64)> = (0..60).map(|k| ("main", k % 4 == 0 || k == 59, k)).collect();
    let h = history(&prs, &[]);
    let full = replay(&h, None);
    let sampled = replay(&h, Some(8));
    assert!(sampled.pr_commits < full.pr_commits);
    let rate = |r: &replay::Report| r.history["web:unit"].fail_permille;
    assert!(rate(&full) > 0);
    assert_eq!(rate(&sampled), rate(&full));
}

#[test]
fn a_release_pull_request_failure_is_not_counted_against_the_push_tier() {
    let h = history(&[("main", true, 0), ("production", true, 1)], &["production"]);
    let r = replay(&h, None);
    assert_eq!((r.pr_commits, r.release_commits), (1, 1));
    assert_eq!(r.failures, 2);
    assert_eq!(r.push_failures, 1);
}

#[test]
fn a_commit_whose_only_failure_is_flaky_is_not_a_failing_commit() {
    // Two pull requests with the same content: web:unit passes on one and fails on the other.
    let h = history(&[("main", false, 7), ("main", true, 7)], &[]);
    let r = replay(&h, None);
    assert_eq!((r.failures, r.flaky_on_same_hash), (0, 1));
    assert_eq!(r.failing_commits, 0);
}

#[test]
fn a_slice_is_billed_and_judged_from_per_file_rows() {
    // Two pull requests change search.mjs, so the decision runs web:integration on
    // the search test only. Its job fails on both: once in the search test, once in
    // the cart test the slice left out.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("repo");
    copy_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/monorepo"), &dir);
    git(&dir, &["init", "-q", "-b", "main"]);
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-q", "-m", "baseline"]);
    let main = git(&dir, &["rev-parse", "HEAD"]);
    git(&dir, &["update-ref", "refs/remotes/origin/main", &main]);
    let cfg = Config::load(&dir.join("ci.config.json")).unwrap();
    let (mut runs, mut jobs) = (Vec::new(), Vec::new());
    let mut tests = std::collections::HashMap::new();
    for (k, failing) in [(0u64, "test/search.integration.test.mjs"), (1, "test/cart.integration.test.mjs")] {
        git(&dir, &["checkout", "-q", "-B", &format!("pr{k}"), &main]);
        std::fs::write(dir.join("apps/web/src/search.mjs"), format!("export const search = (items, q) => items.filter(() => {k} >= 0 && q);\n")).unwrap();
        git(&dir, &["commit", "-qam", "change"]);
        let sha = git(&dir, &["rev-parse", "HEAD"]);
        runs.push(Run {
            id: k + 1,
            name: Some("CI".into()),
            event: "pull_request".into(),
            conclusion: Some("failure".into()),
            head_sha: sha.clone(),
            head_branch: Some(format!("pr{k}")),
            run_attempt: Some(1),
            created_at: format!("2099-01-01T00:0{k}:00Z"),
            pull_requests: vec![PullRef { number: k + 1, base: "main".into(), base_sha: String::new(), head_ref: String::new() }],
        });
        jobs.push(Job {
            run_id: k + 1,
            id: 100 + k,
            name: "web:integration".into(),
            conclusion: Some("failure".into()),
            started_at: Some("2099-01-01T01:00:00Z".into()),
            completed_at: Some("2099-01-01T01:10:00Z".into()),
            labels: vec![],
            run_attempt: Some(1),
            head_sha: sha,
            steps: vec![],
        });
        // Ten minutes: 100 s of setup, 500 s of tests, of which the search test is 100 s.
        let file = |name: &str, seconds: f64| (format!("test/{name}.integration.test.mjs"), seconds, failing.contains(name));
        tests.insert(100 + k, gate::testlog::JobTests { phase: 500.0, expired: false, files: vec![file("search", 100.0), file("cart", 400.0)] });
    }
    let opts = Options { workflow: "CI".into(), threads: 1, tests, ..Default::default() };
    let r = replay::run(&dir, &cfg, &runs, &jobs, &opts).unwrap();
    let s = &r.slices["web:integration"];
    assert_eq!((s.runs, s.runs_with_rows), (2, 2));
    // 100 s setup + 100 s of tests, billed by the minute: 4 minutes of each 10.
    assert_eq!((s.minutes_full_with_rows, s.minutes_slice_with_rows), (20.0, 8.0));
    assert_eq!((s.failures_inside, s.failures_outside), (1, 1));
    assert_eq!(r.slice_misses[0].failing, ["test/cart.integration.test.mjs"]);
    // The slice numbers are new fields; the check-level replay still counts both failures as caught.
    assert!(r.misses.is_empty());
}
