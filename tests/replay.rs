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
    let opts = Options { workflow: "CI".into(), records_dir: None, threads: 1, limit: None, sample, export_rows: None };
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
