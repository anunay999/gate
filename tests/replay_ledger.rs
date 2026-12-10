//! Replay's ledger holds only passes the simulated gate would have recorded.
//! CI ran every job on every push, but gate defers ready-tier checks on a pull
//! request's early pushes, so a pass CI saw there is not one gate has.

use gate::actions::{Job, PullRef, Run};
use gate::config::Config;
use gate::replay::{run, Options};
use std::path::{Path, PathBuf};
use std::process::Command;

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap().flatten() {
        let target = to.join(e.file_name());
        if e.path().is_dir() {
            copy_dir(&e.path(), &target);
        } else {
            std::fs::copy(e.path(), target).unwrap();
        }
    }
}

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["-c", "user.name=gate", "-c", "user.email=gate@example.com", "-c", "commit.gpgsign=false"])
        .args(args)
        .output()
        .unwrap();
    assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn commit(dir: &Path, file: &str, append: &str) -> String {
    let path = dir.join(file);
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, format!("{text}{append}")).unwrap();
    git(dir, &["commit", "-qam", file]);
    git(dir, &["rev-parse", "HEAD"])
}

fn pr_run(id: u64, sha: &str, at: &str) -> Run {
    Run {
        id,
        name: Some("CI".into()),
        event: "pull_request".into(),
        conclusion: Some("success".into()),
        head_sha: sha.into(),
        head_branch: Some("feature".into()),
        run_attempt: Some(1),
        created_at: at.into(),
        pull_requests: vec![PullRef { number: 7, base: "main".into(), base_sha: String::new(), head_ref: "feature".into() }],
    }
}

fn passed(run_id: u64, id: u64, name: &str, at: &str) -> Job {
    serde_json::from_value(serde_json::json!({
        "run_id": run_id, "id": id, "name": name, "conclusion": "success",
        "started_at": at, "completed_at": at, "run_attempt": 1, "head_sha": "", "steps": [], "labels": []
    }))
    .unwrap()
}

#[test]
fn a_check_deferred_on_an_early_push_leaves_no_pass_in_the_ledger() {
    let tmp = tempfile::tempdir().unwrap();
    let dir: PathBuf = tmp.path().join("repo");
    copy_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/monorepo"), &dir);
    git(&dir, &["init", "-q", "-b", "main"]);
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-q", "-m", "baseline"]);
    git(&dir, &["update-ref", "refs/remotes/origin/main", "HEAD"]);
    git(&dir, &["checkout", "-q", "-b", "feature"]);
    // The first push changes the cart; the second only the docs, so both have the same check inputs.
    let first = commit(&dir, "apps/web/src/cart.mjs", "export const empty = [];\n");
    let second = commit(&dir, "README.md", "\nMore words.\n");
    let mut cfg = Config::load(&dir.join("ci.config.json")).unwrap();
    // Nothing is pulled forward, so web:integration is plainly deferred on the first push.
    cfg.ranking.push_budget = 0;

    let (t1, t2) = ("2099-01-01T00:00:00Z", "2099-01-01T01:00:00Z");
    let runs = vec![pr_run(1, &first, t1), pr_run(2, &second, t2)];
    // CI ran both checks on both pushes and they passed.
    let jobs = vec![
        passed(1, 11, "web:unit", t1),
        passed(1, 12, "web:integration", t1),
        passed(2, 21, "web:unit", t2),
        passed(2, 22, "web:integration", t2),
    ];
    let opts = Options { workflow: "CI".into(), records_dir: None, threads: 1, limit: None, sample: None, export_rows: None, tests: Default::default(), holdout_from: None };
    let report = run(&dir, &cfg, &runs, &jobs, &opts).unwrap();

    // web:unit runs from the push tier, so its pass on the first push is real and the
    // last push skips it. web:integration waited for ready, so the last push must run it.
    assert_eq!(report.reasons.get("skip LEDGER_HIT"), Some(&1), "{:?}", report.reasons);
    assert_eq!(report.ledger_entries, 2, "web:unit from the first push, web:integration from the last");
}
