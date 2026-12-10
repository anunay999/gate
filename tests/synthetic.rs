//! A synthetic benchmark with known ground truth. CI history never says what a
//! skipped check would have done; here the generator knows. It builds a
//! workspace of packages with a seeded dependency graph, a history of pull
//! requests where some commits break one package (and so every package that
//! depends on it), and the Actions runs and jobs a run-everything CI would
//! have recorded. The replay must report no miss and exactly the savings the
//! ground truth implies.
//!
//! The history and repo are left in `$CARGO_TARGET_TMPDIR/synthetic*` so
//! `bench/run.sh synthetic` can replay and score them through the CLI.

use gate::actions::{iso, Job, PullRef, Run, Step};
use gate::config::Config;
use gate::git::Repo;
use gate::replay::{run, Options, Report};
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

const PACKAGES: usize = 8;
const PULLS: usize = 30;
/// Every CI job takes this long; billed per started minute.
const JOB_SECONDS: i64 = 120;
const START: i64 = 1_767_225_600; // 2026-01-01T00:00:00Z

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

struct Gen {
    dir: PathBuf,
    clock: i64,
}

impl Gen {
    fn git(&mut self, args: &[&str]) -> String {
        self.clock += 600;
        let date = format!("@{} +0000", self.clock);
        let out = Command::new("git")
            .arg("-C")
            .arg(&self.dir)
            .args(["-c", "user.name=gate", "-c", "user.email=gate@example.com", "-c", "commit.gpgsign=false"])
            .args(args)
            .env("GIT_AUTHOR_DATE", &date)
            .env("GIT_COMMITTER_DATE", &date)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    fn write(&self, path: &str, text: &str) {
        let p = self.dir.join(path);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    fn commit(&mut self, msg: &str) -> String {
        self.git(&["add", "-A"]);
        self.git(&["commit", "-q", "-m", msg]);
        self.git(&["rev-parse", "HEAD"])
    }
}

/// The ground truth of one generated history.
struct Truth {
    cfg: Config,
    runs: Vec<Run>,
    jobs: Vec<Job>,
    /// Non-flaky check failures on pull request commits.
    failures: u64,
    failing_commits: u64,
    /// Failures of the hidden dependant, which no manifest declares.
    hidden_failures: u64,
    merged_pulls: u64,
    minutes_before: f64,
    minutes_after: f64,
}

/// `hidden`: (package, dependant) where the dependant uses the package without
/// declaring it, so a break in the package also fails the dependant.
fn generate(dir: &Path, seed: u64, hidden: Option<(usize, usize)>) -> Truth {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let mut rng = Rng(seed);
    let mut g = Gen { dir: dir.to_path_buf(), clock: START };
    g.git(&["init", "-q", "-b", "main"]);

    // A random DAG: a package may depend on any package with a lower index.
    let deps: Vec<Vec<usize>> = (0..PACKAGES).map(|i| (0..i).filter(|_| rng.below(10) < 3).collect()).collect();
    // Everything a package's tests read: itself and what it depends on, transitively.
    let down = |p: usize| -> BTreeSet<usize> {
        let mut seen = BTreeSet::from([p]);
        let mut stack = vec![p];
        while let Some(x) = stack.pop() {
            for &d in &deps[x] {
                if seen.insert(d) {
                    stack.push(d);
                }
            }
        }
        seen
    };
    let breaks = |k: usize| -> BTreeSet<usize> {
        let mut hit: BTreeSet<usize> = (0..PACKAGES).filter(|&p| down(p).contains(&k)).collect();
        if let Some((pkg, dependant)) = hidden {
            if pkg == k {
                hit.insert(dependant);
            }
        }
        hit
    };
    g.write("package.json", "{\n  \"name\": \"synthetic\",\n  \"private\": true,\n  \"workspaces\": [\"packages/*\"]\n}\n");
    g.write("README.md", "# synthetic\n");
    for (i, d) in deps.iter().enumerate() {
        let dependencies: Vec<String> = d.iter().map(|j| format!("\"p{j}\": \"workspace:*\"")).collect();
        g.write(&format!("packages/p{i}/package.json"), &format!("{{\n  \"name\": \"p{i}\",\n  \"scripts\": {{ \"test\": \"node test.js\" }},\n  \"dependencies\": {{ {} }}\n}}\n", dependencies.join(", ")));
        g.write(&format!("packages/p{i}/src/index.js"), "export const v = 0;\n");
    }
    g.commit("packages");
    let repo = Repo::open(dir).unwrap();
    let config = gate::init::starter(&repo).unwrap();
    g.write("ci.config.json", &config);
    let mut main = g.commit("config");
    let cfg = Config::parse(&config).unwrap();
    assert_eq!(cfg.checks.len(), PACKAGES, "gate init derives one test check per package");

    // A check's input hash is the content of what its tests read, so the ledger
    // skips any (check, contents) that already passed. The truth tracks the same.
    let mut version = vec![0u64; PACKAGES];
    let key = |version: &[u64], p: usize| -> (usize, Vec<u64>) { (p, down(p).iter().map(|&d| version[d]).collect()) };
    let mut passed: HashSet<(usize, Vec<u64>)> = (0..PACKAGES).map(|p| key(&version, p)).collect();
    let (mut runs, mut jobs) = (Vec::new(), Vec::new());
    let mut t = Truth { cfg, runs: vec![], jobs: vec![], failures: 0, failing_commits: 0, hidden_failures: 0, merged_pulls: 0, minutes_before: 0.0, minutes_after: 0.0 };
    let mut ci = |g: &mut Gen, sha: &str, pull: Option<(u64, &str, &str)>, failing: &BTreeSet<usize>| {
        let id = runs.len() as u64 + 1;
        let created = g.clock + 60;
        runs.push(Run {
            id,
            name: Some("CI".into()),
            event: if pull.is_some() { "pull_request" } else { "push" }.into(),
            conclusion: Some(if failing.is_empty() { "success" } else { "failure" }.into()),
            head_sha: sha.into(),
            head_branch: Some(pull.map(|p| p.1.to_string()).unwrap_or("main".into())),
            run_attempt: Some(1),
            created_at: iso(created),
            pull_requests: pull.map(|(number, branch, base)| PullRef { number, base: "main".into(), base_sha: base.into(), head_ref: branch.into() }).into_iter().collect(),
        });
        for p in 0..PACKAGES {
            let conclusion = if failing.contains(&p) { "failure" } else { "success" };
            jobs.push(Job {
                run_id: id,
                id: id * 100 + p as u64,
                name: format!("p{p}:test"),
                conclusion: Some(conclusion.into()),
                started_at: Some(iso(created + 30)),
                completed_at: Some(iso(created + 30 + JOB_SECONDS)),
                labels: vec!["ubuntu-latest".into()],
                run_attempt: Some(1),
                head_sha: sha.into(),
                steps: vec![Step { name: "Run tests".into(), conclusion: Some(conclusion.into()), started_at: None, completed_at: None }],
            });
        }
    };

    for n in 1..=PULLS as u64 {
        let branch = format!("pr-{n}");
        g.git(&["checkout", "-q", "-b", &branch, &main]);
        let k = match hidden {
            Some((pkg, _)) if n == 1 => pkg,
            _ => rng.below(PACKAGES as u64) as usize,
        };
        // About a third of pull requests push a break first and fix it next.
        let broken_first = n == 1 || rng.below(3) == 0;
        let pushes = 1 + broken_first as u64 + rng.below(2);
        let (mut before, mut after) = (0.0, 0.0);
        for push in 0..pushes {
            let broken = broken_first && push == 0;
            // A later push touches docs only, or another package.
            let touched = if push == 0 || broken_first && push == 1 { Some(k) } else if rng.below(2) == 0 { None } else { Some(rng.below(PACKAGES as u64) as usize) };
            match touched {
                Some(p) => {
                    version[p] += 1;
                    let body = if broken { "throw new Error(\"broken\")" } else { "export const v = 0" };
                    g.write(&format!("packages/p{p}/src/index.js"), &format!("{body}; // pr {n} push {push}\n"));
                }
                None => g.write("README.md", &format!("# synthetic\n\npr {n} push {push}\n")),
            }
            let sha = g.commit(&format!("pr {n} push {push}"));
            let failing = if broken { breaks(k) } else { BTreeSet::new() };
            ci(&mut g, &sha, Some((n, &branch, &main)), &failing);
            // Ground truth: what must run is every check whose read contents never passed.
            let must_run: Vec<usize> = (0..PACKAGES).filter(|&p| !passed.contains(&key(&version, p))).collect();
            before += (PACKAGES as i64 * JOB_SECONDS) as f64 / 60.0;
            // Plus the plan job and one gate job, a billed minute each.
            after += (must_run.len() as i64 * JOB_SECONDS) as f64 / 60.0 + 2.0;
            for p in 0..PACKAGES {
                if !failing.contains(&p) {
                    passed.insert(key(&version, p));
                }
            }
            if !failing.is_empty() {
                t.failing_commits += 1;
                let hidden_here = hidden.map(|(_, d)| failing.contains(&d) && !down(d).contains(&k)).unwrap_or(false);
                t.failures += failing.len() as u64 - hidden_here as u64;
                t.hidden_failures += hidden_here as u64;
            }
        }
        if broken_first {
            assert!(version[k] > 0);
        }
        g.git(&["checkout", "-q", "main"]);
        g.git(&["merge", "-q", "--no-ff", "-m", &format!("merge pr {n}"), &branch]);
        main = g.git(&["rev-parse", "HEAD"]);
        ci(&mut g, &main, None, &BTreeSet::new());
        t.merged_pulls += 1;
        t.minutes_before += before;
        t.minutes_after += after;
    }
    g.git(&["update-ref", "refs/remotes/origin/main", "main"]);
    t.runs = runs;
    t.jobs = jobs;
    t
}

fn save(dir: &Path, t: &Truth) {
    let history = dir.join("history");
    std::fs::create_dir_all(&history).unwrap();
    let lines = |rows: Vec<String>| rows.join("\n") + "\n";
    std::fs::write(history.join("runs.jsonl"), lines(t.runs.iter().map(|r| serde_json::to_string(r).unwrap()).collect())).unwrap();
    std::fs::write(history.join("jobs.jsonl"), lines(t.jobs.iter().map(|j| serde_json::to_string(j).unwrap()).collect())).unwrap();
}

fn replay(repo: &Path, t: &Truth) -> Report {
    let opts = Options { workflow: "CI".into(), records_dir: None, threads: 2, limit: None, sample: None, export_rows: None, tests: Default::default(), holdout_from: None };
    run(repo, &t.cfg, &t.runs, &t.jobs, &opts).unwrap()
}

fn out_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

#[test]
fn replay_matches_the_ground_truth() {
    let dir = out_dir("synthetic");
    let t = generate(&dir.join("repo"), 7, None);
    save(&dir, &t);
    let r = replay(&dir.join("repo"), &t);
    assert!(t.failures > 0 && t.failing_commits > 0);
    assert_eq!((r.misses.len(), r.main_misses.len()), (0, 0), "{:?}", r.misses);
    assert_eq!(r.failures, t.failures);
    assert_eq!(r.failing_commits, t.failing_commits);
    assert_eq!((r.flaky_on_same_hash, r.flaky_on_same_commit, r.inherited_failures), (0, 0, 0));
    // Every check is from the push tier, so the push tier catches everything.
    assert_eq!(r.push_failures_caught, t.failures);
    assert_eq!(r.push_failing_commits_caught, t.failing_commits);
    assert_eq!(r.merged_pulls, t.merged_pulls);
    let n = t.merged_pulls as f64;
    assert!((r.minutes_per_pull_before - t.minutes_before / n).abs() < 1e-9, "before {} vs {}", r.minutes_per_pull_before, t.minutes_before / n);
    assert!((r.minutes_per_pull_after - t.minutes_after / n).abs() < 1e-9, "after {} vs {}", r.minutes_per_pull_after, t.minutes_after / n);
    assert!(r.minutes_per_pull_after < r.minutes_per_pull_before * 0.75, "the dependency graph should save real minutes");
    // Same seed, same history, same commits.
    let again = generate(&out_dir("synthetic-again").join("repo"), 7, None);
    assert_eq!(again.runs.iter().map(|r| &r.head_sha).collect::<Vec<_>>(), t.runs.iter().map(|r| &r.head_sha).collect::<Vec<_>>());
}

/// The control: a dependency no manifest declares. Its failures happen on
/// commits the decision skips, so they must not vanish from the report.
#[test]
fn an_undeclared_dependency_is_not_lost() {
    let dir = out_dir("synthetic-hidden");
    // p7 uses p0 without saying so. Whether p7 declares p0 depends on the
    // seeded graph, so pick a seed where it does not.
    let t = (1..50).map(|seed| generate(&dir.join("repo"), seed, Some((0, 7)))).find(|t| t.hidden_failures > 0).expect("a seed where p7 does not depend on p0");
    save(&dir, &t);
    let r = replay(&dir.join("repo"), &t);
    assert_eq!(r.failures, t.failures);
    // The skipped dependant's failure has the same input hash as its passes, so it
    // cannot be told from a flaky test. It must still be listed for a person to look at.
    let surfaced = r.misses.len() as u64 + r.unexplained.len() as u64 + r.inherited_failures;
    assert_eq!(surfaced, t.hidden_failures, "misses {} unexplained {} inherited {}", r.misses.len(), r.unexplained.len(), r.inherited_failures);
    assert!(!r.unexplained.is_empty());
}
