//! The example monorepo with seeded regressions. Each regression is applied as
//! a commit; the test checks the decision, then really runs the commands to
//! prove the checks it selected catch the break and the ones it skipped pass.

use gate::config::{Config, Tier};
use gate::git::Repo;
use gate::ledger::Ledger;
use gate::record::{Code, Hist, Layer, Record};
use std::collections::BTreeMap;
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

struct Fixture {
    _tmp: tempfile::TempDir,
    dir: PathBuf,
    cfg: Config,
    main: String,
}

fn fixture() -> Fixture {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("repo");
    copy_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/monorepo"), &dir);
    git(&dir, &["init", "-q", "-b", "main"]);
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-q", "-m", "baseline"]);
    let cfg = Config::load(&dir.join("ci.config.json")).unwrap();
    let main = git(&dir, &["rev-parse", "HEAD"]);
    Fixture { _tmp: tmp, dir, cfg, main }
}

impl Fixture {
    /// Commit one edit on a fresh branch off main and return its commit.
    fn change(&self, file: &str, find: &str, replace: &str) -> String {
        git(&self.dir, &["checkout", "-q", "-B", "work", &self.main]);
        let path = self.dir.join(file);
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        assert!(find.is_empty() || text.contains(find), "{file} does not contain {find:?}");
        let next = if find.is_empty() { replace.to_string() } else { text.replacen(find, replace, 1) };
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, next).unwrap();
        git(&self.dir, &["add", "-A"]);
        git(&self.dir, &["commit", "-q", "-m", "change"]);
        git(&self.dir, &["rev-parse", "HEAD"])
    }

    fn decide(&self, head: &str, tier: Tier, ledger: &Ledger) -> Record {
        let repo = Repo::open(&self.dir).unwrap();
        gate::decide_at(&repo, &self.cfg, &self.main, head, tier, "test", ledger, &BTreeMap::new()).unwrap()
    }

    fn passes(&self, check: &str, files: &[String]) -> bool {
        Command::new("sh")
            .arg("-c")
            .arg(&self.cfg.checks[check].command)
            .env("GATE_FILES", files.join(" "))
            .current_dir(&self.dir)
            .output()
            .unwrap()
            .status
            .success()
    }
}

#[test]
fn every_check_passes_on_the_baseline() {
    let f = fixture();
    for id in f.cfg.checks.keys() {
        assert!(f.passes(id, &[]), "{id} should pass before any regression");
    }
}

#[test]
fn seeded_regressions_are_selected_and_caught() {
    let f = fixture();
    let cases: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f.dir.join("regressions.json")).unwrap()).unwrap();
    for case in cases.as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let head = f.change(case["file"].as_str().unwrap(), case["find"].as_str().unwrap(), case["replace"].as_str().unwrap());
        let record = f.decide(&head, Tier::Ready, &Ledger::empty());
        let strs = |v: &serde_json::Value| -> Vec<String> { v.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect() };
        let must_fail = strs(&case["fails"]);

        // Safety: every check the regression breaks is in the required set.
        for id in &must_fail {
            let item = record.run.iter().find(|r| &r.check == id).unwrap_or_else(|| panic!("{name}: {id} was not selected"));
            assert_eq!(item.layer, Layer::Required, "{name}: {id}");
        }
        for id in strs(&case["skipped"]) {
            let skip = record.skipped.iter().find(|s| s.check == id).unwrap_or_else(|| panic!("{name}: {id} was not skipped"));
            assert_eq!(skip.reason.code, Code::NotAffected, "{name}: {id}");
        }
        for (id, files) in case["files"].as_object().unwrap() {
            let item = record.run.iter().find(|r| &r.check == id).unwrap();
            assert_eq!(item.files.clone().unwrap_or_default(), strs(files), "{name}: test files of {id}");
        }
        // Reality: what was selected catches the break, with only the files it
        // was handed; everything else, skipped checks included, still passes.
        for item in &record.run {
            let files = item.files.clone().unwrap_or_default();
            assert_eq!(f.passes(&item.check, &files), !must_fail.contains(&item.check), "{name}: outcome of {}", item.check);
        }
        for skip in &record.skipped {
            assert!(f.passes(&skip.check, &[]), "{name}: skipped check {} fails, so skipping it was a miss", skip.check);
        }
    }
}

#[test]
fn a_lockfile_or_an_unclaimed_file_selects_everything() {
    let f = fixture();
    let head = f.change("bun.lock", "", "# changed\n");
    let record = f.decide(&head, Tier::Ready, &Ledger::empty());
    assert!(record.skipped.is_empty());
    assert!(record.run.iter().all(|r| r.reason.code == Code::GlobalInvalidator));

    let head = f.change("tools/unknown.sh", "", "echo hi\n");
    let record = f.decide(&head, Tier::Ready, &Ledger::empty());
    assert!(record.skipped.is_empty(), "a file nothing claims must fail open");
    assert!(record.run.iter().all(|r| r.reason.code == Code::UnclaimedFile));
}

#[test]
fn an_import_the_map_cannot_resolve_falls_back_to_the_project() {
    let f = fixture();
    let head = f.change("apps/web/src/search.mjs", "export const search", "import \"./missing.mjs\";\nexport const search");
    let record = f.decide(&head, Tier::Ready, &Ledger::empty());
    let item = record.run.iter().find(|r| r.check == "web:integration").unwrap();
    assert_eq!(item.reason.code, Code::MapFallback);
    assert!(item.files.is_none(), "a fallback runs the whole suite");
    assert_eq!(record.fallbacks[0].code, "UNRESOLVED_IMPORT");

    // The same holds for a change that would otherwise be out of the tests' reach.
    git(&f.dir, &["checkout", "-q", "work"]);
    std::fs::write(f.dir.join("apps/web/src/banner.mjs"), "export const banner = () => 'x';\n").unwrap();
    git(&f.dir, &["commit", "-q", "-am", "banner"]);
    let record = f.decide(&git(&f.dir, &["rev-parse", "HEAD"]), Tier::Ready, &Ledger::empty());
    assert!(record.run.iter().any(|r| r.check == "web:integration"));
}

#[test]
fn the_push_tier_defers_heavy_checks_and_ranking_only_adds() {
    let f = fixture();
    let head = f.change("apps/web/src/search.mjs", "i.name.toLowerCase()", "i.name");
    let ready = f.decide(&head, Tier::Ready, &Ledger::empty());
    let push = f.decide(&head, Tier::Push, &Ledger::empty());
    // web:integration is required from ready; the ranking pulls it forward.
    let pulled = push.run.iter().find(|r| r.check == "web:integration").unwrap();
    assert_eq!(pulled.layer, Layer::Ranked);
    assert_eq!(pulled.reason.code, Code::RankedHighRisk);
    // Nothing the ready tier requires is missing from push for any reason but deferral.
    for item in &ready.run {
        let in_push = push.run.iter().any(|r| r.check == item.check);
        let deferred = push.skipped.iter().any(|s| s.check == item.check && s.reason.code == Code::DeferredToTier);
        assert!(in_push || deferred, "{} vanished at push", item.check);
    }

    let mut no_ranking = f.cfg.clone();
    no_ranking.ranking.push_budget = 0;
    let repo = Repo::open(&f.dir).unwrap();
    let push = gate::decide_at(&repo, &no_ranking, &f.main, &head, Tier::Push, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    let skip = push.skipped.iter().find(|s| s.check == "web:integration").unwrap();
    assert_eq!((skip.reason.code, skip.reason.tier), (Code::DeferredToTier, Some(Tier::Ready)));

    // A runner-minute budget pulls forward only what fits in it.
    let mut tight = f.cfg.clone();
    tight.ranking.push_minutes = Some(0);
    let push = gate::decide_at(&repo, &tight, &f.main, &head, Tier::Push, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    assert!(push.skipped.iter().any(|s| s.check == "web:integration" && s.reason.code == Code::DeferredToTier));
    tight.ranking.push_minutes = Some(60);
    let push = gate::decide_at(&repo, &tight, &f.main, &head, Tier::Push, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    assert!(push.run.iter().any(|r| r.check == "web:integration" && r.layer == Layer::Ranked));
}

#[test]
fn the_push_tier_buys_the_most_risk_per_minute() {
    let f = fixture();
    let head = f.change("apps/web/src/search.mjs", "i.name.toLowerCase()", "i.name");
    let mut cfg = f.cfg.clone();
    cfg.checks.get_mut("web:unit").unwrap().from = Tier::Ready;
    cfg.ranking.push_budget = 1;
    cfg.ranking.min_score = 0;
    // web:unit scores higher but costs ten times as much per run.
    let history = BTreeMap::from([
        ("web:unit".to_string(), Hist { p50_seconds: 600, fail_permille: 1000, p90_seconds: 0 }),
        ("web:integration".to_string(), Hist { p50_seconds: 60, fail_permille: 0, p90_seconds: 0 }),
    ]);
    let repo = Repo::open(&f.dir).unwrap();
    let push = gate::decide_at(&repo, &cfg, &f.main, &head, Tier::Push, "test", &Ledger::empty(), &history).unwrap();
    let ranked: Vec<&str> = push.run.iter().filter(|r| r.layer == Layer::Ranked).map(|r| r.check.as_str()).collect();
    assert_eq!(ranked, ["web:integration"]);
}

#[test]
fn the_same_content_is_never_run_twice() {
    let f = fixture();
    let head = f.change("apps/web/src/search.mjs", "term.toLowerCase()", "term.toLowerCase().trim()");
    let first = f.decide(&head, Tier::Ready, &Ledger::empty());
    let mut ledger = Ledger::empty();
    for item in &first.run {
        ledger.remember(&item.check, &item.hash);
    }
    // A re-run, and a rebase that changes no content, are ledger hits.
    let again = f.decide(&head, Tier::Ready, &ledger);
    assert!(again.run.is_empty());
    assert!(again.skipped.iter().filter(|s| first.run.iter().any(|r| r.check == s.check)).all(|s| s.reason.code == Code::LedgerHit));

    git(&f.dir, &["commit", "-q", "--amend", "-m", "same tree, new commit"]);
    let amended = git(&f.dir, &["rev-parse", "HEAD"]);
    assert_ne!(amended, head);
    assert!(f.decide(&amended, Tier::Ready, &ledger).run.is_empty());

    // One more byte of real change and the hit is gone.
    let changed = f.change("apps/web/src/search.mjs", "term.toLowerCase()", "term.trim().toLowerCase()");
    assert!(f.decide(&changed, Tier::Ready, &ledger).run.iter().any(|r| r.check == "web:integration"));
}

#[test]
fn shadow_mode_runs_everything_and_says_what_it_would_skip() {
    let f = fixture();
    let mut cfg = f.cfg.clone();
    cfg.mode = gate::config::Mode::Shadow;
    let head = f.change("docs/notes.md", "# Notes", "# Notes!");
    let repo = Repo::open(&f.dir).unwrap();
    let record = gate::decide_at(&repo, &cfg, &f.main, &head, Tier::Ready, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    assert!(record.skipped.is_empty());
    assert_eq!(record.run.len(), cfg.checks.len());
    for item in &record.run {
        assert_eq!(item.layer, Layer::Shadow);
        assert_eq!(item.would_skip.as_ref().unwrap().code, Code::NotAffected);
    }
}

#[test]
fn a_record_replays_byte_for_byte_and_names_its_policy() {
    let f = fixture();
    let head = f.change("packages/math/index.mjs", "a + b", "b + a");
    let mut ledger = Ledger::empty();
    let first = f.decide(&head, Tier::Ready, &ledger);
    ledger.remember("math:test", &first.run.iter().find(|r| r.check == "math:test").unwrap().hash);
    let repo = Repo::open(&f.dir).unwrap();
    for tier in [Tier::Local, Tier::Push, Tier::Ready, Tier::Main, Tier::Release] {
        let record = f.decide(&head, tier, &ledger);
        // The replay gets no ledger: it must use the lookups the record carries.
        let again = gate::replay_record(&repo, &f.cfg, &record).unwrap();
        assert_eq!(again.to_json(), record.to_json(), "tier {tier:?}");
        let parsed: Record = serde_json::from_str(&record.to_json()).unwrap();
        assert_eq!(parsed.to_json(), record.to_json());
    }
    let mut other = f.cfg.clone();
    other.ranking.push_budget = 3;
    assert!(gate::replay_record(&repo, &other, &f.decide(&head, Tier::Ready, &ledger)).is_err(), "a changed policy must refuse to replay");
}

fn gate_bin(dir: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_gate")).arg("--repo").arg(dir).args(args).output().unwrap();
    (out.status.success(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

#[test]
fn the_gate_stays_closed_without_proof() {
    let f = fixture();
    let head = f.change("apps/web/src/search.mjs", "i.name.toLowerCase()", "i.name");
    let artifacts = f.dir.join(".gate/artifacts");
    std::fs::create_dir_all(&artifacts).unwrap();

    // No decision record: a skipped or crashed plan job proves nothing.
    let (ok, out) = gate_bin(&f.dir, &["verify", "--artifacts", artifacts.to_str().unwrap(), "--head", &head]);
    assert!(!ok && out.contains("no decision record"), "{out}");

    let record_path = artifacts.join("decision.json");
    let record_path = record_path.to_str().unwrap();
    let (ok, out) = gate_bin(&f.dir, &["decide", "--base", &f.main, "--head", &head, "--tier", "ready", "--out", record_path]);
    assert!(ok, "{out}");
    // A record, but no results yet.
    let (ok, out) = gate_bin(&f.dir, &["verify", "--artifacts", artifacts.to_str().unwrap(), "--head", &head]);
    assert!(!ok && out.contains("did not pass"), "{out}");
    // A record for another commit cannot open the gate for this one.
    let (ok, out) = gate_bin(&f.dir, &["verify", "--artifacts", artifacts.to_str().unwrap(), "--head", &f.main]);
    assert!(!ok && out.contains("not for the head"), "{out}");

    // Run what the record requires; the broken suite keeps the gate closed.
    let record: Record = serde_json::from_str(&std::fs::read_to_string(artifacts.join("decision.json")).unwrap()).unwrap();
    for item in &record.run {
        gate_bin(&f.dir, &["run", "--record", record_path, "--check", &item.check]);
    }
    copy_dir(&f.dir.join(".gate/results"), &artifacts.join("results"));
    let (ok, out) = gate_bin(&f.dir, &["verify", "--artifacts", artifacts.to_str().unwrap(), "--head", &head]);
    assert!(!ok && out.contains("web:integration did not pass"), "{out}");
    assert!(!out.contains("web:unit did not pass"), "{out}");
}

#[test]
fn the_gate_opens_when_everything_required_passed_and_fills_the_ledger() {
    let f = fixture();
    let head = f.change("apps/web/src/search.mjs", "term.toLowerCase()", "term.toLowerCase().trim()");
    let artifacts = f.dir.join(".gate/artifacts");
    std::fs::create_dir_all(&artifacts).unwrap();
    let record_path = artifacts.join("decision.json");
    let record_path = record_path.to_str().unwrap();
    gate_bin(&f.dir, &["decide", "--base", &f.main, "--head", &head, "--tier", "ready", "--out", record_path]);
    let record: Record = serde_json::from_str(&std::fs::read_to_string(artifacts.join("decision.json")).unwrap()).unwrap();
    assert!(!record.run.is_empty());
    for item in &record.run {
        let (ok, out) = gate_bin(&f.dir, &["run", "--record", record_path, "--check", &item.check]);
        assert!(ok, "{out}");
    }
    copy_dir(&f.dir.join(".gate/results"), &artifacts.join("results"));
    let (ok, out) = gate_bin(&f.dir, &["verify", "--artifacts", artifacts.to_str().unwrap(), "--head", &head, "--write-ledger"]);
    assert!(ok, "{out}");
    // The next decision for the same content has nothing left to run.
    let (ok, out) = gate_bin(&f.dir, &["decide", "--base", &f.main, "--head", &head, "--tier", "ready", "--json"]);
    assert!(ok, "{out}");
    let next: Record = serde_json::from_str(&out[..out.rfind('}').unwrap() + 1]).unwrap();
    assert!(next.run.is_empty(), "{out}");
}

#[test]
fn the_generated_workflow_is_checked_for_drift() {
    let f = fixture();
    let (ok, _) = gate_bin(&f.dir, &["generate", "--check"]);
    assert!(!ok, "a missing workflow is drift");
    assert!(gate_bin(&f.dir, &["generate"]).0);
    assert!(gate_bin(&f.dir, &["generate", "--check"]).0);
    let path = f.dir.join(".github/workflows/gate.yml");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("if: always()") && text.contains("cancel-in-progress"));
    std::fs::write(&path, text.replace("fail-fast: false", "fail-fast: true")).unwrap();
    assert!(!gate_bin(&f.dir, &["generate", "--check"]).0);
}

#[test]
fn init_writes_a_config_the_engine_accepts() {
    let f = fixture();
    std::fs::remove_file(f.dir.join("ci.config.json")).unwrap();
    let (ok, out) = gate_bin(&f.dir, &["init"]);
    assert!(ok, "{out}");
    let cfg = Config::load(&f.dir.join("ci.config.json")).unwrap();
    assert!(cfg.checks.contains_key("math:test"), "{:?}", cfg.checks.keys());
    assert!(cfg.checks.contains_key("pricing:pytest"));
    assert_eq!(cfg.mode, gate::config::Mode::Shadow);
    assert!(f.dir.join(".github/workflows/gate.yml").exists());
}

#[test]
fn a_file_that_cannot_select_a_check_does_not_change_its_hash() {
    // A test that loads a workspace package by name depends on the whole
    // package. Files the check declares irrelevant must stay out of its hash
    // too, or a docs edit there discards a pass the ledger already holds.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let write = |path: &str, text: &str| {
        std::fs::create_dir_all(dir.join(path).parent().unwrap()).unwrap();
        std::fs::write(dir.join(path), text).unwrap();
    };
    write("package.json", r#"{ "name": "root", "workspaces": ["apps/*", "packages/*"] }"#);
    write("packages/lib/package.json", r#"{ "name": "@x/lib" }"#);
    write("packages/lib/index.mjs", "export const one = 1;\n");
    write("packages/lib/README.md", "lib\n");
    write("apps/web/package.json", r#"{ "name": "web", "dependencies": { "@x/lib": "workspace:*" } }"#);
    write("apps/web/a.test.mjs", "import { one } from \"@x/lib\";\n");
    write(
        "ci.config.json",
        r#"{ "schema": 1, "mode": "enforce", "checks": { "web:test": {
            "project": "web", "kind": "mapped", "command": "true",
            "entrypoints": ["apps/web/*.test.mjs"], "unaffectedBy": ["**/*.md"] } } }"#,
    );
    git(dir, &["init", "-q", "-b", "main"]);
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-q", "-m", "baseline"]);
    let main = git(dir, &["rev-parse", "HEAD"]);
    let cfg = Config::load(&dir.join("ci.config.json")).unwrap();
    let repo = Repo::open(dir).unwrap();
    let hash_after = |file: &str, text: &str| {
        git(dir, &["checkout", "-q", "-B", "work", &main]);
        write("apps/web/a.test.mjs", "import { one } from \"@x/lib\";\n// changed\n");
        write(file, text);
        git(dir, &["add", "-A"]);
        git(dir, &["commit", "-q", "-m", "change"]);
        let record = gate::decide_at(&repo, &cfg, &main, &git(dir, &["rev-parse", "HEAD"]), Tier::Ready, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
        record.run.into_iter().find(|r| r.check == "web:test").unwrap().hash
    };
    let base = hash_after("packages/lib/README.md", "lib\n");
    assert_eq!(hash_after("packages/lib/README.md", "lib, described\n"), base);
    // The package's code is still part of the hash.
    assert_ne!(hash_after("packages/lib/index.mjs", "export const one = 2;\n"), base);
}

#[test]
fn a_script_added_after_setup_is_found_and_added_without_touching_the_rest() {
    let f = fixture();
    let repo = Repo::open(&f.dir).unwrap();
    let ids = |cfg: &Config| gate::init::missing(&repo, cfg).unwrap().into_iter().map(|(id, _)| id).collect::<Vec<_>>();
    let before = ids(&f.cfg);
    assert!(!before.contains(&"web:lint".to_string()));

    f.change("apps/web/package.json", "\"type\": \"module\"", "\"type\": \"module\", \"scripts\": { \"lint\": \"true\" }");
    let missing = gate::init::missing(&repo, &f.cfg).unwrap();
    let (_, lint) = missing.iter().find(|(id, _)| id == "web:lint").expect("the new script is found");
    // Lint is fast work: it belongs on the developer's machine first.
    assert_eq!(lint["from"], "local");

    let text = std::fs::read_to_string(f.dir.join("ci.config.json")).unwrap();
    let updated = Config::parse(&gate::init::add_missing(&text, &missing).unwrap()).unwrap();
    assert!(ids(&updated).is_empty());
    for (id, check) in &f.cfg.checks {
        assert_eq!(updated.checks[id].command, check.command);
    }
}
