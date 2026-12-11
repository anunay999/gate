//! Comprehensive integration test suite for soundness fixes, performance
//! invariants, and research features.

use gate::config::{Config, Tier};
use gate::engine::Engine;
use gate::git::Repo;
use gate::learn::{plan, plan_with_options, Action, PlanOptions, PromotePolicy};
use gate::ledger::Ledger;
use gate::predict::{apply_isotonic, fit_isotonic, fit_venn_abers, Model};
use gate::prove::{prove, ProveOptions};
use gate::record::{Code, Layer, Record};
use gate::replay::{
    anytime_upper_bound, bernoulli_ecusum, CheckStats as ReplayCheckStats, Miss, Report, SliceMiss,
};
use gate::score::{score, Targets};
use gate::shard::{
    plan_variance_aware, FileTiming, PRIORITY_DIRECT_IMPORT, PRIORITY_TEST_CHANGED,
};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::{Command, Output};
use std::sync::Arc;

struct TestRepo {
    tmp: tempfile::TempDir,
}

impl TestRepo {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let r = Self { tmp };
        r.git(&["init", "-q", "-b", "main"]);
        r
    }

    fn dir(&self) -> &Path {
        self.tmp.path()
    }

    fn git(&self, args: &[&str]) -> String {
        let out = Command::new("git")
            .args([
                "-c",
                "user.name=gate-test",
                "-c",
                "user.email=gate@example.com",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .current_dir(self.dir())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    }

    fn write(&self, rel: &str, content: &str) {
        let path = self.dir().join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, content).unwrap();
    }

    fn remove(&self, rel: &str) {
        std::fs::remove_file(self.dir().join(rel)).unwrap();
    }

    fn commit(&self, msg: &str) -> String {
        self.git(&["add", "-A"]);
        self.git(&["commit", "-q", "--allow-empty", "-m", msg]);
        self.git(&["rev-parse", "HEAD"])
    }

    fn open(&self) -> Repo {
        Repo::open(self.dir()).unwrap()
    }

    fn gate(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_gate"))
            .arg("--repo")
            .arg(self.dir())
            .args(args)
            .output()
            .unwrap()
    }
}

fn copy_results_to_artifacts(repo_dir: &Path, artifacts_dir: &Path) {
    let src_dir = repo_dir.join(".gate/results");
    let dst_dir = artifacts_dir.join("results");
    std::fs::create_dir_all(&dst_dir).unwrap();
    for entry in std::fs::read_dir(&src_dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_file() {
            std::fs::copy(&p, dst_dir.join(p.file_name().unwrap())).unwrap();
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Draft `push` tier cannot open required checks in `gate verify`
// ---------------------------------------------------------------------------

#[test]
fn draft_push_tier_cannot_open_required_checks_in_verify() {
    let r = TestRepo::new();
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["packages/*"] }"#,
    );
    r.write("packages/app/package.json", r#"{ "name": "app" }"#);
    r.write("packages/app/src/index.js", "export const v = 1;\n");
    r.write(
        "ci.config.json",
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "app:unit": { "project": "app", "command": "true", "from": "push" },
            "app:e2e":  { "project": "app", "command": "true", "from": "ready" }
          }
        }"#,
    );
    let base = r.commit("base");

    r.write("packages/app/src/index.js", "export const v = 2;\n");
    let head = r.commit("change app");

    let artifacts = r.dir().join("artifacts");
    std::fs::create_dir_all(&artifacts).unwrap();
    let rec_path = artifacts.join("decision.json");

    let decide = r.gate(&[
        "decide",
        "--tier",
        "push",
        "--base",
        &base,
        "--head",
        &head,
        "--out",
        rec_path.to_str().unwrap(),
    ]);
    assert!(
        decide.status.success(),
        "decide failed: {}",
        String::from_utf8_lossy(&decide.stderr)
    );
    let rec: Record = serde_json::from_str(&std::fs::read_to_string(&rec_path).unwrap()).unwrap();
    assert_eq!(rec.inputs.tier, Tier::Push);
    assert!(rec.run.iter().any(|x| x.check == "app:unit"));
    assert!(
        rec.skipped
            .iter()
            .any(|s| s.check == "app:e2e" && s.reason.code == Code::DeferredToTier),
        "expected app:e2e to be deferred at push tier: {:#?}",
        rec.skipped
    );

    let run = r.gate(&[
        "run",
        "--record",
        rec_path.to_str().unwrap(),
        "--check",
        "app:unit",
        "--shard",
        "1/1",
    ]);
    assert!(
        run.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    copy_results_to_artifacts(r.dir(), &artifacts);

    // Without --no-fail, verifying a push-tier record with deferred ready checks MUST FAIL.
    let verify_fail = r.gate(&[
        "verify",
        "--artifacts",
        artifacts.to_str().unwrap(),
        "--head",
        &head,
    ]);
    // Closed, but as "waiting for the ready tier" (exit 3), not as a failure.
    assert_eq!(
        verify_fail.status.code(),
        Some(3),
        "gate verify must stay closed on push tier with deferred checks; stdout={}, stderr={}",
        String::from_utf8_lossy(&verify_fail.stdout),
        String::from_utf8_lossy(&verify_fail.stderr)
    );

    // With --write-ledger --no-fail, draft push runs still cache passing push checks.
    let verify_cache = r.gate(&[
        "verify",
        "--artifacts",
        artifacts.to_str().unwrap(),
        "--head",
        &head,
        "--write-ledger",
        "--no-fail",
    ]);
    assert!(
        verify_cache.status.success(),
        "verify --write-ledger --no-fail failed: {}",
        String::from_utf8_lossy(&verify_cache.stderr)
    );

    let unit_hash = &rec.run.iter().find(|x| x.check == "app:unit").unwrap().hash;
    let ledger = Ledger::open(&r.dir().join(".gate/ledger.jsonl")).unwrap();
    assert!(
        ledger.has("app:unit", unit_hash),
        "expected passing push check app:unit to be cached in ledger"
    );

    // A draft whose check failed is a failure (exit 1), not "waiting".
    let empty = r.dir().join("artifacts-without-results");
    std::fs::create_dir_all(&empty).unwrap();
    std::fs::copy(&rec_path, empty.join("decision.json")).unwrap();
    let verify_missing = r.gate(&["verify", "--artifacts", empty.to_str().unwrap(), "--head", &head]);
    assert_eq!(
        verify_missing.status.code(),
        Some(1),
        "a draft with a check that did not pass must fail; stderr={}",
        String::from_utf8_lossy(&verify_missing.stderr)
    );
}

// ---------------------------------------------------------------------------
// 2. Duplicate shard upload cannot satisfy `gate verify`
// ---------------------------------------------------------------------------

#[test]
fn duplicate_shard_upload_cannot_satisfy_verify() {
    let r = TestRepo::new();
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["packages/*"] }"#,
    );
    r.write("packages/app/package.json", r#"{ "name": "app" }"#);
    r.write("packages/app/src/index.js", "export const v = 1;\n");
    r.write(
        "ci.config.json",
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "app:test": { "project": "app", "command": "true", "shards": 2, "from": "ready" }
          }
        }"#,
    );
    let base = r.commit("base");

    r.write("packages/app/src/index.js", "export const v = 2;\n");
    let head = r.commit("change app");

    let artifacts = r.dir().join("artifacts");
    let results_dir = artifacts.join("results");
    std::fs::create_dir_all(&results_dir).unwrap();
    let rec_path = artifacts.join("decision.json");

    let decide = r.gate(&[
        "decide",
        "--tier",
        "ready",
        "--base",
        &base,
        "--head",
        &head,
        "--out",
        rec_path.to_str().unwrap(),
    ]);
    assert!(
        decide.status.success(),
        "decide failed: {}",
        String::from_utf8_lossy(&decide.stderr)
    );
    let rec: Record = serde_json::from_str(&std::fs::read_to_string(&rec_path).unwrap()).unwrap();
    let item = rec.run.iter().find(|x| x.check == "app:test").unwrap();
    assert_eq!(item.shards, 2);

    // Upload TWO passing JSON files that both claim shard "1/2" (shard "2/2" is missing).
    let shard1 = serde_json::json!({
        "check": "app:test",
        "shard": "1/2",
        "hash": item.hash,
        "head": head,
        "passed": true,
        "seconds": 1,
        "why": "PROJECT_CHANGED",
        "cases": []
    });
    std::fs::write(
        results_dir.join("dup_a.json"),
        serde_json::to_string(&shard1).unwrap(),
    )
    .unwrap();
    std::fs::write(
        results_dir.join("dup_b.json"),
        serde_json::to_string(&shard1).unwrap(),
    )
    .unwrap();

    let verify_dup = r.gate(&[
        "verify",
        "--artifacts",
        artifacts.to_str().unwrap(),
        "--head",
        &head,
    ]);
    assert!(
        !verify_dup.status.success(),
        "duplicate shard 1/2 uploads must NOT pass gate verify"
    );

    // Replacing the duplicate with distinct shard "2/2" opens the gate.
    let shard2 = serde_json::json!({
        "check": "app:test",
        "shard": "2/2",
        "hash": item.hash,
        "head": head,
        "passed": true,
        "seconds": 1,
        "why": "PROJECT_CHANGED",
        "cases": []
    });
    std::fs::write(
        results_dir.join("dup_b.json"),
        serde_json::to_string(&shard2).unwrap(),
    )
    .unwrap();

    let verify_ok = r.gate(&[
        "verify",
        "--artifacts",
        artifacts.to_str().unwrap(),
        "--head",
        &head,
    ]);
    assert!(
        verify_ok.status.success(),
        "distinct shards 1/2 and 2/2 must pass gate verify: {}",
        String::from_utf8_lossy(&verify_ok.stderr)
    );
}

// ---------------------------------------------------------------------------
// 3. Partial mapped slice NEVER poisons full-suite ledger hash
// ---------------------------------------------------------------------------

#[test]
fn partial_mapped_slice_never_poisons_full_suite_ledger_hash() {
    let r = TestRepo::new();
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["apps/*"] }"#,
    );
    r.write("apps/web/package.json", r#"{ "name": "web" }"#);
    r.write("apps/web/src/search.mjs", "export const search = 1;\n");
    r.write("apps/web/src/checkout.mjs", "export const checkout = 1;\n");
    r.write("apps/web/fixtures/data.json", r#"{"v":0}"#);
    r.write(
        "apps/web/tests/search.integration.test.mjs",
        "import { search } from '../src/search.mjs';\nexport const s = search;\n",
    );
    r.write(
        "apps/web/tests/checkout.integration.test.mjs",
        "import { checkout } from '../src/checkout.mjs';\nexport const c = checkout;\n",
    );
    let cfg_text = r#"{
      "schema": 1,
      "mode": "enforce",
      "checks": {
        "web:integration": {
          "project": "web",
          "kind": "mapped",
          "command": "true",
          "entrypoints": ["apps/web/tests/*.integration.test.mjs"],
          "from": "ready"
        }
      }
    }"#;
    r.write("ci.config.json", cfg_text);
    let base0 = r.commit("base0");

    // Touch an unmapped fixture in scope on base1, then only search.mjs on head1.
    // On base1..head1: partial slice [search.integration.test.mjs].
    // On base0..head1: full suite (same head1 tree => identical full_hash!).
    r.write("apps/web/fixtures/data.json", r#"{"v":1}"#);
    let base1 = r.commit("update fixture");

    r.write("apps/web/src/search.mjs", "export const search = 2;\n");
    let head1 = r.commit("change search");

    let artifacts = r.dir().join("artifacts");
    std::fs::create_dir_all(&artifacts).unwrap();
    let rec_path = artifacts.join("decision.json");

    let decide = r.gate(&[
        "decide",
        "--tier",
        "ready",
        "--base",
        &base1,
        "--head",
        &head1,
        "--out",
        rec_path.to_str().unwrap(),
    ]);
    assert!(
        decide.status.success(),
        "decide failed: {}",
        String::from_utf8_lossy(&decide.stderr)
    );
    let rec: Record = serde_json::from_str(&std::fs::read_to_string(&rec_path).unwrap()).unwrap();
    let item = rec.run.iter().find(|x| x.check == "web:integration").unwrap();
    assert_eq!(
        item.files.as_deref(),
        Some(&["apps/web/tests/search.integration.test.mjs".to_string()][..])
    );
    let slice_hash = item
        .slice_hash
        .as_deref()
        .expect("partial slice must have distinct slice_hash");
    assert_ne!(slice_hash, item.hash.as_str());

    let run = r.gate(&[
        "run",
        "--record",
        rec_path.to_str().unwrap(),
        "--check",
        "web:integration",
        "--shard",
        "1/1",
    ]);
    assert!(
        run.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    copy_results_to_artifacts(r.dir(), &artifacts);

    let verify = r.gate(&[
        "verify",
        "--artifacts",
        artifacts.to_str().unwrap(),
        "--head",
        &head1,
        "--write-ledger",
    ]);
    assert!(
        verify.status.success(),
        "verify --write-ledger failed: {}",
        String::from_utf8_lossy(&verify.stderr)
    );

    let ledger = Ledger::open(&r.dir().join(".gate/ledger.jsonl")).unwrap();
    assert!(
        ledger.has("web:integration", slice_hash),
        "partial slice hash should be cached in ledger"
    );
    assert!(
        !ledger.has("web:integration", &item.hash),
        "partial slice must NEVER poison the full-suite hash in the ledger"
    );

    let repo = r.open();
    let cfg = Config::parse(cfg_text).unwrap();

    // Re-deciding the exact same partial slice IS a LEDGER_HIT.
    let again_slice = gate::decide_at(
        &repo,
        &cfg,
        &base1,
        &head1,
        Tier::Ready,
        "test",
        &ledger,
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(again_slice.run.is_empty(), "{:#?}", again_slice.run);
    assert!(
        again_slice
            .skipped
            .iter()
            .any(|s| s.check == "web:integration" && s.reason.code == Code::LedgerHit),
        "same partial slice should be LEDGER_HIT: {:#?}",
        again_slice.skipped
    );

    // Deciding a full-suite run on the SAME head1 tree (base0..head1 touches fixture) is NOT a LEDGER_HIT!
    let full_dec = gate::decide_at(
        &repo,
        &cfg,
        &base0,
        &head1,
        Tier::Ready,
        "test",
        &ledger,
        &BTreeMap::new(),
    )
    .unwrap();
    let full_item = full_dec
        .run
        .iter()
        .find(|x| x.check == "web:integration")
        .expect("full-suite decision must run and NOT hit partial-slice ledger entry");
    assert_eq!(full_item.files, None);
    assert_eq!(full_item.hash, item.hash);
}

// ---------------------------------------------------------------------------
// 4. Unclaimed file hashing is NOT diff-dependent (no stale ledger collision)
// ---------------------------------------------------------------------------

#[test]
fn unclaimed_file_hashing_is_not_diff_dependent() {
    let r = TestRepo::new();
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["packages/*"] }"#,
    );
    r.write("packages/math/package.json", r#"{ "name": "math" }"#);
    r.write("packages/math/src/add.js", "export const v = 0;\n");
    r.write("scripts/env.sh", "ENV=v0\n");
    let c0 = r.commit("c0");

    // Commit 1: unclaimed scripts/env.sh = V1, packages/math = P1 -> hash H1
    r.write("scripts/env.sh", "ENV=v1\n");
    r.write("packages/math/src/add.js", "export const v = 1;\n");
    let c1 = r.commit("c1");

    // Commit 2: scripts/env.sh = V2, packages/math = P2
    r.write("scripts/env.sh", "ENV=v2\n");
    r.write("packages/math/src/add.js", "export const v = 2;\n");
    let c2 = r.commit("c2");

    // Commit 3: packages/math reverts to P1 WITHOUT touching scripts/env.sh (still V2) -> hash H3
    r.write("packages/math/src/add.js", "export const v = 1;\n");
    let c3 = r.commit("c3");

    let cfg = Config::parse(
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "math:test": { "project": "math", "kind": "project", "command": "true" }
          }
        }"#,
    )
    .unwrap();
    let repo = r.open();
    let mut engine = Engine::new();
    let f1 = engine.facts(&repo, &cfg, &c0, &c1, &c0).unwrap();
    let f3 = engine.facts(&repo, &cfg, &c2, &c3, &c2).unwrap();

    let h1 = &f1.checks["math:test"].hash;
    let h3 = &f3.checks["math:test"].hash;
    assert_ne!(
        h1, h3,
        "hash must depend on current unclaimed file contents in tree, not only diff-changed unclaimed files"
    );

    // Passing at c1 must NOT produce a stale ledger hit at c3.
    let mut ledger = Ledger::empty();
    ledger.remember("math:test", h1);
    let rec3 = gate::decide_at(
        &repo,
        &cfg,
        &c2,
        &c3,
        Tier::Ready,
        "test",
        &ledger,
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(
        rec3.run.iter().any(|x| x.check == "math:test"),
        "reverted math with changed unclaimed scripts/env.sh must run, not hit stale ledger: {:#?}",
        rec3.skipped
    );
}

// ---------------------------------------------------------------------------
// 5. Deleted setup / code / reads file in mapped check fails open
// ---------------------------------------------------------------------------

#[test]
fn deleted_setup_code_or_reads_file_in_mapped_check_fails_open() {
    let r = TestRepo::new();
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["apps/*"] }"#,
    );
    r.write("apps/web/package.json", r#"{ "name": "web" }"#);
    r.write("apps/web/jest.setup.mjs", "globalThis.SETUP = true;\n");
    r.write("apps/web/src/util.mjs", "export const u = 1;\n");
    r.write("apps/web/src/orphan.mjs", "export const o = 1;\n");
    r.write(
        "apps/web/src/reader.mjs",
        "import { readFileSync } from 'node:fs';\nexport const r = () => readFileSync('apps/web/data/cfg.json');\n",
    );
    r.write("apps/web/data/cfg.json", r#"{"ok":true}"#);
    r.write(
        "apps/web/tests/app.test.mjs",
        "import { u } from '../src/util.mjs';\nimport { r } from '../src/reader.mjs';\nexport const x = [u, r];\n",
    );
    let base = r.commit("base");

    let cfg = Config::parse(
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "web:test": {
              "project": "web",
              "kind": "mapped",
              "command": "true",
              "entrypoints": ["apps/web/tests/*.test.mjs"],
              "reads": {
                "apps/web/src/reader.mjs": ["apps/web/data/**"]
              }
            }
          }
        }"#,
    )
    .unwrap();
    let repo = r.open();

    // Case A: delete implicit setup file jest.setup.mjs
    r.git(&["checkout", "-q", "-B", "del-setup", &base]);
    r.remove("apps/web/jest.setup.mjs");
    let h_setup = r.commit("delete jest.setup.mjs");
    let rec_setup = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_setup,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    let item_setup = rec_setup
        .run
        .iter()
        .find(|x| x.check == "web:test")
        .expect("deleting jest.setup.mjs must select web:test");
    assert_eq!(item_setup.reason.code, Code::UnmappedFileInScope);

    // Case B: delete a declared `reads` target
    r.git(&["checkout", "-q", "-B", "del-reads", &base]);
    r.remove("apps/web/data/cfg.json");
    let h_reads = r.commit("delete reads target");
    let rec_reads = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_reads,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    let item_reads = rec_reads
        .run
        .iter()
        .find(|x| x.check == "web:test")
        .expect("deleting a reads target must select web:test");
    assert!(
        matches!(
            item_reads.reason.code,
            Code::UnmappedFileInScope | Code::TestReadsChangedFile
        ),
        "unexpected reason: {:?}",
        item_reads.reason.code
    );

    // Case C: delete a code file in scope
    r.git(&["checkout", "-q", "-B", "del-code", &base]);
    r.remove("apps/web/src/orphan.mjs");
    let h_code = r.commit("delete code file");
    let rec_code = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_code,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    let item_code = rec_code
        .run
        .iter()
        .find(|x| x.check == "web:test")
        .expect("deleting a code file in scope must fail open");
    assert_eq!(item_code.reason.code, Code::UnmappedFileInScope);
}

// ---------------------------------------------------------------------------
// 6. Python monorepo cross-package workspace imports resolve
// ---------------------------------------------------------------------------

#[test]
fn python_monorepo_cross_package_workspace_imports_resolve() {
    let r = TestRepo::new();
    r.write(
        "pyproject.toml",
        r#"[tool.uv.workspace]
members = ["services/*", "libs/*"]
"#,
    );
    r.write(
        "libs/common/pyproject.toml",
        r#"[project]
name = "common"
version = "0.1.0"
"#,
    );
    r.write("libs/common/src/common/__init__.py", "");
    r.write(
        "libs/common/src/common/util.py",
        "def helper():\n    return 1\n",
    );
    r.write(
        "services/svc_a/pyproject.toml",
        r#"[project]
name = "svc_a"
version = "0.1.0"
dependencies = ["common"]

[tool.uv.sources]
common = { workspace = true }
"#,
    );
    r.write(
        "services/svc_a/tests/test_uses_common.py",
        "from common.util import helper\n\ndef test_helper():\n    assert helper() == 1\n",
    );
    r.write(
        "services/svc_a/tests/test_independent.py",
        "def test_ok():\n    assert True\n",
    );
    let base = r.commit("base");

    r.write(
        "libs/common/src/common/util.py",
        "def helper():\n    return 2\n",
    );
    let head = r.commit("edit common util");

    let cfg = Config::parse(
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "svc_a:test": {
              "project": "svc_a",
              "kind": "mapped",
              "command": "pytest",
              "entrypoints": ["services/svc_a/tests/test_*.py"]
            }
          }
        }"#,
    )
    .unwrap();
    let repo = r.open();
    let rec = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &head,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(rec.fallbacks.is_empty(), "unexpected fallbacks: {:#?}", rec.fallbacks);
    let item = rec
        .run
        .iter()
        .find(|x| x.check == "svc_a:test")
        .expect("editing libs/common/src/common/util.py must select svc_a:test");
    assert_eq!(item.reason.code, Code::TestImportsChangedFile);
    assert_eq!(
        item.files.as_deref(),
        Some(&["services/svc_a/tests/test_uses_common.py".to_string()][..])
    );
}

// ---------------------------------------------------------------------------
// 7. Node `package.json#imports` (`#internal/*`) & TS lexer fixes
// ---------------------------------------------------------------------------

#[test]
fn node_subpath_imports_and_ts_lexer_fixes() {
    let r = TestRepo::new();
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["apps/*"] }"#,
    );
    r.write(
        "apps/web/package.json",
        r##"{
          "name": "web",
          "imports": {
            "#utils": "./src/utils.ts",
            "#internal/*": "./src/internal/*.ts"
          }
        }"##,
    );
    r.write("apps/web/src/utils.ts", "export const u = 1;\n");
    r.write(
        "apps/web/src/internal/fmt.ts",
        "export const fmt = (s: string) => s;\n",
    );
    // Tests:
    // - `import type { Stats } from 'node:fs'` must NOT trigger UNDECLARED_READ
    // - regex literal `/https?:\/\//` must NOT hide the following `#utils` import
    r.write(
        "apps/web/src/service.ts",
        r#"import type { Stats } from 'node:fs';
export type S = Stats;
export const URL_RE = /https?:\/\//;
import { u } from '#utils';
export const value = u;
"#,
    );
    r.write(
        "apps/web/tests/good.test.ts",
        r#"import { value } from '../src/service';
import { fmt } from '#internal/fmt';
export const out = fmt(String(value));
"#,
    );
    r.write("apps/web/tests/other.test.ts", "export const ok = true;\n");
    let base = r.commit("base");

    let cfg = Config::parse(
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "web:test": {
              "project": "web",
              "kind": "mapped",
              "command": "true",
              "entrypoints": ["apps/web/tests/*.test.ts"]
            }
          }
        }"#,
    )
    .unwrap();
    let repo = r.open();

    // 7a. `#utils` after regex `/https?:\/\//` resolves cleanly; `import type` from node:fs does NOT trigger UNDECLARED_READ.
    r.git(&["checkout", "-q", "-B", "edit-utils", &base]);
    r.write("apps/web/src/utils.ts", "export const u = 2;\n");
    let h_utils = r.commit("edit utils");
    let rec_utils = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_utils,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(
        rec_utils.fallbacks.is_empty(),
        "expected no UNDECLARED_READ or UNRESOLVED_IMPORT fallbacks: {:#?}",
        rec_utils.fallbacks
    );
    let item_u = rec_utils
        .run
        .iter()
        .find(|x| x.check == "web:test")
        .expect("editing #utils target must select good.test.ts");
    assert_eq!(item_u.reason.code, Code::TestImportsChangedFile);
    assert_eq!(
        item_u.files.as_deref(),
        Some(&["apps/web/tests/good.test.ts".to_string()][..])
    );

    // 7b. `#internal/*` wildcard subpath resolves cleanly.
    r.git(&["checkout", "-q", "-B", "edit-internal", &base]);
    r.write(
        "apps/web/src/internal/fmt.ts",
        "export const fmt = (s: string) => s.trim();\n",
    );
    let h_int = r.commit("edit internal");
    let rec_int = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_int,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(rec_int.fallbacks.is_empty(), "{:#?}", rec_int.fallbacks);
    let item_i = rec_int.run.iter().find(|x| x.check == "web:test").unwrap();
    assert_eq!(
        item_i.files.as_deref(),
        Some(&["apps/web/tests/good.test.ts".to_string()][..])
    );

    // 7c. Unresolved `#missing` fails open with UNRESOLVED_IMPORT.
    r.git(&["checkout", "-q", "-B", "missing-subpath", &base]);
    r.write(
        "apps/web/tests/other.test.ts",
        "import { nope } from '#missing';\nexport const x = nope;\n",
    );
    let h_miss = r.commit("unresolved #missing");
    let rec_miss = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_miss,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(
        rec_miss
            .fallbacks
            .iter()
            .any(|f| f.code == "UNRESOLVED_IMPORT"),
        "expected UNRESOLVED_IMPORT fallback for #missing: {:#?}",
        rec_miss.fallbacks
    );

    // 7d. Dynamic `import('./dir/' + x)` triggers DYNAMIC_IMPORT fallback.
    r.git(&["checkout", "-q", "-B", "dynamic-imp", &base]);
    r.write(
        "apps/web/tests/other.test.ts",
        "export const load = (x: string) => import('./dir/' + x);\n",
    );
    let h_dyn = r.commit("dynamic import");
    let rec_dyn = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_dyn,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(
        rec_dyn
            .fallbacks
            .iter()
            .any(|f| f.code == "DYNAMIC_IMPORT"),
        "expected DYNAMIC_IMPORT fallback: {:#?}",
        rec_dyn.fallbacks
    );
}

// ---------------------------------------------------------------------------
// 8. Semantic content hashing (`semanticHash: true`)
// ---------------------------------------------------------------------------

#[test]
fn semantic_content_hashing_skips_comment_only_edits_and_runs_logic_edits() {
    let r = TestRepo::new();
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["packages/tsapp"] }"#,
    );
    r.write("packages/tsapp/package.json", r#"{ "name": "tsapp" }"#);
    r.write(
        "packages/tsapp/src/calc.ts",
        "export function add(a: number, b: number) {\n  return a + b;\n}\n",
    );
    r.write(
        "packages/tsapp/tests/calc.test.ts",
        "import { add } from '../src/calc';\nexport const r = add(1, 2);\n",
    );
    r.write(
        "packages/pyapp/pyproject.toml",
        "[project]\nname = \"pyapp\"\nversion = \"0.1.0\"\n",
    );
    r.write(
        "packages/pyapp/src/calc.py",
        "\"\"\"Original docstring.\"\"\"\ndef add(a, b):\n    return a + b\n",
    );
    r.write(
        "packages/pyapp/tests/test_calc.py",
        "from calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
    );
    let base = r.commit("base");

    let cfg = Config::parse(
        r#"{
          "schema": 1,
          "mode": "enforce",
          "projects": {
            "pyapp": { "root": "packages/pyapp", "lang": "python", "pythonRoots": ["packages/pyapp/src"] }
          },
          "checks": {
            "ts:test": {
              "project": "tsapp",
              "kind": "mapped",
              "command": "true",
              "entrypoints": ["packages/tsapp/tests/*.test.ts"],
              "semanticHash": true
            },
            "ts:project": {
              "project": "tsapp",
              "kind": "project",
              "command": "true",
              "semanticHash": true
            },
            "py:test": {
              "project": "pyapp",
              "kind": "mapped",
              "command": "true",
              "entrypoints": ["packages/pyapp/tests/test_*.py"],
              "semanticHash": true
            }
          }
        }"#,
    )
    .unwrap();
    let repo = r.open();

    // Comment / whitespace / docstring-only edits -> Code::NoSemanticChange skip!
    r.git(&["checkout", "-q", "-B", "comments-only", &base]);
    r.write(
        "packages/tsapp/src/calc.ts",
        "/* updated comment */\nexport   function   add(a: number, b: number) {\n  // inline note\n  return a + b;\n}\n",
    );
    r.write(
        "packages/pyapp/src/calc.py",
        "\"\"\"Rewritten docstring.\"\"\"\n# comment\ndef add(a, b):\n    return a + b\n",
    );
    let h_comm = r.commit("comments only");
    let rec_comm = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_comm,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(
        rec_comm.run.is_empty(),
        "comment-only edits should not run semanticHash checks: {:#?}",
        rec_comm.run
    );
    for id in ["ts:test", "ts:project", "py:test"] {
        let sk = rec_comm
            .skipped
            .iter()
            .find(|s| s.check == id)
            .unwrap_or_else(|| panic!("missing skip for {id}"));
        assert_eq!(
            sk.reason.code,
            Code::NoSemanticChange,
            "expected NoSemanticChange for {id}, got {:?}",
            sk.reason.code
        );
    }

    // Real logic edit -> all checks MUST RUN!
    r.git(&["checkout", "-q", "-B", "logic-edit", &base]);
    r.write(
        "packages/tsapp/src/calc.ts",
        "export function add(a: number, b: number) {\n  return a * b;\n}\n",
    );
    r.write(
        "packages/pyapp/src/calc.py",
        "def add(a, b):\n    return a * b\n",
    );
    let h_logic = r.commit("logic edit");
    let rec_logic = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_logic,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    for id in ["ts:test", "ts:project", "py:test"] {
        assert!(
            rec_logic.run.iter().any(|x| x.check == id),
            "logic edit must run {id}: {:#?}",
            rec_logic.skipped
        );
    }
}

// ---------------------------------------------------------------------------
// 9. Barrel-file symbol pruning (`symbolMap: true`)
// ---------------------------------------------------------------------------

#[test]
fn barrel_file_symbol_pruning_skips_unrelated_reexports() {
    let r = TestRepo::new();
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["packages/*"] }"#,
    );
    r.write("packages/ui/package.json", r#"{ "name": "ui" }"#);
    r.write("packages/ui/src/a.ts", "export const a = 1;\n");
    r.write("packages/ui/src/b.ts", "export const b = 2;\n");
    r.write(
        "packages/ui/src/index.ts",
        "export { a } from './a';\nexport { b } from './b';\n",
    );
    r.write(
        "packages/ui/tests/a.test.ts",
        "import { a } from '../src';\nexport const got = a;\n",
    );
    let base = r.commit("base");

    let cfg_pruned = Config::parse(
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "ui:test": {
              "project": "ui",
              "kind": "mapped",
              "command": "true",
              "entrypoints": ["packages/ui/tests/*.test.ts"],
              "symbolMap": true
            }
          }
        }"#,
    )
    .unwrap();
    let cfg_plain = Config::parse(
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "ui:test": {
              "project": "ui",
              "kind": "mapped",
              "command": "true",
              "entrypoints": ["packages/ui/tests/*.test.ts"],
              "symbolMap": false
            }
          }
        }"#,
    )
    .unwrap();
    let repo = r.open();

    // Editing `a.ts` MUST run `ui:test`.
    r.git(&["checkout", "-q", "-B", "edit-a", &base]);
    r.write("packages/ui/src/a.ts", "export const a = 99;\n");
    let h_a = r.commit("edit a.ts");
    let rec_a = gate::decide_at(
        &repo,
        &cfg_pruned,
        &base,
        &h_a,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(rec_a.run.iter().any(|x| x.check == "ui:test"));

    // Editing `b.ts` SKIPS `ui:test` with `symbolMap: true` (and runs with `symbolMap: false`).
    r.git(&["checkout", "-q", "-B", "edit-b", &base]);
    r.write("packages/ui/src/b.ts", "export const b = 99;\n");
    let h_b = r.commit("edit b.ts");
    let rec_b = gate::decide_at(
        &repo,
        &cfg_pruned,
        &base,
        &h_b,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(
        rec_b.run.is_empty(),
        "symbolMap: true should prune unused re-export b.ts: {:#?}",
        rec_b.run
    );
    assert!(rec_b
        .skipped
        .iter()
        .any(|s| s.check == "ui:test" && s.reason.code == Code::NotAffected));

    let rec_b_plain = gate::decide_at(
        &repo,
        &cfg_plain,
        &base,
        &h_b,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(
        rec_b_plain.run.iter().any(|x| x.check == "ui:test"),
        "control: symbolMap: false conservatively follows full barrel"
    );
}

// ---------------------------------------------------------------------------
// 10. Mapped-slice dynamic sharding (no `shards = 1` cliff)
// ---------------------------------------------------------------------------

#[test]
fn mapped_slice_dynamic_sharding_avoids_single_shard_cliff() {
    let r = TestRepo::new();
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["apps/*"] }"#,
    );
    r.write("apps/web/package.json", r#"{ "name": "web" }"#);
    r.write("apps/web/src/shared.mjs", "export const s = 1;\n");
    r.write("apps/web/src/other.mjs", "export const o = 1;\n");
    for i in 1..=6 {
        r.write(
            &format!("apps/web/tests/t{i}.test.mjs"),
            "import { s } from '../src/shared.mjs';\nexport const v = s;\n",
        );
    }
    for i in 7..=8 {
        r.write(
            &format!("apps/web/tests/t{i}.test.mjs"),
            "import { o } from '../src/other.mjs';\nexport const v = o;\n",
        );
    }
    let base = r.commit("base");

    let cfg = Config::parse(
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "web:test": {
              "project": "web",
              "kind": "mapped",
              "command": "true",
              "entrypoints": ["apps/web/tests/*.test.mjs"],
              "shards": 4,
              "estimateSeconds": 240
            }
          }
        }"#,
    )
    .unwrap();
    let repo = r.open();

    // 6 of 8 test files affected => must keep shards > 1 (specifically 3, not collapsed to 1!).
    r.git(&["checkout", "-q", "-B", "big-slice", &base]);
    r.write("apps/web/src/shared.mjs", "export const s = 2;\n");
    let h_big = r.commit("change shared");
    let rec_big = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_big,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    let item_big = rec_big.run.iter().find(|x| x.check == "web:test").unwrap();
    assert_eq!(item_big.files.as_ref().unwrap().len(), 6);
    assert_eq!(item_big.files_total, Some(8));
    assert!(
        item_big.shards > 1 && item_big.shards <= 4,
        "6/8 slice on a 4-shard suite must keep shards > 1, got {}",
        item_big.shards
    );

    // Tiny slice (2 of 8 -> 60s <= target_per_shard) scales down to 1 shard.
    r.git(&["checkout", "-q", "-B", "small-slice", &base]);
    r.write("apps/web/src/other.mjs", "export const o = 2;\n");
    let h_small = r.commit("change other");
    let rec_small = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_small,
        Tier::Ready,
        "test",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    let item_small = rec_small.run.iter().find(|x| x.check == "web:test").unwrap();
    assert_eq!(item_small.files.as_ref().unwrap().len(), 2);
    assert_eq!(item_small.shards, 1);
}

// ---------------------------------------------------------------------------
// 11. `gate learn` & `gate score` block promotion / fail guardrail on
//     `slice_misses` & `unexplained`, plus `RiskBudget` + `pool_by_kind`
// ---------------------------------------------------------------------------

#[test]
fn learn_and_score_block_on_slice_misses_and_unexplained_and_support_risk_budget_pooling() {
    let cfg = Config::parse(
        r#"{
          "schema": 1,
          "mode": "shadow",
          "checks": {
            "a:test": { "project": "a", "kind": "project", "command": "true" },
            "b:test": { "project": "b", "kind": "project", "command": "true" },
            "c:test": { "project": "c", "kind": "project", "command": "true" },
            "web:int": { "project": "web", "kind": "mapped", "command": "true", "entrypoints": ["apps/web/tests/*.test.ts"] }
          }
        }"#,
    )
    .unwrap();

    // 11a. Slice miss fails `score` guardrail AND blocks `learn` promotion.
    let mut r_slice = Report {
        first_run: "2026-01-01T00:00:00Z".into(),
        last_run: "2027-01-01T00:00:00Z".into(),
        pr_commits: 100,
        failures: 50,
        failing_commits: 25,
        push_failures_caught: 50,
        push_failing_commits_caught: 25,
        merged_pulls: 30,
        minutes_per_pull_before: 100.0,
        minutes_per_pull_after: 40.0,
        signal_seconds_before_p50: 300,
        signal_seconds_after_p50: 100,
        decide_ms_p95: 500,
        ..Default::default()
    };
    r_slice.checks.insert(
        "web:int".into(),
        ReplayCheckStats {
            commits: 100,
            would_run: 50,
            failures: 400,
            misses: 0,
            ..Default::default()
        },
    );
    r_slice.slice_misses.push(SliceMiss {
        check: "web:int".into(),
        sha: "deadbeef01".into(),
        tier: "ready".into(),
        pull: Some("42".into()),
        failing: vec!["apps/web/tests/pay.test.ts".into()],
        selected: 1,
        files_total: 10,
        changed: vec!["apps/web/data/rates.json".into()],
    });

    let card = score(&r_slice, &Targets::default());
    assert!(
        card.guardrail_failed,
        "slice_misses must trigger score guardrail failure"
    );
    let miss_row = card.rows.iter().find(|r| r.metric == "misses").unwrap();
    assert_eq!(miss_row.value, Some(1.0));
    assert_eq!(miss_row.pass, Some(false));

    let p_slice = plan(&cfg, &r_slice, 100);
    let step_int = p_slice.steps.iter().find(|s| s.check == "web:int").unwrap();
    assert_eq!(step_int.action, Action::Hold);
    assert!(step_int.why.contains("pay.test.ts"), "{}", step_int.why);

    // 11b. Unexplained skipped failure holds promotion even with 400 own failures & 0 misses.
    let mut r_unexp = Report {
        first_run: "2026-01-01T00:00:00Z".into(),
        last_run: "2027-01-01T00:00:00Z".into(),
        ..Default::default()
    };
    r_unexp.checks.insert(
        "a:test".into(),
        ReplayCheckStats {
            commits: 500,
            would_run: 250,
            failures: 400,
            misses: 0,
            ..Default::default()
        },
    );
    r_unexp.unexplained.push(Miss {
        check: "a:test".into(),
        sha: "cafebabe01".into(),
        tier: "ready".into(),
        pull: Some("9".into()),
        jobs: vec!["a:test".into()],
        changed: vec!["shared/env.json".into()],
        changed_files: 1,
    });
    let p_unexp = plan(&cfg, &r_unexp, 100);
    let step_a = p_unexp.steps.iter().find(|s| s.check == "a:test").unwrap();
    assert_eq!(
        step_a.action,
        Action::Hold,
        "unexplained failure must hold promotion"
    );

    // 11c. RiskBudget + pool_by_kind promotes a zero-miss low-failure check when siblings have 0 misses,
    //      and immediately vetoes pooling if ANY sibling or the check itself has a single miss.
    let mut r_pool = Report {
        first_run: "2026-01-01T00:00:00Z".into(),
        last_run: "2027-01-01T00:00:00Z".into(),
        ..Default::default()
    };
    r_pool.checks.insert(
        "a:test".into(),
        ReplayCheckStats { failures: 30, misses: 0, ..Default::default() },
    );
    r_pool.checks.insert(
        "b:test".into(),
        ReplayCheckStats { failures: 300, misses: 0, ..Default::default() },
    );
    r_pool.checks.insert(
        "c:test".into(),
        ReplayCheckStats { failures: 300, misses: 0, ..Default::default() },
    );

    let opts_no_pool = PlanOptions {
        policy: PromotePolicy::RiskBudget {
            max_escapes_per_year: 0.5,
            min_failures: 25,
        },
        pool_by_kind: false,
        alpha: 0.05,
    };
    let p_no_pool = plan_with_options(&cfg, &r_pool, &opts_no_pool);
    assert_eq!(
        p_no_pool.steps.iter().find(|s| s.check == "a:test").unwrap().action,
        Action::Hold,
        "without pooling, 30 own failures is not enough for 0.5 escapes/yr"
    );

    let opts_pool = PlanOptions {
        pool_by_kind: true,
        ..opts_no_pool
    };
    let p_with_pool = plan_with_options(&cfg, &r_pool, &opts_pool);
    assert_eq!(
        p_with_pool.steps.iter().find(|s| s.check == "a:test").unwrap().action,
        Action::Promote,
        "with pool_by_kind and zero sibling misses, a:test should promote cleanly"
    );

    // Inject a single miss on sibling `b:test` -> vetoes `b:test` AND disables pooling for `a:test`!
    r_pool.checks.get_mut("b:test").unwrap().misses = 1;
    let p_vetoed = plan_with_options(&cfg, &r_pool, &opts_pool);
    assert_eq!(
        p_vetoed.steps.iter().find(|s| s.check == "b:test").unwrap().action,
        Action::Hold
    );
    assert_eq!(
        p_vetoed.steps.iter().find(|s| s.check == "a:test").unwrap().action,
        Action::Hold,
        "any single sibling miss must disable Empirical Bayes pooling"
    );
}

// ---------------------------------------------------------------------------
// 12. SAVI bound + e-CUSUM, Venn-ABERS tied-x calibration, Submodular
//     ChangeRecall push selection, variance-aware LPT + fail-fast ordering,
//     and `prove` mutation testing end-to-end
// ---------------------------------------------------------------------------

#[test]
fn savi_bound_ecusum_and_venn_abers_calibration() {
    // SAVI anytime_upper_bound
    assert_eq!(anytime_upper_bound(0, 0, 0.05), 1.0);
    let b0_100 = anytime_upper_bound(0, 100, 0.05);
    let b0_300 = anytime_upper_bound(0, 300, 0.05);
    let b0_100_tight = anytime_upper_bound(0, 100, 0.005);
    assert!(b0_100 > 0.025 && b0_100 < 0.035, "got {b0_100}");
    assert!(b0_300 < b0_100);
    assert!(b0_100_tight > b0_100);
    let b1_100 = anytime_upper_bound(1, 100, 0.05);
    let b5_100 = anytime_upper_bound(5, 100, 0.05);
    assert!(b1_100 > b0_100 && b1_100 > 0.01 && b1_100 <= 1.0);
    assert!(b5_100 > b1_100 && b5_100 > 0.05 && b5_100 <= 1.0);

    // Bernoulli e-CUSUM drift detector
    let calm = vec![false; 200];
    assert!(bernoulli_ecusum(&calm, 0.01, 0.25, 20.0).is_none());
    let mut drifted = vec![false; 50];
    drifted.extend(std::iter::repeat_n(true, 20));
    let (idx, peak) = bernoulli_ecusum(&drifted, 0.01, 0.25, 20.0)
        .expect("e-CUSUM must detect sustained rate jump");
    assert!((50..70).contains(&idx), "drift index={idx}");
    assert!(peak >= 20.0, "peak={peak}");

    // Tied-x isotonic calibration merges ties cleanly into one block
    let tied = vec![
        (0.5, false, 1.0),
        (0.5, true, 1.0),
        (0.5, false, 1.0),
        (0.5, true, 1.0),
    ];
    let iso_tied = fit_isotonic(&tied);
    assert_eq!(iso_tied.len(), 1, "tied x must collapse into a single block: {iso_tied:?}");
    assert!((apply_isotonic(&iso_tied, 0.5) - 0.5).abs() < 1e-6);

    // Venn-ABERS smooths extreme 0.0 / 1.0 overfitting on sparse calibration sets
    let sparse = vec![
        (0.05, false, 1.0),
        (0.1, false, 1.0),
        (0.2, false, 1.0),
        (0.4, false, 1.0),
        (0.5, false, 1.0),
        (0.8, true, 1.0),
        (0.9, true, 1.0),
    ];
    let iso = fit_isotonic(&sparse);
    let va = fit_venn_abers(&sparse);
    assert_eq!(apply_isotonic(&iso, 0.1), 0.0);
    assert_eq!(apply_isotonic(&iso, 0.9), 1.0);
    let va_lo = apply_isotonic(&va, 0.1);
    let va_hi = apply_isotonic(&va, 0.9);
    assert!(va_lo > 0.0 && va_lo < 0.5, "va_lo={va_lo}");
    assert!(va_hi > 0.5 && va_hi < 1.0, "va_hi={va_hi}");
    assert!(va_lo < va_hi);
    for w in va.windows(2) {
        assert!(w[0][1] <= w[1][1], "Venn-ABERS must stay monotonic: {va:?}");
    }
}

#[test]
fn submodular_change_recall_avoids_pulling_redundant_costly_second_check() {
    let r = TestRepo::new();
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["packages/*"] }"#,
    );
    r.write("packages/p1/package.json", r#"{ "name": "p1" }"#);
    r.write("packages/p2/package.json", r#"{ "name": "p2" }"#);
    r.write("packages/p1/src/index.js", "export const a = 1;\n");
    r.write("packages/p2/src/index.js", "export const b = 1;\n");
    let base = r.commit("base");

    // Constant Schema-2 model predicting p = sigmoid(1.38629436) ≈ 0.80 (score = 800)
    // with late_cost_minutes = 10.0 (600s).
    // Check 1 (p1:e2e, cost=60s): marginal gain = 0.80 * 600 = 480s > 60s -> PULLED!
    //   Remaining uncaught probability = 1 - 0.80 = 0.20.
    // Check 2 (p2:e2e, cost=180s): marginal gain = 0.20 * 0.80 * 600 = 96s < 180s -> NOT pulled redundantly!
    //   (Without submodular discounting, 0.80 * 600 = 480s > 180s would have pulled it!)
    let model = Model::parse(
        br#"{
          "schema": 2,
          "featureNames": ["checkTransRate"],
          "features": ["checkTransRate"],
          "booster": { "base": 1.38629436, "trees": [], "gain": [0.0] },
          "prior": 0.8,
          "checks": {},
          "paths": {},
          "flaky": {},
          "importance": {},
          "trained": { "rows": 100, "positives": 80, "from": 0, "to": 1000, "params": null },
          "calibration": [],
          "lateCostMinutes": 10.0,
          "label": "failure"
        }"#,
    )
    .unwrap();

    let mut cfg = Config::parse(
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "p1:e2e": { "project": "p1", "command": "true", "from": "ready", "estimateSeconds": 60 },
            "p2:e2e": { "project": "p2", "command": "true", "from": "ready", "estimateSeconds": 180 }
          }
        }"#,
    )
    .unwrap();
    cfg.model = Some(Arc::new(model));

    let repo = r.open();

    // Case 1: Both p1 and p2 changed -> p1:e2e pulled forward, costly p2:e2e deferred (submodular)!
    r.git(&["checkout", "-q", "-B", "both", &base]);
    r.write("packages/p1/src/index.js", "export const a = 2;\n");
    r.write("packages/p2/src/index.js", "export const b = 2;\n");
    let h_both = r.commit("both changed");
    let rec_both = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_both,
        Tier::Push,
        "pull_request",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(
        rec_both
            .run
            .iter()
            .any(|x| x.check == "p1:e2e" && x.layer == Layer::Ranked && x.reason.code == Code::RankedHighRisk),
        "p1:e2e should be pulled forward: {:#?}",
        rec_both.run
    );
    assert!(
        rec_both
            .skipped
            .iter()
            .any(|s| s.check == "p2:e2e" && s.reason.code == Code::DeferredToTier),
        "p2:e2e should NOT be pulled redundantly once p1:e2e already covers push with p=0.80: run={:#?}, skipped={:#?}",
        rec_both.run,
        rec_both.skipped
    );

    // Case 2: Only p2 changed -> uncaught=1.0, so p2:e2e IS pulled forward (480s > 180s)!
    r.git(&["checkout", "-q", "-B", "only-p2", &base]);
    r.write("packages/p2/src/index.js", "export const b = 3;\n");
    let h_p2 = r.commit("only p2 changed");
    let rec_p2 = gate::decide_at(
        &repo,
        &cfg,
        &base,
        &h_p2,
        Tier::Push,
        "pull_request",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(
        rec_p2
            .run
            .iter()
            .any(|x| x.check == "p2:e2e" && x.layer == Layer::Ranked),
        "when p2:e2e is the only affected check, it should be pulled forward"
    );
}

#[test]
fn variance_aware_lpt_and_fail_fast_intra_shard_ordering() {
    let files = vec![
        "hi_var_1.test.ts".to_string(),
        "hi_var_2.test.ts".to_string(),
        "stable_1.test.ts".to_string(),
        "stable_2.test.ts".to_string(),
    ];
    let mut stats = BTreeMap::new();
    stats.insert("hi_var_1.test.ts".into(), FileTiming { mean_ms: 10_000, var_ms: 25_000_000, samples: 10 });
    stats.insert("hi_var_2.test.ts".into(), FileTiming { mean_ms: 10_000, var_ms: 25_000_000, samples: 10 });
    stats.insert("stable_1.test.ts".into(), FileTiming { mean_ms: 10_000, var_ms: 0, samples: 10 });
    stats.insert("stable_2.test.ts".into(), FileTiming { mean_ms: 10_000, var_ms: 0, samples: 10 });

    let plan_2 = plan_variance_aware(&files, &BTreeMap::new(), Some(&stats), &HashMap::new(), 2);
    assert_eq!(plan_2.shards.len(), 2);
    let s0_hi = plan_2.shards[0].iter().filter(|f| f.starts_with("hi_var")).count();
    let s1_hi = plan_2.shards[1].iter().filter(|f| f.starts_with("hi_var")).count();
    assert_eq!((s0_hi, s1_hi), (1, 1), "high-variance files must be balanced across shards: {:?}", plan_2.shards);

    // Intra-shard fail-fast ordering: descending priority -> ascending duration -> alphabetical
    let ord_files = vec![
        "slow_plain.test.ts".to_string(),
        "fast_plain.test.ts".to_string(),
        "direct_imp.test.ts".to_string(),
        "changed_test.test.ts".to_string(),
    ];
    let mut known = BTreeMap::new();
    known.insert("slow_plain.test.ts".into(), 8_000);
    known.insert("fast_plain.test.ts".into(), 1_000);
    known.insert("direct_imp.test.ts".into(), 4_000);
    known.insert("changed_test.test.ts".into(), 5_000);
    let mut priorities = HashMap::new();
    priorities.insert("changed_test.test.ts".into(), PRIORITY_TEST_CHANGED);
    priorities.insert("direct_imp.test.ts".into(), PRIORITY_DIRECT_IMPORT);

    let plan_1 = plan_variance_aware(&ord_files, &known, None, &priorities, 1);
    assert_eq!(
        plan_1.shards[0],
        vec![
            "changed_test.test.ts",
            "direct_imp.test.ts",
            "fast_plain.test.ts",
            "slow_plain.test.ts",
        ]
    );
}

#[test]
fn mutation_proving_end_to_end_catches_safe_and_flags_escape() {
    let r = TestRepo::new();
    r.write("app/math.py", "def add(a, b):\n    return a + b\n");
    r.write("hidden/cfg.py", "def enabled():\n    return True\n");
    r.write(
        "app/test_math.py",
        "from app.math import add\nfrom hidden.cfg import enabled\nassert add(2, 3) == 5\nassert enabled()\n",
    );
    let cfg_text = r#"{
      "schema": 1,
      "mode": "shadow",
      "projects": {
        "app": { "root": "app", "lang": "python", "pythonRoots": ["."] },
        "hidden": { "root": "hidden", "lang": "python" }
      },
      "checks": {
        "app:test": {
          "project": "app",
          "kind": "project",
          "command": "PYTHONPATH=. python3 app/test_math.py"
        },
        "leaky:test": {
          "project": "app",
          "alsoProjects": ["hidden"],
          "kind": "mapped",
          "entrypoints": ["app/test_math.py"],
          "unaffectedBy": ["hidden/**"],
          "command": "PYTHONPATH=. python3 app/test_math.py"
        }
      }
    }"#;
    r.write("ci.config.json", cfg_text);
    let head_before = r.commit("init");
    let cfg = Config::parse(cfg_text).unwrap();

    // Safe check: every killed mutant is selected by gate (0 escapes).
    let ok = prove(
        r.dir(),
        &cfg,
        &ProveOptions { check: "app:test".into(), max_mutants: 5, seed: 7 },
    )
    .unwrap();
    assert!(ok.killed >= 1, "{ok:#?}");
    assert_eq!(ok.selected_of_killed, ok.killed);
    assert!(ok.escaped.is_empty(), "{ok:#?}");

    // Unsound check: `unaffectedBy: ["hidden/**"]` causes a concrete escape in `hidden/cfg.py`.
    let leaky = prove(
        r.dir(),
        &cfg,
        &ProveOptions { check: "leaky:test".into(), max_mutants: 10, seed: 7 },
    )
    .unwrap();
    assert!(
        leaky
            .escaped
            .iter()
            .any(|e| e.file == "hidden/cfg.py" && e.check_killed && !e.gate_selected),
        "expected escape in hidden/cfg.py: {leaky:#?}"
    );

    // Original repository HEAD was never mutated.
    assert_eq!(r.git(&["rev-parse", "HEAD"]), head_before);
}

// ---------------------------------------------------------------------------
// 13. Worktree-shared ledger, orphan `refs/gate/ledger` round-trip, and
//     fast `worktree_snapshot`
// ---------------------------------------------------------------------------

#[test]
fn worktree_shared_ledger_git_ref_roundtrip_and_fast_worktree_snapshot() {
    let r = TestRepo::new();
    r.write(".gitignore", ".gate/\n");
    r.write(
        "package.json",
        r#"{ "name": "root", "workspaces": ["packages/*"] }"#,
    );
    r.write("packages/app/package.json", r#"{ "name": "app" }"#);
    r.write("packages/app/src/index.js", "export const v = 1;\n");
    let base = r.commit("base");

    r.write("packages/app/src/index.js", "export const v = 2;\n");
    let head = r.commit("head");

    // 13a. Worktree-shared ledger across linked git worktrees
    let wt_tmp = tempfile::tempdir().unwrap();
    let wt_path = wt_tmp.path().join("wt");
    r.git(&["worktree", "add", "-q", "-b", "wt-branch", wt_path.to_str().unwrap()]);

    let repo_main = r.open();
    let repo_wt = Repo::open(&wt_path).unwrap();
    let mut main_ledger =
        Ledger::open_shared(&repo_main, &r.dir().join(".gate/ledger.jsonl")).unwrap();
    main_ledger
        .add_shared(&repo_main, "app:test", "shared-hash-1", &head)
        .unwrap();

    let wt_ledger = Ledger::open_shared(&repo_wt, &wt_path.join(".gate/ledger.jsonl")).unwrap();
    assert!(
        wt_ledger.has("app:test", "shared-hash-1"),
        "linked git worktree must see entries written via add_shared"
    );

    // 13b. Orphan `refs/gate/ledger` round-trip + commutative union-merge
    let mut l_a = Ledger::empty();
    l_a.remember("a:test", "hash-a");
    l_a.save_git_ref(&repo_main, "refs/gate/ledger").unwrap();

    let mut l_b = Ledger::empty();
    l_b.remember("b:test", "hash-b");
    l_b.save_git_ref(&repo_main, "refs/gate/ledger").unwrap();

    let mut l_loaded = Ledger::empty();
    let added = l_loaded.load_git_ref(&repo_main, "refs/gate/ledger").unwrap();
    assert_eq!(added, 2);
    assert!(l_loaded.has("a:test", "hash-a"));
    assert!(l_loaded.has("b:test", "hash-b"));

    // 13c. Fast `worktree_snapshot`: matches HEAD byte-for-byte when clean, catches dirty edits
    let cfg = Config::parse(
        r#"{
          "schema": 1,
          "mode": "enforce",
          "checks": {
            "app:test": { "project": "app", "kind": "project", "command": "true" }
          }
        }"#,
    )
    .unwrap();
    let rec_head = gate::decide_at(
        &repo_main,
        &cfg,
        &base,
        &head,
        Tier::Ready,
        "local",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    let rec_clean_wt = gate::decide_at(
        &repo_main,
        &cfg,
        &base,
        "WORKTREE",
        Tier::Ready,
        "local",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(rec_head.inputs.tree, rec_clean_wt.inputs.tree);
    assert_eq!(rec_head.run[0].hash, rec_clean_wt.run[0].hash);

    // Make an uncommitted edit and an untracked file; WORKTREE detects both without staging them.
    r.write("packages/app/src/index.js", "export const v = 3;\n");
    r.write("packages/app/src/untracked.js", "export const u = 1;\n");
    let rec_dirty_wt = gate::decide_at(
        &repo_main,
        &cfg,
        &head,
        "WORKTREE",
        Tier::Ready,
        "local",
        &Ledger::empty(),
        &BTreeMap::new(),
    )
    .unwrap();
    let dirty_item = rec_dirty_wt
        .run
        .iter()
        .find(|x| x.check == "app:test")
        .expect("WORKTREE must catch uncommitted edits");
    assert_eq!(dirty_item.reason.code, Code::ProjectChanged);
    assert_ne!(dirty_item.hash, rec_head.run[0].hash);
    assert!(
        !r.git(&["status", "--porcelain"]).is_empty(),
        "worktree_snapshot must not stage or mutate git index"
    );
}

// ---------------------------------------------------------------------------
// 14. Polyglot `gate init` discovery (Rust, Go, pnpm-workspace `!` exclusions)
// ---------------------------------------------------------------------------

#[test]
fn polyglot_init_discovers_rust_go_and_pnpm_exclusions() {
    // 14a. Single-project Rust repo (`Cargo.toml`) discovers fmt / clippy / test
    let rust_repo = TestRepo::new();
    rust_repo.write(
        "Cargo.toml",
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    );
    rust_repo.write("src/main.rs", "fn main() {}\n");
    rust_repo.commit("init rust");
    let rust_cfg = Config::parse(&gate::init::starter(&rust_repo.open()).unwrap()).unwrap();
    assert_eq!(rust_cfg.checks["demo:fmt"].command, "cargo fmt --check");
    assert_eq!(
        rust_cfg.checks["demo:clippy"].command,
        "cargo clippy --all-targets"
    );
    assert_eq!(rust_cfg.checks["demo:test"].command, "cargo test");

    // 14b. Single-project Go repo (`go.mod`) discovers vet / test
    let go_repo = TestRepo::new();
    go_repo.write("go.mod", "module example.com/demo\n\ngo 1.22\n");
    go_repo.write("main.go", "package main\nfunc main() {}\n");
    go_repo.commit("init go");
    let go_cfg = Config::parse(&gate::init::starter(&go_repo.open()).unwrap()).unwrap();
    assert_eq!(go_cfg.checks["demo:vet"].command, "go vet ./...");
    assert_eq!(go_cfg.checks["demo:test"].command, "go test ./...");

    // 14c. `pnpm-workspace.yaml` with `!` exclusions excludes playgrounds
    let pnpm_repo = TestRepo::new();
    pnpm_repo.write(
        "pnpm-workspace.yaml",
        "packages:\n  - 'packages/*'\n  - '!packages/playground*'\n",
    );
    pnpm_repo.write(
        "packages/core/package.json",
        r#"{ "name": "core", "scripts": { "test": "node test.js" } }"#,
    );
    pnpm_repo.write("packages/core/src/index.js", "export const ok = 1;\n");
    pnpm_repo.write(
        "packages/playground-demo/package.json",
        r#"{ "name": "playground-demo", "scripts": { "test": "node test.js" } }"#,
    );
    pnpm_repo.write("packages/playground-demo/src/index.js", "export const p = 1;\n");
    pnpm_repo.commit("init pnpm");
    let pnpm_cfg = Config::parse(&gate::init::starter(&pnpm_repo.open()).unwrap()).unwrap();
    assert!(
        pnpm_cfg.checks.contains_key("core:test"),
        "expected core:test in {:?}",
        pnpm_cfg.checks.keys().collect::<Vec<_>>()
    );
    assert!(
        !pnpm_cfg.checks.keys().any(|k| k.contains("playground")),
        "playground package must be excluded by `!packages/playground*`: {:?}",
        pnpm_cfg.checks.keys().collect::<Vec<_>>()
    );
}
