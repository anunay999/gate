//! Gate v0.5 integration and empirical evaluation test suite.
//!
//! Covers all 5 hypotheses from the Gate v0.5 specification:
//! - H1a: 30-day adaptive sliding window + 14-day exponential recency decay beats 90d uniform under concept drift
//! - H1b: Low-volume repository adaptively expands the 30-day window without held-out leakage
//! - H2: Persistent OID-keyed parse cache speeds up mapped `decide_at`, shares across worktrees, stays byte-identical, fails open, and never pollutes uninitialized repos
//! - H3: Zero-subprocess toolchain & `envFiles` fingerprinting invalidates on pin/directive changes and ignores unrelated `go.mod`/`Dockerfile` edits
//! - H4: `gate diagnose` dead-glob linting, hotspot diagnostics, 0 false positives on starter `gate init`, and `--fail-on` exit codes
//! - H5: `gate generate --maintain`, drift check, `gate.yml` parse-cache & ledger compaction, and `gate shard advise --apply`

use gate::actions::{Job, Step};
use gate::config::{Config, Tier, ENGINE};
use gate::diagnose::{Finding, FindingKind};
use gate::engine::{extract_dockerfile_from, extract_go_toolchain, Engine, TOOLCHAIN_PIN_FILES};
use gate::generate::{maintain_workflow, workflow, MAINTAIN_WORKFLOW_PATH, WORKFLOW_PATH};
use gate::git::Repo;
use gate::imports::{SharedParseCache, PARSE_CACHE_VERSION};
use gate::ledger::Ledger;
use gate::predict::{Params, Row};
use gate::record::Code;
use gate::shard::{advise_check, apply_advice};
use gate::train::{adaptive_window_start, build2, run2, Options2};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::{Command, Output};
use std::sync::Arc;
use std::time::Instant;

const DAY: i64 = 86_400;

/// Deterministic LCG stream in [0, 1) for reproducible synthetic benchmarks.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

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
        git_in(self.dir(), args)
    }

    fn write(&self, rel: &str, content: &str) {
        let path = self.dir().join(rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, content).unwrap();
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
        gate_in(self.dir(), args)
    }
}

fn git_in(dir: &Path, args: &[&str]) -> String {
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
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {:?} in {} failed: {}",
        args,
        dir.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn gate_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_gate"))
        .arg("--repo")
        .arg(dir)
        .args(args)
        .output()
        .unwrap()
}

// ===========================================================================
// H1a: 30-day adaptive sliding window + exponential decay beats 90d under drift
// ===========================================================================

#[test]
fn thirty_day_adaptive_window_with_decay_beats_90d_under_concept_drift() {
    // 90 days x 20 PRs/day = 1,800 commits with genuine feature-to-label concept drift at Day 50:
    // Overall per-check and per-path-key failure rates stay stationary (~31.5%) across both regimes
    // (so windowed check/key base rates alone cannot solve the shift), while the failure-inducing
    // diff signature flips sharply at Day 50:
    // - Days 0..49 (Regime 1): large config-heavy direct diffs (`files=12, config=4, test=0,
    //   lines=500, proximity=100, PROJECT_CHANGED`) fail 60%; small test-touching dependency diffs
    //   (`files=2, config=0, test=1, lines=30, proximity=50, DEPENDENCY_CHANGED`) fail 3%.
    // - Days 50..89 (Regime 2): config-heavy diffs are stabilized (3% fail), while small
    //   test-touching dependency diffs begin failing 60%.
    // Held-out evaluation: Days 75..89 (split = 75.0 / 90.0, 300 commits).
    let base_t: i64 = 1_700_000_000;
    let mut rng = Lcg(0x5EED_051A);
    let mut rows: Vec<Row> = Vec::with_capacity(1800 * 3);

    for day in 0..90i64 {
        let regime2 = day >= 50;
        for slot in 0..20i64 {
            let idx = day * 20 + slot;
            let t = base_t + day * DAY + slot * 3600;
            let sha = format!("{idx:040x}");
            let pull = Some(format!("#{}", idx + 1));
            let small_dep_diff = slot % 2 == 1;
            let key = if (slot / 2) % 2 == 0 { "apps/ui" } else { "apps/api" };
            let keys = vec![key.to_string()];

            let (files, test_files, config_files, lines, reason_str, proximity) = if small_dep_diff {
                (2usize, 1usize, 0usize, 30u64, "DEPENDENCY_CHANGED", 50u32)
            } else {
                (12usize, 0usize, 4usize, 500u64, "PROJECT_CHANGED", 100u32)
            };

            let fail_p = if (!regime2 && !small_dep_diff) || (regime2 && small_dep_diff) {
                0.60
            } else {
                0.03
            };
            let api_failed = rng.next() < fail_p;
            let ui_failed = rng.next() < fail_p;

            // Check A: api:e2e (deferred candidate)
            rows.push(Row {
                t,
                sha: sha.clone(),
                pull: pull.clone(),
                tier: "ready".into(),
                check: "api:e2e".into(),
                reason: Some(reason_str.into()),
                proximity,
                deferred: true,
                push: false,
                est_seconds: 600,
                billed: 600,
                hash: format!("api-{idx}"),
                outcome: Some(if api_failed { "fail" } else { "pass" }.into()),
                files,
                test_files,
                config_files,
                keys: keys.clone(),
                lines,
                ..Default::default()
            });

            // Check B: ui:e2e (deferred candidate)
            rows.push(Row {
                t,
                sha: sha.clone(),
                pull: pull.clone(),
                tier: "ready".into(),
                check: "ui:e2e".into(),
                reason: Some(reason_str.into()),
                proximity,
                deferred: true,
                push: false,
                est_seconds: 180,
                billed: 180,
                hash: format!("ui-{idx}"),
                outcome: Some(if ui_failed { "fail" } else { "pass" }.into()),
                files,
                test_files,
                config_files,
                keys: keys.clone(),
                lines,
                ..Default::default()
            });

            // Fast required push check
            rows.push(Row {
                t,
                sha,
                pull,
                tier: "ready".into(),
                check: "quick:lint".into(),
                reason: Some("PROJECT_CHANGED".into()),
                proximity: 100,
                deferred: false,
                push: true,
                est_seconds: 60,
                billed: 60,
                hash: format!("lint-{idx}"),
                outcome: Some("pass".into()),
                files,
                test_files,
                config_files,
                keys,
                lines,
                ..Default::default()
            });
        }
    }

    let params = Params { trees: 100, ..Params::default() };

    let opts_30 = Options2 {
        split: 75.0 / 90.0,
        params: params.clone(),
        window_days: Some(30),
        min_positives: 20,
        max_window_days: 90,
        recency_half_life_days: Some(14.0),
        ..Options2::default()
    };
    let opts_90 = Options2 {
        split: 75.0 / 90.0,
        params,
        window_days: Some(90),
        min_positives: 0,
        max_window_days: 90,
        recency_half_life_days: None,
        ..Options2::default()
    };

    let (model_30, _measured_30, eval_30, _) = run2(rows.clone(), &opts_30).unwrap();
    let (_model_90, _measured_90, eval_90, _) = run2(rows, &opts_90).unwrap();

    let s30 = eval_30
        .scorers
        .iter()
        .find(|s| s.name == "evidence model (schema 2)")
        .expect("30d schema-2 scorer present");
    let s90 = eval_90
        .scorers
        .iter()
        .find(|s| s.name == "evidence model (schema 2)")
        .expect("90d schema-2 scorer present");

    let delta_auc = s30.auc - s90.auc;
    let delta_ap = s30.ap - s90.ap;
    let logloss_reduction_pct = (eval_90.logloss_cal - eval_30.logloss_cal) / eval_90.logloss_cal.max(1e-9) * 100.0;

    eprintln!(
        "[H1a] 30d+14d_decay: ROC-AUC={:.4}, PR-AUC={:.4}, logloss_cal={:.4}, brier_cal={:.4}, eff_win={:.1}d, expanded={}, trees={}",
        s30.auc, s30.ap, eval_30.logloss_cal, eval_30.brier_cal, eval_30.effective_window_days, eval_30.window_expanded, eval_30.trees
    );
    eprintln!(
        "[H1a] 90d_uniform:   ROC-AUC={:.4}, PR-AUC={:.4}, logloss_cal={:.4}, brier_cal={:.4}, eff_win={:.1}d, expanded={}, trees={}",
        s90.auc, s90.ap, eval_90.logloss_cal, eval_90.brier_cal, eval_90.effective_window_days, eval_90.window_expanded, eval_90.trees
    );
    eprintln!(
        "[H1a] Delta: dAUC={:+.4}, dAP={:+.4}, logloss_reduction={:+.1}%",
        delta_auc, delta_ap, logloss_reduction_pct
    );

    assert!(
        delta_auc >= 0.05,
        "expected 30d+decay ROC-AUC ({:.4}) to beat 90d ({:.4}) by >= +0.05 (got {:+.4})",
        s30.auc,
        s90.auc,
        delta_auc
    );
    assert!(
        delta_ap >= 0.05,
        "expected 30d+decay PR-AUC ({:.4}) to beat 90d ({:.4}) by >= +0.05 (got {:+.4})",
        s30.ap,
        s90.ap,
        delta_ap
    );
    assert!(
        eval_30.logloss_cal < eval_90.logloss_cal,
        "expected 30d+decay calibrated log-loss ({:.4}) < 90d ({:.4})",
        eval_30.logloss_cal,
        eval_90.logloss_cal
    );
    assert!(!eval_30.window_expanded, "high-volume 30d window should not expand");
    assert!(
        eval_30.effective_window_days <= 31.0,
        "expected ~30d effective window, got {:.1}",
        eval_30.effective_window_days
    );
    assert_eq!(model_30.trained.window_days, Some(30));
    assert_eq!(model_30.trained.half_life_days, Some(14.0));
}

// ===========================================================================
// H1b: Low-volume repository adaptively expands 30d window without leakage
// ===========================================================================

#[test]
fn low_volume_repo_expands_30d_window_adaptively_without_leakage() {
    // 90 days x 2 PRs/day = 180 commits.
    // Split at Day 75 (unit 150):
    // - Days 0..44 (units 0..90): 22 failures on `slow:e2e`
    // - Days 45..74 (units 90..150, last 30d before cut): only 3 failures (units 100, 116, 132)
    // - Days 75..89 (units 150..180, held-out): 3 failures (units 156, 166, 174)
    let base_t: i64 = 1_710_000_000;
    let mut rows: Vec<Row> = Vec::with_capacity(180 * 2);

    let early_fail_units: [i64; 22] = [
        2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74, 78, 82, 86,
    ];
    let recent_fail_units: [i64; 3] = [100, 116, 132];
    let holdout_fail_units: [i64; 3] = [156, 166, 174];

    for day in 0..90i64 {
        for slot in 0..2i64 {
            let idx = day * 2 + slot;
            let t = base_t + day * DAY + slot * 21_600;
            let sha = format!("{idx:040x}");
            let pull = Some(format!("#{}", idx + 1));
            let failed = early_fail_units.contains(&idx)
                || recent_fail_units.contains(&idx)
                || holdout_fail_units.contains(&idx);
            let touches_core = failed || (idx % 5 == 0);
            let keys = if touches_core {
                vec!["apps/core".to_string()]
            } else {
                vec!["apps/docs".to_string()]
            };

            rows.push(Row {
                t,
                sha: sha.clone(),
                pull: pull.clone(),
                tier: "ready".into(),
                check: "slow:e2e".into(),
                reason: Some(if touches_core { "PROJECT_CHANGED" } else { "DEPENDENCY_CHANGED" }.into()),
                proximity: if touches_core { 100 } else { 50 },
                deferred: true,
                push: false,
                est_seconds: 300,
                billed: 300,
                hash: format!("slow-{idx}"),
                outcome: Some(if failed { "fail" } else { "pass" }.into()),
                files: if touches_core { 6 } else { 2 },
                test_files: 1,
                keys: keys.clone(),
                lines: if touches_core { 180 } else { 20 },
                ..Default::default()
            });

            rows.push(Row {
                t,
                sha,
                pull,
                tier: "ready".into(),
                check: "fast:lint".into(),
                reason: Some("PROJECT_CHANGED".into()),
                proximity: 100,
                deferred: false,
                push: true,
                est_seconds: 30,
                billed: 30,
                hash: format!("lint-{idx}"),
                outcome: Some("pass".into()),
                files: 2,
                test_files: 0,
                keys,
                lines: 20,
                ..Default::default()
            });
        }
    }

    let opts = Options2 {
        split: 75.0 / 90.0,
        params: Params { trees: 60, ..Params::default() },
        window_days: Some(30),
        min_positives: 20,
        max_window_days: 90,
        recency_half_life_days: Some(14.0),
        ..Options2::default()
    };

    // Zero-leakage check: mutating ALL held-out outcomes [cut, n) to "fail"
    // must NOT alter `adaptive_window_start(d, cut, &opts)`.
    let cut = 150usize;
    let d_orig = build2(rows.clone(), false, Some(cut));
    let mut rows_mutated = rows.clone();
    for r in &mut rows_mutated {
        if r.t >= base_t + 75 * DAY {
            r.outcome = Some("fail".into());
        }
    }
    let d_mutated = build2(rows_mutated, false, Some(cut));
    let win_orig = adaptive_window_start(&d_orig, cut, &opts);
    let win_mutated = adaptive_window_start(&d_mutated, cut, &opts);
    assert_eq!(
        win_orig, win_mutated,
        "adaptive window selection must be strictly backward-looking with zero held-out leakage"
    );

    let (ship_model, measured_model, eval, _) = run2(rows, &opts).unwrap();

    eprintln!(
        "[H1b] low-volume adaptive floor: window_expanded={}, effective_window_days={:.1}d, fit_positives={}, ship_window_days={:?}, measured_window_days={:?}, half_life={:?}",
        eval.window_expanded,
        eval.effective_window_days,
        eval.fit_positives,
        ship_model.trained.window_days,
        measured_model.trained.window_days,
        ship_model.trained.half_life_days
    );

    assert!(eval.window_expanded, "expected 30d window to expand on low-volume repo");
    assert!(
        eval.effective_window_days > 30.0,
        "expected effective_window_days > 30.0, got {:.1}",
        eval.effective_window_days
    );
    assert!(eval.fit_positives >= 20, "expected >= 20 training positives after expansion, got {}", eval.fit_positives);
    assert!(
        measured_model.trained.window_days.is_some_and(|w| w > 30),
        "expected measured TrainInfo.window_days > 30, got {:?}",
        measured_model.trained.window_days
    );
    assert!(
        ship_model.trained.window_days.is_some_and(|w| w > 30),
        "expected shipped TrainInfo.window_days > 30, got {:?}",
        ship_model.trained.window_days
    );
    assert_eq!(ship_model.trained.half_life_days, Some(14.0));
    assert_eq!(measured_model.trained.half_life_days, Some(14.0));
    assert!(!ship_model.calibration.is_empty(), "shipped model should be calibrated");
}

// ===========================================================================
// H2: Persistent OID-keyed parse cache speedup, worktree sharing & fail-open
// ===========================================================================

#[test]
fn persistent_parse_cache_speeds_up_mapped_decide_shares_across_worktrees_and_is_byte_identical() {
    let tmp = tempfile::tempdir().unwrap();
    let main_dir = tmp.path().join("main");
    let wt_dir = tmp.path().join("wt");
    std::fs::create_dir_all(&main_dir).unwrap();

    git_in(&main_dir, &["init", "-q", "-b", "main"]);

    let write_file = |root: &Path, rel: &str, content: &str| {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, content).unwrap();
    };

    // Build a realistic repo with 120 TS modules + 15 TS tests + 40 Python modules + 5 Python tests = 180 code files.
    write_file(
        &main_dir,
        "package.json",
        r#"{"name":"monorepo","private":true,"workspaces":["apps/*"]}"#,
    );
    write_file(&main_dir, "apps/web/package.json", r#"{"name":"web"}"#);
    write_file(
        &main_dir,
        "apps/py/pyproject.toml",
        "[project]\nname = \"pyapp\"\nversion = \"0.1.0\"\n",
    );

    // 120 TypeScript modules organized into 15 chains of 8 files each.
    for i in 0..120usize {
        let chain_pos = i % 8;
        let import_line = if chain_pos == 0 {
            String::new()
        } else {
            format!("import {{ compute_{} }} from \"./mod_{}\";\n", i - 1, i - 1)
        };
        let call_expr = if chain_pos == 0 {
            format!("{i}")
        } else {
            format!("compute_{}(x) + {i}", i - 1)
        };
        let mut body = format!(
            "// Module {i} in synthetic benchmark\n{import_line}\nexport interface Config_{i} {{\n  readonly id: number;\n  readonly tag: string;\n}}\n\nexport function compute_{i}(x: number): number {{\n  const base = {call_expr};\n  return base * 2 + (x & 7);\n}}\n"
        );
        for k in 0..8 {
            body.push_str(&format!(
                "export const CONST_{i}_{k}: number = {};\nexport function helper_{i}_{k}(v: number): number {{ return v + CONST_{i}_{k}; }}\n",
                i * 10 + k
            ));
        }
        write_file(&main_dir, &format!("apps/web/src/mod_{i}.ts"), &body);
    }

    // 15 mapped TypeScript test entrypoints.
    for t_idx in 0..15usize {
        let tip = t_idx * 8 + 7;
        let content = format!(
            "import {{ compute_{tip} }} from \"../src/mod_{tip}\";\n\nexport function runTest_{t_idx}() {{\n  return compute_{tip}({t_idx});\n}}\n"
        );
        write_file(&main_dir, &format!("apps/web/tests/t_{t_idx}.test.ts"), &content);
    }

    // 40 Python modules organized into 5 chains of 8 files each.
    for i in 0..40usize {
        let chain_pos = i % 8;
        let import_line = if chain_pos == 0 {
            String::new()
        } else {
            format!("from p_{} import calc_{}\n", i - 1, i - 1)
        };
        let expr = if chain_pos == 0 {
            format!("x + {i}")
        } else {
            format!("calc_{}(x) + {i}", i - 1)
        };
        let mut body = format!(
            "\"\"\"Synthetic Python module {i}.\"\"\"\n{import_line}\ndef calc_{i}(x: int) -> int:\n    return {expr}\n"
        );
        for k in 0..6 {
            body.push_str(&format!("def aux_{i}_{k}(v: int) -> int:\n    return v + {}\n", i * 10 + k));
        }
        write_file(&main_dir, &format!("apps/py/src/p_{i}.py"), &body);
    }

    // 5 mapped Python test entrypoints.
    for t_idx in 0..5usize {
        let tip = t_idx * 8 + 7;
        let content = format!(
            "from p_{tip} import calc_{tip}\n\ndef test_chain_{t_idx}():\n    assert calc_{tip}(1) > 0\n"
        );
        write_file(&main_dir, &format!("apps/py/tests/test_{t_idx}.py"), &content);
    }

    let cfg_json = r#"{
  "schema": 1,
  "mode": "enforce",
  "projects": {
    "web": { "root": "apps/web", "lang": "ts" },
    "pyapp": { "root": "apps/py", "lang": "python", "pythonRoots": ["apps/py/src"] }
  },
  "checks": {
    "web:e2e": {
      "project": "web",
      "kind": "mapped",
      "entrypoints": ["apps/web/tests/*.test.ts"],
      "command": "true"
    },
    "py:e2e": {
      "project": "pyapp",
      "kind": "mapped",
      "entrypoints": ["apps/py/tests/test_*.py"],
      "command": "true"
    }
  }
}"#;
    write_file(&main_dir, "ci.config.json", cfg_json);

    // Initialize `.gate/` so local parse-cache.json persists.
    std::fs::create_dir_all(main_dir.join(".gate")).unwrap();
    write_file(&main_dir, ".gate/.gitignore", "*\n");

    git_in(&main_dir, &["add", "-A"]);
    git_in(&main_dir, &["commit", "-q", "-m", "baseline"]);
    let base = git_in(&main_dir, &["rev-parse", "HEAD"]);

    // Commit 1: edit 1 TS module (`mod_0.ts`).
    write_file(
        &main_dir,
        "apps/web/src/mod_0.ts",
        "// edited v1\nexport function compute_0(x: number): number { return x + 100; }\n",
    );
    git_in(&main_dir, &["add", "-A"]);
    git_in(&main_dir, &["commit", "-q", "-m", "edit mod_0"]);
    let head1 = git_in(&main_dir, &["rev-parse", "HEAD"]);

    let repo = Repo::open(&main_dir).unwrap();
    let cfg = Config::load(&main_dir.join("ci.config.json")).unwrap();
    let local_cache = main_dir.join(".gate/parse-cache.json");
    let shared_cache = repo.common_dir().unwrap().join("gate-parse-cache.json");
    assert!(!local_cache.exists());
    assert!(!shared_cache.exists());

    // 1. Cold `decide_at` populates both `.gate/parse-cache.json` and `.git/gate-parse-cache.json`.
    let t_cold_decide = Instant::now();
    let rec_cold1 = gate::decide_at(&repo, &cfg, &base, &head1, Tier::Ready, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    let cold_decide_ms = t_cold_decide.elapsed().as_secs_f64() * 1000.0;
    assert!(rec_cold1.fallbacks.is_empty(), "expected clean import map with zero fallbacks: {:?}", rec_cold1.fallbacks);
    assert!(local_cache.exists(), "expected .gate/parse-cache.json to be persisted");
    assert!(shared_cache.exists(), "expected common_dir()/gate-parse-cache.json to be persisted");

    let persisted = SharedParseCache::open_file(&local_cache).unwrap();
    let (_, _, persisted_len) = persisted.stats();
    assert!(persisted_len >= 180, "expected >= 180 cached parsed blobs, got {persisted_len}");

    // Commit 2: 1-file edit (`mod_8.ts`) to measure cold vs warm on a realistic 1-file diff.
    write_file(
        &main_dir,
        "apps/web/src/mod_8.ts",
        "// edited v2\nexport function compute_8(x: number): number { return x + 200; }\n",
    );
    git_in(&main_dir, &["add", "-A"]);
    git_in(&main_dir, &["commit", "-q", "-m", "edit mod_8"]);
    let head2 = git_in(&main_dir, &["rev-parse", "HEAD"]);

    // Measure cold (no-cache) `Engine::new().facts(...)` vs warm `SharedParseCache::open_shared`.
    let t0 = Instant::now();
    let mut nocache_engine = Engine::new();
    let nocache_facts = nocache_engine.facts(&repo, &cfg, &base, &head2, &base).unwrap();
    let cold_facts_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let rec_nocache = gate::engine::decide(&cfg, &nocache_facts, Tier::Ready, "test", &BTreeMap::new(), &BTreeMap::new(), None).unwrap();

    let warm_cache = SharedParseCache::open_shared(&repo, &local_cache);
    let t1 = Instant::now();
    let mut warm_engine = Engine::with_shared_cache(Arc::clone(&warm_cache));
    let warm_facts = warm_engine.facts(&repo, &cfg, &base, &head2, &base).unwrap();
    let warm_facts_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let rec_warm_engine = gate::engine::decide(&cfg, &warm_facts, Tier::Ready, "test", &BTreeMap::new(), &BTreeMap::new(), None).unwrap();

    let (hits, misses, cache_len) = warm_cache.stats();
    let hit_rate = hits as f64 / (hits + misses).max(1) as f64;
    let speedup = cold_facts_ms / warm_facts_ms.max(0.001);

    let t_warm_decide = Instant::now();
    let rec_warm_decide = gate::decide_at(&repo, &cfg, &base, &head2, Tier::Ready, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    let warm_decide_ms = t_warm_decide.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "[H2] 180-file repo: cold_facts={:.2}ms, warm_facts={:.2}ms (speedup={:.2}x), cold_decide={:.2}ms, warm_decide={:.2}ms, hits={}, misses={}, hit_rate={:.2}%, entries={}",
        cold_facts_ms, warm_facts_ms, speedup, cold_decide_ms, warm_decide_ms, hits, misses, hit_rate * 100.0, cache_len
    );

    assert!(hits >= 175, "expected >= 175 cache hits on 1-file edit, got {hits}");
    assert!(misses <= 2, "expected <= 2 cache misses on 1-file edit, got {misses}");
    assert!(hit_rate >= 0.95, "expected >= 95% cache hit rate, got {:.2}%", hit_rate * 100.0);
    assert!(
        warm_facts_ms < cold_facts_ms,
        "expected warm facts ({:.2}ms) < cold facts ({:.2}ms)",
        warm_facts_ms,
        cold_facts_ms
    );
    // Byte-identical decision JSON regardless of cache state (Engine::decide cold vs warm).
    assert_eq!(rec_warm_engine.to_json(), rec_nocache.to_json(), "warm Engine decision must be byte-identical to cold");

    // 2. Cross-worktree sharing via `--git-common-dir`: new worktree has NO `.gate/parse-cache.json`.
    git_in(&main_dir, &["worktree", "add", "-q", "-b", "wt-eval", wt_dir.to_str().unwrap(), &head2]);
    assert!(!wt_dir.join(".gate/parse-cache.json").exists(), "fresh worktree must not have local .gate/parse-cache.json");

    let wt_repo = Repo::open(&wt_dir).unwrap();
    let wt_cache = SharedParseCache::open_shared(&wt_repo, &wt_dir.join(".gate/parse-cache.json"));
    assert!(wt_cache.stats().2 >= 180, "worktree must load shared parse cache via --git-common-dir");
    let mut wt_engine = Engine::with_shared_cache(Arc::clone(&wt_cache));
    let wt_facts = wt_engine.facts(&wt_repo, &cfg, &base, &head2, &base).unwrap();
    let (wt_hits, wt_misses, _) = wt_cache.stats();
    eprintln!("[H2] worktree cross-share: hits={wt_hits}, misses={wt_misses}");
    assert!(wt_hits >= 175, "expected cross-worktree cache hits >= 175, got {wt_hits}");
    assert_eq!(wt_misses, 0, "expected 0 misses in sibling worktree for identical commit");

    let rec_wt = gate::decide_at(&wt_repo, &cfg, &base, &head2, Tier::Ready, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    assert_eq!(rec_wt.to_json(), rec_warm_decide.to_json(), "worktree decision must be byte-identical to main repo");
    assert_eq!(wt_facts.tree, nocache_facts.tree);

    // Cold no-cache `decide_at` on `head2` must be byte-identical to warm `decide_at`.
    let _ = std::fs::remove_file(&local_cache);
    let _ = std::fs::remove_file(&shared_cache);
    let rec_cold_decide2 = gate::decide_at(&repo, &cfg, &base, &head2, Tier::Ready, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    assert_eq!(
        rec_warm_decide.to_json(),
        rec_cold_decide2.to_json(),
        "warm decide_at decision must be byte-identical to cold decide_at"
    );

    // 3. Corrupt JSON and version-mismatch (`v: 999`) fail open cleanly.
    let corrupt_path = tmp.path().join("corrupt.json");
    std::fs::write(&corrupt_path, "{broken json!!!").unwrap();
    let c_corrupt = SharedParseCache::open_file(&corrupt_path).unwrap();
    assert_eq!(c_corrupt.stats(), (0, 0, 0), "corrupt cache must fail open to empty");

    let future_path = tmp.path().join("future.json");
    std::fs::write(
        &future_path,
        format!(r#"{{"v":{},"entries":{{"ts:deadbeef":{{"t":1765500000,"p":{{}}}}}}}}"#, PARSE_CACHE_VERSION + 998),
    )
    .unwrap();
    let c_future = SharedParseCache::open_file(&future_path).unwrap();
    assert_eq!(c_future.stats(), (0, 0, 0), "version mismatch (v: 999) must fail open to empty");

    // Even if BOTH on-disk caches are corrupted, `decide_at` recovers cleanly and rewrites valid JSON.
    std::fs::write(&local_cache, "NOT JSON").unwrap();
    std::fs::write(&shared_cache, r#"{"v":999,"entries":{}}"#).unwrap();
    let rec_recovered = gate::decide_at(&repo, &cfg, &base, &head2, Tier::Ready, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    assert_eq!(rec_recovered.to_json(), rec_cold_decide2.to_json());
    let healed = SharedParseCache::open_file(&local_cache).unwrap();
    assert!(healed.stats().2 >= 180, "corrupt cache should be healed on next decide_at");

    // 4. Uninitialized repo (no `.gate/` directory) must NEVER create an untracked `.gate/` directory.
    let uninit = TestRepo::new();
    uninit.write("apps/web/package.json", r#"{"name":"web"}"#);
    uninit.write("apps/web/src/a.ts", "export const A = 1;\n");
    uninit.write("apps/web/tests/a.test.ts", "import { A } from '../src/a';\nconsole.log(A);\n");
    uninit.write(
        "ci.config.json",
        r#"{"schema":1,"mode":"enforce","projects":{"web":{"root":"apps/web"}},"checks":{"web:e2e":{"project":"web","kind":"mapped","entrypoints":["apps/web/tests/*.test.ts"],"command":"true"}}}"#,
    );
    let u_base = uninit.commit("init");
    uninit.write("apps/web/src/a.ts", "export const A = 2;\n");
    let u_head = uninit.commit("edit");
    assert!(!uninit.dir().join(".gate").exists());

    let u_repo = uninit.open();
    let u_cfg = Config::load(&uninit.dir().join("ci.config.json")).unwrap();
    let _ = gate::decide_at(&u_repo, &u_cfg, &u_base, &u_head, Tier::Ready, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
    assert!(
        !uninit.dir().join(".gate").exists(),
        "decide_at must NEVER create an untracked .gate/ directory in an uninitialized repo"
    );
    assert!(
        uninit.git(&["status", "--porcelain"]).is_empty(),
        "working tree must remain completely clean after decide_at"
    );
    assert!(
        u_repo.common_dir().unwrap().join("gate-parse-cache.json").exists(),
        "shared cache should still be written inside .git/"
    );
}

// ===========================================================================
// H3: Toolchain & envFiles fingerprinting soundness & precision
// ===========================================================================

#[test]
fn toolchain_fingerprinting_invalidates_on_pin_or_directive_changes_and_ignores_unrelated_edits() {
    assert_eq!(ENGINE, "gate/0.5");

    // Quick sanity check on exported directive extractors.
    assert_eq!(extract_go_toolchain("module x\ngo 1.22 // comment\nrequire foo v1.0.0\n"), "go 1.22");
    assert_eq!(extract_dockerfile_from("# comment\nFROM node:20-alpine AS build\nRUN echo hi\n"), "FROM node:20-alpine AS build");

    let r = TestRepo::new();
    r.write("apps/web/package.json", r#"{"name":"web"}"#);
    r.write("apps/web/src/index.ts", "export const ok = true;\n");
    r.write(".nvmrc", "20.11.0\n");
    r.write(".node-version", "20.11.0\n");
    r.write(".python-version", "3.12.1\n");
    r.write("rust-toolchain.toml", "[toolchain]\nchannel = \"1.80.0\"\n");
    r.write("rust-toolchain", "1.80.0\n");
    r.write(".tool-versions", "nodejs 20.11.0\n");
    r.write("mise.toml", "[tools]\nnode = \"20\"\n");
    r.write(".mise.toml", "[tools]\npython = \"3.12\"\n");
    r.write("config/runtime.env", "NODE_OPTIONS=--max-old-space-size=4096\n");
    r.write(
        "go.mod",
        "module example.com/demo\n\ngo 1.22\n\nrequire (\n\tgithub.com/pkg/errors v0.9.1\n)\n",
    );
    r.write(
        "Dockerfile",
        "# base image\nFROM node:20-alpine AS builder\nRUN echo build-v1\nCOPY . .\n",
    );

    // Claim go.mod & Dockerfile via dedicated rules and pin files via inert rule
    // so they are NOT in `unclaimed`; the ONLY way they influence `web:unit` or
    // `always:check` hashes is through `Engine::toolchain_fingerprint`!
    r.write(
        "ci.config.json",
        r#"{
  "schema": 1,
  "mode": "enforce",
  "projects": { "web": { "root": "apps/web" } },
  "envFiles": ["config/runtime.env"],
  "rules": [
    { "paths": ["go.mod"], "run": ["go:test"], "why": "go module" },
    { "paths": ["Dockerfile"], "run": ["docker:build"], "why": "container build" },
    {
      "paths": [".nvmrc", ".node-version", ".python-version", "rust-toolchain.toml", "rust-toolchain", ".tool-versions", "mise.toml", ".mise.toml"],
      "run": ["none"],
      "why": "isolate pin hash test"
    }
  ],
  "checks": {
    "web:unit": { "project": "web", "command": "true" },
    "go:test": { "command": "true" },
    "docker:build": { "command": "true" },
    "always:check": { "kind": "always", "command": "true" }
  }
}"#,
    );

    let base = r.commit("baseline");
    let repo = r.open();
    let cfg = Config::load(&r.dir().join("ci.config.json")).unwrap();

    let hash_at = |rev: &str, check_id: &str| -> String {
        let mut eng = Engine::new();
        eng.facts(&repo, &cfg, &base, rev, &base).unwrap().checks[check_id].hash.clone()
    };

    let base_web_hash = hash_at(&base, "web:unit");
    let base_always_hash = hash_at(&base, "always:check");

    // Seed a ledger with the baseline `always:check` hash so we can verify real ledger hit vs invalidation.
    let mut ledger = Ledger::empty();
    ledger.remember("always:check", &base_always_hash);

    // 1. Every auto-detected pin file in TOOLCHAIN_PIN_FILES + custom `envFiles` MUST change hashes and invalidate the ledger.
    let pin_mutations: [(&str, &str); 9] = [
        (".nvmrc", "22.0.0\n"),
        (".node-version", "22.0.0\n"),
        (".python-version", "3.13.0\n"),
        ("rust-toolchain.toml", "[toolchain]\nchannel = \"1.82.0\"\n"),
        ("rust-toolchain", "1.82.0\n"),
        (".tool-versions", "nodejs 22.0.0\n"),
        ("mise.toml", "[tools]\nnode = \"22\"\n"),
        (".mise.toml", "[tools]\npython = \"3.13\"\n"),
        ("config/runtime.env", "NODE_OPTIONS=--max-old-space-size=8192\n"),
    ];
    assert_eq!(TOOLCHAIN_PIN_FILES.len(), 8);

    let mut invalidated_count = 0usize;
    for (file, new_content) in pin_mutations {
        let prev = std::fs::read_to_string(r.dir().join(file)).unwrap();
        r.write(file, new_content);
        let head = r.commit(&format!("bump {file}"));

        let web_h = hash_at(&head, "web:unit");
        let always_h = hash_at(&head, "always:check");
        assert_ne!(web_h, base_web_hash, "editing {file} must change web:unit hash");
        assert_ne!(always_h, base_always_hash, "editing {file} must change always:check hash");

        // Ledger hit for baseline must be invalidated: `always:check` must RUN!
        let rec = gate::decide_at(&repo, &cfg, &base, &head, Tier::Ready, "test", &ledger, &BTreeMap::new()).unwrap();
        assert!(
            rec.run.iter().any(|i| i.check == "always:check"),
            "editing {file} must invalidate ledger hit for always:check"
        );
        if file == "config/runtime.env" {
            let web_item = rec.run.iter().find(|i| i.check == "web:unit").expect("envFiles edit must invalidate web:unit");
            assert_eq!(web_item.reason.code, Code::GlobalInvalidator);
        }
        invalidated_count += 1;

        // Restore baseline content for isolated testing of the next file.
        r.write(file, &prev);
        r.commit(&format!("restore {file}"));
    }

    // 2. `go.mod`: editing `require (...)` must NOT change `web:unit` or `always:check` hash (ledger HIT!),
    //    while bumping `go 1.22` -> `go 1.23` MUST change hashes (ledger INVALIDATED!).
    let orig_gomod = std::fs::read_to_string(r.dir().join("go.mod")).unwrap();
    r.write(
        "go.mod",
        "module example.com/demo\n\ngo 1.22\n\nrequire (\n\tgithub.com/pkg/errors v0.9.1\n\tgolang.org/x/sync v0.8.0\n)\n",
    );
    let head_gomod_dep = r.commit("go.mod require dep edit");
    assert_eq!(
        hash_at(&head_gomod_dep, "web:unit"),
        base_web_hash,
        "go.mod require(...) edit must NOT perturb unrelated web:unit hash"
    );
    assert_eq!(
        hash_at(&head_gomod_dep, "always:check"),
        base_always_hash,
        "go.mod require(...) edit must NOT perturb always:check hash"
    );
    let rec_gomod_dep = gate::decide_at(&repo, &cfg, &base, &head_gomod_dep, Tier::Ready, "test", &ledger, &BTreeMap::new()).unwrap();
    assert!(
        rec_gomod_dep.skipped.iter().any(|s| s.check == "always:check" && s.reason.code == Code::LedgerHit),
        "go.mod require(...) edit must preserve always:check LedgerHit"
    );

    r.write(
        "go.mod",
        "module example.com/demo\n\ngo 1.23\n\nrequire (\n\tgithub.com/pkg/errors v0.9.1\n)\n",
    );
    let head_gomod_ver = r.commit("go.mod go 1.23 bump");
    assert_ne!(hash_at(&head_gomod_ver, "web:unit"), base_web_hash, "go 1.22 -> 1.23 must change web:unit hash");
    let rec_gomod_ver = gate::decide_at(&repo, &cfg, &base, &head_gomod_ver, Tier::Ready, "test", &ledger, &BTreeMap::new()).unwrap();
    assert!(
        rec_gomod_ver.run.iter().any(|i| i.check == "always:check"),
        "go 1.22 -> 1.23 must invalidate always:check ledger hit"
    );
    r.write("go.mod", &orig_gomod);
    r.commit("restore go.mod");

    // 3. `Dockerfile`: editing `RUN` / `# comment` must NOT change `web:unit` or `always:check` hash (ledger HIT!),
    //    while bumping `FROM node:20-alpine` -> `FROM node:22-alpine` MUST change hashes (ledger INVALIDATED!).
    let orig_docker = std::fs::read_to_string(r.dir().join("Dockerfile")).unwrap();
    r.write(
        "Dockerfile",
        "# updated comment only\nFROM node:20-alpine AS builder\nRUN echo build-v2 && echo extra\nCOPY . .\n",
    );
    let head_docker_run = r.commit("Dockerfile RUN/comment edit");
    assert_eq!(
        hash_at(&head_docker_run, "web:unit"),
        base_web_hash,
        "Dockerfile RUN/comment edit must NOT perturb unrelated web:unit hash"
    );
    let rec_docker_run = gate::decide_at(&repo, &cfg, &base, &head_docker_run, Tier::Ready, "test", &ledger, &BTreeMap::new()).unwrap();
    assert!(
        rec_docker_run.skipped.iter().any(|s| s.check == "always:check" && s.reason.code == Code::LedgerHit),
        "Dockerfile RUN/comment edit must preserve always:check LedgerHit"
    );

    r.write(
        "Dockerfile",
        "# base image\nFROM node:22-alpine AS builder\nRUN echo build-v1\nCOPY . .\n",
    );
    let head_docker_from = r.commit("Dockerfile FROM bump");
    assert_ne!(hash_at(&head_docker_from, "web:unit"), base_web_hash, "Dockerfile FROM bump must change web:unit hash");
    let rec_docker_from = gate::decide_at(&repo, &cfg, &base, &head_docker_from, Tier::Ready, "test", &ledger, &BTreeMap::new()).unwrap();
    assert!(
        rec_docker_from.run.iter().any(|i| i.check == "always:check"),
        "Dockerfile FROM bump must invalidate always:check ledger hit"
    );
    r.write("Dockerfile", &orig_docker);
    r.commit("restore Dockerfile");

    eprintln!(
        "[H3] toolchain matrix: {}/{} pins+envFiles invalidated (100%), go.mod & Dockerfile directives invalidated (2/2), non-directive edits ignored (2/2, 0% false invalidation)",
        invalidated_count,
        pin_mutations.len()
    );
}

// ===========================================================================
// H4: `gate diagnose` dead-glob linting, hotspots & `--fail-on` exit codes
// ===========================================================================

#[test]
fn diagnose_dead_globs_hotspots_and_fail_on_exit_codes() {
    // Part 1: Fresh `gate init` starter config has 0 dead-glob / Structure false positives.
    let starter = TestRepo::new();
    starter.write(
        "package.json",
        r#"{"name":"starter","private":true,"workspaces":["apps/*"]}"#,
    );
    starter.write(
        "apps/web/package.json",
        r#"{"name":"web","scripts":{"lint":"eslint .","test":"vitest run"}}"#,
    );
    starter.write("apps/web/src/index.ts", "export const x = 1;\n");
    starter.write("README.md", "# Starter\n");
    starter.commit("baseline");

    let init_out = starter.gate(&["init"]);
    assert!(
        init_out.status.success(),
        "gate init failed: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );
    starter.commit("add starter ci.config.json");

    let diag_starter = starter.gate(&["diagnose", "--fail-on", "structure", "--json"]);
    assert_eq!(
        diag_starter.status.code(),
        Some(0),
        "starter gate init config must exit 0 with --fail-on structure; stdout={} stderr={}",
        String::from_utf8_lossy(&diag_starter.stdout),
        String::from_utf8_lossy(&diag_starter.stderr)
    );
    let starter_findings: Vec<Finding> = serde_json::from_slice(&diag_starter.stdout).unwrap();
    let starter_structure = starter_findings.iter().filter(|f| f.kind == FindingKind::Structure).count();
    assert_eq!(starter_structure, 0, "starter config must have 0 Structure findings: {starter_findings:#?}");

    // Part 2: Planted dead globs in every config field -> all caught as Structure;
    // `--fail-on structure` exits 1, omitted `--fail-on` exits 0.
    let dead = TestRepo::new();
    dead.write("apps/web/package.json", r#"{"name":"web"}"#);
    dead.write("apps/web/src/index.ts", "export const ok = 1;\n");
    dead.write("apps/web/src/reader.ts", "export const r = 1;\n");
    dead.write("apps/web/src/ok-reader.ts", "export const okr = 1;\n");
    dead.write("apps/web/tests/a.test.ts", "import { ok } from '../src/index';\nconsole.log(ok);\n");
    dead.write(
        "ci.config.json",
        r#"{
  "schema": 1,
  "projects": { "web": { "root": "apps/web" } },
  "envFiles": ["config/missing.env"],
  "databases": { "primary": ["db/missing-migrations/**"] },
  "generatedSources": {
    "apps/web/dist/schema.ts": ["apps/web/missing-schema.graphql"],
    "apps/web/dist/empty.ts": []
  },
  "rules": [
    { "paths": ["apps/web/missing-rule/**"], "run": ["web:e2e"], "why": "dead non-inert rule" },
    { "paths": [".changeset/**"], "run": ["none"], "why": "defensive inert rule" }
  ],
  "checks": {
    "web:e2e": {
      "project": "web",
      "kind": "mapped",
      "entrypoints": ["apps/web/tests/*.test.ts"],
      "inputs": ["apps/web/missing-input.sql"],
      "unaffectedBy": ["apps/web/missing-ignore/**"],
      "reads": {
        "apps/web/src/deleted-reader.ts": ["apps/web/src/index.ts"],
        "apps/web/src/reader.ts": ["apps/web/missing-fixture.json"],
        "apps/web/src/ok-reader.ts": []
      },
      "command": "true"
    }
  }
}"#,
    );
    dead.commit("planted dead globs");

    // Omitted `--fail-on` exits 0 even when findings exist.
    let diag_no_fail = dead.gate(&["diagnose", "--json"]);
    assert_eq!(diag_no_fail.status.code(), Some(0), "omitted --fail-on must exit 0");
    let dead_findings: Vec<Finding> = serde_json::from_slice(&diag_no_fail.stdout).unwrap();

    let expected_dead = [
        "apps/web/src/deleted-reader.ts",
        "apps/web/missing-fixture.json",
        "apps/web/missing-input.sql",
        "apps/web/missing-ignore/**",
        "apps/web/missing-schema.graphql",
        "apps/web/dist/empty.ts",
        "apps/web/missing-rule/**",
        "db/missing-migrations/**",
        "config/missing.env",
    ];
    for needle in expected_dead {
        assert!(
            dead_findings
                .iter()
                .any(|f| f.kind == FindingKind::Structure && (f.file.as_deref() == Some(needle) || f.what.contains(needle))),
            "expected Structure finding for planted dead glob `{needle}`; findings={dead_findings:#?}"
        );
    }
    // Inert `run: ["none"]` rule and valid `[]` reads must NOT be flagged!
    assert!(
        !dead_findings.iter().any(|f| f.file.as_deref() == Some(".changeset/**") || f.what.contains(".changeset/**")),
        "inert run:[\"none\"] rule must not produce a dead-glob finding"
    );
    assert!(
        !dead_findings.iter().any(|f| f.file.as_deref() == Some("apps/web/src/ok-reader.ts")),
        "valid empty [] reads entry must not produce a dead-glob finding"
    );

    // `--fail-on structure` exits 1 and still prints full JSON output.
    let diag_fail_struct = dead.gate(&["diagnose", "--fail-on", "structure", "--json"]);
    assert_eq!(diag_fail_struct.status.code(), Some(1), "--fail-on structure must exit 1 on dead globs");
    let parsed_fail: Vec<Finding> = serde_json::from_slice(&diag_fail_struct.stdout).unwrap();
    assert!(!parsed_fail.is_empty());

    // Part 3: Over-broad `globalInvalidators` ("**/*.json") + `generated` without `generatedSources`
    // -> caught as Imprecise; `--fail-on structure` exits 0, `--fail-on imprecise` & `--fail-on any` exit 1.
    let hot = TestRepo::new();
    hot.write("apps/web/package.json", r#"{"name":"web"}"#);
    hot.write("apps/web/src/index.ts", "export const v = 1;\n");
    hot.write(
        "apps/web/tests/a.test.ts",
        "import { client } from '../dist/generated-client';\nconsole.log(client);\n",
    );
    // Add >= 25 total files including >= 6 `.json` files so `**/*.json` hits >= 5 files & >= 10%.
    for i in 0..8 {
        hot.write(&format!("apps/web/fixtures/f_{i}.json"), &format!("{{\"id\":{i}}}\n"));
    }
    for i in 0..16 {
        hot.write(&format!("apps/web/src/m_{i}.ts"), &format!("export const m_{i} = {i};\n"));
    }
    hot.write(
        "ci.config.json",
        r#"{
  "schema": 1,
  "projects": { "web": { "root": "apps/web" } },
  "globalInvalidators": ["**/*.json"],
  "generated": ["**/dist/**"],
  "checks": {
    "web:e2e": {
      "project": "web",
      "kind": "mapped",
      "entrypoints": ["apps/web/tests/*.test.ts"],
      "command": "true"
    }
  }
}"#,
    );
    hot.commit("hotspots");

    let hot_struct = hot.gate(&["diagnose", "--fail-on", "structure", "--json"]);
    assert_eq!(
        hot_struct.status.code(),
        Some(0),
        "--fail-on structure must exit 0 when only Imprecise findings exist; stdout={} stderr={}",
        String::from_utf8_lossy(&hot_struct.stdout),
        String::from_utf8_lossy(&hot_struct.stderr)
    );
    let hot_findings: Vec<Finding> = serde_json::from_slice(&hot_struct.stdout).unwrap();
    assert!(
        hot_findings
            .iter()
            .any(|f| f.kind == FindingKind::Imprecise && f.file.as_deref() == Some("**/*.json")),
        "expected Imprecise finding for over-broad globalInvalidators `**/*.json`: {hot_findings:#?}"
    );
    assert!(
        hot_findings
            .iter()
            .any(|f| f.kind == FindingKind::Imprecise && f.what.contains("generatedSources")),
        "expected Imprecise finding for generated fallback without generatedSources: {hot_findings:#?}"
    );

    let hot_imprecise = hot.gate(&["diagnose", "--fail-on", "imprecise"]);
    assert_eq!(hot_imprecise.status.code(), Some(1), "--fail-on imprecise must exit 1");

    let hot_any = hot.gate(&["diagnose", "--fail-on", "any"]);
    assert_eq!(hot_any.status.code(), Some(1), "--fail-on any must exit 1");

    let hot_other = hot.gate(&["diagnose", "--fail-on", "broken,flaky"]);
    assert_eq!(hot_other.status.code(), Some(0), "--fail-on broken,flaky must exit 0 when only imprecise exists");

    let hot_bad = hot.gate(&["diagnose", "--fail-on", "nonsense"]);
    assert!(!hot_bad.status.success(), "unknown --fail-on value must fail with CLI error");

    eprintln!(
        "[H4] starter_structure_fp={}, planted_dead_recall={}/{}, hotspots_detected={}",
        starter_structure,
        expected_dead.len(),
        expected_dead.len(),
        hot_findings.iter().filter(|f| f.kind == FindingKind::Imprecise).count()
    );
}

// ===========================================================================
// H5: Self-maintaining CI workflow generator, drift check & `shard advise --apply`
// ===========================================================================

fn make_job(id: u64, name: &str, steps: &[(&str, i64)]) -> Job {
    let stamp = |secs: i64| format!("2026-01-01T00:{:02}:{:02}Z", secs / 60, secs % 60);
    let mut t = 0i64;
    let steps = steps
        .iter()
        .map(|(n, secs)| {
            let s = Step {
                name: (*n).to_string(),
                conclusion: Some("success".into()),
                started_at: Some(stamp(t)),
                completed_at: Some(stamp(t + *secs)),
            };
            t += *secs;
            s
        })
        .collect();
    Job {
        run_id: id,
        id,
        name: name.into(),
        conclusion: Some("success".into()),
        started_at: Some(stamp(0)),
        completed_at: Some(stamp(t)),
        labels: vec![],
        run_attempt: Some(1),
        head_sha: format!("{id:040x}"),
        steps,
    }
}

#[test]
fn maintain_workflow_generation_drift_check_and_shard_advise_apply() {
    let r = TestRepo::new();
    r.write("apps/web/package.json", r#"{"name":"web"}"#);
    r.write("apps/api/package.json", r#"{"name":"api"}"#);
    r.write(
        "ci.config.json",
        r#"{
  "schema": 1,
  "projects": {
    "web": { "root": "apps/web" },
    "api": { "root": "apps/api" }
  },
  "checks": {
    "web:types": {
      "project": "web",
      "ciJobs": ["Web: types"],
      "command": "bun run lint && bun run tsc",
      "estimateSeconds": 250
    },
    "api:lint": {
      "project": "api",
      "ciJobs": ["API: lint"],
      "command": "bun run lint",
      "estimateSeconds": 40
    }
  }
}
"#,
    );
    r.commit("initial");

    // 1. `gate generate --maintain` generates BOTH `gate.yml` and `gate-maintain.yml`.
    let gen_out = r.gate(&["generate", "--maintain"]);
    assert!(
        gen_out.status.success(),
        "gate generate --maintain failed: {}",
        String::from_utf8_lossy(&gen_out.stderr)
    );

    let gate_yml = std::fs::read_to_string(r.dir().join(WORKFLOW_PATH)).unwrap();
    let maintain_yml = std::fs::read_to_string(r.dir().join(MAINTAIN_WORKFLOW_PATH)).unwrap();

    // Verify `gate.yml` parse-cache restore/save and ledger compaction in `verify`.
    assert!(gate_yml.contains("name: Restore parse cache"), "{gate_yml}");
    assert!(gate_yml.contains("gate-parse-v1-${{ github.sha }}"), "{gate_yml}");
    assert!(gate_yml.contains("name: Save parse cache"), "{gate_yml}");
    assert!(gate_yml.contains("gate-parse-v1-${{ hashFiles('.gate/parse-cache.json') }}"), "{gate_yml}");
    let rec_pos = gate_yml.find("name: Record passes").expect("Record passes step");
    let compact_pos = gate_yml.find("gate ledger compact --max-age-days 30").expect("Compact step");
    let save_pos = gate_yml.rfind("gate-ledger-${{ github.run_id }}").expect("Save ledger step");
    assert!(
        rec_pos < compact_pos && compact_pos < save_pos,
        "ledger compaction must run between Record passes and Save ledger"
    );

    // Verify `gate-maintain.yml` default v0.5 contents.
    for needle in [
        "cron: \"0 6 * * 1\"",
        "workflow_dispatch: {}",
        "gate init --update",
        "date -u -d \"30 days ago\"",
        "gate fetch",
        "gate replay --history .gate/history",
        "gate learn --report .gate/replay.json --policy risk-budget --max-escapes-per-year 0.5 --apply",
        "gate train --rows .gate/rows.jsonl --window-days 30",
        "gate ledger compact --max-age-days 30",
        "gate generate --maintain",
        "gh pr create",
        "gh pr edit",
        "git push --force-with-lease",
    ] {
        assert!(maintain_yml.contains(needle), "gate-maintain.yml missing `{needle}`:\n{maintain_yml}");
    }

    // Drift check passes when fresh and fails when modified.
    let chk_ok = r.gate(&["generate", "--maintain", "--check"]);
    assert!(chk_ok.status.success(), "generate --maintain --check should pass");

    r.write(MAINTAIN_WORKFLOW_PATH, &format!("{maintain_yml}# manual drift\n"));
    let chk_drift = r.gate(&["generate", "--maintain", "--check"]);
    assert!(!chk_drift.status.success(), "generate --maintain --check must fail on drift");

    // 2. `maintain.enabled: true` with `proveChecks` enables auto-generation without `--maintain`.
    let cfg_with_maintain = r#"{
  "schema": 1,
  "maintain": {
    "enabled": true,
    "windowDays": 30,
    "proveChecks": ["web:types"],
    "proveMutants": 20
  },
  "projects": {
    "web": { "root": "apps/web" },
    "api": { "root": "apps/api" }
  },
  "checks": {
    "web:types": {
      "project": "web",
      "ciJobs": ["Web: types"],
      "command": "bun run lint && bun run tsc",
      "estimateSeconds": 250
    },
    "api:lint": {
      "project": "api",
      "ciJobs": ["API: lint"],
      "command": "bun run lint",
      "estimateSeconds": 40
    }
  }
}
"#;
    r.write("ci.config.json", cfg_with_maintain);

    let gen_auto = r.gate(&["generate"]);
    assert!(
        gen_auto.status.success(),
        "gate generate with maintain.enabled failed: {}",
        String::from_utf8_lossy(&gen_auto.stderr)
    );
    let maintain_enabled_yml = std::fs::read_to_string(r.dir().join(MAINTAIN_WORKFLOW_PATH)).unwrap();
    assert!(
        maintain_enabled_yml.contains("gate prove \"web:types\" --mutate 20"),
        "expected prove step in gate-maintain.yml:\n{maintain_enabled_yml}"
    );
    assert!(
        maintain_enabled_yml.contains("run: gate generate\n"),
        "when maintain.enabled=true, maintain workflow should invoke plain `gate generate`"
    );
    assert!(r.gate(&["generate", "--check"]).status.success(), "gate generate --check should pass when maintain.enabled=true");

    // 3. `gate shard advise --apply` (lib + CLI) updates `shards`, preserves key order,
    //    passes `Config::parse`, and regenerates `.github/workflows/gate.yml` (and `gate-maintain.yml`).
    let jobs = vec![
        make_job(
            1,
            "Web: types",
            &[("Set up job", 10), ("Run bun run build", 20), ("Run bun run lint", 120), ("Run bun run tsc", 100)],
        ),
        make_job(
            2,
            "Web: types",
            &[("Set up job", 10), ("Run bun run build", 20), ("Run bun run lint", 125), ("Run bun run tsc", 105)],
        ),
        make_job(3, "API: lint", &[("Set up job", 10), ("Run bun run lint", 30)]),
    ];

    // Direct library check for structured `Advice` + `apply_advice`.
    let parsed_before = Config::parse(cfg_with_maintain).unwrap();
    let adv_web = advise_check(&parsed_before, "web:types", &jobs, &HashMap::new(), 180.0, 4);
    let adv_api = advise_check(&parsed_before, "api:lint", &jobs, &HashMap::new(), 180.0, 4);
    assert_eq!(adv_web.runs, 2);
    assert_eq!(adv_web.current_shards, 1);
    assert_eq!(adv_web.proposed_shards, Some(2));
    assert_eq!(adv_api.current_shards, 1);
    assert_eq!(adv_api.proposed_shards, Some(1));
    let applied_lib = apply_advice(cfg_with_maintain, &[adv_web, adv_api]).unwrap();
    assert_eq!(Config::parse(&applied_lib).unwrap().checks["web:types"].shards, 2);

    // End-to-end CLI check: write `jobs.jsonl`, remove workflows, run `gate shard advise --apply`.
    let hist_dir = r.dir().join(".gate/history");
    std::fs::create_dir_all(&hist_dir).unwrap();
    let jobs_jsonl: String = jobs
        .iter()
        .map(|j| serde_json::to_string(j).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(hist_dir.join("jobs.jsonl"), jobs_jsonl).unwrap();

    // Remove generated workflow to prove `--apply` regenerates it.
    std::fs::remove_file(r.dir().join(WORKFLOW_PATH)).unwrap();
    std::fs::remove_file(r.dir().join(MAINTAIN_WORKFLOW_PATH)).unwrap();

    let advise_out = r.gate(&[
        "shard",
        "advise",
        "--history",
        hist_dir.to_str().unwrap(),
        "--target",
        "180",
        "--max",
        "4",
        "--apply",
    ]);
    assert!(
        advise_out.status.success(),
        "gate shard advise --apply failed: {}",
        String::from_utf8_lossy(&advise_out.stderr)
    );

    let updated_text = std::fs::read_to_string(r.dir().join("ci.config.json")).unwrap();
    let updated_cfg = Config::parse(&updated_text).unwrap();
    assert_eq!(updated_cfg.checks["web:types"].shards, 2, "web:types should be updated to 2 shards");
    assert_eq!(updated_cfg.checks["api:lint"].shards, 1, "api:lint should remain 1 shard");

    // Verify top-level and check-level JSON key order was preserved.
    let i_schema = updated_text.find("\"schema\"").unwrap();
    let i_maintain = updated_text.find("\"maintain\"").unwrap();
    let i_projects = updated_text.find("\"projects\"").unwrap();
    let i_checks = updated_text.find("\"checks\"").unwrap();
    assert!(
        i_schema < i_maintain && i_maintain < i_projects && i_projects < i_checks,
        "top-level JSON key order must be preserved:\n{updated_text}"
    );
    let web_block = &updated_text[updated_text.find("\"web:types\"").unwrap()..updated_text.find("\"api:lint\"").unwrap()];
    let i_proj = web_block.find("\"project\"").unwrap();
    let i_cijobs = web_block.find("\"ciJobs\"").unwrap();
    let i_cmd = web_block.find("\"command\"").unwrap();
    let i_est = web_block.find("\"estimateSeconds\"").unwrap();
    let i_shards = web_block.find("\"shards\"").unwrap();
    assert!(
        i_proj < i_cijobs && i_cijobs < i_cmd && i_cmd < i_est && i_est < i_shards,
        "per-check JSON key order must be preserved:\n{web_block}"
    );

    // Verify workflows were regenerated to match the updated config.
    assert_eq!(
        std::fs::read_to_string(r.dir().join(WORKFLOW_PATH)).unwrap(),
        workflow(&updated_cfg),
        "gate.yml must be regenerated after shard advise --apply"
    );
    assert_eq!(
        std::fs::read_to_string(r.dir().join(MAINTAIN_WORKFLOW_PATH)).unwrap(),
        maintain_workflow(&updated_cfg),
        "gate-maintain.yml must be regenerated after shard advise --apply when maintain.enabled=true"
    );

    // Idempotency: re-running `--apply` must leave `ci.config.json` byte-identical.
    let advise_again = r.gate(&[
        "shard",
        "advise",
        "--history",
        hist_dir.to_str().unwrap(),
        "--target",
        "180",
        "--max",
        "4",
        "--apply",
    ]);
    assert!(advise_again.status.success());
    assert_eq!(
        std::fs::read_to_string(r.dir().join("ci.config.json")).unwrap(),
        updated_text,
        "second shard advise --apply must be a byte-identical no-op"
    );

    eprintln!("[H5] maintain workflow + drift check + shard advise --apply (1 -> 2 shards, key order preserved, workflows regenerated) passed");
}
