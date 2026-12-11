//! Imports of build outputs: without `generatedSources` they depend on the whole
//! project; with it they follow the files the output is built from, and a stale
//! mapping fails open to the whole project.

use gate::config::{Config, Tier};
use gate::ledger::Ledger;
use std::collections::BTreeMap;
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

fn write(dir: &Path, path: &str, text: &str) {
    let p = dir.join(path);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

struct Shop {
    tmp: tempfile::TempDir,
    main: String,
}

fn shop() -> Shop {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    write(dir, "package.json", r#"{ "name": "root", "workspaces": ["apps/*"] }"#);
    write(dir, "apps/shop/package.json", r#"{ "name": "shop" }"#);
    write(dir, ".gitignore", "apps/shop/src/generated/\n");
    write(dir, "apps/shop/src/worker/entry.mjs", "import { a } from \"../lib/a.mjs\";\nexport const run = () => a;\n");
    write(dir, "apps/shop/src/lib/a.mjs", "export const a = 1;\n");
    write(dir, "apps/shop/src/other.mjs", "export const other = 1;\n");
    // The job loads the bundle a build step writes; the bundle is not committed.
    write(dir, "apps/shop/jobs/run.mjs", "import { run } from \"../src/generated/worker.mjs\";\nexport default run;\n");
    write(dir, "apps/shop/tests/run.test.mjs", "import run from \"../jobs/run.mjs\";\n");
    write(dir, "apps/shop/tests/other.test.mjs", "import { other } from \"../src/other.mjs\";\n");
    git(dir, &["init", "-q", "-b", "main"]);
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-q", "-m", "baseline"]);
    let main = git(dir, &["rev-parse", "HEAD"]);
    Shop { tmp, main }
}

impl Shop {
    /// The test files of `shop:test` a change selects (empty when the check is skipped).
    fn selected(&self, sources: &str, path: &str, text: &str) -> Vec<String> {
        let dir = self.tmp.path();
        git(dir, &["checkout", "-q", "-B", "work", &self.main]);
        write(dir, path, text);
        git(dir, &["add", "-A"]);
        git(dir, &["commit", "-q", "-m", "change"]);
        let cfg = Config::parse(&format!(
            r#"{{ "schema": 1, "mode": "enforce",
                "generated": ["apps/*/src/generated/**"], "generatedSources": {sources},
                "checks": {{ "shop:test": {{ "project": "shop", "kind": "mapped", "command": "true",
                "entrypoints": ["apps/shop/tests/*.test.mjs"] }} }} }}"#
        ))
        .unwrap();
        let repo = gate::git::Repo::open(dir).unwrap();
        let head = git(dir, &["rev-parse", "HEAD"]);
        let record = gate::decide_at(&repo, &cfg, &self.main, &head, Tier::Ready, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
        let Some(item) = record.run.into_iter().find(|r| r.check == "shop:test") else { return Vec::new() };
        let mut files: Vec<String> = match item.file_reasons {
            Some(reasons) => reasons.into_keys().map(|f| f.trim_start_matches("apps/shop/tests/").to_string()).collect(),
            None => vec!["<whole suite>".to_string()],
        };
        files.sort();
        files
    }
}

const MAPPED: &str = r#"{ "apps/shop/src/generated/worker.mjs": ["apps/shop/src/worker/entry.mjs"] }"#;

#[test]
fn without_a_mapping_an_imported_build_output_depends_on_the_whole_project() {
    let s = shop();
    let picked = s.selected("{}", "apps/shop/src/other.mjs", "export const other = 2;\n");
    assert!(picked.iter().any(|f| f == "run.test.mjs" || f == "<whole suite>"), "{picked:?}");
}

#[test]
fn a_mapped_build_output_follows_only_the_files_it_is_built_from() {
    let s = shop();
    // Outside the bundle's sources: only the test that imports the change runs.
    assert_eq!(s.selected(MAPPED, "apps/shop/src/other.mjs", "export const other = 2;\n"), ["other.test.mjs"]);
    // A file the bundle's entry imports, two hops from the test, selects the job's test.
    assert_eq!(s.selected(MAPPED, "apps/shop/src/lib/a.mjs", "export const a = 2;\n"), ["run.test.mjs"]);
    // The entry itself, too.
    assert_eq!(s.selected(MAPPED, "apps/shop/src/worker/entry.mjs", "export const run = () => 2;\n"), ["run.test.mjs"]);
}

#[test]
fn a_mapping_whose_source_is_gone_fails_open_to_the_whole_project() {
    let s = shop();
    let stale = r#"{ "apps/shop/src/generated/worker.mjs": ["apps/shop/src/worker/moved.mjs"] }"#;
    let picked = s.selected(stale, "apps/shop/src/other.mjs", "export const other = 2;\n");
    assert!(picked.iter().any(|f| f == "run.test.mjs" || f == "<whole suite>"), "{picked:?}");
}

#[test]
fn an_empty_mapping_fails_open_to_the_whole_project() {
    let s = shop();
    let empty = r#"{ "apps/shop/src/generated/worker.mjs": [] }"#;
    let picked = s.selected(empty, "apps/shop/src/other.mjs", "export const other = 2;\n");
    assert!(picked.iter().any(|f| f == "run.test.mjs" || f == "<whole suite>"), "{picked:?}");
}
