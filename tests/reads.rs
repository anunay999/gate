//! Tests that read files at run time: declared reads select precisely, and an
//! undeclared reader fails open for that test file alone.

use gate::config::{Config, Tier};
use gate::ledger::Ledger;
use gate::record::{Code, RunItem};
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

struct Shop {
    _tmp: tempfile::TempDir,
    main: String,
}

impl Shop {
    fn dir(&self) -> &Path {
        self._tmp.path()
    }
    fn write(&self, path: &str, text: &str) {
        let p = self.dir().join(path);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
    /// The decision for one change on top of main, as the `shop:test` item (None when skipped).
    fn decide(&self, reads: &str, edits: &[(&str, &str)]) -> Option<RunItem> {
        let dir = self.dir();
        git(dir, &["checkout", "-q", "-B", "work", &self.main]);
        for (path, text) in edits {
            self.write(path, text);
        }
        git(dir, &["add", "-A"]);
        git(dir, &["commit", "-q", "--allow-empty", "-m", "change"]);
        let cfg = Config::parse(&format!(
            r#"{{ "schema": 1, "mode": "enforce", "checks": {{ "shop:test": {{
                "project": "shop", "kind": "mapped", "command": "true",
                "entrypoints": ["apps/shop/tests/*.test.mjs"], "reads": {reads} }} }} }}"#
        ))
        .unwrap();
        let repo = gate::git::Repo::open(dir).unwrap();
        let head = git(dir, &["rev-parse", "HEAD"]);
        let record = gate::decide_at(&repo, &cfg, &self.main, &head, Tier::Ready, "test", &Ledger::empty(), &BTreeMap::new()).unwrap();
        record.run.into_iter().find(|r| r.check == "shop:test")
    }
}

fn shop() -> Shop {
    shop_with(&[])
}

fn shop_with(extra: &[(&str, &str)]) -> Shop {
    let s = Shop { _tmp: tempfile::tempdir().unwrap(), main: String::new() };
    for (path, text) in extra {
        s.write(path, text);
    }
    s.write("package.json", r#"{ "name": "root", "workspaces": ["apps/*"] }"#);
    s.write("apps/shop/package.json", r#"{ "name": "shop" }"#);
    s.write("apps/shop/src/price.mjs", "export const price = 3;\n");
    s.write("apps/shop/src/tax.mjs", "export const tax = 0.2;\n");
    s.write("apps/shop/src/menu.mjs", "import { readFileSync } from \"node:fs\";\nexport const menu = () => readFileSync(new URL(\"../data/menu.json\", import.meta.url));\n");
    s.write("apps/shop/src/handlers/open.mjs", "export const open = true;\n");
    s.write("apps/shop/data/menu.json", "[]\n");
    s.write("apps/shop/tests/price.test.mjs", "import { price } from \"../src/price.mjs\";\n");
    s.write("apps/shop/tests/tax.test.mjs", "import { tax } from \"../src/tax.mjs\";\n");
    s.write("apps/shop/tests/menu.test.mjs", "import { menu } from \"../src/menu.mjs\";\n");
    // Lists a directory to check every handler exports something: no import sees that.
    s.write("apps/shop/tests/handlers.test.mjs", "import { readdirSync } from \"node:fs\";\nreaddirSync(new URL(\"../src/handlers\", import.meta.url));\n");
    let dir = s.dir();
    git(dir, &["init", "-q", "-b", "main"]);
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-q", "-m", "baseline"]);
    Shop { main: git(dir, &["rev-parse", "HEAD"]), ..s }
}

const DECLARED: &str = r#"{ "apps/shop/src/menu.mjs": ["apps/shop/data/**"], "apps/shop/tests/handlers.test.mjs": ["apps/shop/src/handlers/**"] }"#;

fn reasons(item: &RunItem) -> Vec<(String, Code)> {
    item.file_reasons.clone().unwrap_or_default().into_iter().map(|(f, c)| (f.trim_start_matches("apps/shop/tests/").to_string(), c)).collect()
}

#[test]
fn an_undeclared_directory_listing_runs_its_test_on_every_change_to_the_project() {
    let s = shop();
    // A new handler is a file no test imports. Without a declaration the listing test
    // still runs, alone, and says why.
    let item = s.decide(r#"{ "apps/shop/src/menu.mjs": ["apps/shop/data/**"] }"#, &[("apps/shop/src/handlers/close.mjs", "export const close = 1;\n")]).expect("the listing test runs");
    assert_eq!(item.reason.code, Code::UndeclaredFileRead);
    assert_eq!(reasons(&item), [("handlers.test.mjs".to_string(), Code::UndeclaredFileRead)]);
    // A change other tests import runs those, plus the undeclared reader.
    let item = s.decide(r#"{ "apps/shop/src/menu.mjs": ["apps/shop/data/**"] }"#, &[("apps/shop/src/price.mjs", "export const price = 4;\n")]).unwrap();
    assert_eq!(item.reason.code, Code::TestImportsChangedFile);
    assert_eq!(reasons(&item), [("handlers.test.mjs".to_string(), Code::UndeclaredFileRead), ("price.test.mjs".to_string(), Code::TestImportsChangedFile)]);
}

#[test]
fn a_declared_read_selects_only_the_tests_that_reach_the_reader() {
    let s = shop();
    let item = s.decide(DECLARED, &[("apps/shop/data/menu.json", "[\"tea\"]\n")]).expect("a declared input changed");
    assert_eq!(reasons(&item), [("menu.test.mjs".to_string(), Code::TestReadsChangedFile)]);
    let item = s.decide(DECLARED, &[("apps/shop/src/handlers/close.mjs", "export const close = 1;\n")]).unwrap();
    assert_eq!(reasons(&item), [("handlers.test.mjs".to_string(), Code::TestReadsChangedFile)]);
    // Declared, the listing test no longer runs for a change outside what it lists.
    let item = s.decide(DECLARED, &[("apps/shop/src/tax.mjs", "export const tax = 0.1;\n")]).unwrap();
    assert_eq!(reasons(&item), [("tax.test.mjs".to_string(), Code::TestImportsChangedFile)]);
}

#[test]
fn a_change_to_a_declared_read_changes_the_check_hash() {
    // Otherwise a ledger hit on the old hash would skip the test the change selects.
    let s = shop();
    let a = s.decide(DECLARED, &[("apps/shop/src/price.mjs", "export const price = 4;\n")]).unwrap().hash;
    let b = s.decide(DECLARED, &[("apps/shop/src/price.mjs", "export const price = 4;\n"), ("apps/shop/data/menu.json", "[\"tea\"]\n")]).unwrap().hash;
    assert_ne!(a, b);
}

#[test]
fn import_text_inside_a_string_is_not_an_import_and_a_constant_path_is_one() {
    // The probe module a test writes to disk is a string; the constant path resolves.
    let s = shop_with(&[(
        "apps/shop/tests/probe.test.mjs",
        "const PROBE = 'import { x } from \"./missing\";';\nconst PRICE = \"../src/price.mjs\";\nconst { price } = require(PRICE);\n",
    )]);
    let item = s.decide(DECLARED, &[("apps/shop/src/price.mjs", "export const price = 5;\n")]).expect("no fallback widens it");
    assert_eq!(reasons(&item), [("price.test.mjs".to_string(), Code::TestImportsChangedFile), ("probe.test.mjs".to_string(), Code::TestImportsChangedFile)]);
}

#[test]
fn a_manual_mock_runs_the_whole_suite() {
    // Jest loads __mocks__/price.mjs for `jest.mock("../src/price.mjs")` by its location; no import names it.
    let s = shop_with(&[("apps/shop/src/__mocks__/price.mjs", "export const price = 0;\n")]);
    let item = s.decide(DECLARED, &[("apps/shop/src/__mocks__/price.mjs", "export const price = 1;\n")]).expect("the suite runs");
    assert_eq!(item.files, None);
}

#[test]
fn diagnose_names_each_undeclared_reader_with_the_reads_entry_that_narrows_it() {
    let s = shop();
    let cfg = Config::parse(
        r#"{ "schema": 1, "mode": "enforce", "checks": { "shop:test": {
            "project": "shop", "kind": "mapped", "command": "true",
            "entrypoints": ["apps/shop/tests/*.test.mjs"] } } }"#,
    )
    .unwrap();
    let repo = gate::git::Repo::open(s.dir()).unwrap();
    let found = gate::diagnose::undeclared_reads(&repo, &cfg, "HEAD").unwrap();
    let mut got: Vec<(&str, usize, Vec<String>)> = found.iter().map(|u| (u.file.as_str(), u.tests, u.suggest.clone())).collect();
    got.sort();
    assert_eq!(
        got,
        [
            ("apps/shop/src/menu.mjs", 1, vec!["apps/shop/data/menu.json".to_string()]),
            ("apps/shop/tests/handlers.test.mjs", 1, vec!["apps/shop/src/handlers/**".to_string()]),
        ]
    );
    let findings = gate::diagnose::undeclared_findings(&found);
    assert!(findings.iter().all(|f| f.check.as_deref() == Some("shop:test")));
    assert!(findings[0].fix.contains(r#""reads": {"#), "{}", findings[0].fix);
}

#[test]
fn diagnose_says_when_a_setup_file_makes_every_test_an_undeclared_reader() {
    // The runner loads the global setup into every test, so its unnamed read widens all of them.
    let s = shop_with(&[("apps/shop/tests/global-setup.mjs", "import { menu } from \"../src/menu.mjs\";\n")]);
    let cfg = Config::parse(
        r#"{ "schema": 1, "mode": "enforce", "checks": { "shop:test": {
            "project": "shop", "kind": "mapped", "command": "true",
            "entrypoints": ["apps/shop/tests/*.test.mjs"] } } }"#,
    )
    .unwrap();
    let repo = gate::git::Repo::open(s.dir()).unwrap();
    let found = gate::diagnose::undeclared_reads(&repo, &cfg, "HEAD").unwrap();
    let menu = found.iter().find(|u| u.file == "apps/shop/src/menu.mjs").unwrap();
    assert!(menu.via_setup);
    assert_eq!(menu.tests, 4);
    assert!(gate::diagnose::undeclared_findings(&found)[0].what.contains("a setup file loads it into every test"));
}
