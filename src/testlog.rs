//! Per-test-file evidence from CI job logs: which test files a job ran, how
//! long each took and whether it failed. Replay uses it to bill a slice of a
//! suite and to tell whether a failing test file was inside the slice.
//!
//! Reads the default reporters of Jest (`PASS path`), Vitest (`✓ path (n tests) 12ms`),
//! bun test (a `path:` header, then `(pass) name [12.00ms]`), pytest (`PASSED path::test`,
//! `path::test FAILED`, `path ..F`), and JUnit XML.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::BufRead;
use std::sync::OnceLock;

/// One row of `tests.jsonl`. A file row has `file`; the job's own row has
/// `phase`: wall seconds of the steps that printed test results.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Row {
    pub job: u64,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub file: String,
    #[serde(skip_serializing_if = "is_zero")]
    pub seconds: f64,
    /// "passed" or "failed".
    #[serde(skip_serializing_if = "String::is_empty")]
    pub outcome: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase: Option<f64>,
    /// Job rows: the log was gone (expired or deleted) when fetched.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub expired: bool,
}

fn is_zero(n: &f64) -> bool {
    *n == 0.0
}

/// What one job log says, per test file.
#[derive(Debug, Default, PartialEq)]
pub struct Parsed {
    /// file -> (seconds, failed), in the order first seen.
    pub files: Vec<(String, f64, bool)>,
    /// Wall seconds of the steps that printed results.
    pub phase: f64,
}

impl Parsed {
    pub fn rows(&self, job: u64) -> Vec<Row> {
        let mut out = vec![Row { job, phase: Some((self.phase * 10.0).round() / 10.0), ..Default::default() }];
        for (file, seconds, failed) in &self.files {
            out.push(Row { job, file: file.clone(), seconds: (seconds * 1000.0).round() / 1000.0, outcome: if *failed { "failed" } else { "passed" }.into(), ..Default::default() });
        }
        out
    }
}

const TEST_EXT: &str = r"[\w@./()\[\]+-]+\.(?:[cm]?[jt]sx?|py)";
const PY_EXT: &str = r"[\w@./()\[\]+-]+\.py";

struct Patterns {
    jest: regex::Regex,
    vitest: regex::Regex,
    vitest_fail: regex::Regex,
    bun_file: regex::Regex,
    bun_case: regex::Regex,
    pytest_status_first: regex::Regex,
    pytest_status_last: regex::Regex,
    pytest_dots: regex::Regex,
}

static PATTERNS: OnceLock<Patterns> = OnceLock::new();

impl Patterns {
    fn get() -> &'static Patterns {
        PATTERNS.get_or_init(Patterns::new)
    }

    fn new() -> Patterns {
        Patterns {
            jest: regex::Regex::new(&format!(r"(?:^|\s)(PASS|FAIL)\s+(?:\S+\s+)??({TEST_EXT})(?:\s+\((\d+(?:\.\d+)?)\s*(ms|s)\))?\s*$")).unwrap(),
            vitest: regex::Regex::new(&format!(r"(?:^|\s)(✓|×|❯|✗)\s+({TEST_EXT})\s+\((\d+) tests?([^)]*)\)(?:\s+(\d+(?:\.\d+)?)(ms|s))?")).unwrap(),
            vitest_fail: regex::Regex::new(&format!(r"(?:^|\s)FAIL\s+({TEST_EXT})\s+>")).unwrap(),
            bun_file: regex::Regex::new(&format!(r"^({TEST_EXT}):$")).unwrap(),
            bun_case: regex::Regex::new(r"^\((pass|fail)\) .*\[(\d+(?:\.\d+)?)(ms|s)\]\s*$").unwrap(),
            pytest_status_first: regex::Regex::new(&format!(r"^(PASSED|FAILED|ERROR)\s+({PY_EXT})::(.+?)(?:\s+-\s+.*)?$")).unwrap(),
            pytest_status_last: regex::Regex::new(&format!(r"^({PY_EXT})::(.+?)\s+(PASSED|FAILED|ERROR)(?:\s+\[\s*\d+%\])?\s*$")).unwrap(),
            pytest_dots: regex::Regex::new(&format!(r"^({PY_EXT})\s+([.FEesxX]+)(?:\s+\[\s*\d+%\])?\s*$")).unwrap(),
        }
    }
}

/// `2026-01-02T03:04:05.1234567Z rest` -> (seconds since 1970, rest).
fn split_timestamp(line: &str) -> (Option<f64>, &str) {
    let Some((ts, rest)) = line.split_once(' ') else { return (None, line) };
    if ts.len() < 20 || !ts.ends_with('Z') || ts.as_bytes()[10] != b'T' {
        return (None, line);
    }
    let whole = crate::actions::epoch(&ts[..19]);
    let frac: f64 = ts[19..ts.len() - 1].strip_prefix('.').and_then(|f| format!("0.{f}").parse().ok()).unwrap_or(0.0);
    (whole.map(|w| w as f64 + frac), rest)
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            chars.next();
            for d in chars.by_ref() {
                if d.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Read a job log line by line. Jest prints durations only for slow files
/// (e.g. `(6.1 s)` / `(450 ms)`); when absent (and for pytest), a file's
/// seconds fall back to the wall time since the previous result line.
pub fn parse<R: BufRead>(log: R) -> Parsed {
    let p = Patterns::get();
    let mut files: BTreeMap<String, (usize, f64, bool)> = BTreeMap::new();
    let add = |files: &mut BTreeMap<String, (usize, f64, bool)>, file: &str, secs: f64, failed: bool| {
        let n = files.len();
        let e = files.entry(file.to_string()).or_insert((n, 0.0, false));
        e.1 += secs;
        e.2 |= failed;
    };
    // Steps (a `##[group]Run` line each): start time, and whether they printed results.
    let mut steps: Vec<(f64, bool)> = Vec::new();
    let (mut last_ts, mut prev_result): (f64, Option<f64>) = (0.0, None);
    let mut bun_file: Option<String> = None;
    let mut pytest_cases: BTreeSet<(String, String)> = BTreeSet::new();
    let mut pytest_dot_files: BTreeSet<String> = BTreeSet::new();
    let mut buf = Vec::new();
    let mut reader = log;
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let raw = String::from_utf8_lossy(&buf);
        let (ts, rest) = split_timestamp(raw.trim_end_matches(['\n', '\r']));
        if let Some(t) = ts {
            last_ts = t;
        }
        if rest.starts_with("##[group]Run ") {
            steps.push((last_ts, false));
            prev_result = None;
            bun_file = None;
            pytest_cases.clear();
            pytest_dot_files.clear();
            continue;
        }
        let mut line = strip_ansi(rest.strip_prefix("##[group]").unwrap_or(rest));
        // Turborepo prefixes each line with `package task: `.
        if let Some((pre, after)) = line.split_once(": ") {
            if !pre.contains(['(', '[']) && pre.split(' ').count() == 2 && pre.split(' ').nth(1).is_some_and(|t| t.chars().all(|c| c.is_alphanumeric() || ":-_".contains(c))) {
                line = after.to_string();
            }
        }
        let line = line.trim();
        let mut result = false;
        if let Some(c) = p.bun_case.captures(line) {
            if let Some(f) = &bun_file {
                let secs = c[2].parse::<f64>().unwrap_or(0.0) / if &c[3] == "ms" { 1000.0 } else { 1.0 };
                add(&mut files, &f.clone(), secs, &c[1] == "fail");
                result = true;
            }
        } else if let Some(c) = p.bun_file.captures(line) {
            bun_file = Some(c[1].to_string());
        } else if bun_file.is_some() && line.ends_with(" failed:") && line.split(' ').next().is_some_and(|n| n.parse::<u32>().is_ok()) {
            // `N tests failed:` repeats the failures of every file; they are not the last file's.
            bun_file = None;
        } else if let Some(c) = p.vitest.captures(line) {
            let failed = &c[1] != "✓" && (c[4].contains("failed") || &c[1] == "×" || &c[1] == "✗");
            let secs = c.get(5).map(|v| v.as_str().parse::<f64>().unwrap_or(0.0) / if &c[6] == "ms" { 1000.0 } else { 1.0 }).unwrap_or(0.0);
            add(&mut files, &c[2], secs, failed);
            result = true;
        } else if let Some(c) = p.vitest_fail.captures(line) {
            add(&mut files, &c[1], 0.0, true);
        } else if let Some(c) = p.jest.captures(line) {
            let file = c[2].to_string();
            // The summary repeats failing files; only the first line is the run's.
            if !files.contains_key(&file) {
                let printed = c.get(3).and_then(|v| {
                    let n = v.as_str().parse::<f64>().ok()?;
                    let unit = c.get(4).map(|u| u.as_str()).unwrap_or("s");
                    Some(if unit == "ms" { n / 1000.0 } else { n })
                });
                let start = prev_result.or(steps.last().map(|s| s.0)).unwrap_or(last_ts);
                let secs = printed.unwrap_or_else(|| (last_ts - start).max(0.0));
                add(&mut files, &file, secs, &c[1] == "FAIL");
                prev_result = Some(last_ts);
            } else if &c[1] == "FAIL" {
                add(&mut files, &file, 0.0, true);
            }
            result = true;
        } else if let Some(c) = p.pytest_status_first.captures(line) {
            let failed = &c[1] != "PASSED";
            let file = c[2].to_string();
            let case = c[3].trim().to_string();
            if pytest_dot_files.contains(&file) || !pytest_cases.insert((file.clone(), case)) {
                add(&mut files, &file, 0.0, failed);
            } else {
                let start = prev_result.or(steps.last().map(|s| s.0)).unwrap_or(last_ts);
                add(&mut files, &file, (last_ts - start).max(0.0), failed);
                prev_result = Some(last_ts);
            }
            result = true;
        } else if let Some(c) = p.pytest_status_last.captures(line) {
            let file = c[1].to_string();
            let case = c[2].trim().to_string();
            let failed = &c[3] != "PASSED";
            if pytest_dot_files.contains(&file) || !pytest_cases.insert((file.clone(), case)) {
                add(&mut files, &file, 0.0, failed);
            } else {
                let start = prev_result.or(steps.last().map(|s| s.0)).unwrap_or(last_ts);
                add(&mut files, &file, (last_ts - start).max(0.0), failed);
                prev_result = Some(last_ts);
            }
            result = true;
        } else if let Some(c) = p.pytest_dots.captures(line) {
            let file = c[1].to_string();
            let failed = c[2].contains(['F', 'E']);
            let start = prev_result.or(steps.last().map(|s| s.0)).unwrap_or(last_ts);
            pytest_dot_files.insert(file.clone());
            add(&mut files, &file, (last_ts - start).max(0.0), failed);
            prev_result = Some(last_ts);
            result = true;
        }
        if result {
            if let Some(s) = steps.last_mut() {
                s.1 = true;
            }
        }
    }
    let mut phase = 0.0;
    for (i, (start, printed)) in steps.iter().enumerate() {
        if *printed {
            phase += steps.get(i + 1).map(|s| s.0).unwrap_or(last_ts) - start;
        }
    }
    let mut ordered: Vec<(usize, String, f64, bool)> = files.into_iter().map(|(f, (n, s, x))| (n, f, s, x)).collect();
    ordered.sort_by_key(|r| r.0);
    Parsed { files: ordered.into_iter().map(|(_, f, s, x)| (f, s, x)).collect(), phase }
}

/// The same per-file rows from a JUnit report.
pub fn from_junit(xml: &str) -> anyhow::Result<Parsed> {
    let mut by_file: BTreeMap<String, (f64, bool)> = BTreeMap::new();
    for c in crate::diagnose::junit_cases(xml)? {
        let e = by_file.entry(c.file).or_default();
        e.0 += c.seconds;
        e.1 |= c.outcome == crate::diagnose::Outcome::Failed;
    }
    let phase = by_file.values().map(|v| v.0).sum();
    Ok(Parsed { files: by_file.into_iter().map(|(f, (s, x))| (f, s, x)).collect(), phase })
}

/// Whether `selected` (a repo path) is the file a log names as `logged`
/// (relative to the package the runner started in).
pub fn same_file(selected: &str, logged: &str) -> bool {
    let logged = logged.trim_start_matches("./");
    selected == logged || selected.ends_with(&format!("/{logged}"))
}

/// Per job: the rows `tests.jsonl` holds for it.
#[derive(Debug, Default, Clone)]
pub struct JobTests {
    pub phase: f64,
    pub expired: bool,
    pub files: Vec<(String, f64, bool)>,
}

pub fn load(path: &std::path::Path) -> anyhow::Result<std::collections::HashMap<u64, JobTests>> {
    let mut out: std::collections::HashMap<u64, JobTests> = std::collections::HashMap::new();
    if !path.exists() {
        return Ok(out);
    }
    for r in crate::actions::read_jsonl::<Row>(path)? {
        let e = out.entry(r.job).or_default();
        if let Some(p) = r.phase {
            e.phase = p;
        }
        e.expired |= r.expired;
        if !r.file.is_empty() {
            e.files.push((r.file, r.seconds, r.outcome == "failed"));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jest_files_take_the_time_since_the_previous_result() {
        let log = "\
2026-01-01T00:00:00.0000000Z ##[group]Run bun run test --shard=1/2
2026-01-01T00:00:10.0000000Z PASS tests/a.test.ts
2026-01-01T00:00:12.5000000Z PASS tests/b/c.test.tsx (6.1 s)
2026-01-01T00:00:13.0000000Z FAIL tests/d.test.ts
2026-01-01T00:00:13.2000000Z PASS tests/e.test.ts (450 ms)
2026-01-01T00:00:14.0000000Z Summary of all failing tests
2026-01-01T00:00:14.0000000Z FAIL tests/d.test.ts
2026-01-01T00:00:15.0000000Z ##[group]Run '/job_completed.sh'
2026-01-01T00:00:16.0000000Z done
";
        let p = parse(log.as_bytes());
        // Jest only prints `(6.1 s)` / `(450 ms)` when it reports an explicit per-file duration;
        // using that printed value is more accurate than the inter-line wall delta (e.g. 6.1s vs 2.5s
        // under parallel workers), while files without a printed duration fall back to wall delta.
        assert_eq!(
            p.files,
            vec![
                ("tests/a.test.ts".into(), 10.0, false),
                ("tests/b/c.test.tsx".into(), 6.1, false),
                ("tests/d.test.ts".into(), 0.5, true),
                ("tests/e.test.ts".into(), 0.45, false),
            ]
        );
        assert_eq!(p.phase, 15.0);
    }

    #[test]
    fn vitest_and_bun_report_their_own_durations() {
        let log = "\
2026-01-01T00:00:00.0000000Z ##[group]Run turbo run test
2026-01-01T00:00:01.0000000Z @acme/cal test:integration:  \u{1b}[32m✓\u{1b}[39m tests/pg.integration.test.ts (8 tests) 174ms
2026-01-01T00:00:02.0000000Z @acme/cal test:integration:  ❯ tests/store.test.ts (10 tests | 1 failed) 1.5s
2026-01-01T00:00:03.0000000Z ##[group]Run lanes
2026-01-01T00:00:09.0000000Z ##[group]tests/access.integration.test.ts:
2026-01-01T00:00:09.0000000Z (pass) access > refuses unknown users [45.00ms]
2026-01-01T00:00:09.0000000Z (fail) access > reads fresh [5.00ms]
2026-01-01T00:00:09.0000000Z (pass) access > other [1.5s]
2026-01-01T00:00:10.0000000Z ##[group]Run report
2026-01-01T00:00:11.0000000Z nothing
";
        let p = parse(log.as_bytes());
        assert_eq!(p.files[0], ("tests/pg.integration.test.ts".into(), 0.174, false));
        assert_eq!(p.files[1], ("tests/store.test.ts".into(), 1.5, true));
        assert_eq!(p.files[2].0, "tests/access.integration.test.ts");
        assert!((p.files[2].1 - 1.55).abs() < 1e-9 && p.files[2].2);
        assert_eq!(p.phase, 10.0);
    }

    #[test]
    fn pytest_verbose_summary_and_dot_formats_are_parsed() {
        let log = "\
2026-01-01T00:00:00.0000000Z ##[group]Run pytest -v
2026-01-01T00:00:01.0000000Z PASSED tests/test_math.py::test_add
2026-01-01T00:00:03.0000000Z FAILED tests/test_math.py::test_sub - AssertionError: 1 != 2
2026-01-01T00:00:04.5000000Z tests/test_api.py::test_ok PASSED [100%]
2026-01-01T00:00:05.0000000Z FAILED tests/test_math.py::test_sub - AssertionError: 1 != 2
2026-01-01T00:00:06.0000000Z ##[group]Run pytest
2026-01-01T00:00:08.0000000Z tests/test_dots.py ..F [ 60%]
2026-01-01T00:00:10.0000000Z tests/test_ok.py .. [100%]
2026-01-01T00:00:11.0000000Z FAILED tests/test_dots.py::test_broken
2026-01-01T00:00:12.0000000Z ##[group]Run cleanup
";
        let p = parse(log.as_bytes());
        assert_eq!(
            p.files,
            vec![
                ("tests/test_math.py".into(), 3.0, true),
                ("tests/test_api.py".into(), 1.5, false),
                ("tests/test_dots.py".into(), 2.0, true),
                ("tests/test_ok.py".into(), 2.0, false),
            ]
        );
        assert_eq!(p.phase, 12.0);
    }

    #[test]
    fn bun_repeats_failures_after_the_last_file_without_making_it_fail() {
        let log = "\
2026-01-01T00:00:00.0000000Z ##[group]Run lanes
2026-01-01T00:00:01.0000000Z tests/access.integration.test.ts:
2026-01-01T00:00:01.0000000Z (fail) access > reads fresh [5.00ms]
2026-01-01T00:00:02.0000000Z tests/zones.integration.test.ts:
2026-01-01T00:00:02.0000000Z (pass) zones > pins [2.00ms]
2026-01-01T00:00:03.0000000Z 1 tests failed:
2026-01-01T00:00:03.0000000Z (fail) access > reads fresh [5.00ms]
2026-01-01T00:00:04.0000000Z ##[group]Run report
";
        let p = parse(log.as_bytes());
        assert_eq!(p.files, vec![("tests/access.integration.test.ts".into(), 0.005, true), ("tests/zones.integration.test.ts".into(), 0.002, false)]);
    }

    #[test]
    fn a_logged_path_matches_the_repo_path_it_ends() {
        assert!(same_file("apps/web/tests/a.test.ts", "tests/a.test.ts"));
        assert!(same_file("apps/web/tests/a.test.ts", "./tests/a.test.ts"));
        assert!(!same_file("apps/web/tests/xa.test.ts", "a.test.ts"));
    }
}
