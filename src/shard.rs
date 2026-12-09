//! Time-based shards. Durations come from JUnit reports; a shard is an explicit
//! file list, so Playwright, Jest and bun run exactly what they are handed.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// suite -> test file -> seconds (millisecond precision, stored as integer ms).
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Timings {
    #[serde(default)]
    pub suites: BTreeMap<String, BTreeMap<String, u64>>,
}

impl Timings {
    pub fn load(path: &Path) -> Result<Timings> {
        if !path.exists() {
            return Ok(Timings::default());
        }
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)? + "\n")?;
        Ok(())
    }

    /// Fold one JUnit report into a suite's timings. Returns files seen.
    pub fn record_junit(&mut self, suite: &str, xml: &str) -> Result<usize> {
        let doc = roxmltree::Document::parse(xml).context("parsing JUnit XML")?;
        let mut per_file: BTreeMap<String, f64> = BTreeMap::new();
        for case in doc.descendants().filter(|n| n.has_tag_name("testcase")) {
            let file = case
                .attribute("file")
                .or_else(|| case.ancestors().find_map(|a| a.attribute("file")))
                .or_else(|| case.attribute("classname"))
                .or_else(|| case.ancestors().filter(|a| a.has_tag_name("testsuite")).find_map(|a| a.attribute("name")));
            let Some(file) = file else { continue };
            let secs: f64 = case.attribute("time").and_then(|t| t.parse().ok()).unwrap_or(0.0);
            *per_file.entry(file.to_string()).or_default() += secs;
        }
        let n = per_file.len();
        let target = self.suites.entry(suite.to_string()).or_default();
        for (file, secs) in per_file {
            target.insert(file, (secs * 1000.0).round() as u64);
        }
        Ok(n)
    }

    /// pytest-split reads `{ "test id": seconds }`; hand it what we have.
    pub fn pytest_durations(&self, suite: &str) -> BTreeMap<String, f64> {
        self.suites.get(suite).map(|m| m.iter().map(|(k, v)| (k.clone(), *v as f64 / 1000.0)).collect()).unwrap_or_default()
    }
}

#[derive(Debug, Serialize)]
pub struct Plan {
    /// "time" when history covered at least one file, else "count".
    pub basis: &'static str,
    pub shards: Vec<Vec<String>>,
    pub seconds: Vec<f64>,
}

/// Longest-processing-time-first: sort by duration, give each file to the
/// lightest shard. A file with no history gets the median of the known ones.
pub fn plan(files: &[String], known: &BTreeMap<String, u64>, total: usize) -> Plan {
    let total = total.max(1);
    let mut durations: Vec<u64> = files.iter().filter_map(|f| known.get(f).copied()).collect();
    durations.sort();
    let basis = if durations.is_empty() { "count" } else { "time" };
    let median = durations.get(durations.len() / 2).copied().unwrap_or(1000).max(1);
    let mut weighted: Vec<(u64, &String)> = files.iter().map(|f| (known.get(f).copied().unwrap_or(median), f)).collect();
    weighted.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
    let mut shards: Vec<Vec<String>> = vec![Vec::new(); total];
    let mut load: Vec<u64> = vec![0; total];
    for (ms, file) in weighted {
        let lightest = (0..total).min_by_key(|i| (load[*i], *i)).unwrap();
        load[lightest] += ms;
        shards[lightest].push(file.clone());
    }
    for s in &mut shards {
        s.sort();
    }
    Plan { basis, shards, seconds: load.iter().map(|ms| *ms as f64 / 1000.0).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balances_by_time_not_count() {
        // The measured lanes: 172 s, 119 s and 79 s when split by file count.
        let known: BTreeMap<String, u64> =
            [("a", 90_000), ("b", 82_000), ("c", 70_000), ("d", 49_000), ("e", 40_000), ("f", 39_000)]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
        let files: Vec<String> = known.keys().cloned().collect();
        let p = plan(&files, &known, 3);
        let max = p.seconds.iter().cloned().fold(0.0, f64::max);
        let min = p.seconds.iter().cloned().fold(f64::MAX, f64::min);
        assert_eq!(p.basis, "time");
        assert!(max - min <= 12.0, "lanes {:?}", p.seconds);
        assert_eq!(p.shards.iter().map(Vec::len).sum::<usize>(), 6);
    }

    #[test]
    fn falls_back_to_count_without_history() {
        let files: Vec<String> = (0..7).map(|i| format!("t{i}")).collect();
        let p = plan(&files, &BTreeMap::new(), 3);
        assert_eq!(p.basis, "count");
        let sizes: Vec<usize> = p.shards.iter().map(Vec::len).collect();
        assert_eq!(sizes, vec![3, 2, 2]);
    }

    #[test]
    fn reads_junit_file_times() {
        let xml = r#"<testsuites><testsuite name="s" file="tests/a.test.ts"><testcase name="x" time="1.5"/><testcase name="y" time="0.5"/></testsuite><testsuite name="t"><testcase name="z" file="tests/b.test.ts" time="3"/></testsuite></testsuites>"#;
        let mut t = Timings::default();
        assert_eq!(t.record_junit("suite", xml).unwrap(), 2);
        assert_eq!(t.suites["suite"]["tests/a.test.ts"], 2000);
        assert_eq!(t.suites["suite"]["tests/b.test.ts"], 3000);
    }
}
