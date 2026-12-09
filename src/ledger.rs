//! The ledger: `(check, input hash) -> passed`, one JSON line per entry.
//! It covers the checks a build cache cannot (suites that need services), so
//! a release PR, a rebase with no content change and a re-run are all hits.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub check: String,
    pub hash: String,
    /// The commit that first proved it. Informational; lookups ignore it.
    #[serde(default)]
    pub sha: String,
}

pub struct Ledger {
    path: PathBuf,
    passed: BTreeSet<(String, String)>,
}

impl Ledger {
    pub fn open(path: &Path) -> Result<Ledger> {
        let mut passed = BTreeSet::new();
        if path.exists() {
            let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                // A torn last line from a cancelled job is skipped: a missing
                // entry only means the check runs again.
                if let Ok(e) = serde_json::from_str::<Entry>(line) {
                    passed.insert((e.check, e.hash));
                }
            }
        }
        Ok(Ledger { path: path.to_path_buf(), passed })
    }

    pub fn empty() -> Ledger {
        Ledger { path: PathBuf::new(), passed: BTreeSet::new() }
    }

    pub fn has(&self, check: &str, hash: &str) -> bool {
        self.passed.contains(&(check.to_string(), hash.to_string()))
    }

    pub fn len(&self) -> usize {
        self.passed.len()
    }

    pub fn is_empty(&self) -> bool {
        self.passed.is_empty()
    }

    pub fn remember(&mut self, check: &str, hash: &str) -> bool {
        self.passed.insert((check.to_string(), hash.to_string()))
    }

    pub fn add(&mut self, check: &str, hash: &str, sha: &str) -> Result<()> {
        if !self.remember(check, hash) || self.path.as_os_str().is_empty() {
            return Ok(());
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        let entry = Entry { check: check.to_string(), hash: hash.to_string(), sha: sha.to_string() };
        writeln!(f, "{}", serde_json::to_string(&entry)?)?;
        Ok(())
    }
}
