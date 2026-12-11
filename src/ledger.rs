//! The ledger: `(check, input hash) -> passed`, one JSON line per entry.
//! It covers the checks a build cache cannot (suites that need services), so
//! a release PR, a rebase with no content change and a re-run are all hits.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

fn is_zero_u64(n: &u64) -> bool {
    *n == 0
}

fn now_epoch() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub check: String,
    pub hash: String,
    /// The commit that first proved it. Informational; lookups ignore it.
    #[serde(default)]
    pub sha: String,
    /// Unix timestamp (seconds) when recorded, for TTL compaction.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub ts: u64,
}

pub struct Ledger {
    path: PathBuf,
    passed: HashMap<String, HashSet<String>>,
    /// Kept in deterministic order for compaction / union-merge serialization.
    entries: BTreeMap<(String, String), Entry>,
}

impl Ledger {
    pub fn open(path: &Path) -> Result<Ledger> {
        let mut ledger = Ledger { path: path.to_path_buf(), passed: HashMap::new(), entries: BTreeMap::new() };
        if path.exists() {
            ledger.load_file(path)?;
        }
        Ok(ledger)
    }

    /// Open a worktree-shared local ledger under `git rev-parse --git-common-dir`
    /// (falling back to `.gate/ledger.jsonl`), merging both so parallel coding-agent
    /// git worktrees automatically share passing test stamps.
    pub fn open_shared(repo: &crate::git::Repo, local_path: &Path) -> Result<Ledger> {
        let mut ledger = Ledger::open(local_path)?;
        if let Ok(common) = repo.common_dir() {
            let shared_path = common.join("gate-ledger.jsonl");
            if shared_path != local_path && shared_path.exists() {
                let _ = ledger.load_file(&shared_path);
            }
        }
        Ok(ledger)
    }

    fn load_file(&mut self, path: &Path) -> Result<()> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            // A torn last line from a cancelled job is skipped: a missing
            // entry only means the check runs again.
            if let Ok(e) = serde_json::from_str::<Entry>(line) {
                self.passed.entry(e.check.clone()).or_default().insert(e.hash.clone());
                let key = (e.check.clone(), e.hash.clone());
                self.entries
                    .entry(key)
                    .and_modify(|prev| {
                        if e.ts > prev.ts {
                            *prev = e.clone();
                        }
                    })
                    .or_insert(e);
            }
        }
        Ok(())
    }

    pub fn empty() -> Ledger {
        Ledger { path: PathBuf::new(), passed: HashMap::new(), entries: BTreeMap::new() }
    }

    /// Zero-allocation lookup.
    pub fn has(&self, check: &str, hash: &str) -> bool {
        self.passed.get(check).is_some_and(|s| s.contains(hash))
    }

    pub fn len(&self) -> usize {
        self.passed.values().map(HashSet::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn remember(&mut self, check: &str, hash: &str) -> bool {
        let inserted = self.passed.entry(check.to_string()).or_default().insert(hash.to_string());
        if inserted {
            self.entries.insert(
                (check.to_string(), hash.to_string()),
                Entry { check: check.to_string(), hash: hash.to_string(), sha: String::new(), ts: now_epoch() },
            );
        }
        inserted
    }

    pub fn add(&mut self, check: &str, hash: &str, sha: &str) -> Result<()> {
        if !self.passed.entry(check.to_string()).or_default().insert(hash.to_string()) {
            return Ok(());
        }
        let entry = Entry { check: check.to_string(), hash: hash.to_string(), sha: sha.to_string(), ts: now_epoch() };
        self.entries.insert((check.to_string(), hash.to_string()), entry.clone());
        if self.path.as_os_str().is_empty() {
            return Ok(());
        }
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        writeln!(f, "{}", serde_json::to_string(&entry)?)?;
        Ok(())
    }

    /// Also mirror an entry into the git common-dir shared ledger so sibling
    /// git worktrees share passing test stamps locally.
    pub fn add_shared(&mut self, repo: &crate::git::Repo, check: &str, hash: &str, sha: &str) -> Result<()> {
        self.add(check, hash, sha)?;
        if let Ok(common) = repo.common_dir() {
            let shared_path = common.join("gate-ledger.jsonl");
            if shared_path != self.path {
                if let Ok(mut shared) = Ledger::open(&shared_path) {
                    let _ = shared.add(check, hash, sha);
                }
            }
        }
        Ok(())
    }

    /// Commutative union-merge of another JSONL ledger file into this one.
    pub fn merge_from(&mut self, other: &Path) -> Result<usize> {
        let before = self.len();
        if other.exists() {
            self.load_file(other)?;
        }
        Ok(self.len().saturating_sub(before))
    }

    /// Compact and deduplicate the ledger on disk, optionally pruning entries
    /// older than `max_age_days` (legacy entries with `ts == 0` are retained).
    /// Returns number of entries kept.
    pub fn compact(&mut self, max_age_days: Option<u64>) -> Result<usize> {
        if let Some(days) = max_age_days {
            let cutoff = now_epoch().saturating_sub(days.saturating_mul(86_400));
            self.entries.retain(|_, e| e.ts == 0 || e.ts >= cutoff);
            self.passed.clear();
            for (c, h) in self.entries.keys() {
                self.passed.entry(c.clone()).or_default().insert(h.clone());
            }
        }
        if !self.path.as_os_str().is_empty() {
            self.save_to(&self.path)?;
        }
        Ok(self.len())
    }

    /// Write canonical deduplicated JSONL to `dest`.
    pub fn save_to(&self, dest: &Path) -> Result<()> {
        if let Some(dir) = dest.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut out = String::new();
        for e in self.entries.values() {
            out.push_str(&serde_json::to_string(e)?);
            out.push('\n');
        }
        std::fs::write(dest, out)?;
        Ok(())
    }

    /// Load entries stored in an orphan git ref (e.g. `refs/gate/ledger`),
    /// union-merging them into this ledger. Silently no-ops if the ref does not exist.
    pub fn load_git_ref(&mut self, repo: &crate::git::Repo, git_ref: &str) -> Result<usize> {
        let before = self.len();
        let Ok(raw) = repo.git_bytes(&["show", &format!("{git_ref}:ledger.jsonl")]) else {
            return Ok(0);
        };
        let text = String::from_utf8_lossy(&raw);
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            if let Ok(e) = serde_json::from_str::<Entry>(line) {
                self.passed.entry(e.check.clone()).or_default().insert(e.hash.clone());
                self.entries.entry((e.check.clone(), e.hash.clone())).or_insert(e);
            }
        }
        Ok(self.len().saturating_sub(before))
    }

    /// Write the union-merged ledger into an orphan git ref (`refs/gate/ledger`)
    /// locally. Callers in CI push with `--force-with-lease` (retrying on race).
    pub fn save_git_ref(&mut self, repo: &crate::git::Repo, git_ref: &str) -> Result<String> {
        let _ = self.load_git_ref(repo, git_ref);
        let mut content = String::new();
        for e in self.entries.values() {
            content.push_str(&serde_json::to_string(e)?);
            content.push('\n');
        }
        let mut child = std::process::Command::new("git")
            .arg("-C")
            .arg(repo.dir())
            .args(["hash-object", "-w", "--stdin"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .context("running git hash-object")?;
        child.stdin.take().unwrap().write_all(content.as_bytes())?;
        let out = child.wait_with_output()?;
        if !out.status.success() {
            anyhow::bail!("git hash-object failed: {}", String::from_utf8_lossy(&out.stderr));
        }
        let blob = String::from_utf8_lossy(&out.stdout).trim().to_string();

        let mut tree_child = std::process::Command::new("git")
            .arg("-C")
            .arg(repo.dir())
            .args(["mktree"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .context("running git mktree")?;
        writeln!(tree_child.stdin.take().unwrap(), "100644 blob {blob}\tledger.jsonl")?;
        let tree_out = tree_child.wait_with_output()?;
        if !tree_out.status.success() {
            anyhow::bail!("git mktree failed: {}", String::from_utf8_lossy(&tree_out.stderr));
        }
        let tree = String::from_utf8_lossy(&tree_out.stdout).trim().to_string();

        let parent = repo.git(&["rev-parse", "--verify", git_ref]).ok();
        let mut commit_cmd = std::process::Command::new("git");
        commit_cmd
            .arg("-C")
            .arg(repo.dir())
            .args(["-c", "user.name=gate", "-c", "user.email=gate@localhost", "commit-tree", &tree, "-m", "gate ledger update"]);
        if let Some(p) = &parent {
            commit_cmd.args(["-p", p]);
        }
        let commit_out = commit_cmd.output()?;
        if !commit_out.status.success() {
            anyhow::bail!("git commit-tree failed: {}", String::from_utf8_lossy(&commit_out.stderr));
        }
        let commit = String::from_utf8_lossy(&commit_out.stdout).trim().to_string();
        repo.git(&["update-ref", git_ref, &commit])?;
        Ok(commit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_alloc_lookup_and_compaction_preserve_recent_entries() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("ledger.jsonl");
        let mut l = Ledger::open(&p).unwrap();
        l.add("web:test", "h1", "sha1").unwrap();
        assert!(l.has("web:test", "h1"));
        assert!(!l.has("web:test", "h2"));
        // Duplicate add is a no-op.
        l.add("web:test", "h1", "sha2").unwrap();
        assert_eq!(l.len(), 1);
        // Write an old entry manually and compact with 30-day TTL.
        let mut f = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
        writeln!(f, r#"{{"check":"old:test","hash":"h0","sha":"s0","ts":100}}"#).unwrap();
        let mut l2 = Ledger::open(&p).unwrap();
        assert_eq!(l2.len(), 2);
        let kept = l2.compact(Some(30)).unwrap();
        assert_eq!(kept, 1);
        assert!(l2.has("web:test", "h1"));
        assert!(!l2.has("old:test", "h0"));
    }
}
