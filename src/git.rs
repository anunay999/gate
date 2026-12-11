//! Thin wrapper over the git CLI. Everything the engine reads from a repo comes
//! through here, addressed by tree or blob id, so a decision depends on content
//! and never on the state of a working directory.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha1::{Digest as _, Sha1};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Added,
    Modified,
    Deleted,
    Renamed,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Change {
    pub status: Status,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub from: Option<String>,
}

/// Every blob (and git submodule commit pointer) of one tree: path -> oid.
/// The oid is git's content hash, so the engine never has to read a file to
/// know whether it changed.
#[derive(Debug, Clone)]
pub struct Tree {
    pub oid: String,
    pub files: BTreeMap<String, String>,
    /// Fast worktree overlay: dirty/untracked file contents read directly from
    /// disk without polluting `.git/objects` via `git add -A`.
    pub overlays: BTreeMap<String, Vec<u8>>,
}

struct CatFile {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

pub struct Repo {
    dir: PathBuf,
    cat: RefCell<Option<CatFile>>,
}

impl Drop for Repo {
    fn drop(&mut self) {
        if let Some(mut c) = self.cat.borrow_mut().take() {
            let _ = c.child.kill();
            let _ = c.child.wait();
        }
    }
}

/// Compute git's exact blob SHA-1 object id (`"blob <len>\0<bytes>"`).
pub fn git_blob_oid(bytes: &[u8]) -> String {
    let mut h = Sha1::new();
    h.update(format!("blob {}\0", bytes.len()).as_bytes());
    h.update(bytes);
    format!("{:x}", h.finalize())
}

impl Repo {
    pub fn open(dir: &Path) -> Result<Repo> {
        let r = Repo { dir: dir.to_path_buf(), cat: RefCell::new(None) };
        r.git(&["rev-parse", "--git-dir"]).context("not a git repository")?;
        Ok(r)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Return the repository's shared git common directory (identical across all
    /// linked git worktrees) for sharing local ledgers across parallel agents.
    pub fn common_dir(&self) -> Result<PathBuf> {
        let raw = self.git(&["rev-parse", "--path-format=absolute", "--git-common-dir"])?;
        Ok(PathBuf::from(raw))
    }

    pub fn git_bytes(&self, args: &[&str]) -> Result<Vec<u8>> {
        let out = Command::new("git")
            .arg("-C")
            .arg(&self.dir)
            .args(["-c", "core.quotepath=off"])
            .args(args)
            .output()
            .context("running git")?;
        if !out.status.success() {
            bail!("git {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(out.stdout)
    }

    pub fn git(&self, args: &[&str]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.git_bytes(args)?).trim().to_string())
    }

    pub fn rev_parse(&self, rev: &str) -> Result<String> {
        self.git(&["rev-parse", "--verify", &format!("{rev}^{{commit}}")])
    }

    /// Resolve multiple revisions in one `git rev-parse` subprocess spawn.
    pub fn rev_parse_many(&self, revs: &[&str]) -> Result<Vec<String>> {
        if revs.is_empty() {
            return Ok(vec![]);
        }
        let mut args = vec!["rev-parse"];
        args.extend(revs.iter().copied());
        let out = self.git(&args)?;
        let lines: Vec<String> = out.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_string).collect();
        if lines.len() != revs.len() {
            bail!("rev-parse returned {} lines for {} revs", lines.len(), revs.len());
        }
        Ok(lines)
    }

    pub fn has_commit(&self, sha: &str) -> bool {
        self.git(&["cat-file", "-e", &format!("{sha}^{{commit}}")]).is_ok()
    }

    pub fn is_ancestor(&self, ancestor: &str, descendant: &str) -> bool {
        Command::new("git")
            .arg("-C")
            .arg(&self.dir)
            .args(["merge-base", "--is-ancestor", ancestor, descendant])
            .status()
            .is_ok_and(|s| s.success())
    }

    pub fn merge_base(&self, a: &str, b: &str) -> Result<String> {
        self.git(&["merge-base", a, b])
    }

    pub fn tree_oid(&self, rev: &str) -> Result<String> {
        self.git(&["rev-parse", "--verify", &format!("{rev}^{{tree}}")])
    }

    pub fn tree(&self, rev: &str) -> Result<Tree> {
        let oid = self.tree_oid(rev)?;
        let raw = self.git_bytes(&["ls-tree", "-r", "-z", &oid])?;
        let mut files = BTreeMap::new();
        for entry in raw.split(|b| *b == 0) {
            if entry.is_empty() {
                continue;
            }
            let s = String::from_utf8_lossy(entry);
            // "<mode> <type> <oid>\t<path>"
            let (meta, path) = s.split_once('\t').ok_or_else(|| anyhow!("bad ls-tree line"))?;
            let mut it = meta.split(' ');
            let (_mode, kind, obj) = (it.next(), it.next(), it.next());
            // Include blobs and submodule commit pointers (160000 commit) so
            // submodule updates are always hashed and detected.
            if matches!(kind, Some("blob" | "commit")) {
                files.insert(path.to_string(), obj.unwrap_or_default().to_string());
            }
        }
        Ok(Tree { oid, files, overlays: BTreeMap::new() })
    }

    /// Patch `prev` into `next_rev`'s tree using `git diff-tree -r --raw -z`,
    /// avoiding a full `O(F)` `ls-tree` walk during multi-commit replays.
    pub fn tree_incremental(&self, prev: &Tree, next_rev: &str) -> Result<Tree> {
        let next_oid = self.tree_oid(next_rev)?;
        if next_oid == prev.oid {
            return Ok(prev.clone());
        }
        let raw = self.git_bytes(&["diff-tree", "-r", "--raw", "-z", "--no-renames", &prev.oid, &next_oid])?;
        let mut files = prev.files.clone();
        let parts: Vec<&[u8]> = raw.split(|b| *b == 0).filter(|p| !p.is_empty()).collect();
        let mut i = 0;
        while i + 1 < parts.len() {
            let meta = String::from_utf8_lossy(parts[i]);
            let path = String::from_utf8_lossy(parts[i + 1]).to_string();
            i += 2;
            // ":<old_mode> <new_mode> <old_oid> <new_oid> <status>"
            let mut it = meta.trim_start_matches(':').split_whitespace();
            let (_old_m, new_m, _old_o, new_o, status) = (it.next(), it.next(), it.next(), it.next(), it.next());
            match status.and_then(|s| s.chars().next()) {
                Some('D') => {
                    files.remove(&path);
                }
                Some('A' | 'M' | 'T') => {
                    if let (Some(mode), Some(oid)) = (new_m, new_o) {
                        if mode == "100644" || mode == "100755" || mode == "120000" || mode == "160000" {
                            files.insert(path, oid.to_string());
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(Tree { oid: next_oid, files, overlays: BTreeMap::new() })
    }

    /// Changed files between two trees, with renames detected.
    pub fn diff(&self, base: &str, head: &str) -> Result<Vec<Change>> {
        let raw = self.git_bytes(&["diff", "--name-status", "-M", "-z", base, head])?;
        parse_diff_name_status(&raw)
    }

    /// Fast working-tree snapshot + diff against `diff_base` without running
    /// `git add -A` or writing loose objects into `.git/objects`.
    /// Falls back to `worktree_tree()` if git attributes/autocrlf could alter blob hashes.
    pub fn worktree_snapshot(&self, diff_base: &str) -> Result<(Tree, Vec<Change>)> {
        let mut tree = self.tree("HEAD")?;
        let base_changes = if diff_base == tree.oid || self.tree_oid(diff_base).ok().as_deref() == Some(tree.oid.as_str()) {
            vec![]
        } else {
            self.diff(diff_base, "HEAD")?
        };
        let status_raw = self.git_bytes(&["status", "--porcelain=v1", "-z", "-uall"])?;
        let mut dirty_paths: BTreeMap<String, Status> = BTreeMap::new();
        let entries: Vec<&[u8]> = status_raw.split(|b| *b == 0).filter(|e| !e.is_empty()).collect();
        let mut i = 0;
        while i < entries.len() {
            let line = String::from_utf8_lossy(entries[i]);
            i += 1;
            if line.len() < 4 {
                continue;
            }
            let x = line.as_bytes()[0] as char;
            let y = line.as_bytes()[1] as char;
            let path = line[3..].to_string();
            if x == 'R' || x == 'C' || y == 'R' || y == 'C' {
                // In porcelain -z, rename is followed by original path.
                if i < entries.len() {
                    let orig = String::from_utf8_lossy(entries[i]).to_string();
                    i += 1;
                    if x == 'R' || y == 'R' {
                        tree.files.remove(&orig);
                        dirty_paths.insert(orig, Status::Deleted);
                    }
                }
            }
            let full = self.dir.join(&path);
            if y == 'D' || (x == 'D' && !full.exists()) {
                tree.files.remove(&path);
                dirty_paths.insert(path, Status::Deleted);
            } else if full.is_file() {
                let bytes = std::fs::read(&full).with_context(|| format!("reading {}", full.display()))?;
                let oid = git_blob_oid(&bytes);
                let prev = tree.files.insert(path.clone(), oid.clone());
                tree.overlays.insert(oid, bytes);
                let st = if prev.is_none() { Status::Added } else { Status::Modified };
                dirty_paths.insert(path, st);
            } else if full.is_symlink() {
                if let Ok(target) = std::fs::read_link(&full) {
                    let bytes = target.to_string_lossy().as_bytes().to_vec();
                    let oid = git_blob_oid(&bytes);
                    let prev = tree.files.insert(path.clone(), oid.clone());
                    tree.overlays.insert(oid, bytes);
                    let st = if prev.is_none() { Status::Added } else { Status::Modified };
                    dirty_paths.insert(path, st);
                }
            }
        }
        // Compute a deterministic synthetic tree OID from sorted (path, oid) when dirty.
        if !dirty_paths.is_empty() {
            let mut h = Sha1::new();
            h.update(b"worktree\0");
            for (p, o) in &tree.files {
                h.update(p.as_bytes());
                h.update(b"\0");
                h.update(o.as_bytes());
                h.update(b"\n");
            }
            tree.oid = format!("{:x}", h.finalize());
        }
        // Merge base..HEAD changes with HEAD..WORKTREE changes.
        let mut merged: BTreeMap<String, Change> = BTreeMap::new();
        for ch in base_changes {
            merged.insert(ch.path.clone(), ch);
        }
        if !dirty_paths.is_empty() {
            // Compare against diff_base tree directly for exact Added/Modified/Deleted status on dirty files.
            let base_tree = self.tree(diff_base)?;
            for (path, _) in dirty_paths {
                match (base_tree.files.get(&path), tree.files.get(&path)) {
                    (Some(bo), Some(wo)) if bo == wo => {
                        merged.remove(&path);
                    }
                    (Some(_), Some(_)) => {
                        merged.insert(path.clone(), Change { status: Status::Modified, path, from: None });
                    }
                    (None, Some(_)) => {
                        merged.insert(path.clone(), Change { status: Status::Added, path, from: None });
                    }
                    (Some(_), None) => {
                        merged.insert(path.clone(), Change { status: Status::Deleted, path, from: None });
                    }
                    (None, None) => {
                        merged.remove(&path);
                    }
                }
            }
        }
        let mut out: Vec<Change> = merged.into_values().collect();
        out.sort();
        Ok((tree, out))
    }

    fn ensure_cat(&self) -> Result<()> {
        let mut slot = self.cat.borrow_mut();
        if slot.is_none() {
            let mut child = Command::new("git")
                .arg("-C")
                .arg(&self.dir)
                .args(["cat-file", "--batch"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .context("starting git cat-file")?;
            let stdin = child.stdin.take().unwrap();
            let stdout = BufReader::new(child.stdout.take().unwrap());
            *slot = Some(CatFile { child, stdin, stdout });
        }
        Ok(())
    }

    /// Read a blob, checking `tree.overlays` first (for zero-write WORKTREE mode).
    pub fn blob_in(&self, tree: &Tree, oid: &str) -> Result<Vec<u8>> {
        if let Some(bytes) = tree.overlays.get(oid) {
            return Ok(bytes.clone());
        }
        self.blob(oid)
    }

    /// Read one blob through a long-lived `git cat-file --batch`.
    pub fn blob(&self, oid: &str) -> Result<Vec<u8>> {
        self.ensure_cat()?;
        let mut slot = self.cat.borrow_mut();
        let cat = slot.as_mut().unwrap();
        writeln!(cat.stdin, "{oid}")?;
        cat.stdin.flush()?;
        read_cat_entry(&mut cat.stdout, oid)
    }

    /// Pipelined multi-blob read: writes all OIDs before flushing stdin, cutting
    /// IPC round-trips from N to 1.
    pub fn blob_batch(&self, oids: &[&str]) -> Result<Vec<Vec<u8>>> {
        if oids.is_empty() {
            return Ok(vec![]);
        }
        self.ensure_cat()?;
        let mut slot = self.cat.borrow_mut();
        let cat = slot.as_mut().unwrap();
        for oid in oids {
            writeln!(cat.stdin, "{oid}")?;
        }
        cat.stdin.flush()?;
        let mut out = Vec::with_capacity(oids.len());
        for oid in oids {
            out.push(read_cat_entry(&mut cat.stdout, oid)?);
        }
        Ok(out)
    }

    /// The working directory as a tree id, uncommitted changes included, without
    /// touching the user's index.
    pub fn worktree_tree(&self) -> Result<String> {
        let tmp = std::env::temp_dir().join(format!("gate-index-{}", std::process::id()));
        let git_dir = self.git(&["rev-parse", "--absolute-git-dir"])?;
        let real_index = Path::new(&git_dir).join("index");
        if real_index.exists() {
            std::fs::copy(&real_index, &tmp)?;
        }
        let run = |args: &[&str]| -> Result<String> {
            let out = Command::new("git")
                .arg("-C")
                .arg(&self.dir)
                .env("GIT_INDEX_FILE", &tmp)
                .args(args)
                .output()?;
            if !out.status.success() {
                bail!("git {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim());
            }
            Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
        };
        let result = run(&["add", "-A"]).and_then(|_| run(&["write-tree"]));
        let _ = std::fs::remove_file(&tmp);
        result
    }
}

fn read_cat_entry(stdout: &mut BufReader<ChildStdout>, oid: &str) -> Result<Vec<u8>> {
    let mut header = String::new();
    stdout.read_line(&mut header)?;
    let mut it = header.split_whitespace();
    let (_oid, kind, size) = (it.next(), it.next(), it.next());
    if kind == Some("missing") || size.is_none() {
        bail!("object {oid} is missing");
    }
    let size: usize = size.unwrap().parse()?;
    let mut buf = vec![0u8; size + 1];
    stdout.read_exact(&mut buf)?;
    buf.pop();
    Ok(buf)
}

fn parse_diff_name_status(raw: &[u8]) -> Result<Vec<Change>> {
    let parts: Vec<String> = raw
        .split(|b| *b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| String::from_utf8_lossy(p).to_string())
        .collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < parts.len() {
        let code = parts[i].chars().next().unwrap_or('M');
        match code {
            'R' | 'C' => {
                if i + 2 >= parts.len() {
                    bail!("bad rename entry in git diff");
                }
                let status = if code == 'R' { Status::Renamed } else { Status::Added };
                let from = if code == 'R' { Some(parts[i + 1].clone()) } else { None };
                out.push(Change { status, path: parts[i + 2].clone(), from });
                i += 3;
            }
            _ => {
                if i + 1 >= parts.len() {
                    bail!("bad entry in git diff");
                }
                let status = match code {
                    'A' => Status::Added,
                    'D' => Status::Deleted,
                    _ => Status::Modified,
                };
                out.push(Change { status, path: parts[i + 1].clone(), from: None });
                i += 2;
            }
        }
    }
    out.sort();
    Ok(out)
}
