//! Thin wrapper over the git CLI. Everything the engine reads from a repo comes
//! through here, addressed by tree or blob id, so a decision depends on content
//! and never on the state of a working directory.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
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

/// Every blob of one tree: path -> blob id. The blob id is git's content hash,
/// so the engine never has to read a file to know whether it changed.
#[derive(Debug, Clone)]
pub struct Tree {
    pub oid: String,
    pub files: BTreeMap<String, String>,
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

impl Repo {
    pub fn open(dir: &Path) -> Result<Repo> {
        let r = Repo { dir: dir.to_path_buf(), cat: RefCell::new(None) };
        r.git(&["rev-parse", "--git-dir"]).context("not a git repository")?;
        Ok(r)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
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

    pub fn has_commit(&self, sha: &str) -> bool {
        self.git(&["cat-file", "-e", &format!("{sha}^{{commit}}")]).is_ok()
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
            let (_mode, kind, blob) = (it.next(), it.next(), it.next());
            if kind == Some("blob") {
                files.insert(path.to_string(), blob.unwrap_or_default().to_string());
            }
        }
        Ok(Tree { oid, files })
    }

    /// Changed files between two trees, with renames detected.
    pub fn diff(&self, base: &str, head: &str) -> Result<Vec<Change>> {
        let raw = self.git_bytes(&["diff", "--name-status", "-M", "-z", base, head])?;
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

    /// Read one blob through a long-lived `git cat-file --batch`.
    pub fn blob(&self, oid: &str) -> Result<Vec<u8>> {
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
        let cat = slot.as_mut().unwrap();
        writeln!(cat.stdin, "{oid}")?;
        cat.stdin.flush()?;
        let mut header = String::new();
        cat.stdout.read_line(&mut header)?;
        let mut it = header.split_whitespace();
        let (_oid, kind, size) = (it.next(), it.next(), it.next());
        if kind == Some("missing") || size.is_none() {
            bail!("object {oid} is missing");
        }
        let size: usize = size.unwrap().parse()?;
        let mut buf = vec![0u8; size + 1];
        cat.stdout.read_exact(&mut buf)?;
        buf.pop();
        Ok(buf)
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
