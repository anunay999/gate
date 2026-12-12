//! Offline runtime file-read discovery (`gate trace <check>`, Shopify 2021).
//!
//! Runs a check under Linux `strace` (or a Python `sys.addaudithook` fallback
//! when `strace` is unavailable for Python commands), captures every file read
//! inside the repository that is not already tracked by the static import map,
//! collapses noisy fixture directories (>3 files) into `dir/**` globs, and
//! pairs them with undeclared readers from `crate::diagnose::undeclared_reads`
//! to produce ready-to-review `reads` JSON entries for `ci.config.json`.

use crate::config::{globset, Config, Kind};
use crate::git::Repo;
use crate::graph::{normalize, Graph};
use crate::imports::{is_code, Importer, MapOptions};
use anyhow::{bail, Context, Result};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TraceReport {
    pub check: String,
    pub opened_files: Vec<String>,
    pub suggested_reads: BTreeMap<String, Vec<String>>,
}

struct TempPathGuard(PathBuf);

impl TempPathGuard {
    fn unique_path(prefix: &str, suffix: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("{prefix}-{pid}-{nanos}-{id}{suffix}"))
    }
}

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        if self.0.is_dir() {
            let _ = std::fs::remove_dir_all(&self.0);
        } else {
            let _ = std::fs::remove_file(&self.0);
        }
    }
}

/// Lexically normalize an absolute POSIX path (resolving `.` and `..`) without
/// requiring the path to exist on disk.
fn normalize_abs_path(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    format!("/{}", parts.join("/"))
}

fn is_excluded_path(rel: &str) -> bool {
    if rel.is_empty() {
        return true;
    }
    for seg in rel.split('/') {
        if matches!(seg, ".git" | "node_modules" | "__pycache__" | ".gate") {
            return true;
        }
    }
    false
}

/// Resolve an opened path string (absolute or relative to `repo_root`) into a
/// normalized repo-relative path, returning `None` if it lies outside
/// `repo_root` or matches excluded directories.
fn to_repo_relative(raw_path: &str, root_candidates: &[String]) -> Option<String> {
    let raw_path = raw_path.trim();
    if raw_path.is_empty() {
        return None;
    }
    let rel = if raw_path.starts_with('/') {
        let norm = normalize_abs_path(raw_path);
        let mut matched = None;
        for root in root_candidates {
            if norm == *root {
                return None;
            }
            if let Some(rest) = norm.strip_prefix(root.as_str()).and_then(|s| s.strip_prefix('/')) {
                matched = Some(rest.to_string());
                break;
            }
        }
        matched?
    } else {
        normalize(raw_path)?
    };

    if is_excluded_path(&rel) {
        return None;
    }
    Some(rel)
}

fn root_prefixes(repo_root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let raw = normalize_abs_path(&repo_root.to_string_lossy());
    if !raw.is_empty() && raw != "/" {
        out.push(raw.clone());
    }
    if let Ok(canon) = std::fs::canonicalize(repo_root) {
        let c = normalize_abs_path(&canon.to_string_lossy());
        if !c.is_empty() && c != "/" && !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// Parse the first double-quoted string literal starting at `s` (which must
/// begin with `"`), returning `(unescaped_value, rest_of_line)`.
fn parse_quoted(s: &str) -> Option<(String, &str)> {
    let mut chars = s.char_indices();
    let (_, first) = chars.next()?;
    if first != '"' {
        return None;
    }
    let mut out = String::new();
    while let Some((i, ch)) = chars.next() {
        match ch {
            '"' => return Some((out, &s[i + 1..])),
            '\\' => {
                let (_, esc) = chars.next()?;
                match esc {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    '\\' => out.push('\\'),
                    '"' => out.push('"'),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            }
            c => out.push(c),
        }
    }
    None
}

/// Extract repo-relative opened file paths from Linux `strace -f -e trace=openat,open`
/// output. Ignores failed opens (`= -1`), directory opens (`O_DIRECTORY`),
/// write-only opens (`O_WRONLY`), paths outside `repo_root`, and excluded paths
/// (`.git/`, `node_modules/`, `__pycache__/`, `.gate/`).
pub fn parse_strace_opens(strace_output: &str, repo_root: &Path) -> Vec<String> {
    let roots = root_prefixes(repo_root);
    let mut found: BTreeSet<String> = BTreeSet::new();

    for line in strace_output.lines() {
        // Must have a successful non-negative return fd (`) = <fd>`).
        let Some((call_part, ret_part)) = line.rsplit_once(") = ") else {
            continue;
        };
        let ret_tok = ret_part.split_whitespace().next().unwrap_or("");
        if ret_tok.starts_with('-') || ret_tok.parse::<i64>().is_err() {
            continue;
        }

        // Locate `openat(` or `open(`.
        let args = if let Some(idx) = call_part.find("openat(") {
            &call_part[idx + "openat(".len()..]
        } else if let Some(idx) = call_part.find("open(") {
            // Avoid matching `fopen(` or similar suffixes if they ever appear.
            if idx > 0 && call_part.as_bytes()[idx - 1].is_ascii_alphanumeric() {
                continue;
            }
            &call_part[idx + "open(".len()..]
        } else {
            continue;
        };

        // Find the first quoted path argument inside the syscall arguments.
        let Some(qpos) = args.find('"') else {
            continue;
        };
        let Some((path, rest)) = parse_quoted(&args[qpos..]) else {
            continue;
        };

        // Skip directory enumerations and write-only outputs.
        if rest.contains("O_DIRECTORY") || rest.contains("O_WRONLY") {
            continue;
        }

        if let Some(rel) = to_repo_relative(&path, &roots) {
            found.insert(rel);
        }
    }

    found.into_iter().collect()
}

/// Collapse directories that contain more than 3 opened fixture files into
/// `dir/**` globs, keeping smaller directories and repo-root files explicit.
/// Any file or deeper glob subsumed by an emitted `dir/**` glob is deduplicated.
pub fn collapse_globs(paths: &[String]) -> Vec<String> {
    let mut by_dir: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for p in paths {
        let dir = p.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
        by_dir.entry(dir).or_default().push(p.as_str());
    }

    // Identify every non-empty directory with > 3 direct files.
    let mut collapsed_dirs: Vec<String> = Vec::new();
    for (dir, files) in &by_dir {
        if !dir.is_empty() && files.len() > 3 {
            collapsed_dirs.push((*dir).to_string());
        }
    }
    // Keep only top-most collapsed directories (if `a` is collapsed, `a/b` is subsumed).
    collapsed_dirs.sort_by_key(|d| (d.matches('/').count(), d.clone()));
    let mut minimal_dirs: Vec<String> = Vec::new();
    for d in collapsed_dirs {
        let already_covered = minimal_dirs
            .iter()
            .any(|parent| d == *parent || d.starts_with(&format!("{parent}/")));
        if !already_covered {
            minimal_dirs.push(d);
        }
    }

    let mut out: BTreeSet<String> = BTreeSet::new();
    for d in &minimal_dirs {
        out.insert(format!("{d}/**"));
    }
    for p in paths {
        let covered = minimal_dirs
            .iter()
            .any(|d| p.starts_with(&format!("{d}/")));
        if !covered {
            out.insert(p.clone());
        }
    }

    out.into_iter().collect()
}

fn has_strace() -> bool {
    Command::new("strace")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn looks_like_python_command(command: &str) -> bool {
    let lower = command.to_ascii_lowercase();
    lower.split_whitespace().any(|tok| {
        matches!(
            tok,
            "python" | "python3" | "pytest" | "py.test" | "unittest" | "uv" | "poetry" | "hatch"
        ) || tok.ends_with("/python")
            || tok.ends_with("/python3")
            || tok.ends_with("/pytest")
            || tok.ends_with(".py")
    })
}

fn run_with_strace(repo_dir: &Path, command: &str) -> Result<Vec<String>> {
    let trace_file = TempPathGuard(TempPathGuard::unique_path("gate-trace", ".strace"));
    let out = Command::new("strace")
        .arg("-f")
        .arg("-e")
        .arg("trace=openat,open")
        .arg("-o")
        .arg(&trace_file.0)
        .arg("sh")
        .arg("-c")
        .arg(command)
        .current_dir(repo_dir)
        .output()
        .context("running strace")?;

    let stderr = String::from_utf8_lossy(&out.stderr);
    if stderr.contains("PTRACE_") || stderr.contains("ptrace(") || stderr.contains("Operation not permitted") {
        bail!("strace ptrace denied: {}", stderr.trim());
    }
    let raw = std::fs::read_to_string(&trace_file.0)
        .with_context(|| format!("reading strace output (strace stderr: {})", stderr.trim()))?;
    if raw.trim().is_empty() && !out.status.success() {
        bail!("strace produced no trace output (stderr: {})", stderr.trim());
    }
    Ok(parse_strace_opens(&raw, repo_dir))
}

fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn find_in_path(bin: &str, path_env: &str) -> Option<PathBuf> {
    for dir in std::env::split_paths(path_env) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = std::fs::metadata(&candidate) {
                    if meta.permissions().mode() & 0o111 != 0 {
                        return Some(candidate);
                    }
                }
            }
            #[cfg(not(unix))]
            return Some(candidate);
        }
    }
    None
}

fn run_with_python_audit_hook(repo_dir: &Path, command: &str) -> Result<Vec<String>> {
    let hook_dir = TempPathGuard(TempPathGuard::unique_path("gate-pytrace-dir", ""));
    let shim_dir = TempPathGuard(TempPathGuard::unique_path("gate-pytrace-bin", ""));
    let log_file = TempPathGuard(TempPathGuard::unique_path("gate-pytrace", ".log"));
    std::fs::create_dir_all(&hook_dir.0)?;
    std::fs::create_dir_all(&shim_dir.0)?;

    let hook_script = r#"import os, sys
_log = os.environ.get("GATE_TRACE_LOG")
def _gate_audit(event, args):
    if event != "open" or not _log or not args:
        return
    path = args[0]
    mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    if "w" in mode or "a" in mode or "x" in mode:
        if "+" not in mode:
            return
    try:
        p = os.fsdecode(path)
        if p == _log:
            return
        with open(_log, "a", encoding="utf-8") as fh:
            fh.write(os.path.abspath(p) + "\n")
    except Exception:
        pass
sys.addaudithook(_gate_audit)
"#;
    let site_file = hook_dir.0.join("sitecustomize.py");
    std::fs::write(&site_file, hook_script)?;

    // Prepend thin wrapper shims for python/python3/pytest so commands that
    // explicitly set `PYTHONPATH=...` inline (e.g. `PYTHONPATH=. python3 ...`)
    // still load our `sitecustomize.py` audit hook on macOS and non-strace hosts.
    let existing_path = std::env::var("PATH").unwrap_or_default();
    let hook_dir_str = hook_dir.0.to_string_lossy().to_string();
    let mut created_shim = false;
    for bin in ["python3", "python", "pytest", "py.test"] {
        if let Some(real_bin) = find_in_path(bin, &existing_path) {
            let shim_path = shim_dir.0.join(bin);
            let script = format!(
                "#!/bin/sh\nif [ -n \"${{PYTHONPATH:-}}\" ]; then\n  export PYTHONPATH={}:\"$PYTHONPATH\"\nelse\n  export PYTHONPATH={}\nfi\nexec {} \"$@\"\n",
                sh_quote(&hook_dir_str),
                sh_quote(&hook_dir_str),
                sh_quote(&real_bin.to_string_lossy()),
            );
            std::fs::write(&shim_path, script)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&shim_path, std::fs::Permissions::from_mode(0o755))?;
            }
            created_shim = true;
        }
    }

    let existing_pypath = std::env::var("PYTHONPATH").unwrap_or_default();
    let new_pypath = if existing_pypath.is_empty() {
        hook_dir_str
    } else {
        format!("{hook_dir_str}:{existing_pypath}")
    };
    let new_path = if created_shim {
        if existing_path.is_empty() {
            shim_dir.0.to_string_lossy().to_string()
        } else {
            format!("{}:{existing_path}", shim_dir.0.to_string_lossy())
        }
    } else {
        existing_path
    };

    let _out = Command::new("sh")
        .arg("-c")
        .arg(command)
        .current_dir(repo_dir)
        .env("PATH", new_path)
        .env("PYTHONPATH", new_pypath)
        .env("PYTHONSTARTUP", &site_file)
        .env("GATE_TRACE_LOG", &log_file.0)
        .output()
        .with_context(|| format!("running `{command}` with Python audit hook"))?;

    let roots = root_prefixes(repo_dir);
    let mut found = BTreeSet::new();
    if let Ok(text) = std::fs::read_to_string(&log_file.0) {
        for line in text.lines() {
            if let Some(rel) = to_repo_relative(line, &roots) {
                found.insert(rel);
            }
        }
    }
    Ok(found.into_iter().collect())
}

fn mapped_code_files(repo: &Repo, cfg: &Config, check_id: &str) -> Result<BTreeSet<String>> {
    let check = &cfg.checks[check_id];
    if check.kind != Kind::Mapped {
        return Ok(BTreeSet::new());
    }
    let tree = repo.tree("HEAD")?;
    let graph = Graph::build(repo, &tree, cfg)?;
    let entry = globset(&check.entrypoints)?;
    let tests: Vec<String> = tree.files.keys().filter(|p| entry.is_match(p.as_str())).cloned().collect();
    let root_prefix = graph
        .projects
        .get(&check.project)
        .map(|p| if p.root.is_empty() { String::new() } else { format!("{}/", p.root) })
        .unwrap_or_else(|| "\u{0}".into());
    let implicit_set = globset(&crate::engine::IMPLICIT_ENTRYPOINTS.map(String::from))?;
    let implicit: Vec<String> = tree
        .files
        .keys()
        .filter(|p| {
            (root_prefix.is_empty() || p.starts_with(&root_prefix))
                && is_code(p)
                && implicit_set.is_match(p.as_str())
                && !entry.is_match(p.as_str())
        })
        .cloned()
        .collect();
    let all: Vec<String> = tests.iter().chain(&implicit).cloned().collect();
    let mut importer = Importer::new();
    let map = importer.map(repo, &tree, &graph, &MapOptions::for_check(cfg, check)?, &all)?;
    Ok(map.files.into_iter().filter(|f| is_code(f)).collect())
}

/// Trace runtime file reads of `check_id` inside `repo_dir`, filter out files
/// already covered by the static import map, collapse fixture directories with
/// more than 3 files into `dir/**`, and pair them with undeclared readers from
/// `crate::diagnose::undeclared_reads`.
pub fn trace_check(repo_dir: &Path, cfg: &Config, check_id: &str) -> Result<TraceReport> {
    let Some(check) = cfg.checks.get(check_id) else {
        bail!("unknown check '{check_id}'");
    };

    let raw_opened = if has_strace() {
        match run_with_strace(repo_dir, &check.command) {
            Ok(files) => files,
            Err(_) if looks_like_python_command(&check.command) => {
                run_with_python_audit_hook(repo_dir, &check.command)?
            }
            Err(e) => return Err(e),
        }
    } else if looks_like_python_command(&check.command) {
        run_with_python_audit_hook(repo_dir, &check.command)?
    } else {
        bail!(
            "`strace` is not installed and check '{check_id}' (`{}`) is not a Python command; install `strace` to trace runtime file reads",
            check.command
        );
    };

    let repo = Repo::open(repo_dir)?;
    let tree = repo.tree("HEAD")?;
    let known_code = mapped_code_files(&repo, cfg, check_id)?;

    let opened_files: Vec<String> = raw_opened
        .into_iter()
        .filter(|p| !known_code.contains(p))
        .filter(|p| tree.files.contains_key(p) || repo_dir.join(p).is_file())
        .collect();

    let collapsed = collapse_globs(&opened_files);
    let undeclared = crate::diagnose::undeclared_reads(&repo, cfg, "HEAD")?;
    let readers: Vec<_> = undeclared.into_iter().filter(|u| u.check == check_id).collect();

    let mut suggested_reads: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if readers.len() == 1 {
        suggested_reads.insert(readers[0].file.clone(), collapsed);
    } else {
        for reader in &readers {
            let mut matched: Vec<String> = Vec::new();
            if !reader.suggest.is_empty() {
                if let Ok(gs) = globset(&reader.suggest) {
                    for g in &collapsed {
                        let base = g.trim_end_matches("/**");
                        if gs.is_match(g.as_str())
                            || gs.is_match(base)
                            || reader
                                .suggest
                                .iter()
                                .any(|s| s == g || s.starts_with(&format!("{base}/")) || g.starts_with(&format!("{s}/")))
                        {
                            matched.push(g.clone());
                        }
                    }
                }
            }
            if matched.is_empty() {
                // Fail-open for review: if static suggestions cannot disambiguate
                // which reader opened which fixtures, attach all collapsed globs.
                matched = collapsed.clone();
            }
            suggested_reads.insert(reader.file.clone(), matched);
        }
    }

    Ok(TraceReport {
        check: check_id.to_string(),
        opened_files,
        suggested_reads,
    })
}

pub fn markdown(r: &TraceReport) -> String {
    let mut o = String::new();
    let _ = writeln!(o, "# Runtime file-read trace: `{}`\n", r.check);
    let _ = writeln!(o, "Discovered **{}** repo file(s) opened at runtime outside the static import map.\n", r.opened_files.len());
    if !r.suggested_reads.is_empty() {
        let _ = writeln!(o, "## Suggested `reads` entries for `ci.config.json`\n");
        if let Ok(json) = serde_json::to_string_pretty(&r.suggested_reads) {
            let _ = writeln!(o, "```json\n\"reads\": {json}\n```\n");
        }
    }
    if !r.opened_files.is_empty() {
        let _ = writeln!(o, "## Opened files\n");
        for f in &r.opened_files {
            let _ = writeln!(o, "- `{f}`");
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_strace_opens_extracts_repo_reads_and_filters_noise() {
        let root = Path::new("/workspace/myrepo");
        let sample = r#"
1001 openat(AT_FDCWD, "/workspace/myrepo/fixtures/a.json", O_RDONLY|O_CLOEXEC) = 3
[pid 1002] openat(AT_FDCWD, "fixtures/b.json", O_RDONLY) = 4
1001 open("/workspace/myrepo/data/../sql/schema.sql", O_RDONLY) = 5
1001 openat(AT_FDCWD, "/workspace/myrepo/missing.json", O_RDONLY) = -1 ENOENT (No such file or directory)
1001 openat(AT_FDCWD, "/workspace/myrepo/fixtures", O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_DIRECTORY) = 6
1001 openat(AT_FDCWD, "/workspace/myrepo/reports/junit.xml", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 7
1001 openat(AT_FDCWD, "/etc/ld.so.cache", O_RDONLY|O_CLOEXEC) = 3
1001 openat(AT_FDCWD, "/workspace/myrepo/.git/HEAD", O_RDONLY) = 8
1001 openat(AT_FDCWD, "/workspace/myrepo/packages/web/node_modules/pkg/index.js", O_RDONLY) = 9
1001 openat(AT_FDCWD, "/workspace/myrepo/app/__pycache__/mod.cpython-312.pyc", O_RDONLY) = 10
1001 openat(AT_FDCWD, "/workspace/myrepo/.gate/ledger.jsonl", O_RDONLY) = 11
1001 openat(AT_FDCWD, "../outside/secret.txt", O_RDONLY) = 12
"#;
        let files = parse_strace_opens(sample, root);
        assert_eq!(
            files,
            vec![
                "fixtures/a.json".to_string(),
                "fixtures/b.json".to_string(),
                "sql/schema.sql".to_string(),
            ]
        );
    }

    #[test]
    fn collapse_globs_collapses_dirs_with_more_than_three_files_and_keeps_small_dirs() {
        let input: Vec<String> = vec![
            "fixtures/a.json",
            "fixtures/b.json",
            "fixtures/c.json",
            "fixtures/d.json",
            "fixtures/nested/sub.json",
            "small/one.json",
            "small/two.json",
            "small/three.json",
            "root1.env",
            "root2.env",
            "root3.env",
            "root4.env",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let collapsed = collapse_globs(&input);
        assert_eq!(
            collapsed,
            vec![
                "fixtures/**".to_string(),
                "root1.env".to_string(),
                "root2.env".to_string(),
                "root3.env".to_string(),
                "root4.env".to_string(),
                "small/one.json".to_string(),
                "small/three.json".to_string(),
                "small/two.json".to_string(),
            ]
        );
    }

    #[test]
    fn trace_check_discovers_runtime_fixtures_and_pairs_with_undeclared_readers() -> Result<()> {
        let guard = TempPathGuard(TempPathGuard::unique_path("gate-trace-test", ""));
        let dir = &guard.0;
        std::fs::create_dir_all(dir.join("app/fixtures"))?;

        let git = |args: &[&str]| {
            let out = Command::new("git").arg("-C").arg(dir).args(args).output().unwrap();
            assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        };
        git(&["init", "-q"]);
        git(&["config", "user.email", "test@local"]);
        git(&["config", "user.name", "test"]);

        for name in ["f1.txt", "f2.txt", "f3.txt", "f4.txt"] {
            std::fs::write(dir.join("app/fixtures").join(name), "hello\n")?;
        }
        std::fs::write(
            dir.join("app/loader.py"),
            "def load_all():\n    return [open(f'app/fixtures/f{i}.txt').read() for i in range(1, 5)]\n",
        )?;
        std::fs::write(
            dir.join("app/test_loader.py"),
            "from app.loader import load_all\nassert len(load_all()) == 4\n",
        )?;

        let cfg_text = r#"{
          "schema": 1,
          "mode": "shadow",
          "projects": {
            "app": { "root": "app", "lang": "python", "pythonRoots": ["."] }
          },
          "checks": {
            "app:test": {
              "project": "app",
              "kind": "mapped",
              "entrypoints": ["app/test_loader.py"],
              "command": "PYTHONPATH=. python3 app/test_loader.py"
            }
          }
        }"#;
        std::fs::write(dir.join("ci.config.json"), cfg_text)?;
        git(&["add", "-A"]);
        git(&["commit", "-q", "-m", "init"]);

        let cfg = Config::parse(cfg_text)?;
        let report = trace_check(dir, &cfg, "app:test")?;

        assert_eq!(report.check, "app:test");
        // Code files in the import map (`app/loader.py`, `app/test_loader.py`) are excluded.
        assert!(!report.opened_files.iter().any(|p| p == "app/loader.py"), "{report:#?}");
        assert!(!report.opened_files.iter().any(|p| p == "app/test_loader.py"), "{report:#?}");
        // All 4 fixtures were discovered!
        for name in ["f1.txt", "f2.txt", "f3.txt", "f4.txt"] {
            let expected = format!("app/fixtures/{name}");
            assert!(report.opened_files.contains(&expected), "missing {expected} in {report:#?}");
        }
        // Collapsed into `app/fixtures/**` and paired with undeclared reader `app/loader.py`!
        let suggested = report.suggested_reads.get("app/loader.py").expect("app/loader.py suggested_reads");
        assert!(suggested.iter().any(|g| g == "app/fixtures/**"), "{suggested:?}");
        Ok(())
    }

    #[test]
    fn python_audit_hook_survives_inline_pythonpath_override() -> Result<()> {
        let guard = TempPathGuard(TempPathGuard::unique_path("gate-pyhook-test", ""));
        let dir = &guard.0;
        std::fs::create_dir_all(dir.join("app/fixtures"))?;
        std::fs::write(dir.join("app/fixtures/f1.txt"), "hello\n")?;
        std::fs::write(
            dir.join("app/loader.py"),
            "def load():\n    return open('app/fixtures/f1.txt').read()\n",
        )?;
        std::fs::write(
            dir.join("app/test_loader.py"),
            "from app.loader import load\nassert load().strip() == 'hello'\n",
        )?;

        let opened = run_with_python_audit_hook(dir, "PYTHONPATH=. python3 app/test_loader.py")?;
        assert!(opened.iter().any(|p| p == "app/fixtures/f1.txt"), "missing fixture in {opened:?}");
        Ok(())
    }
}
