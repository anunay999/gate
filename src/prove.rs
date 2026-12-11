//! Active mutation safety proving (`gate prove --mutate`, Zeng et al. 2024).
//!
//! Instead of waiting months for organic CI failures to accumulate confidence,
//! `gate prove` injects deterministic, line-level source mutations into an
//! isolated temporary copy of the repository, commits each mutant on a
//! temporary branch, asks `gate` whether it would select the check (and which
//! test slice), and runs the check to see if the mutant is killed. Any mutant
//! that the check kills (`check_killed == true`) while `gate` failed to select
//! it (`gate_selected == false`) is a concrete **escape** proving a soundness
//! gap in the configuration or dependency map.

use crate::config::{globset, Config, Kind, Mode, Tier};
use crate::git::Repo;
use crate::graph::Graph;
use crate::imports::{Importer, MapOptions};
use crate::ledger::Ledger;
use anyhow::{bail, Context, Result};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct ProveOptions {
    pub check: String,
    pub max_mutants: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MutantResult {
    pub file: String,
    pub line: usize,
    pub original: String,
    pub mutated: String,
    pub check_killed: bool,
    pub gate_selected: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProveReport {
    pub check: String,
    pub tested: usize,
    pub killed: usize,
    pub selected_of_killed: usize,
    pub escaped: Vec<MutantResult>,
    pub results: Vec<MutantResult>,
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn create(prefix: &str) -> Result<Self> {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}-{pid}-{nanos}-{id}"));
        std::fs::create_dir_all(&dir).with_context(|| format!("creating temp dir {}", dir.display()))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lang {
    JsTs,
    Python,
    Rust,
    Go,
}

fn lang_of(path: &str) -> Option<Lang> {
    let ext = crate::imports::ext(path);
    match ext {
        "ts" | "tsx" | "mts" | "cts" | "js" | "jsx" | "mjs" | "cjs" => Some(Lang::JsTs),
        "py" => Some(Lang::Python),
        "rs" => Some(Lang::Rust),
        "go" => Some(Lang::Go),
        _ => None,
    }
}

fn is_import_or_directive_line(trimmed: &str, lang: Lang) -> bool {
    if trimmed.is_empty() {
        return true;
    }
    match lang {
        Lang::JsTs => {
            trimmed.starts_with("import ")
                || trimmed.starts_with("import{")
                || trimmed.starts_with("import*")
                || trimmed.starts_with("import\"")
                || trimmed.starts_with("import'")
                || trimmed.starts_with("export * from")
                || trimmed.starts_with("export type ")
                || (trimmed.starts_with("export {") && trimmed.contains(" from "))
                || trimmed.starts_with("type ")
                || trimmed.starts_with("interface ")
                || trimmed.starts_with("declare ")
                || trimmed.starts_with('@')
        }
        Lang::Python => {
            trimmed.starts_with("import ")
                || trimmed.starts_with("from ")
                || trimmed.starts_with('@')
        }
        Lang::Rust => {
            trimmed.starts_with("use ")
                || trimmed.starts_with("pub use ")
                || trimmed.starts_with("pub(crate) use ")
                || trimmed.starts_with("extern crate ")
                || trimmed.starts_with("mod ")
                || trimmed.starts_with("pub mod ")
                || trimmed.starts_with("#[")
                || trimmed.starts_with("#![")
        }
        Lang::Go => {
            trimmed.starts_with("package ")
                || trimmed.starts_with("import ")
                || trimmed.starts_with("import(")
        }
    }
}

/// Return byte ranges of `line` that lie outside string literals and trailing
/// inline comments (`//` for C-like languages, `#` for Python).
fn code_ranges(line: &str, is_py: bool) -> Vec<(usize, usize)> {
    let b = line.as_bytes();
    let mut ranges = Vec::new();
    let mut i = 0;
    let mut seg_start = 0;
    while i < b.len() {
        if is_py && b[i] == b'#' {
            if seg_start < i {
                ranges.push((seg_start, i));
            }
            return ranges;
        }
        if !is_py && i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
            if seg_start < i {
                ranges.push((seg_start, i));
            }
            return ranges;
        }
        if !is_py && i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
            if seg_start < i {
                ranges.push((seg_start, i));
            }
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(b.len());
            seg_start = i;
            continue;
        }
        if b[i] == b'"' || b[i] == b'\'' || (!is_py && b[i] == b'`') {
            let quote = b[i];
            if seg_start < i {
                ranges.push((seg_start, i));
            }
            i += 1;
            while i < b.len() {
                if b[i] == b'\\' && quote != b'`' {
                    i += 2;
                    continue;
                }
                if b[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            seg_start = i.min(b.len());
            continue;
        }
        i += 1;
    }
    if seg_start < b.len() {
        ranges.push((seg_start, b.len()));
    }
    ranges
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_return_or_const_line(trimmed: &str) -> bool {
    trimmed.starts_with("return ")
        || trimmed.starts_with("const ")
        || trimmed.starts_with("pub const ")
        || trimmed.starts_with("export const ")
        || trimmed.contains(" return ")
}

/// Generate deterministic, pure-Rust line-level mutations for supported source
/// files (`.ts/.js/.mjs/.py/.rs/.go` and related TS/JS extensions).
///
/// Returns `(1_based_line_number, original_line, mutated_line)` tuples.
/// Never mutates comments, docstrings, import lines, or string literals.
pub fn generate_mutants(path: &str, content: &str) -> Vec<(usize, String, String)> {
    let Some(lang) = lang_of(path) else {
        return Vec::new();
    };
    let is_py = lang == Lang::Python;
    let mut out = Vec::new();
    let mut in_block_comment = false;
    let mut in_py_docstring: Option<&'static str> = None;
    let mut in_go_import_block = false;

    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();

        // Track multi-line comments / docstrings / Go import blocks.
        if is_py {
            if let Some(delim) = in_py_docstring {
                if trimmed.contains(delim) {
                    in_py_docstring = None;
                }
                continue;
            }
            if trimmed.starts_with('#') {
                continue;
            }
            for delim in ["\"\"\"", "'''"] {
                if let Some(rest) = trimmed.strip_prefix(delim) {
                    if !rest.contains(delim) {
                        in_py_docstring = Some(delim);
                    }
                    // Skip single-line and opening docstring lines alike.
                    continue;
                }
            }
            if trimmed.starts_with("\"\"\"") || trimmed.starts_with("'''") {
                continue;
            }
        } else {
            if in_block_comment {
                if trimmed.contains("*/") {
                    in_block_comment = false;
                }
                continue;
            }
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.starts_with("/*") {
                if !trimmed.contains("*/") {
                    in_block_comment = true;
                }
                continue;
            }
            if trimmed.starts_with('*') && !trimmed.starts_with("*=") {
                // Likely JSDoc / block-comment continuation line.
                if raw_line.starts_with(" *") || raw_line.starts_with("\t*") || trimmed == "*/" {
                    continue;
                }
            }
        }

        if lang == Lang::Go {
            if in_go_import_block {
                if trimmed.starts_with(')') {
                    in_go_import_block = false;
                }
                continue;
            }
            if trimmed.starts_with("import (") || trimmed == "import (" {
                if !trimmed.contains(')') {
                    in_go_import_block = true;
                }
                continue;
            }
        }

        if is_import_or_directive_line(trimmed, lang) {
            continue;
        }

        let ranges = code_ranges(raw_line, is_py);
        if ranges.is_empty() {
            continue;
        }

        let mut line_mutants: Vec<String> = Vec::new();
        let mut push_mut = |pos: usize, len: usize, repl: &str| {
            let mut m = String::with_capacity(raw_line.len() + repl.len());
            m.push_str(&raw_line[..pos]);
            m.push_str(repl);
            m.push_str(&raw_line[pos + len..]);
            if m != raw_line && !line_mutants.contains(&m) {
                line_mutants.push(m);
            }
        };

        let bytes = raw_line.as_bytes();
        let allow_arith = is_return_or_const_line(trimmed);

        for (start, end) in ranges {
            let mut i = start;
            while i < end {
                // 1. Strict equality in JS/TS (`===` <-> `!==`)
                if lang == Lang::JsTs && i + 3 <= end {
                    let s3 = &raw_line[i..i + 3];
                    if s3 == "===" {
                        push_mut(i, 3, "!==");
                        i += 3;
                        continue;
                    }
                    if s3 == "!==" {
                        push_mut(i, 3, "===");
                        i += 3;
                        continue;
                    }
                }

                // 2. Two-char relational / equality operators (`==`, `!=`, `>=`, `<=`)
                if i + 2 <= end {
                    let s2 = &raw_line[i..i + 2];
                    let prev = if i > 0 { Some(bytes[i - 1]) } else { None };
                    let next = if i + 2 < end { Some(bytes[i + 2]) } else { None };
                    match s2 {
                        "==" if prev != Some(b'=') && prev != Some(b'!') && next != Some(b'=') => {
                            push_mut(i, 2, "!=");
                            i += 2;
                            continue;
                        }
                        "!=" if prev != Some(b'!') && next != Some(b'=') => {
                            push_mut(i, 2, "==");
                            i += 2;
                            continue;
                        }
                        ">=" if prev != Some(b'>') => {
                            push_mut(i, 2, "<=");
                            i += 2;
                            continue;
                        }
                        "<=" if prev != Some(b'<') => {
                            push_mut(i, 2, ">=");
                            i += 2;
                            continue;
                        }
                        // Skip arrows and shift operators so `<`/`>` check won't touch them.
                        "=>" | "->" | "<-" | "<<" | ">>" => {
                            i += 2;
                            continue;
                        }
                        _ => {}
                    }
                }

                // 3. Strict comparison ` > ` <-> ` < ` (whitespace-bounded to avoid generics/JSX)
                if i + 3 <= end {
                    let s3 = &raw_line[i..i + 3];
                    if s3 == " > " {
                        push_mut(i, 3, " < ");
                        i += 3;
                        continue;
                    }
                    if s3 == " < " {
                        push_mut(i, 3, " > ");
                        i += 3;
                        continue;
                    }
                }

                // 4. Arithmetic ` + ` <-> ` - ` in return / const lines
                if allow_arith && i + 3 <= end {
                    let s3 = &raw_line[i..i + 3];
                    if s3 == " + " {
                        push_mut(i, 3, " - ");
                        i += 3;
                        continue;
                    }
                    if s3 == " - " {
                        push_mut(i, 3, " + ");
                        i += 3;
                        continue;
                    }
                }

                // 5. Boolean literals (word-bounded)
                let bool_pairs: &[(&str, &str)] = if is_py {
                    &[("True", "False"), ("False", "True")]
                } else {
                    &[("true", "false"), ("false", "true")]
                };
                let mut matched_bool = false;
                for &(from_kw, to_kw) in bool_pairs {
                    let kw_len = from_kw.len();
                    if i + kw_len <= end && &raw_line[i..i + kw_len] == from_kw {
                        let prev_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
                        let next_ok = i + kw_len >= bytes.len() || !is_ident_byte(bytes[i + kw_len]);
                        if prev_ok && next_ok {
                            push_mut(i, kw_len, to_kw);
                            i += kw_len;
                            matched_bool = true;
                            break;
                        }
                    }
                }
                if matched_bool {
                    continue;
                }

                i += 1;
            }
        }

        for mutated in line_mutants {
            out.push((line_no, raw_line.to_string(), mutated));
        }
    }

    out
}

/// Deterministic SplitMix64 step for reproducible mutant sampling.
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Deterministically sample up to `k` elements from `items` using `seed`.
fn sample_mutants<T>(mut items: Vec<T>, k: usize, seed: u64) -> Vec<T> {
    if k == 0 || items.is_empty() {
        return Vec::new();
    }
    let n = items.len();
    if n <= k {
        return items;
    }
    let mut rng = seed ^ 0x517cc1b727220a95;
    for i in 0..k {
        let j = i + (next_u64(&mut rng) as usize % (n - i));
        items.swap(i, j);
    }
    items.truncate(k);
    items
}

fn copy_repo(src: &Path, dst: &Path) -> Result<()> {
    fn walk(src_dir: &Path, dst_dir: &Path, is_root: bool) -> Result<()> {
        std::fs::create_dir_all(dst_dir)?;
        for entry in std::fs::read_dir(src_dir).with_context(|| format!("reading {}", src_dir.display()))? {
            let entry = entry?;
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if is_root && name_str == ".gate" {
                continue;
            }
            let src_path = entry.path();
            let dst_path = dst_dir.join(&name);
            let meta = std::fs::symlink_metadata(&src_path)?;
            if meta.file_type().is_symlink() {
                let target = std::fs::read_link(&src_path)?;
                #[cfg(unix)]
                std::os::unix::fs::symlink(&target, &dst_path)?;
                #[cfg(not(unix))]
                if src_path.is_file() {
                    std::fs::copy(&src_path, &dst_path)?;
                }
            } else if meta.is_dir() {
                // Symlink heavy read-only dependency caches so copying a monorepo stays instant.
                if matches!(name_str.as_ref(), "node_modules" | ".venv" | "venv") {
                    #[cfg(unix)]
                    {
                        let abs = std::fs::canonicalize(&src_path).unwrap_or(src_path);
                        std::os::unix::fs::symlink(&abs, &dst_path)?;
                        continue;
                    }
                }
                walk(&src_path, &dst_path, false)?;
            } else if meta.is_file() {
                std::fs::copy(&src_path, &dst_path)
                    .with_context(|| format!("copying {} -> {}", src_path.display(), dst_path.display()))?;
            }
        }
        Ok(())
    }
    walk(src, dst, true)
}

fn looks_like_test_file(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let file = lower.rsplit('/').next().unwrap_or(&lower);
    file.contains(".test.")
        || file.contains(".spec.")
        || file.ends_with("_test.go")
        || file.ends_with("_test.py")
        || file.ends_with("_test.rs")
        || file.starts_with("test_")
        || lower.contains("/__tests__/")
        || lower.starts_with("tests/")
        || lower.contains("/tests/")
}

fn collect_candidate_files(repo: &Repo, cfg: &Config, check_id: &str) -> Result<Vec<String>> {
    let check = &cfg.checks[check_id];
    let tree = repo.tree("HEAD")?;
    let graph = Graph::build(repo, &tree, cfg)?;
    let mut files: BTreeSet<String> = BTreeSet::new();

    // 1. If mapped, include all files reachable in the check's import map.
    if check.kind == Kind::Mapped {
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
                    && crate::imports::is_code(p)
                    && implicit_set.is_match(p.as_str())
                    && !entry.is_match(p.as_str())
            })
            .cloned()
            .collect();
        let all_entries: Vec<String> = tests.iter().chain(&implicit).cloned().collect();
        let mut importer = Importer::new();
        let map = importer.map(repo, &tree, &graph, &MapOptions::for_check(cfg, check)?, &all_entries)?;
        for f in map.files {
            if lang_of(&f).is_some() {
                files.insert(f);
            }
        }
    }

    // 2. Include code files in the check's project, its transitive workspace deps, and also_projects.
    if !check.project.is_empty() {
        let mut projects_to_visit: Vec<String> = vec![check.project.clone()];
        projects_to_visit.extend(check.also_projects.iter().cloned());
        let mut visited: BTreeSet<String> = BTreeSet::new();
        while let Some(pname) = projects_to_visit.pop() {
            if !visited.insert(pname.clone()) {
                continue;
            }
            if let Some(proj) = graph.projects.get(&pname) {
                for dep in &proj.deps {
                    projects_to_visit.push(dep.clone());
                }
                if proj.root.is_empty() {
                    for f in tree.files.keys() {
                        if lang_of(f).is_some() {
                            files.insert(f.clone());
                        }
                    }
                } else {
                    let prefix = format!("{}/", proj.root);
                    for f in tree.files.range(prefix.clone()..) {
                        if !f.0.starts_with(&prefix) {
                            break;
                        }
                        if lang_of(f.0).is_some() {
                            files.insert(f.0.clone());
                        }
                    }
                }
            }
        }
    }

    // 3. Fallback (e.g. Always / rule-only checks or empty project): all repo mutable files.
    if files.is_empty() {
        for f in tree.files.keys() {
            if lang_of(f).is_some() {
                files.insert(f.clone());
            }
        }
    }

    // Prefer non-test source files so mutations test real code coverage rather
    // than trivially mutating test files themselves; fall back if none exist.
    let entry_set = globset(&check.entrypoints)?;
    let non_tests: Vec<String> = files
        .iter()
        .filter(|p| !entry_set.is_match(p.as_str()) && !looks_like_test_file(p))
        .cloned()
        .collect();
    if !non_tests.is_empty() {
        Ok(non_tests)
    } else {
        Ok(files.into_iter().collect())
    }
}

fn replace_line(content: &str, line_1_based: usize, replacement: &str) -> Result<String> {
    let mut out = String::with_capacity(content.len() + replacement.len());
    let mut found = false;
    for (idx, piece) in content.split_inclusive('\n').enumerate() {
        if idx + 1 == line_1_based {
            found = true;
            if piece.ends_with("\r\n") {
                out.push_str(replacement);
                out.push_str("\r\n");
            } else if piece.ends_with('\n') {
                out.push_str(replacement);
                out.push('\n');
            } else {
                out.push_str(replacement);
            }
        } else {
            out.push_str(piece);
        }
    }
    if !found {
        bail!("line {line_1_based} out of range");
    }
    Ok(out)
}

fn run_check_command(dir: &Path, command: &str, gate_files: Option<&[String]>) -> Result<bool> {
    let mut cmd = Command::new("sh");
    cmd.arg("-c").arg(command).current_dir(dir);
    if let Some(files) = gate_files {
        cmd.env("GATE_FILES", files.join(" "));
    } else {
        cmd.env_remove("GATE_FILES");
    }
    let out = cmd.output().with_context(|| format!("running check command `{command}`"))?;
    Ok(out.status.success())
}

/// Actively prove safety of `opts.check` by injecting up to `opts.max_mutants`
/// deterministic source mutations into an isolated copy of `repo_dir`.
pub fn prove(repo_dir: &Path, cfg: &Config, opts: &ProveOptions) -> Result<ProveReport> {
    let Some(check) = cfg.checks.get(&opts.check) else {
        bail!("unknown check '{}'", opts.check);
    };

    let guard = TempDirGuard::create("gate-prove")?;
    let work_dir = guard.path();
    copy_repo(repo_dir, work_dir)?;

    let temp_repo = Repo::open(work_dir)?;
    let _ = temp_repo.git(&["config", "user.email", "gate-prove@local"]);
    let _ = temp_repo.git(&["config", "user.name", "gate-prove"]);

    let base_sha = temp_repo.rev_parse("HEAD")?;
    temp_repo.git(&["checkout", "-B", "gate-prove-mutants", &base_sha])?;
    temp_repo.git(&["reset", "--hard", &base_sha])?;

    let candidate_files = collect_candidate_files(&temp_repo, cfg, &opts.check)?;
    let mut all_mutants: Vec<(String, usize, String, String)> = Vec::new();
    for file in &candidate_files {
        let full = work_dir.join(file);
        let Ok(content) = std::fs::read_to_string(&full) else {
            continue;
        };
        for (line, original, mutated) in generate_mutants(file, &content) {
            all_mutants.push((file.clone(), line, original, mutated));
        }
    }

    let sampled = sample_mutants(all_mutants, opts.max_mutants, opts.seed);

    // Evaluate `decide_at` in enforcing mode so shadow-mode checks are tested
    // for what enforcing gate would actually select or skip.
    let mut eval_cfg = cfg.clone();
    eval_cfg.mode = Mode::Enforce;
    for c in eval_cfg.checks.values_mut() {
        c.mode = None;
    }
    let ledger = Ledger::empty();
    let history = BTreeMap::new();

    let mut results = Vec::with_capacity(sampled.len());
    for (file, line, original, mutated) in sampled {
        let full_path = work_dir.join(&file);
        let content = std::fs::read_to_string(&full_path)
            .with_context(|| format!("reading {}", full_path.display()))?;
        let new_content = replace_line(&content, line, &mutated)?;
        std::fs::write(&full_path, new_content)
            .with_context(|| format!("writing mutant to {}", full_path.display()))?;

        temp_repo.git(&["add", "--", &file])?;
        temp_repo.git(&["commit", "-m", "gate prove mutant", "--no-verify"])?;
        let head_sha = temp_repo.rev_parse("HEAD")?;

        let record = crate::decide_at(
            &temp_repo,
            &eval_cfg,
            &base_sha,
            &head_sha,
            Tier::Ready,
            "prove",
            &ledger,
            &history,
        )?;
        let selected_item = record.run.iter().find(|r| r.check == opts.check);

        let (check_killed, gate_selected) = match selected_item {
            Some(item) => {
                if let Some(files) = &item.files {
                    // Run with GATE_FILES first; if the slice passes, verify the full
                    // suite to detect slice escapes.
                    let slice_passed = run_check_command(work_dir, &check.command, Some(files))?;
                    if !slice_passed {
                        (true, true)
                    } else {
                        let full_passed = run_check_command(work_dir, &check.command, None)?;
                        if !full_passed {
                            // Full suite kills the mutant, but the selected slice missed it!
                            (true, false)
                        } else {
                            (false, true)
                        }
                    }
                } else {
                    let passed = run_check_command(work_dir, &check.command, None)?;
                    (!passed, true)
                }
            }
            None => {
                let passed = run_check_command(work_dir, &check.command, None)?;
                (!passed, false)
            }
        };

        results.push(MutantResult {
            file,
            line,
            original,
            mutated,
            check_killed,
            gate_selected,
        });

        // Cleanly rewind to base commit for the next mutant.
        temp_repo.git(&["reset", "--hard", &base_sha])?;
    }

    let tested = results.len();
    let killed = results.iter().filter(|r| r.check_killed).count();
    let selected_of_killed = results.iter().filter(|r| r.check_killed && r.gate_selected).count();
    let escaped: Vec<MutantResult> = results
        .iter()
        .filter(|r| r.check_killed && !r.gate_selected)
        .cloned()
        .collect();

    Ok(ProveReport {
        check: opts.check.clone(),
        tested,
        killed,
        selected_of_killed,
        escaped,
        results,
    })
}

pub fn markdown(r: &ProveReport) -> String {
    let mut o = String::new();
    let rate = if r.killed == 0 {
        "n/a".to_string()
    } else {
        format!("{:.1}%", r.selected_of_killed as f64 / r.killed as f64 * 100.0)
    };
    let _ = writeln!(o, "# Mutation safety proof: `{}`\n", r.check);
    let _ = writeln!(o, "| Measure | Result |\n| --- | ---: |");
    let _ = writeln!(o, "| Mutants tested | {} |", r.tested);
    let _ = writeln!(o, "| Mutants killed by check | {} |", r.killed);
    let _ = writeln!(o, "| Killed mutants selected by gate | {} ({rate}) |", r.selected_of_killed);
    let _ = writeln!(o, "| Escapes (killed by check, missed by gate) | **{}** |", r.escaped.len());

    if !r.escaped.is_empty() {
        let _ = writeln!(o, "\n## Escaped mutants\n\n| File | Line | Original | Mutated |\n| --- | ---: | --- | --- |");
        for e in &r.escaped {
            let orig = e.original.trim().replace('|', "\\|");
            let mutd = e.mutated.trim().replace('|', "\\|");
            let _ = writeln!(o, "| `{}` | {} | `{orig}` | `{mutd}` |", e.file, e.line);
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_mutants_handles_ts_py_rs_go_and_skips_comments_and_imports() {
        let ts = "\
import { add } from './math';
// comment with a == b and true
/* block comment
   if (x >= 1) return a + b;
*/
export function check(a: number, b: number): boolean {
  const msg = \"a == b and true\";
  if (a === b) return true;
  if (a >= b) return false;
  if (a > b) return true;
  return a + b > 0;
}
";
        let ts_muts = generate_mutants("src/check.ts", ts);
        // Never mutates import line (1), comment lines (2-5), or string literal line (7).
        assert!(!ts_muts.iter().any(|(l, _, _)| *l <= 5 || *l == 7), "{ts_muts:#?}");
        // Mutates ===, true, >=, false, >, +, return line.
        assert!(ts_muts.iter().any(|(l, _, m)| *l == 8 && m.contains("!==")));
        assert!(ts_muts.iter().any(|(l, _, m)| *l == 8 && m.contains("return false;")));
        assert!(ts_muts.iter().any(|(l, _, m)| *l == 9 && m.contains("<=")));
        assert!(ts_muts.iter().any(|(l, _, m)| *l == 10 && m.contains(" < ")));
        assert!(ts_muts.iter().any(|(l, _, m)| *l == 11 && m.contains("a - b")));

        let py = "\
import os
from math import floor
# x == 1 and True
\"\"\"docstring with True and ==\"\"\"
def ok(x):
    if x == 0:
        return True
    return x + 1
";
        let py_muts = generate_mutants("pkg/mod.py", py);
        assert!(!py_muts.iter().any(|(l, _, _)| *l <= 4), "{py_muts:#?}");
        assert!(py_muts.iter().any(|(l, _, m)| *l == 6 && m.contains("!=")));
        assert!(py_muts.iter().any(|(l, _, m)| *l == 7 && m.contains("False")));
        assert!(py_muts.iter().any(|(l, _, m)| *l == 8 && m.contains("x - 1")));

        let rs = "\
use std::collections::BTreeMap;
#[derive(Debug)]
pub fn cmp(a: i32, b: i32) -> bool {
    const DELTA: i32 = 1 + 2;
    a != b && true
}
";
        let rs_muts = generate_mutants("src/lib.rs", rs);
        assert!(!rs_muts.iter().any(|(l, _, _)| *l <= 2), "{rs_muts:#?}");
        assert!(rs_muts.iter().any(|(l, _, m)| *l == 4 && m.contains("1 - 2")));
        assert!(rs_muts.iter().any(|(l, _, m)| *l == 5 && m.contains("==")));
        assert!(rs_muts.iter().any(|(l, _, m)| *l == 5 && m.contains("false")));

        let go = "\
package math
import (
    \"fmt\"
)
func Sum(a, b int) int {
    return a + b
}
";
        let go_muts = generate_mutants("pkg/math.go", go);
        assert!(!go_muts.iter().any(|(l, _, _)| *l <= 4), "{go_muts:#?}");
        assert!(go_muts.iter().any(|(l, _, m)| *l == 6 && m.contains("a - b")));

        // Unsupported extensions produce no mutants.
        assert!(generate_mutants("README.md", "return a + b").is_empty());
    }

    #[test]
    fn prove_catches_safe_mutants_and_flags_escapes_without_modifying_repo() -> Result<()> {
        let guard = TempDirGuard::create("gate-prove-test")?;
        let dir = guard.path();

        let git = |args: &[&str]| {
            let out = Command::new("git").arg("-C").arg(dir).args(args).output().unwrap();
            assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        };
        git(&["init", "-q"]);
        git(&["config", "user.email", "test@local"]);
        git(&["config", "user.name", "test"]);

        // Create a project `app` with `calc.py` and an undeclared dependency `hidden/secret.py`.
        std::fs::create_dir_all(dir.join("app")).unwrap();
        std::fs::create_dir_all(dir.join("hidden")).unwrap();
        std::fs::write(dir.join("app/calc.py"), "def ok():\n    return True\n").unwrap();
        std::fs::write(dir.join("hidden/secret.py"), "def flag():\n    return True\n").unwrap();
        std::fs::write(
            dir.join("app/test_calc.py"),
            "from app.calc import ok\nfrom hidden.secret import flag\nassert ok()\nassert flag()\n",
        )
        .unwrap();

        let cfg_text = r#"{
          "schema": 1,
          "mode": "shadow",
          "projects": {
            "app": { "root": "app", "lang": "python", "pythonRoots": ["."] },
            "hidden": { "root": "hidden", "lang": "python" }
          },
          "checks": {
            "app:test": {
              "project": "app",
              "kind": "project",
              "command": "PYTHONPATH=. python3 app/test_calc.py"
            },
            "all:test": {
              "project": "app",
              "alsoProjects": ["hidden"],
              "kind": "mapped",
              "entrypoints": ["app/test_calc.py"],
              "unaffectedBy": ["hidden/**"],
              "command": "PYTHONPATH=. python3 app/test_calc.py"
            }
          }
        }"#;
        std::fs::write(dir.join("ci.config.json"), cfg_text).unwrap();
        git(&["add", "-A"]);
        git(&["commit", "-q", "-m", "init"]);

        let head_before = Repo::open(dir).unwrap().rev_parse("HEAD").unwrap();
        let cfg = Config::parse(cfg_text).unwrap();

        // 1. Safe project check: mutating app/calc.py is both killed AND selected by gate (0 escapes).
        let report_ok = prove(
            dir,
            &cfg,
            &ProveOptions { check: "app:test".into(), max_mutants: 5, seed: 42 },
        )
        .unwrap();
        assert_eq!(report_ok.tested, 1);
        assert_eq!(report_ok.killed, 1);
        assert_eq!(report_ok.selected_of_killed, 1);
        assert!(report_ok.escaped.is_empty(), "{report_ok:#?}");

        // 2. Unsound config: `all:test` marks `hidden/**` as `unaffectedBy`, so mutating
        //    `hidden/secret.py` kills the test while gate skips the check -> ESCAPE!
        let report_escape = prove(
            dir,
            &cfg,
            &ProveOptions { check: "all:test".into(), max_mutants: 10, seed: 7 },
        )
        .unwrap();
        assert!(report_escape.killed >= 2, "{report_escape:#?}");
        assert!(
            report_escape.escaped.iter().any(|e| e.file == "hidden/secret.py" && e.check_killed && !e.gate_selected),
            "expected escape in hidden/secret.py, got: {report_escape:#?}"
        );
        let md = markdown(&report_escape);
        assert!(md.contains("hidden/secret.py"), "{md}");
        assert!(md.contains("Escaped mutants"), "{md}");

        // Original repo HEAD and working tree were never touched.
        let head_after = Repo::open(dir).unwrap().rev_parse("HEAD").unwrap();
        assert_eq!(head_before, head_after);
        Ok::<(), anyhow::Error>(())
    }
}
