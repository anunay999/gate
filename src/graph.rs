//! The project graph: which projects exist in a tree, where they live and
//! which workspace projects each depends on. Read directly from git blobs so
//! historical commits need no checkout.
//!
//! Supports:
//! - JS/TS workspaces (`package.json` workspaces, `pnpm-workspace.yaml` with `!` exclusions)
//! - Python workspaces & packages (`pyproject.toml` via TOML: uv, poetry, hatch, setuptools, PEP 621)
//! - Rust workspaces & crates (`Cargo.toml` via TOML)
//! - Go workspaces & modules (`go.work`, `go.mod`)
//! - Single-project root repositories (when no workspace subpackages exist)

use crate::config::{globset, Config};
use crate::git::{Repo, Tree};
use anyhow::Result;
use globset::GlobSet;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Debug, Clone)]
pub struct Project {
    pub name: String,
    /// Directory relative to the repo root, with no trailing slash.
    /// Empty string `""` means the repository root itself.
    pub root: String,
    /// Workspace projects this one depends on (direct).
    pub deps: BTreeSet<String>,
    /// Extra roots for Python imports, relative to the repo root.
    pub python_roots: Vec<String>,
    /// Detected language ("ts", "python", "rust", "go"), when known.
    pub lang: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Graph {
    pub projects: BTreeMap<String, Project>,
    /// (root, name) sorted longest root first so `owner()` finds the deepest match.
    roots: Vec<(String, String)>,
    /// O(1) lookup from project name to project name for bare specifiers.
    by_name: HashMap<String, String>,
    /// Go module path -> project name (for Go import resolution).
    pub go_modules: HashMap<String, String>,
}

/// Normalize a repo-relative path, resolving `.` and `..`. None if it leaves the repo.
pub fn normalize(path: &str) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            s => parts.push(s),
        }
    }
    Some(parts.join("/"))
}

pub fn normalize_root(root: &str) -> String {
    let trimmed = root.trim().trim_matches('/');
    if trimmed == "." {
        String::new()
    } else {
        trimmed.to_string()
    }
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map(|(d, _)| d).unwrap_or("")
}

/// Parse `packages:` globs from `pnpm-workspace.yaml`, preserving `!` exclusions
/// and handling both block list (`- 'packages/*'`) and inline flow syntax (`packages: ['a/*']`).
pub fn parse_pnpm_workspaces(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut inside = false;
    for line in text.lines() {
        let item = line.split(" #").next().unwrap_or("").trim_end();
        let trimmed = item.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !line.starts_with([' ', '\t', '-']) {
            if let Some(rest) = trimmed.strip_prefix("packages:") {
                let rest = rest.trim();
                if let Some(inner) = rest.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                    for tok in inner.split(',') {
                        let g = tok.trim().trim_matches(|c| c == '\'' || c == '"');
                        if !g.is_empty() {
                            out.push(g.to_string());
                        }
                    }
                    inside = false;
                } else {
                    inside = true;
                }
            } else {
                inside = false;
            }
            continue;
        }
        if inside {
            if let Some(glob) = trimmed.strip_prefix("- ") {
                let glob = glob.trim().trim_matches(|c| c == '\'' || c == '"');
                if !glob.is_empty() {
                    out.push(glob.to_string());
                }
            }
        }
    }
    out
}

/// A workspace matcher supporting positive globs and `!` negation exclusions.
pub struct WorkspaceMatcher {
    include: GlobSet,
    exclude: GlobSet,
    has_includes: bool,
}

impl WorkspaceMatcher {
    pub fn new(patterns: &[String]) -> Result<Self> {
        let mut inc = Vec::new();
        let mut exc = Vec::new();
        for p in patterns {
            let p = p.trim();
            if let Some(neg) = p.strip_prefix('!') {
                let clean = neg.trim_end_matches('/');
                if !clean.is_empty() {
                    exc.push(clean.to_string());
                }
            } else {
                let clean = p.trim_end_matches('/');
                if !clean.is_empty() {
                    inc.push(clean.to_string());
                }
            }
        }
        Ok(Self {
            has_includes: !inc.is_empty(),
            include: globset(&inc)?,
            exclude: globset(&exc)?,
        })
    }

    pub fn is_match(&self, dir: &str) -> bool {
        self.has_includes && self.include.is_match(dir) && !self.exclude.is_match(dir)
    }
}

/// Cached parsed manifest data keyed by git blob OID so multi-commit replays
/// never re-read or re-parse unchanged `package.json`, `pyproject.toml`,
/// `Cargo.toml`, or `go.mod` files.
#[derive(Default)]
pub struct ManifestCache {
    pkg_json: HashMap<String, ParsedPkgJson>,
    pyproject: HashMap<String, ParsedPyProject>,
    cargo: HashMap<String, ParsedCargo>,
    go_mod: HashMap<String, ParsedGoMod>,
}

#[derive(Clone, Default)]
struct ParsedPkgJson {
    name: Option<String>,
    workspaces: Vec<String>,
    deps: Vec<String>,
}

#[derive(Clone, Default)]
struct ParsedPyProject {
    name: Option<String>,
    workspace_members: Vec<String>,
    path_deps: Vec<String>,
    workspace_deps: Vec<String>,
    python_roots: Vec<String>,
}

#[derive(Clone, Default)]
struct ParsedCargo {
    package_name: Option<String>,
    workspace_members: Vec<String>,
    workspace_exclude: Vec<String>,
    deps: Vec<String>,
    path_deps: Vec<String>,
}

#[derive(Clone, Default)]
struct ParsedGoMod {
    module: Option<String>,
    replaces: Vec<(String, String)>,
    requires: Vec<String>,
}

fn parse_pkg_json(bytes: &[u8]) -> ParsedPkgJson {
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return ParsedPkgJson::default();
    };
    let name = v["name"].as_str().map(str::to_string);
    let workspaces = match &v["workspaces"] {
        serde_json::Value::Array(a) => a.iter().filter_map(|p| p.as_str().map(str::to_string)).collect(),
        serde_json::Value::Object(o) => o
            .get("packages")
            .and_then(|p| p.as_array())
            .map(|a| a.iter().filter_map(|p| p.as_str().map(str::to_string)).collect())
            .unwrap_or_default(),
        _ => vec![],
    };
    let mut deps = Vec::new();
    for key in ["dependencies", "devDependencies", "peerDependencies", "optionalDependencies"] {
        if let Some(o) = v[key].as_object() {
            for (k, val) in o {
                deps.push(k.clone());
                // Support npm alias syntax: `"foo": "npm:@org/bar@workspace:*"`
                if let Some(spec) = val.as_str().and_then(|s| s.strip_prefix("npm:")) {
                    let target = if let Some(rest) = spec.strip_prefix('@') {
                        match rest.find('@') {
                            Some(idx) => &spec[..idx + 1],
                            None => spec,
                        }
                    } else {
                        spec.split('@').next().unwrap_or(spec)
                    };
                    if !target.is_empty() && target != k {
                        deps.push(target.to_string());
                    }
                }
            }
        }
    }
    ParsedPkgJson { name, workspaces, deps }
}

fn parse_pyproject(bytes: &[u8]) -> ParsedPyProject {
    let text = String::from_utf8_lossy(bytes);
    let Ok(val) = toml::from_str::<toml::Value>(&text) else {
        return ParsedPyProject::default();
    };
    let mut out = ParsedPyProject::default();
    out.name = val
        .get("project")
        .and_then(|p| p.get("name"))
        .and_then(|n| n.as_str())
        .or_else(|| val.get("tool").and_then(|t| t.get("poetry")).and_then(|p| p.get("name")).and_then(|n| n.as_str()))
        .map(str::to_string);

    if let Some(tool) = val.get("tool") {
        // uv workspaces: [tool.uv.workspace] members = [...], exclude = [...]
        if let Some(uv) = tool.get("uv") {
            if let Some(ws) = uv.get("workspace") {
                if let Some(members) = ws.get("members").and_then(|m| m.as_array()) {
                    for m in members.iter().filter_map(|v| v.as_str()) {
                        out.workspace_members.push(m.to_string());
                    }
                }
                if let Some(exc) = ws.get("exclude").and_then(|m| m.as_array()) {
                    for e in exc.iter().filter_map(|v| v.as_str()) {
                        out.workspace_members.push(format!("!{e}"));
                    }
                }
            }
            if let Some(sources) = uv.get("sources").and_then(|s| s.as_table()) {
                for (dep, spec) in sources {
                    if let Some(tbl) = spec.as_table() {
                        if tbl.get("workspace").and_then(|v| v.as_bool()) == Some(true) {
                            out.workspace_deps.push(dep.clone());
                        }
                        if let Some(p) = tbl.get("path").and_then(|v| v.as_str()) {
                            out.path_deps.push(p.to_string());
                        }
                    } else if let Some(arr) = spec.as_array() {
                        for item in arr {
                            if let Some(tbl) = item.as_table() {
                                if tbl.get("workspace").and_then(|v| v.as_bool()) == Some(true) {
                                    out.workspace_deps.push(dep.clone());
                                }
                                if let Some(p) = tbl.get("path").and_then(|v| v.as_str()) {
                                    out.path_deps.push(p.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
        // Poetry path deps: [tool.poetry.dependencies] & group.*.dependencies
        if let Some(poetry) = tool.get("poetry") {
            let mut tables = Vec::new();
            if let Some(t) = poetry.get("dependencies").and_then(|d| d.as_table()) {
                tables.push(t);
            }
            if let Some(t) = poetry.get("dev-dependencies").and_then(|d| d.as_table()) {
                tables.push(t);
            }
            if let Some(groups) = poetry.get("group").and_then(|g| g.as_table()) {
                for g in groups.values() {
                    if let Some(t) = g.get("dependencies").and_then(|d| d.as_table()) {
                        tables.push(t);
                    }
                }
            }
            for tbl in tables {
                for v in tbl.values() {
                    if let Some(p) = v.get("path").and_then(|x| x.as_str()) {
                        out.path_deps.push(p.to_string());
                    }
                }
            }
        }
        // Auto-detect python_roots from hatch, setuptools, pytest
        if let Some(hatch_pkgs) = tool
            .get("hatch")
            .and_then(|h| h.get("build"))
            .and_then(|b| b.get("targets"))
            .and_then(|t| t.get("wheel"))
            .and_then(|w| w.get("packages"))
            .and_then(|p| p.as_array())
        {
            for p in hatch_pkgs.iter().filter_map(|v| v.as_str()) {
                let r = parent(p.trim_end_matches('/'));
                if !r.is_empty() {
                    out.python_roots.push(r.to_string());
                }
            }
        }
        if let Some(where_arr) = tool
            .get("setuptools")
            .and_then(|s| s.get("packages"))
            .and_then(|p| p.get("find"))
            .and_then(|f| f.get("where"))
            .and_then(|w| w.as_array())
        {
            for w in where_arr.iter().filter_map(|v| v.as_str()) {
                out.python_roots.push(w.to_string());
            }
        }
        if let Some(pypath) = tool
            .get("pytest")
            .and_then(|p| p.get("ini_options"))
            .and_then(|i| i.get("pythonpath"))
        {
            if let Some(arr) = pypath.as_array() {
                for p in arr.iter().filter_map(|v| v.as_str()) {
                    out.python_roots.push(p.to_string());
                }
            } else if let Some(s) = pypath.as_str() {
                for p in s.split_whitespace() {
                    out.python_roots.push(p.to_string());
                }
            }
        }
    }
    out
}

fn parse_cargo_toml(bytes: &[u8]) -> ParsedCargo {
    let text = String::from_utf8_lossy(bytes);
    let Ok(val) = toml::from_str::<toml::Value>(&text) else {
        return ParsedCargo::default();
    };
    let mut out = ParsedCargo::default();
    out.package_name = val.get("package").and_then(|p| p.get("name")).and_then(|n| n.as_str()).map(str::to_string);
    if let Some(ws) = val.get("workspace") {
        if let Some(members) = ws.get("members").and_then(|m| m.as_array()) {
            out.workspace_members = members.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
        }
        if let Some(exc) = ws.get("exclude").and_then(|m| m.as_array()) {
            out.workspace_exclude = exc.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
        }
    }
    for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
        if let Some(tbl) = val.get(section).and_then(|s| s.as_table()) {
            for (k, v) in tbl {
                let pkg = v.get("package").and_then(|p| p.as_str()).unwrap_or(k.as_str());
                out.deps.push(pkg.to_string());
                if let Some(p) = v.get("path").and_then(|x| x.as_str()) {
                    out.path_deps.push(p.to_string());
                }
            }
        }
    }
    out
}

fn parse_go_mod(bytes: &[u8]) -> ParsedGoMod {
    let text = String::from_utf8_lossy(bytes);
    let mut out = ParsedGoMod::default();
    let mut block: Option<&str> = None;
    for raw in text.lines() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line == ")" {
            block = None;
            continue;
        }
        if let Some(rest) = line.strip_prefix("module ") {
            out.module = Some(rest.trim().trim_matches('"').to_string());
            continue;
        }
        if line.starts_with("require (") || line == "require(" {
            block = Some("require");
            continue;
        }
        if line.starts_with("replace (") || line == "replace(" {
            block = Some("replace");
            continue;
        }
        let body = if let Some(b) = block {
            Some((b, line))
        } else if let Some(rest) = line.strip_prefix("require ") {
            Some(("require", rest.trim()))
        } else if let Some(rest) = line.strip_prefix("replace ") {
            Some(("replace", rest.trim()))
        } else {
            None
        };
        if let Some((kind, body)) = body {
            match kind {
                "require" => {
                    if let Some(mod_path) = body.split_whitespace().next() {
                        out.requires.push(mod_path.trim_matches('"').to_string());
                    }
                }
                "replace" => {
                    if let Some((lhs, rhs)) = body.split_once("=>") {
                        let old_mod = lhs.split_whitespace().next().unwrap_or("").trim_matches('"');
                        let new_target = rhs.split_whitespace().next().unwrap_or("").trim_matches('"');
                        if !old_mod.is_empty() && (new_target.starts_with('.') || new_target.starts_with('/')) {
                            out.replaces.push((old_mod.to_string(), new_target.to_string()));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    out
}

fn parse_go_work(bytes: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(bytes);
    let mut out = Vec::new();
    let mut in_use = false;
    for raw in text.lines() {
        let line = raw.split("//").next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line == ")" {
            in_use = false;
            continue;
        }
        if line.starts_with("use (") || line == "use(" {
            in_use = true;
            continue;
        }
        let item = if in_use {
            Some(line)
        } else {
            line.strip_prefix("use ").map(str::trim)
        };
        if let Some(dir) = item {
            let clean = dir.trim_matches('"').trim_start_matches("./").trim_end_matches('/');
            if !clean.is_empty() {
                out.push(clean.to_string());
            }
        }
    }
    out
}

impl Graph {
    pub fn build(repo: &Repo, tree: &Tree, cfg: &Config) -> Result<Graph> {
        let mut cache = ManifestCache::default();
        Self::build_cached(repo, tree, cfg, &mut cache)
    }

    pub fn build_cached(repo: &Repo, tree: &Tree, cfg: &Config, cache: &mut ManifestCache) -> Result<Graph> {
        let mut patterns = cfg.workspaces.clone();

        // 1. Read root workspace manifests (package.json, pnpm-workspace.yaml, Cargo.toml, pyproject.toml, go.work).
        if let Some(oid) = tree.files.get("package.json") {
            let parsed = if let Some(p) = cache.pkg_json.get(oid) {
                p.clone()
            } else {
                let p = parse_pkg_json(&repo.blob_in(tree, oid)?);
                cache.pkg_json.insert(oid.clone(), p.clone());
                p
            };
            patterns.extend(parsed.workspaces);
        }
        if let Some(oid) = tree.files.get("pnpm-workspace.yaml") {
            let text = String::from_utf8_lossy(&repo.blob_in(tree, oid)?).to_string();
            patterns.extend(parse_pnpm_workspaces(&text));
        }
        if let Some(oid) = tree.files.get("pyproject.toml") {
            let parsed = if let Some(p) = cache.pyproject.get(oid) {
                p.clone()
            } else {
                let p = parse_pyproject(&repo.blob_in(tree, oid)?);
                cache.pyproject.insert(oid.clone(), p.clone());
                p
            };
            patterns.extend(parsed.workspace_members);
        }
        if let Some(oid) = tree.files.get("Cargo.toml") {
            let parsed = if let Some(p) = cache.cargo.get(oid) {
                p.clone()
            } else {
                let p = parse_cargo_toml(&repo.blob_in(tree, oid)?);
                cache.cargo.insert(oid.clone(), p.clone());
                p
            };
            patterns.extend(parsed.workspace_members);
            for e in parsed.workspace_exclude {
                patterns.push(format!("!{e}"));
            }
        }
        if let Some(oid) = tree.files.get("go.work") {
            let dirs = parse_go_work(&repo.blob_in(tree, oid)?);
            patterns.extend(dirs);
        }

        let ws = WorkspaceMatcher::new(&patterns)?;

        // 2. Single fast pass over tree.files: check manifest filename BEFORE globset!
        let mut pkg_entries: Vec<(&str, &str, &str)> = Vec::new();
        let mut py_entries: Vec<(&str, &str, &str)> = Vec::new();
        let mut cargo_entries: Vec<(&str, &str, &str)> = Vec::new();
        let mut go_entries: Vec<(&str, &str, &str)> = Vec::new();
        let mut uncached_oids: Vec<&str> = Vec::new();

        for (path, oid) in &tree.files {
            if path.contains("node_modules/") || path.contains("target/") || path.contains(".venv/") || path.contains("vendor/") {
                continue;
            }
            let file = path.rsplit('/').next().unwrap_or(path.as_str());
            let dir = parent(path);
            match file {
                "package.json" if !dir.is_empty() && ws.is_match(dir) => {
                    if !cache.pkg_json.contains_key(oid) && !tree.overlays.contains_key(oid) {
                        uncached_oids.push(oid.as_str());
                    }
                    pkg_entries.push((path.as_str(), dir, oid.as_str()));
                }
                "pyproject.toml" if !dir.is_empty() && ws.is_match(dir) => {
                    if !cache.pyproject.contains_key(oid) && !tree.overlays.contains_key(oid) {
                        uncached_oids.push(oid.as_str());
                    }
                    py_entries.push((path.as_str(), dir, oid.as_str()));
                }
                "Cargo.toml" if !dir.is_empty() && ws.is_match(dir) => {
                    if !cache.cargo.contains_key(oid) && !tree.overlays.contains_key(oid) {
                        uncached_oids.push(oid.as_str());
                    }
                    cargo_entries.push((path.as_str(), dir, oid.as_str()));
                }
                "go.mod" if !dir.is_empty() && (ws.is_match(dir) || !ws.has_includes) => {
                    if !cache.go_mod.contains_key(oid) && !tree.overlays.contains_key(oid) {
                        uncached_oids.push(oid.as_str());
                    }
                    go_entries.push((path.as_str(), dir, oid.as_str()));
                }
                _ => {}
            }
        }

        // Batch-read all uncached manifest blobs in ONE cat-file flush.
        uncached_oids.sort_unstable();
        uncached_oids.dedup();
        let prefetched: HashMap<&str, Vec<u8>> = if !uncached_oids.is_empty() {
            let blobs = repo.blob_batch(&uncached_oids)?;
            uncached_oids.into_iter().zip(blobs).collect()
        } else {
            HashMap::new()
        };
        let get_blob = |oid: &str| -> Result<Vec<u8>> {
            if let Some(b) = prefetched.get(oid) {
                return Ok(b.clone());
            }
            repo.blob_in(tree, oid)
        };

        let mut projects: BTreeMap<String, Project> = BTreeMap::new();
        let mut manifest_deps: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut path_deps: Vec<(String, String)> = Vec::new();
        let mut go_modules: HashMap<String, String> = HashMap::new();
        let mut go_requires: Vec<(String, String)> = Vec::new();

        for (_, dir, oid) in pkg_entries {
            let parsed = if let Some(p) = cache.pkg_json.get(oid) {
                p.clone()
            } else {
                let p = parse_pkg_json(&get_blob(oid)?);
                cache.pkg_json.insert(oid.to_string(), p.clone());
                p
            };
            let name = parsed.name.unwrap_or_else(|| dir.to_string());
            manifest_deps.entry(name.clone()).or_default().extend(parsed.deps);
            projects.entry(name.clone()).or_insert(Project {
                name,
                root: dir.to_string(),
                deps: BTreeSet::new(),
                python_roots: vec![],
                lang: Some("ts".into()),
            });
        }

        for (_, dir, oid) in py_entries {
            let parsed = if let Some(p) = cache.pyproject.get(oid) {
                p.clone()
            } else {
                let p = parse_pyproject(&get_blob(oid)?);
                cache.pyproject.insert(oid.to_string(), p.clone());
                p
            };
            let existing = projects.values().find(|p| p.root == dir).map(|p| p.name.clone());
            let base_name = existing.unwrap_or_else(|| {
                let leaf = dir.rsplit('/').next().unwrap_or(dir).to_string();
                parsed.name.unwrap_or(leaf)
            });
            // Disambiguate colliding project names pointing to different roots.
            let name = if projects.get(&base_name).is_some_and(|p| p.root != dir) {
                dir.to_string()
            } else {
                base_name
            };
            let py_roots: Vec<String> = parsed
                .python_roots
                .iter()
                .filter_map(|r| normalize(&format!("{dir}/{r}")))
                .collect();
            let entry = projects.entry(name.clone()).or_insert(Project {
                name: name.clone(),
                root: dir.to_string(),
                deps: BTreeSet::new(),
                python_roots: vec![],
                lang: Some("python".into()),
            });
            for r in py_roots {
                if !entry.python_roots.contains(&r) {
                    entry.python_roots.push(r);
                }
            }
            manifest_deps.entry(name.clone()).or_default().extend(parsed.workspace_deps);
            for rel in parsed.path_deps {
                if let Some(target) = normalize(&format!("{dir}/{rel}")) {
                    path_deps.push((name.clone(), target));
                }
            }
        }

        for (_, dir, oid) in cargo_entries {
            let parsed = if let Some(p) = cache.cargo.get(oid) {
                p.clone()
            } else {
                let p = parse_cargo_toml(&get_blob(oid)?);
                cache.cargo.insert(oid.to_string(), p.clone());
                p
            };
            let Some(pkg_name) = parsed.package_name else { continue };
            let name = if projects.get(&pkg_name).is_some_and(|p| p.root != dir) {
                dir.to_string()
            } else {
                pkg_name
            };
            projects.entry(name.clone()).or_insert(Project {
                name: name.clone(),
                root: dir.to_string(),
                deps: BTreeSet::new(),
                python_roots: vec![],
                lang: Some("rust".into()),
            });
            manifest_deps.entry(name.clone()).or_default().extend(parsed.deps);
            for rel in parsed.path_deps {
                if let Some(target) = normalize(&format!("{dir}/{rel}")) {
                    path_deps.push((name.clone(), target));
                }
            }
        }

        for (_, dir, oid) in go_entries {
            let parsed = if let Some(p) = cache.go_mod.get(oid) {
                p.clone()
            } else {
                let p = parse_go_mod(&get_blob(oid)?);
                cache.go_mod.insert(oid.to_string(), p.clone());
                p
            };
            let leaf = dir.rsplit('/').next().unwrap_or(dir).to_string();
            let name = if projects.get(&leaf).is_some_and(|p| p.root != dir) {
                dir.to_string()
            } else {
                leaf
            };
            projects.entry(name.clone()).or_insert(Project {
                name: name.clone(),
                root: dir.to_string(),
                deps: BTreeSet::new(),
                python_roots: vec![],
                lang: Some("go".into()),
            });
            if let Some(m) = parsed.module {
                go_modules.insert(m, name.clone());
            }
            for req in parsed.requires {
                go_requires.push((name.clone(), req));
            }
            for (_, rel) in parsed.replaces {
                if let Some(target) = normalize(&format!("{dir}/{rel}")) {
                    path_deps.push((name.clone(), target));
                }
            }
        }

        // 3. Single-project root fallback: if no workspace subprojects were found
        // and no manual projects cover root, discover a root package.json,
        // Cargo.toml, pyproject.toml, or go.mod.
        if projects.is_empty() && cfg.projects.is_empty() {
            if let Some(oid) = tree.files.get("Cargo.toml") {
                let p = parse_cargo_toml(&repo.blob_in(tree, oid)?);
                if let Some(name) = p.package_name {
                    projects.insert(
                        name.clone(),
                        Project { name, root: String::new(), deps: BTreeSet::new(), python_roots: vec![], lang: Some("rust".into()) },
                    );
                }
            } else if let Some(oid) = tree.files.get("package.json") {
                let p = parse_pkg_json(&repo.blob_in(tree, oid)?);
                let name = p.name.unwrap_or_else(|| "root".into());
                projects.insert(
                    name.clone(),
                    Project { name, root: String::new(), deps: BTreeSet::new(), python_roots: vec![], lang: Some("ts".into()) },
                );
            } else if let Some(oid) = tree.files.get("pyproject.toml") {
                let p = parse_pyproject(&repo.blob_in(tree, oid)?);
                let name = p.name.unwrap_or_else(|| "root".into());
                let py_roots = p.python_roots.into_iter().filter_map(|r| normalize(&r)).collect();
                projects.insert(
                    name.clone(),
                    Project { name, root: String::new(), deps: BTreeSet::new(), python_roots: py_roots, lang: Some("python".into()) },
                );
            } else if let Some(oid) = tree.files.get("go.mod") {
                let p = parse_go_mod(&repo.blob_in(tree, oid)?);
                let name = p
                    .module
                    .as_deref()
                    .and_then(|m| m.rsplit('/').next())
                    .unwrap_or("root")
                    .to_string();
                if let Some(m) = p.module {
                    go_modules.insert(m, name.clone());
                }
                projects.insert(
                    name.clone(),
                    Project { name, root: String::new(), deps: BTreeSet::new(), python_roots: vec![], lang: Some("go".into()) },
                );
            }
        }

        // 4. Merge explicit `cfg.projects` declarations (normalizing `"."` -> `""`).
        for (name, decl) in &cfg.projects {
            let root = normalize_root(&decl.root);
            let p = projects.entry(name.clone()).or_insert(Project {
                name: name.clone(),
                root: root.clone(),
                deps: BTreeSet::new(),
                python_roots: vec![],
                lang: decl.lang.clone(),
            });
            p.root = root;
            p.deps.extend(decl.deps.iter().cloned());
            if !decl.python_roots.is_empty() {
                p.python_roots = decl.python_roots.iter().map(|r| normalize_root(r)).collect();
            }
            if decl.lang.is_some() {
                p.lang = decl.lang.clone();
            }
        }

        let names: BTreeSet<String> = projects.keys().cloned().collect();
        for (name, deps) in manifest_deps {
            if let Some(p) = projects.get_mut(&name) {
                p.deps.extend(deps.into_iter().filter(|d| names.contains(d) && *d != name));
            }
        }
        for (name, req_mod) in go_requires {
            if let Some(dep_proj) = go_modules.get(&req_mod) {
                if dep_proj != &name {
                    if let Some(p) = projects.get_mut(&name) {
                        p.deps.insert(dep_proj.clone());
                    }
                }
            }
        }

        let mut roots: Vec<(String, String)> = projects.values().map(|p| (p.root.clone(), p.name.clone())).collect();
        roots.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.cmp(b)));
        let by_name: HashMap<String, String> = projects.keys().map(|k| (k.clone(), k.clone())).collect();
        let mut g = Graph { projects, roots, by_name, go_modules };

        for (name, target) in path_deps {
            let probe = if target.is_empty() { "x".to_string() } else { format!("{target}/x") };
            if let Some(owner) = g.owner(&probe).map(str::to_string) {
                if owner != name {
                    g.projects.get_mut(&name).unwrap().deps.insert(owner);
                }
            }
        }
        for e in &cfg.edges {
            if names.contains(&e.to) {
                if let Some(p) = g.projects.get_mut(&e.from) {
                    p.deps.insert(e.to.clone());
                }
            }
        }
        // A workspace nested inside another is part of what the outer one ships.
        let pairs: Vec<(String, String)> = g
            .roots
            .iter()
            .filter(|(inner, _)| !inner.is_empty())
            .flat_map(|(inner, inner_name)| {
                g.roots
                    .iter()
                    .filter(move |(outer, _)| {
                        !outer.is_empty()
                            && inner.len() > outer.len()
                            && inner.starts_with(outer.as_str())
                            && inner.as_bytes()[outer.len()] == b'/'
                    })
                    .map(move |(_, outer_name)| (outer_name.clone(), inner_name.clone()))
            })
            .collect();
        for (outer, inner) in pairs {
            if outer != inner {
                g.projects.get_mut(&outer).unwrap().deps.insert(inner);
            }
        }
        Ok(g)
    }

    /// The deepest project whose root contains `path`. Handles root projects (`""`).
    pub fn owner(&self, path: &str) -> Option<&str> {
        for (root, name) in &self.roots {
            if root.is_empty() {
                return Some(name.as_str());
            }
            if path.len() > root.len() && path.starts_with(root.as_str()) && path.as_bytes()[root.len()] == b'/' {
                return Some(name.as_str());
            }
        }
        None
    }

    /// Assign every non-inert file in `tree.files` to its deepest owning project
    /// in `O(P log F + F)` using `BTreeMap::range` instead of `O(F × P)`.
    pub fn partition_files<'a>(
        &'a self,
        tree: &'a Tree,
        is_inert: &dyn Fn(&str) -> bool,
    ) -> (BTreeMap<&'a str, Vec<(&'a String, &'a String)>>, Vec<(&'a String, &'a String)>) {
        let mut by_project: BTreeMap<&'a str, Vec<(&'a String, &'a String)>> = BTreeMap::new();
        let mut claimed_paths: HashMap<&'a str, &'a str> = HashMap::new();
        // `self.roots` is sorted longest-root first, so deeper nested projects claim first.
        let mut root_owner: Option<&'a str> = None;
        for (root, name) in &self.roots {
            if root.is_empty() {
                root_owner = Some(name.as_str());
                continue;
            }
            let prefix = format!("{root}/");
            for (path, oid) in tree.files.range(prefix.clone()..) {
                if !path.starts_with(prefix.as_str()) {
                    break;
                }
                if is_inert(path) {
                    continue;
                }
                if claimed_paths.entry(path.as_str()).or_insert(name.as_str()) == &name.as_str() {
                    by_project.entry(name.as_str()).or_default().push((path, oid));
                }
            }
        }
        let mut unowned = Vec::new();
        for (path, oid) in &tree.files {
            if claimed_paths.contains_key(path.as_str()) || is_inert(path) {
                continue;
            }
            if let Some(ro) = root_owner {
                by_project.entry(ro).or_default().push((path, oid));
            } else {
                unowned.push((path, oid));
            }
        }
        (by_project, unowned)
    }

    /// `name` and everything it depends on, transitively.
    pub fn closure(&self, name: &str) -> BTreeSet<String> {
        let mut seen = BTreeSet::new();
        let mut stack = vec![name.to_string()];
        while let Some(n) = stack.pop() {
            if !seen.insert(n.clone()) {
                continue;
            }
            if let Some(p) = self.projects.get(&n) {
                stack.extend(p.deps.iter().cloned());
            }
        }
        seen
    }

    /// Shortest dependency hop count from `from` to any project in `targets`.
    /// Returns `Some(0)` if `from` is in `targets`, `None` if unreachable.
    pub fn min_hops(&self, from: &str, targets: &BTreeSet<String>) -> Option<u32> {
        if targets.is_empty() || from.is_empty() {
            return None;
        }
        if targets.contains(from) {
            return Some(0);
        }
        let mut seen = BTreeSet::from([from]);
        let mut q = std::collections::VecDeque::from([(from, 0u32)]);
        while let Some((cur, d)) = q.pop_front() {
            if let Some(p) = self.projects.get(cur) {
                for dep in &p.deps {
                    if targets.contains(dep.as_str()) {
                        return Some(d + 1);
                    }
                    if seen.insert(dep.as_str()) {
                        q.push_back((dep.as_str(), d + 1));
                    }
                }
            }
        }
        None
    }

    /// The workspace package a bare import specifier names, if any. O(1) average.
    pub fn package_of_specifier(&self, spec: &str) -> Option<&str> {
        // Fast path: exact match or `@scope/pkg` or `pkg` prefix.
        if let Some(n) = self.by_name.get(spec) {
            return Some(n.as_str());
        }
        if spec.starts_with('@') {
            if let Some(first) = spec.find('/') {
                if let Some(second) = spec[first + 1..].find('/') {
                    let prefix = &spec[..first + 1 + second];
                    if let Some(n) = self.by_name.get(prefix) {
                        return Some(n.as_str());
                    }
                }
            }
        } else if let Some(first) = spec.find('/') {
            let prefix = &spec[..first];
            if let Some(n) = self.by_name.get(prefix) {
                return Some(n.as_str());
            }
        }
        // Fallback for multi-segment names (e.g. directory-named projects).
        let mut best: Option<&str> = None;
        for name in self.projects.keys() {
            if spec == name || (spec.starts_with(name.as_str()) && spec.as_bytes().get(name.len()) == Some(&b'/')) {
                if best.map_or(true, |b| name.len() > b.len()) {
                    best = Some(name);
                }
            }
        }
        best
    }
}

/// Affected packages according to Turborepo, for cross-checking this adapter on
/// a checked-out head. Returns None when turbo is not installed.
pub fn turbo_affected(repo: &Repo, base: &str, head: &str) -> Option<BTreeSet<String>> {
    for bin in [vec!["turbo"], vec!["bunx", "turbo"], vec!["npx", "--no-install", "turbo"]] {
        let Ok(out) = std::process::Command::new(bin[0])
            .args(&bin[1..])
            .args(["query", "affected", "--packages", "--base", base, "--head", head])
            .current_dir(repo.dir())
            .output()
        else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout) else {
            continue;
        };
        let mut names = BTreeSet::new();
        collect_names(&v, &mut names);
        return Some(names);
    }
    None
}

fn collect_names(v: &serde_json::Value, out: &mut BTreeSet<String>) {
    match v {
        serde_json::Value::Array(a) => a.iter().for_each(|x| collect_names(x, out)),
        serde_json::Value::Object(o) => {
            if let Some(n) = o.get("name").and_then(|n| n.as_str()) {
                out.insert(n.to_string());
            }
            o.values().for_each(|x| collect_names(x, out));
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_matcher_honors_negations() {
        let m = WorkspaceMatcher::new(&["packages/*".into(), "!packages/playground*".into()]).unwrap();
        assert!(m.is_match("packages/core"));
        assert!(!m.is_match("packages/playground-react"));
    }

    #[test]
    fn parses_pnpm_workspaces_block_and_flow_with_exclusions() {
        let block = "packages:\n  - 'packages/*'\n  - '!packages/fixture'\n";
        assert_eq!(parse_pnpm_workspaces(block), ["packages/*", "!packages/fixture"]);
        let flow = "packages: ['packages/*', \"!packages/demo\"]\n";
        assert_eq!(parse_pnpm_workspaces(flow), ["packages/*", "!packages/demo"]);
    }

    #[test]
    fn parses_uv_and_cargo_and_go_manifests() {
        let py = parse_pyproject(
            br#"
[project]
name = "svc-a"
[tool.uv.workspace]
members = ["packages/*"]
exclude = ["packages/ignored"]
[tool.uv.sources]
shared = { workspace = true }
[tool.pytest.ini_options]
pythonpath = ["src"]
"#,
        );
        assert_eq!(py.name.as_deref(), Some("svc-a"));
        assert_eq!(py.workspace_members, ["packages/*", "!packages/ignored"]);
        assert_eq!(py.workspace_deps, ["shared"]);
        assert_eq!(py.python_roots, ["src"]);

        let cargo = parse_cargo_toml(
            br#"
[package]
name = "my-bin"
[dependencies]
my-lib = { path = "../my-lib" }
"#,
        );
        assert_eq!(cargo.package_name.as_deref(), Some("my-bin"));
        assert_eq!(cargo.path_deps, ["../my-lib"]);

        let gm = parse_go_mod(b"module github.com/acme/app\nrequire (\n  github.com/acme/lib v0.0.0\n)\nreplace github.com/acme/lib => ../lib\n");
        assert_eq!(gm.module.as_deref(), Some("github.com/acme/app"));
        assert_eq!(gm.requires, ["github.com/acme/lib"]);
        assert_eq!(gm.replaces, [("github.com/acme/lib".into(), "../lib".into())]);
    }

    #[test]
    fn root_project_owner_matches_files_when_root_is_dot_or_empty() {
        let g = Graph {
            projects: BTreeMap::from([(
                "gate".into(),
                Project { name: "gate".into(), root: String::new(), deps: BTreeSet::new(), python_roots: vec![], lang: Some("rust".into()) },
            )]),
            roots: vec![(String::new(), "gate".into())],
            by_name: HashMap::from([("gate".into(), "gate".into())]),
            go_modules: HashMap::new(),
        };
        assert_eq!(g.owner("src/main.rs"), Some("gate"));
        assert_eq!(g.owner("Cargo.toml"), Some("gate"));
    }
}
