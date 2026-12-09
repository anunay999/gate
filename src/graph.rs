//! The project graph: which directory is which project, and what depends on
//! what. Read from the manifests of one git tree (package.json workspaces,
//! pyproject path sources) plus the edges the config declares.
//!
//! This is the `workspaces` adapter. It exists because replay has to rebuild
//! the graph of any historical tree without a checkout or an install; `turbo
//! query affected` answers the same question for a checked-out head and is
//! used to cross-check it (see `turbo_affected`).

use crate::config::{globset, Config};
use crate::git::{Repo, Tree};
use anyhow::Result;
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct Project {
    pub name: String,
    pub root: String,
    pub deps: BTreeSet<String>,
    pub python_roots: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Graph {
    pub projects: BTreeMap<String, Project>,
    /// (root, name), longest root first, so the deepest project owns a file.
    roots: Vec<(String, String)>,
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map(|(d, _)| d).unwrap_or("")
}

pub fn normalize(path: &str) -> Option<String> {
    let mut out: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                out.pop()?;
            }
            s => out.push(s),
        }
    }
    Some(out.join("/"))
}

impl Graph {
    pub fn build(repo: &Repo, tree: &Tree, cfg: &Config) -> Result<Graph> {
        let mut patterns = cfg.workspaces.clone();
        if let Some(oid) = tree.files.get("package.json") {
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&repo.blob(oid)?) {
                let ws = match &v["workspaces"] {
                    serde_json::Value::Array(a) => a.clone(),
                    serde_json::Value::Object(o) => {
                        o.get("packages").and_then(|p| p.as_array()).cloned().unwrap_or_default()
                    }
                    _ => vec![],
                };
                patterns.extend(ws.iter().filter_map(|p| p.as_str().map(str::to_string)));
            }
        }
        let ws = globset(&patterns)?;
        let mut projects: BTreeMap<String, Project> = BTreeMap::new();
        let mut manifest_deps: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for (path, oid) in &tree.files {
            let dir = parent(path);
            if dir.is_empty() || path.contains("node_modules/") || !ws.is_match(dir) {
                continue;
            }
            let file = &path[dir.len() + 1..];
            if file == "package.json" {
                let Ok(v) = serde_json::from_slice::<serde_json::Value>(&repo.blob(oid)?) else {
                    continue;
                };
                let name = v["name"].as_str().unwrap_or(dir).to_string();
                let mut deps = Vec::new();
                for key in ["dependencies", "devDependencies", "peerDependencies", "optionalDependencies"] {
                    if let Some(o) = v[key].as_object() {
                        deps.extend(o.keys().cloned());
                    }
                }
                manifest_deps.entry(name.clone()).or_default().extend(deps);
                projects.entry(name.clone()).or_insert(Project {
                    name,
                    root: dir.to_string(),
                    deps: BTreeSet::new(),
                    python_roots: vec![],
                });
            }
        }
        // A directory with only a pyproject.toml is a Python project named after it.
        let path_dep = Regex::new(r#"path\s*=\s*"([^"]+)""#).unwrap();
        let mut py_paths: Vec<(String, String)> = Vec::new();
        for (path, oid) in &tree.files {
            let dir = parent(path);
            if dir.is_empty() || !path.ends_with("/pyproject.toml") || !ws.is_match(dir) {
                continue;
            }
            let name = projects
                .values()
                .find(|p| p.root == dir)
                .map(|p| p.name.clone())
                .unwrap_or_else(|| dir.rsplit('/').next().unwrap_or(dir).to_string());
            projects.entry(name.clone()).or_insert(Project {
                name: name.clone(),
                root: dir.to_string(),
                deps: BTreeSet::new(),
                python_roots: vec![],
            });
            let text = String::from_utf8_lossy(&repo.blob(oid)?).to_string();
            for cap in path_dep.captures_iter(&text) {
                if let Some(target) = normalize(&format!("{dir}/{}", &cap[1])) {
                    py_paths.push((name.clone(), target));
                }
            }
        }
        for (name, decl) in &cfg.projects {
            let p = projects.entry(name.clone()).or_insert(Project {
                name: name.clone(),
                root: decl.root.clone(),
                deps: BTreeSet::new(),
                python_roots: vec![],
            });
            p.root = decl.root.clone();
            p.deps.extend(decl.deps.iter().cloned());
            p.python_roots = decl.python_roots.clone();
        }

        let names: BTreeSet<String> = projects.keys().cloned().collect();
        for (name, deps) in manifest_deps {
            if let Some(p) = projects.get_mut(&name) {
                p.deps.extend(deps.into_iter().filter(|d| names.contains(d) && *d != name));
            }
        }
        let mut roots: Vec<(String, String)> =
            projects.values().map(|p| (p.root.clone(), p.name.clone())).collect();
        roots.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.cmp(b)));
        let mut g = Graph { projects, roots };

        for (name, target) in py_paths {
            if let Some(owner) = g.owner(&format!("{target}/x")).map(str::to_string) {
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
            .flat_map(|(inner, inner_name)| {
                g.roots
                    .iter()
                    .filter(move |(outer, _)| inner.starts_with(&format!("{outer}/")))
                    .map(move |(_, outer_name)| (outer_name.clone(), inner_name.clone()))
            })
            .collect();
        for (outer, inner) in pairs {
            g.projects.get_mut(&outer).unwrap().deps.insert(inner);
        }
        Ok(g)
    }

    /// The deepest project whose root contains `path`.
    pub fn owner(&self, path: &str) -> Option<&str> {
        self.roots
            .iter()
            .find(|(root, _)| path.len() > root.len() && path.starts_with(root.as_str()) && path.as_bytes()[root.len()] == b'/')
            .map(|(_, name)| name.as_str())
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

    /// The workspace package a bare import specifier names, if any.
    pub fn package_of_specifier(&self, spec: &str) -> Option<&str> {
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
        let out = std::process::Command::new(bin[0])
            .args(&bin[1..])
            .args(["query", "affected", "--packages", "--base", base, "--head", head])
            .current_dir(repo.dir())
            .output()
            .ok()?;
        if !out.status.success() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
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
