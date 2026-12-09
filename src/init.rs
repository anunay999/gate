//! `gate init`: write a starter ci.config.json from what the repo already
//! says about itself (workspaces, package scripts, pyproject files, lockfiles).
//! Everything starts in shadow mode, so adopting it cannot skip a check.

use crate::config::Config;
use crate::git::{Repo, Tree};
use crate::graph::Graph;
use anyhow::Result;
use serde_json::{json, Map, Value};

/// Scripts worth turning into checks: (script, earliest tier, estimate seconds).
const SCRIPTS: [(&str, &str, u64); 9] = [
    ("fmt:check", "local", 20),
    ("format:check", "local", 20),
    ("lint", "local", 60),
    ("typecheck", "local", 90),
    ("test", "push", 120),
    ("test:unit", "push", 120),
    ("build", "ready", 240),
    ("test:integration", "ready", 300),
    ("test:e2e", "ready", 600),
];

/// The checks gate would set up for the repo as it is today: one per known
/// script of each project, placed at the tier its kind of work belongs to.
fn derive(repo: &Repo, tree: &Tree, graph: &Graph) -> Result<Map<String, Value>> {
    let has = |p: &str| tree.files.contains_key(p);
    let run = |name: &str, script: &str| -> String {
        if has("bun.lock") || has("bun.lockb") {
            format!("bun run --filter {name} {script}")
        } else if has("pnpm-lock.yaml") {
            format!("pnpm --filter {name} run {script}")
        } else if has("yarn.lock") {
            format!("yarn workspace {name} run {script}")
        } else {
            format!("npm run {script} --workspace {name}")
        }
    };
    let mut checks = Map::new();
    for p in graph.projects.values() {
        let short = p.name.rsplit('/').next().unwrap_or(&p.name);
        let under = |suffix: &str| tree.files.keys().any(|f| f.starts_with(&format!("{}/", p.root)) && f.contains(suffix));
        if let Some(oid) = tree.files.get(&format!("{}/package.json", p.root)) {
            let manifest: Value = serde_json::from_slice(&repo.blob(oid)?).unwrap_or_default();
            for (script, from, estimate) in SCRIPTS {
                if manifest["scripts"][script].is_string() {
                    let mut check = json!({ "project": p.name, "command": run(&p.name, script), "from": from, "estimateSeconds": estimate });
                    if script == "test:integration" && under(".integration.test.") {
                        check["kind"] = json!("mapped");
                        check["entrypoints"] = json!([format!("{}/**/*.integration.test.*", p.root)]);
                        check["inputs"] = json!([format!("{}/**/fixtures/**", p.root), format!("{}/**/*.sql", p.root)]);
                    }
                    checks.insert(format!("{short}:{script}"), check);
                }
            }
        }
        if has(&format!("{}/pyproject.toml", p.root)) {
            checks.insert(format!("{short}:ruff"), json!({ "project": p.name, "command": format!("cd {} && uv run ruff check .", p.root), "from": "local", "estimateSeconds": 20 }));
            if under("/tests/") || under("/test_") {
                checks.insert(format!("{short}:pytest"), json!({ "project": p.name, "command": format!("cd {} && uv run pytest", p.root), "from": "push", "estimateSeconds": 120 }));
            }
        }
    }
    Ok(checks)
}

/// A check `gate init` would create today that the config does not have: a
/// project gained a script, or a project was added, after the config was written.
pub fn missing(repo: &Repo, cfg: &Config) -> Result<Vec<(String, Value)>> {
    let tree = repo.tree("HEAD")?;
    let graph = Graph::build(repo, &tree, cfg)?;
    let covered = |id: &str, want: &Value| {
        let script = id.rsplit(':').next().unwrap_or(id);
        cfg.checks.contains_key(id)
            || cfg.checks.values().any(|c| {
                let same_project = want["project"].as_str() == Some(c.project.as_str());
                // The same script under another id, or a command that runs it for every project.
                (same_project || c.project.is_empty()) && c.command.split(|ch: char| !(ch.is_alphanumeric() || ch == ':' || ch == '-' || ch == '_')).any(|w| w == script)
            })
    };
    Ok(derive(repo, &tree, &graph)?.into_iter().filter(|(id, want)| !covered(id, want)).collect())
}

/// The config with the missing checks added. Nothing existing is changed.
pub fn add_missing(config_text: &str, missing: &[(String, Value)]) -> Result<String> {
    let mut root: Value = serde_json::from_str(config_text)?;
    let checks = root.get_mut("checks").and_then(Value::as_object_mut).ok_or_else(|| anyhow::anyhow!("the config has no checks object"))?;
    for (id, check) in missing {
        checks.insert(id.clone(), check.clone());
    }
    let text = serde_json::to_string_pretty(&root)? + "\n";
    Config::parse(&text)?;
    Ok(text)
}

/// The `packages:` globs of a pnpm-workspace.yaml. Exclusions (`!…`) are
/// dropped: the graph has no negation, so an excluded directory stays a project.
fn pnpm_workspaces(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut inside = false;
    for line in text.lines() {
        let item = line.split(" #").next().unwrap_or("").trim_end();
        if !line.starts_with([' ', '\t', '-']) && !item.trim().is_empty() && !item.trim_start().starts_with('#') {
            inside = item == "packages:";
            continue;
        }
        if let Some(glob) = item.trim().strip_prefix("- ").filter(|_| inside) {
            let glob = glob.trim().trim_matches(|c| c == '\'' || c == '"');
            if !glob.starts_with('!') && !glob.is_empty() {
                out.push(glob.to_string());
            }
        }
    }
    out
}

pub fn starter(repo: &Repo) -> Result<String> {
    let tree = repo.tree("HEAD")?;
    // A pnpm workspace lists its packages outside package.json, so the config has to carry them.
    let workspaces = match tree.files.get("pnpm-workspace.yaml") {
        Some(oid) => pnpm_workspaces(&String::from_utf8_lossy(&repo.blob(oid)?)),
        None => vec![],
    };
    let empty = Config::parse(&json!({ "schema": 1, "workspaces": workspaces, "checks": {} }).to_string())?;
    let graph = Graph::build(repo, &tree, &empty)?;
    let has = |p: &str| tree.files.contains_key(p);
    let checks = derive(repo, &tree, &graph)?;
    let invalidators: Vec<&str> = [
        "bun.lock", "bun.lockb", "pnpm-lock.yaml", "yarn.lock", "package-lock.json", "uv.lock", "package.json", "turbo.json", "bunfig.toml",
        "pnpm-workspace.yaml", "tsconfig.json", "tsconfig.base.json", "pyproject.toml", "ruff.toml", ".tool-versions", ".nvmrc",
    ]
    .into_iter()
    .filter(|f| has(f))
    .chain(["ci.config.json", ".github/workflows/gate.yml", ".github/actions/**"])
    .collect();
    // A clone knows the remote's default branch; replay and decide compare with origin/<it>.
    let default_branch = repo.git(&["symbolic-ref", "--short", "refs/remotes/origin/HEAD"]).ok().and_then(|r| r.strip_prefix("origin/").map(str::to_string)).unwrap_or_else(|| "main".into());
    let mut config = json!({
        "schema": 1,
        "defaultBranch": default_branch,
        "mode": "shadow",
        "globalInvalidators": invalidators,
        "rules": [{ "paths": ["*.md", "docs/**", ".changeset/**", "LICENSE", ".gitignore", ".vscode/**"], "run": ["none"], "why": "docs, release notes and editor settings" }],
        "checks": checks,
        "runners": {
            "small": { "label": "ubuntu-latest", "vcpu": 2, "usdPerMinute": 0.006, "billingUnitSeconds": 60 }
        },
        "requiredChecks": [{ "name": "gate / required" }],
    });
    if !workspaces.is_empty() {
        config["workspaces"] = json!(workspaces);
    }
    // Parse it back: a starter the engine rejects is a bug here, not the user's.
    let text = serde_json::to_string_pretty(&config)? + "\n";
    Config::parse(&text)?;
    Ok(text)
}

#[cfg(test)]
mod tests {
    #[test]
    fn pnpm_workspace_globs_are_read_and_exclusions_dropped() {
        let text = "packages:\n  - 'packages/*'\n  - \"apps/**\" # apps\n  # a comment\n  - '!packages/fixture'\n  - docs\n\ncatalog:\n  - not-a-package\n";
        assert_eq!(super::pnpm_workspaces(text), ["packages/*", "apps/**", "docs"]);
    }
}
