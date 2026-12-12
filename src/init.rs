//! `gate init`: write a starter ci.config.json from what the repo already
//! says about itself (workspaces, package scripts, pyproject files, Cargo, Go, lockfiles).
//! Everything starts in shadow mode, so adopting it cannot skip a check.

use crate::config::Config;
use crate::git::{Repo, Tree};
use crate::graph::Graph;
use anyhow::Result;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

fn join_root(root: &str, rel: &str) -> String {
    if root.is_empty() {
        rel.to_string()
    } else {
        format!("{root}/{rel}")
    }
}

/// Check whether any file under `root` satisfies `pred` (receiving the path
/// relative to `root`). Uses `BTreeMap::range` for O(log F + F_p) traversal.
fn any_file_under(tree: &Tree, root: &str, pred: impl Fn(&str) -> bool) -> bool {
    if root.is_empty() {
        tree.files.keys().any(|f| pred(f))
    } else {
        let start = format!("{root}/");
        // '/' is ASCII 47, '0' is ASCII 48: covers every key starting with "{root}/".
        let end = format!("{root}0");
        tree.files.range(start..end).any(|(f, _)| {
            let rel = f.strip_prefix(root).and_then(|s| s.strip_prefix('/')).unwrap_or(f);
            pred(rel)
        })
    }
}

/// Classify a JS/TS `package.json` script worth turning into a check:
/// `(earliest tier, estimate seconds)`.
fn classify_js_script(script: &str) -> Option<(&'static str, u64)> {
    match script {
        "fmt:check" | "format:check" => Some(("local", 20)),
        "lint" | "test:eslint" => Some(("local", 60)),
        "typecheck" | "type-check" | "types" | "test:types" | "check" => Some(("local", 90)),
        "test" | "test:unit" | "test:lib" | "test:ci" => Some(("push", 120)),
        "build" | "verify" => Some(("ready", 240)),
        "test:integration" => Some(("ready", 300)),
        "test:e2e" => Some(("ready", 600)),
        s if s.starts_with("lint:") && !s.ends_with(":fix") => Some(("local", 60)),
        _ => None,
    }
}

fn tier_rank(tier: &str) -> u8 {
    match tier {
        "local" => 0,
        "push" => 1,
        "ready" => 2,
        _ => 3,
    }
}

/// Compute a collision-free check-ID prefix for every project in `graph`.
/// Uses the short leaf name when unique; disambiguates collisions (e.g.
/// `@acme/utils` & `@other/utils`) with the normalized scoped name or root dir.
fn project_prefixes(graph: &Graph) -> BTreeMap<&str, String> {
    let mut short_counts: HashMap<&str, usize> = HashMap::new();
    for p in graph.projects.values() {
        let short = p.name.rsplit('/').next().unwrap_or(&p.name);
        *short_counts.entry(short).or_default() += 1;
    }
    let mut initial: Vec<(&str, String)> = Vec::with_capacity(graph.projects.len());
    for p in graph.projects.values() {
        let short = p.name.rsplit('/').next().unwrap_or(&p.name);
        let cand = if short_counts[short] == 1 {
            short.to_string()
        } else if p.name.contains('/') {
            p.name.trim_start_matches('@').replace('/', "-")
        } else if !p.root.is_empty() {
            p.root.replace('/', "-")
        } else {
            short.to_string()
        };
        initial.push((p.name.as_str(), cand));
    }
    let mut cand_counts: HashMap<String, usize> = HashMap::new();
    for (_, c) in &initial {
        *cand_counts.entry(c.clone()).or_default() += 1;
    }
    let mut used: HashSet<String> = HashSet::new();
    let mut out = BTreeMap::new();
    for (name, cand) in initial {
        let mut prefix = if cand_counts[&cand] > 1 {
            let root = &graph.projects[name].root;
            if !root.is_empty() {
                root.replace('/', "-")
            } else {
                cand
            }
        } else {
            cand
        };
        if !used.insert(prefix.clone()) {
            let base = prefix.clone();
            let mut n = 2usize;
            loop {
                let next = format!("{base}-{n}");
                if used.insert(next.clone()) {
                    prefix = next;
                    break;
                }
                n += 1;
            }
        }
        out.insert(name, prefix);
    }
    out
}

fn insert_check(checks: &mut Map<String, Value>, prefix: &str, primary: &str, fallback: &str, mut val: Value, ci_jobs: &[String], single_project: bool) {
    let key = if !checks.contains_key(&format!("{prefix}:{primary}")) {
        format!("{prefix}:{primary}")
    } else {
        format!("{prefix}:{fallback}")
    };
    if !ci_jobs.is_empty() {
        let project = val["project"].as_str().unwrap_or("");
        let matched = match_ci_jobs(&key, prefix, project, primary, ci_jobs, single_project);
        if !matched.is_empty() {
            val["ciJobs"] = json!(matched);
        }
    }
    checks.insert(key, val);
}

fn parse_toml_blob(repo: &Repo, tree: &Tree, path: &str) -> Option<toml::Value> {
    let oid = tree.files.get(path)?;
    let bytes = repo.blob_in(tree, oid).ok()?;
    toml::from_str::<toml::Value>(&String::from_utf8_lossy(&bytes)).ok()
}

/// The checks gate would set up for the repo as it is today: one per known
/// script or language tool of each project, placed at the tier its kind of work belongs to.
fn derive(repo: &Repo, tree: &Tree, graph: &Graph, ci_jobs: &[String]) -> Result<Map<String, Value>> {
    let has = |p: &str| tree.files.contains_key(p);
    let run_js = |root: &str, name: &str, script: &str| -> String {
        if root.is_empty() {
            if has("bun.lock") || has("bun.lockb") {
                format!("bun run {script}")
            } else if has("pnpm-lock.yaml") {
                format!("pnpm run {script}")
            } else if has("yarn.lock") {
                format!("yarn run {script}")
            } else {
                format!("npm run {script}")
            }
        } else if has("bun.lock") || has("bun.lockb") {
            format!("bun run --filter {name} {script}")
        } else if has("pnpm-lock.yaml") {
            format!("pnpm --filter {name} run {script}")
        } else if has("yarn.lock") {
            format!("yarn workspace {name} run {script}")
        } else {
            format!("npm run {script} --workspace {name}")
        }
    };

    let root_py_toml = parse_toml_blob(repo, tree, "pyproject.toml");
    let root_cargo_toml = parse_toml_blob(repo, tree, "Cargo.toml");
    let root_is_cargo_ws = root_cargo_toml.as_ref().and_then(|v| v.get("workspace")).is_some();

    let prefixes = project_prefixes(graph);
    let single_project = graph.projects.len() == 1;
    let mut checks = Map::new();

    for p in graph.projects.values() {
        let prefix = &prefixes[p.name.as_str()];
        let cd_cmd = |cmd: String| -> String {
            if p.root.is_empty() {
                cmd
            } else {
                format!("cd {} && {cmd}", p.root)
            }
        };

        // 1. JS/TS (`package.json`)
        let pkg_path = join_root(&p.root, "package.json");
        if let Some(oid) = tree.files.get(&pkg_path) {
            let manifest: Value = serde_json::from_slice(&repo.blob_in(tree, oid)?).unwrap_or_default();
            if let Some(scripts) = manifest["scripts"].as_object() {
                let mut matched: Vec<(&str, &str, u64)> = scripts
                    .iter()
                    .filter(|(_, v)| v.is_string())
                    .filter_map(|(name, _)| classify_js_script(name).map(|(from, est)| (name.as_str(), from, est)))
                    .collect();
                matched.sort_by(|a, b| tier_rank(a.1).cmp(&tier_rank(b.1)).then(a.0.cmp(b.0)));

                let has_integration_files = matched.iter().any(|(s, _, _)| *s == "test:integration")
                    && any_file_under(tree, &p.root, |rel| rel.contains(".integration.test."));

                for (script, from, estimate) in matched {
                    let mut check = json!({
                        "project": p.name,
                        "command": run_js(&p.root, &p.name, script),
                        "from": from,
                        "estimateSeconds": estimate,
                    });
                    if script == "test:integration" && has_integration_files {
                        check["kind"] = json!("mapped");
                        check["entrypoints"] = json!([join_root(&p.root, "**/*.integration.test.*")]);
                        check["inputs"] = json!([join_root(&p.root, "**/fixtures/**"), join_root(&p.root, "**/*.sql")]);
                    }
                    insert_check(&mut checks, prefix, script, script, check, ci_jobs, single_project);
                }
            }
        }

        // 2. Python (`pyproject.toml`)
        let py_path = join_root(&p.root, "pyproject.toml");
        if has(&py_path) {
            let py_toml = if p.root.is_empty() { root_py_toml.clone() } else { parse_toml_blob(repo, tree, &py_path) };
            let has_uv = has("uv.lock") || has(&join_root(&p.root, "uv.lock"));
            let has_poetry = has("poetry.lock")
                || has(&join_root(&p.root, "poetry.lock"))
                || py_toml.as_ref().and_then(|v| v.get("tool")).and_then(|t| t.get("poetry")).is_some();
            let has_hatch = has("hatch.toml")
                || has(&join_root(&p.root, "hatch.toml"))
                || py_toml.as_ref().and_then(|v| v.get("tool")).and_then(|t| t.get("hatch")).is_some();

            let py_prefix = if has_uv {
                "uv run "
            } else if has_poetry {
                "poetry run "
            } else if has_hatch {
                "hatch run "
            } else {
                ""
            };

            let has_ruff = has_uv
                || has("ruff.toml")
                || has(".ruff.toml")
                || has(&join_root(&p.root, "ruff.toml"))
                || has(&join_root(&p.root, ".ruff.toml"))
                || py_toml.as_ref().and_then(|v| v.get("tool")).and_then(|t| t.get("ruff")).is_some()
                || root_py_toml.as_ref().and_then(|v| v.get("tool")).and_then(|t| t.get("ruff")).is_some();

            if has_ruff {
                let check = json!({
                    "project": p.name,
                    "command": cd_cmd(format!("{py_prefix}ruff check .")),
                    "from": "local",
                    "estimateSeconds": 20,
                });
                insert_check(&mut checks, prefix, "ruff", "py-ruff", check, ci_jobs, single_project);
            }

            let has_py_tests = any_file_under(tree, &p.root, |rel| {
                rel.starts_with("tests/")
                    || rel.contains("/tests/")
                    || rel.starts_with("test_")
                    || rel.contains("/test_")
                    || rel.ends_with("_test.py")
            });
            if has_py_tests {
                let check = json!({
                    "project": p.name,
                    "command": cd_cmd(format!("{py_prefix}pytest")),
                    "from": "push",
                    "estimateSeconds": 120,
                });
                insert_check(&mut checks, prefix, "pytest", "py-pytest", check, ci_jobs, single_project);
            }
        }

        // 3. Rust (`Cargo.toml`)
        let cargo_path = join_root(&p.root, "Cargo.toml");
        if has(&cargo_path) {
            let cargo_toml = if p.root.is_empty() { root_cargo_toml.clone() } else { parse_toml_blob(repo, tree, &cargo_path) };
            let pkg_name = cargo_toml
                .as_ref()
                .and_then(|v| v.get("package"))
                .and_then(|pkg| pkg.get("name"))
                .and_then(|n| n.as_str());
            if let Some(pkg_name) = pkg_name {
                let (fmt_cmd, clippy_cmd, test_cmd) = if !p.root.is_empty() && root_is_cargo_ws {
                    (
                        format!("cargo fmt -p {pkg_name} --check"),
                        format!("cargo clippy -p {pkg_name} --all-targets"),
                        format!("cargo test -p {pkg_name}"),
                    )
                } else {
                    (
                        cd_cmd("cargo fmt --check".into()),
                        cd_cmd("cargo clippy --all-targets".into()),
                        cd_cmd("cargo test".into()),
                    )
                };
                insert_check(
                    &mut checks,
                    prefix,
                    "fmt",
                    "cargo-fmt",
                    json!({ "project": p.name, "command": fmt_cmd, "from": "local", "estimateSeconds": 20 }),
                    ci_jobs,
                    single_project,
                );
                insert_check(
                    &mut checks,
                    prefix,
                    "clippy",
                    "cargo-clippy",
                    json!({ "project": p.name, "command": clippy_cmd, "from": "local", "estimateSeconds": 90 }),
                    ci_jobs,
                    single_project,
                );
                insert_check(
                    &mut checks,
                    prefix,
                    "test",
                    "cargo-test",
                    json!({ "project": p.name, "command": test_cmd, "from": "push", "estimateSeconds": 120 }),
                    ci_jobs,
                    single_project,
                );
            }
        }

        // 4. Go (`go.mod`)
        let go_path = join_root(&p.root, "go.mod");
        if has(&go_path) {
            insert_check(
                &mut checks,
                prefix,
                "vet",
                "go-vet",
                json!({ "project": p.name, "command": cd_cmd("go vet ./...".into()), "from": "local", "estimateSeconds": 30 }),
                ci_jobs,
                single_project,
            );
            insert_check(
                &mut checks,
                prefix,
                "test",
                "go-test",
                json!({ "project": p.name, "command": cd_cmd("go test ./...".into()), "from": "push", "estimateSeconds": 120 }),
                ci_jobs,
                single_project,
            );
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
        let script = id.split_once(':').map(|(_, s)| s).unwrap_or(id);
        cfg.checks.contains_key(id)
            || cfg.checks.values().any(|c| {
                let same_project = want["project"].as_str() == Some(c.project.as_str());
                // The same script under another id, or a command that runs it for every project.
                (same_project || c.project.is_empty())
                    && c.command
                        .split(|ch: char| !(ch.is_alphanumeric() || ch == ':' || ch == '-' || ch == '_'))
                        .any(|w| w == script)
            })
    };
    Ok(derive(repo, &tree, &graph, &[])?.into_iter().filter(|(id, want)| !covered(id, want)).collect())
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

/// The `packages:` globs of a `pnpm-workspace.yaml`, preserving `!` exclusions
/// and inline flow syntax via `crate::graph::parse_pnpm_workspaces`.
fn pnpm_workspaces(text: &str) -> Vec<String> {
    crate::graph::parse_pnpm_workspaces(text)
}

/// Inspect `CODEOWNERS` (if present in `.github/CODEOWNERS`, `CODEOWNERS`, or
/// `docs/CODEOWNERS`). If `ci.config.json` or `.github/workflows/gate.yml` is
/// not covered by an ownership rule, return an actionable warning message.
pub fn codeowners_warning(tree: &Tree, repo: &Repo) -> Option<String> {
    let (co_path, oid) = [".github/CODEOWNERS", "CODEOWNERS", "docs/CODEOWNERS"]
        .into_iter()
        .find_map(|p| tree.files.get(p).map(|oid| (p, oid)))?;
    let bytes = repo.blob_in(tree, oid).ok()?;
    let text = String::from_utf8_lossy(&bytes);

    let patterns: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.split_whitespace().next())
        .collect();

    let covered = |target: &str| -> bool {
        let base = target.rsplit('/').next().unwrap_or(target);
        patterns.iter().any(|&raw| {
            let pat = raw.trim_start_matches('/');
            if pat == "*" || pat == "**" || pat == target || (!raw.contains('/') && pat == base) {
                return true;
            }
            if let Some(dir) = pat.strip_suffix('/') {
                if target.starts_with(&format!("{dir}/")) {
                    return true;
                }
            }
            // Also support standard CODEOWNERS globs like `ci.config.*` or `.github/workflows/*`.
            let glob_str = if pat.ends_with('/') { format!("{pat}**") } else { pat.to_string() };
            globset::GlobBuilder::new(&glob_str)
                .literal_separator(true)
                .build()
                .ok()
                .map(|g| {
                    let m = g.compile_matcher();
                    m.is_match(target) || (!raw.contains('/') && m.is_match(base))
                })
                .unwrap_or(false)
        })
    };

    let mut missing = Vec::new();
    if !covered("ci.config.json") {
        missing.push("ci.config.json");
    }
    if !covered(".github/workflows/gate.yml") {
        missing.push(".github/workflows/gate.yml");
    }
    if missing.is_empty() {
        None
    } else {
        Some(format!(
            "{co_path} does not list {}; add code-owner rules so pull requests cannot weaken CI gates without review",
            missing.join(" or ")
        ))
    }
}

/// Extract static job names (or job IDs) from existing `.github/workflows/*.yml`
/// files (excluding `gate.yml`) so `starter()` can suggest `ciJobs` for replay.
pub fn discover_workflow_jobs(repo: &Repo, tree: &Tree) -> Vec<String> {
    let mut jobs = Vec::new();
    let mut seen = HashSet::new();
    let start = ".github/workflows/".to_string();
    let end = ".github/workflows0".to_string();
    for (path, oid) in tree.files.range(start..end) {
        let file = path.rsplit('/').next().unwrap_or(path);
        if file == "gate.yml" || file == "gate.yaml" || (!file.ends_with(".yml") && !file.ends_with(".yaml")) {
            continue;
        }
        let Ok(bytes) = repo.blob_in(tree, oid) else { continue };
        let text = String::from_utf8_lossy(&bytes);
        for name in parse_workflow_job_names(&text) {
            if seen.insert(name.clone()) {
                jobs.push(name);
            }
        }
    }
    jobs
}

fn parse_workflow_job_names(yaml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_jobs = false;
    let mut current_id: Option<String> = None;
    let mut current_name: Option<String> = None;

    let flush = |out: &mut Vec<String>, id: &mut Option<String>, name: &mut Option<String>| {
        if let Some(n) = name.take() {
            out.push(n);
            id.take();
        } else if let Some(j) = id.take() {
            out.push(j);
        }
    };

    for raw in yaml.lines() {
        let line = raw.split(" #").next().unwrap_or(raw).trim_end();
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start_matches(' ').len();
        if indent == 0 {
            if in_jobs {
                flush(&mut out, &mut current_id, &mut current_name);
            }
            in_jobs = trimmed == "jobs:";
            continue;
        }
        if !in_jobs {
            continue;
        }
        if indent == 2 && trimmed.ends_with(':') {
            flush(&mut out, &mut current_id, &mut current_name);
            let key = trimmed.trim_end_matches(':').trim().trim_matches(|c| c == '\'' || c == '"');
            if !key.is_empty() {
                current_id = Some(key.to_string());
            }
        } else if indent == 4 && current_id.is_some() {
            if let Some(rest) = trimmed.strip_prefix("name:") {
                let val = rest.trim().trim_matches(|c| c == '\'' || c == '"');
                if !val.is_empty() && !val.contains("${{") {
                    current_name = Some(val.to_string());
                }
            }
        }
    }
    if in_jobs {
        flush(&mut out, &mut current_id, &mut current_name);
    }
    out
}

fn norm_tokens(s: &str) -> Vec<String> {
    s.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

fn match_ci_jobs(check_id: &str, prefix: &str, project: &str, script: &str, job_names: &[String], single_project: bool) -> Vec<String> {
    let check_toks = norm_tokens(check_id);
    let proj_script_toks = norm_tokens(&format!("{project} {script}"));
    let prefix_script_toks = norm_tokens(&format!("{prefix} {script}"));
    let script_toks = norm_tokens(script);

    let mut matched = Vec::new();
    for job in job_names {
        let jtoks = norm_tokens(job);
        if jtoks.is_empty() {
            continue;
        }
        let exact = job.eq_ignore_ascii_case(check_id)
            || jtoks == check_toks
            || jtoks == proj_script_toks
            || jtoks == prefix_script_toks
            || (single_project && jtoks == script_toks);
        if exact {
            matched.push(job.clone());
        }
    }
    matched
}

pub fn starter(repo: &Repo) -> Result<String> {
    let tree = repo.tree("HEAD")?;
    // A pnpm workspace lists its packages outside package.json, so the config has to carry them.
    let workspaces = match tree.files.get("pnpm-workspace.yaml") {
        Some(oid) => pnpm_workspaces(&String::from_utf8_lossy(&repo.blob_in(&tree, oid)?)),
        None => vec![],
    };
    let empty = Config::parse(&json!({ "schema": 1, "workspaces": workspaces, "checks": {} }).to_string())?;
    let graph = Graph::build(repo, &tree, &empty)?;
    let has = |p: &str| tree.files.contains_key(p);
    let ci_jobs = discover_workflow_jobs(repo, &tree);
    let checks = derive(repo, &tree, &graph, &ci_jobs)?;
    if let Some(warn) = codeowners_warning(&tree, repo) {
        eprintln!("gate: note: {warn}");
    }
    let invalidators: Vec<&str> = [
        "bun.lock",
        "bun.lockb",
        "pnpm-lock.yaml",
        "yarn.lock",
        "package-lock.json",
        "uv.lock",
        "poetry.lock",
        "pdm.lock",
        "package.json",
        "turbo.json",
        "nx.json",
        "bunfig.toml",
        "pnpm-workspace.yaml",
        "tsconfig.json",
        "tsconfig.base.json",
        "biome.json",
        "biome.jsonc",
        "eslint.config.js",
        "eslint.config.mjs",
        "eslint.config.ts",
        "pyproject.toml",
        "ruff.toml",
        ".ruff.toml",
        ".python-version",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "rust-toolchain",
        "go.mod",
        "go.sum",
        "go.work",
        ".tool-versions",
        ".nvmrc",
        ".node-version",
        "mise.toml",
        ".mise.toml",
    ]
    .into_iter()
    .filter(|f| has(f))
    .chain(["ci.config.json", ".github/workflows/**", ".github/actions/**"])
    .collect();
    // A clone knows the remote's default branch; replay and decide compare with origin/<it>.
    let default_branch = repo
        .git(&["symbolic-ref", "--short", "refs/remotes/origin/HEAD"])
        .ok()
        .and_then(|r| r.strip_prefix("origin/").map(str::to_string))
        .unwrap_or_else(|| "main".into());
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
    use super::*;
    use std::process::Command;

    fn git(dir: &std::path::Path, args: &[&str]) {
        let out = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(["-c", "user.name=gate", "-c", "user.email=gate@example.com", "-c", "commit.gpgsign=false"])
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    }

    fn mk_repo(files: &[(&str, &str)]) -> (tempfile::TempDir, Repo) {
        let tmp = tempfile::tempdir().unwrap();
        for (p, body) in files {
            let full = tmp.path().join(p);
            std::fs::create_dir_all(full.parent().unwrap()).unwrap();
            std::fs::write(full, body).unwrap();
        }
        git(tmp.path(), &["init", "-q", "-b", "main"]);
        git(tmp.path(), &["add", "-A"]);
        git(tmp.path(), &["commit", "-q", "-m", "init"]);
        let repo = Repo::open(tmp.path()).unwrap();
        (tmp, repo)
    }

    #[test]
    fn pnpm_workspace_globs_and_exclusions_are_preserved() {
        let text = "packages:\n  - 'packages/*'\n  - \"apps/**\" # apps\n  # a comment\n  - '!packages/fixture'\n  - docs\n\ncatalog:\n  - not-a-package\n";
        assert_eq!(super::pnpm_workspaces(text), ["packages/*", "apps/**", "!packages/fixture", "docs"]);
    }

    #[test]
    fn single_project_rust_root_discovers_fmt_clippy_test_and_ci_jobs() {
        let (_tmp, repo) = mk_repo(&[
            ("Cargo.toml", "[package]\nname = \"gate\"\nversion = \"0.1.0\"\n"),
            ("Cargo.lock", ""),
            ("src/main.rs", "fn main() {}\n"),
            (".github/workflows/ci.yml", "name: CI\non: push\njobs:\n  test:\n    name: Test\n    runs-on: ubuntu-latest\n  clippy:\n    runs-on: ubuntu-latest\n"),
            (".github/CODEOWNERS", "*.rs @owner\n"),
        ]);
        let text = starter(&repo).unwrap();
        let cfg = Config::parse(&text).unwrap();
        assert_eq!(cfg.checks["gate:fmt"].command, "cargo fmt --check");
        assert_eq!(cfg.checks["gate:clippy"].command, "cargo clippy --all-targets");
        assert_eq!(cfg.checks["gate:test"].command, "cargo test");
        assert_eq!(cfg.checks["gate:test"].ci_jobs, vec!["Test"]);
        assert_eq!(cfg.checks["gate:clippy"].ci_jobs, vec!["clippy"]);
        assert!(cfg.global_invalidators.contains(&"Cargo.toml".to_string()));
        assert!(cfg.global_invalidators.contains(&"Cargo.lock".to_string()));
        assert!(cfg.global_invalidators.contains(&".github/workflows/**".to_string()));

        let tree = repo.tree("HEAD").unwrap();
        let warn = codeowners_warning(&tree, &repo).unwrap();
        assert!(warn.contains("ci.config.json") && warn.contains(".github/workflows/gate.yml"), "{warn}");
    }

    #[test]
    fn colliding_short_names_and_broad_js_scripts_are_discovered() {
        let (_tmp, repo) = mk_repo(&[
            ("package.json", r#"{"name":"root","private":true,"workspaces":["packages/*"]}"#),
            ("pnpm-lock.yaml", ""),
            (
                "packages/a/package.json",
                r#"{"name":"@acme/utils","scripts":{"test:lib":"vitest","test:types":"tsc","test:eslint":"eslint","lint:ts":"eslint"}}"#,
            ),
            ("packages/b/package.json", r#"{"name":"@other/utils","scripts":{"test:lib":"vitest","type-check":"tsc"}}"#),
        ]);
        let cfg = Config::parse(&starter(&repo).unwrap()).unwrap();
        assert!(cfg.checks.contains_key("acme-utils:test:lib"), "{:?}", cfg.checks.keys());
        assert!(cfg.checks.contains_key("acme-utils:test:types"));
        assert!(cfg.checks.contains_key("acme-utils:test:eslint"));
        assert!(cfg.checks.contains_key("acme-utils:lint:ts"));
        assert!(cfg.checks.contains_key("other-utils:test:lib"));
        assert!(cfg.checks.contains_key("other-utils:type-check"));
    }

    #[test]
    fn go_and_python_runners_are_derived_accurately() {
        let (_tmp, repo) = mk_repo(&[
            ("go.work", "go 1.22\nuse ./svc\n"),
            ("svc/go.mod", "module example.com/svc\n"),
            ("svc/main.go", "package main\n"),
        ]);
        let cfg = Config::parse(&starter(&repo).unwrap()).unwrap();
        assert_eq!(cfg.checks["svc:vet"].command, "cd svc && go vet ./...");
        assert_eq!(cfg.checks["svc:test"].command, "cd svc && go test ./...");

        let (_tmp2, repo2) = mk_repo(&[
            ("pyproject.toml", "[project]\nname = \"app\"\n[tool.ruff]\nline-length = 100\n"),
            ("poetry.lock", ""),
            ("tests/test_app.py", "def test_ok(): pass\n"),
        ]);
        let cfg2 = Config::parse(&starter(&repo2).unwrap()).unwrap();
        assert_eq!(cfg2.checks["app:ruff"].command, "poetry run ruff check .");
        assert_eq!(cfg2.checks["app:pytest"].command, "poetry run pytest");
        assert!(cfg2.global_invalidators.contains(&"poetry.lock".to_string()));
    }

    #[test]
    fn starter_includes_toolchain_pin_files_in_global_invalidators() {
        let (_tmp, repo) = mk_repo(&[
            ("Cargo.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\n"),
            ("src/main.rs", "fn main() {}\n"),
            (".node-version", "22.1.0\n"),
            ("rust-toolchain", "1.82.0\n"),
            ("mise.toml", "[tools]\nnode = \"22\"\n"),
            (".mise.toml", "[tools]\npython = \"3.12\"\n"),
        ]);
        let cfg = Config::parse(&starter(&repo).unwrap()).unwrap();
        for pin in [".node-version", "rust-toolchain", "mise.toml", ".mise.toml"] {
            assert!(
                cfg.global_invalidators.contains(&pin.to_string()),
                "missing {pin} in {:?}",
                cfg.global_invalidators
            );
        }
    }
}
