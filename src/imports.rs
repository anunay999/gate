//! The file -> test map: the transitive imports of each test entrypoint, for
//! suites the project graph cannot see into (integration, E2E).
//!
//! The map is allowed to be imprecise in one direction only. An import it
//! cannot resolve, or a dynamic import whose target is not a literal, is
//! reported so the caller falls back to the whole project.

use crate::git::{Repo, Tree};
use crate::graph::{normalize, Graph};
use anyhow::Result;
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet, HashMap};

const TS_EXT: [&str; 8] = ["ts", "tsx", "mts", "cts", "js", "jsx", "mjs", "cjs"];
const RESOLVE_EXT: [&str; 10] = ["ts", "tsx", "mts", "cts", "js", "jsx", "mjs", "cjs", "json", "d.ts"];

pub fn ext(path: &str) -> &str {
    let file = path.rsplit('/').next().unwrap_or(path);
    file.rsplit_once('.').map(|(_, e)| e).unwrap_or("")
}

/// Files whose imports this module parses. Anything else is a non-code input.
pub fn is_code(path: &str) -> bool {
    let e = ext(path);
    TS_EXT.contains(&e) || e == "py"
}

#[derive(Debug, Clone, Default)]
struct Parsed {
    specs: Vec<String>,
    /// Python only: (module, imported names) pairs.
    py: Vec<(String, Vec<String>)>,
    dynamic: bool,
}

#[derive(Debug, Clone, Default)]
struct TsConfig {
    base: Option<String>,
    /// (prefix, suffix, targets with `*`), relative to the repo root.
    paths: Vec<(String, String, Vec<String>)>,
}

#[derive(Debug, Default)]
pub struct TestMap {
    /// node -> nodes it imports. A node is a file path or `pkg:<project>`.
    pub edges: BTreeMap<String, BTreeSet<String>>,
    pub files: BTreeSet<String>,
    pub packages: BTreeSet<String>,
    /// "file -> specifier" the resolver could not place.
    pub unresolved: Vec<String>,
    /// Files with a non-literal dynamic import.
    pub dynamic: Vec<String>,
}

impl TestMap {
    /// Entrypoints whose transitive imports include any of `targets`.
    pub fn entrypoints_reaching(&self, entrypoints: &[String], targets: &BTreeSet<String>) -> BTreeSet<String> {
        let mut reverse: HashMap<&str, Vec<&str>> = HashMap::new();
        for (from, tos) in &self.edges {
            for to in tos {
                reverse.entry(to.as_str()).or_default().push(from.as_str());
            }
        }
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut stack: Vec<&str> = targets.iter().map(String::as_str).collect();
        while let Some(n) = stack.pop() {
            if !seen.insert(n) {
                continue;
            }
            if let Some(parents) = reverse.get(n) {
                stack.extend(parents.iter().copied());
            }
        }
        entrypoints.iter().filter(|e| seen.contains(e.as_str())).cloned().collect()
    }
}

/// What the config declares about imports the parser cannot follow.
#[derive(Default)]
pub struct MapOptions {
    /// Build outputs that are not in git. Importing one depends on the whole
    /// project that owns the path, because its bundle can hold any of it.
    pub generated: Option<globset::GlobSet>,
    /// Files with a computed import (a glob) -> the files they may load.
    pub dynamic: Vec<(globset::GlobSet, globset::GlobSet)>,
}

/// Parses and resolves imports. Parse results are cached by blob id, so the
/// same file content is never parsed twice, across commits included.
pub struct Importer {
    parsed: HashMap<String, Parsed>,
    tsconfigs: HashMap<String, TsConfig>,
    re_ts: Vec<Regex>,
    re_ts_dynamic: Regex,
    re_ts_template: Regex,
    re_py: Regex,
    re_py_dynamic: Regex,
}

impl Default for Importer {
    fn default() -> Self {
        Self::new()
    }
}

impl Importer {
    pub fn new() -> Importer {
        let q = r#"['"`]([^'"`\n$]+)['"`]"#;
        Importer {
            parsed: HashMap::new(),
            tsconfigs: HashMap::new(),
            re_ts: vec![
                Regex::new(&format!(r"\bfrom\s*{q}")).unwrap(),
                Regex::new(&format!(r"\bimport\s*{q}")).unwrap(),
                Regex::new(&format!(r"\b(?:import|require|require\.resolve)\s*\(\s*{q}")).unwrap(),
                Regex::new(&format!(r"\b(?:mock\.module|jest\.mock|vi\.mock|vi\.doMock|jest\.doMock|jest\.requireActual|vi\.importActual)\s*\(\s*{q}")).unwrap(),
            ],
            re_ts_dynamic: Regex::new(r"\b(?:import|require)\s*\(\s*[A-Za-z_$]").unwrap(),
            re_ts_template: Regex::new(r"\b(?:import|require)\s*\(\s*`([^`$\n]*)\$\{").unwrap(),
            re_py: Regex::new(r"(?m)^[ \t]*(?:from[ \t]+([.\w]+)[ \t]+import[ \t]+(\([^)]*\)|[^\n#]+)|import[ \t]+([^\n#]+))").unwrap(),
            re_py_dynamic: Regex::new(r"\b(?:import_module|__import__)\s*\(\s*[A-Za-z_]").unwrap(),
        }
    }

    fn parse(&mut self, repo: &Repo, path: &str, oid: &str) -> Result<&Parsed> {
        if !self.parsed.contains_key(oid) {
            let text = String::from_utf8_lossy(&repo.blob(oid)?).to_string();
            let mut p = Parsed::default();
            if ext(path) == "py" {
                for cap in self.re_py.captures_iter(&text) {
                    if let Some(module) = cap.get(1) {
                        let names = cap[2]
                            .trim_matches(|c| c == '(' || c == ')')
                            .split(',')
                            .map(|n| n.split_whitespace().next().unwrap_or("").to_string())
                            .filter(|n| !n.is_empty() && n != "*")
                            .collect();
                        p.py.push((module.as_str().to_string(), names));
                    } else if let Some(list) = cap.get(3) {
                        for m in list.as_str().split(',') {
                            if let Some(name) = m.split_whitespace().next() {
                                p.py.push((name.to_string(), vec![]));
                            }
                        }
                    }
                }
                p.dynamic = self.re_py_dynamic.is_match(&text);
            } else {
                let text = strip_comments(&text);
                let mut specs = BTreeSet::new();
                for re in &self.re_ts {
                    for cap in re.captures_iter(&text) {
                        specs.insert(cap[1].to_string());
                    }
                }
                p.dynamic = self.re_ts_dynamic.is_match(&text);
                // `import(\`./x?v=${n}\`)` always loads ./x; any other
                // interpolated path is a computed import.
                for cap in self.re_ts_template.captures_iter(&text) {
                    match cap[1].split_once('?') {
                        Some((path, _)) if !path.is_empty() => {
                            specs.insert(path.to_string());
                        }
                        _ => p.dynamic = true,
                    }
                }
                p.specs = specs.into_iter().collect();
            }
            self.parsed.insert(oid.to_string(), p);
        }
        Ok(&self.parsed[oid])
    }

    fn tsconfig(&mut self, repo: &Repo, tree: &Tree, file: &str) -> Result<TsConfig> {
        let mut dir = file.rsplit_once('/').map(|(d, _)| d).unwrap_or("").to_string();
        loop {
            let candidate = if dir.is_empty() { "tsconfig.json".to_string() } else { format!("{dir}/tsconfig.json") };
            if let Some(oid) = tree.files.get(&candidate) {
                if let Some(c) = self.tsconfigs.get(oid) {
                    return Ok(c.clone());
                }
                let c = self.load_tsconfig(repo, tree, &candidate, 0)?;
                self.tsconfigs.insert(oid.clone(), c.clone());
                return Ok(c);
            }
            match dir.rsplit_once('/') {
                Some((up, _)) => dir = up.to_string(),
                None if !dir.is_empty() => dir.clear(),
                None => return Ok(TsConfig::default()),
            }
        }
    }

    fn load_tsconfig(&mut self, repo: &Repo, tree: &Tree, path: &str, depth: u8) -> Result<TsConfig> {
        let Some(oid) = tree.files.get(path) else { return Ok(TsConfig::default()) };
        let text = strip_jsonc(&String::from_utf8_lossy(&repo.blob(oid)?));
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return Ok(TsConfig::default()) };
        let dir = path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
        let co = &v["compilerOptions"];
        let mut cfg = TsConfig::default();
        if depth < 5 {
            if let Some(parent) = v["extends"].as_str().filter(|e| e.starts_with('.')) {
                let mut target = normalize(&format!("{dir}/{parent}")).unwrap_or_default();
                if !target.ends_with(".json") {
                    target.push_str(".json");
                }
                cfg = self.load_tsconfig(repo, tree, &target, depth + 1)?;
            }
        }
        let base_url = co["baseUrl"].as_str().and_then(|b| normalize(&format!("{dir}/{b}")));
        if base_url.is_some() {
            cfg.base = base_url.clone();
        }
        if let Some(paths) = co["paths"].as_object() {
            let anchor = base_url.unwrap_or_else(|| dir.to_string());
            cfg.paths = paths
                .iter()
                .map(|(pattern, targets)| {
                    let (pre, suf) = pattern.split_once('*').unwrap_or((pattern.as_str(), "\u{0}"));
                    let targets = targets
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|t| t.as_str())
                                .filter_map(|t| normalize(&format!("{anchor}/{t}")))
                                .collect()
                        })
                        .unwrap_or_default();
                    (pre.to_string(), suf.to_string(), targets)
                })
                .collect();
        }
        Ok(cfg)
    }

    fn file_candidate(tree: &Tree, p: &str) -> Option<String> {
        if tree.files.contains_key(p) {
            return Some(p.to_string());
        }
        for e in RESOLVE_EXT {
            let c = format!("{p}.{e}");
            if tree.files.contains_key(&c) {
                return Some(c);
            }
        }
        // `./x.js` written for ESM, resolved to `./x.ts` by the compiler.
        if let Some((stem, e)) = p.rsplit_once('.') {
            let swaps: &[&str] = match e {
                "js" => &["ts", "tsx"],
                "mjs" => &["mts"],
                "cjs" => &["cts"],
                "jsx" => &["tsx"],
                _ => &[],
            };
            for s in swaps {
                let c = format!("{stem}.{s}");
                if tree.files.contains_key(&c) {
                    return Some(c);
                }
            }
        }
        for e in RESOLVE_EXT {
            let c = format!("{p}/index.{e}");
            if tree.files.contains_key(&c) {
                return Some(c);
            }
        }
        None
    }

    /// Some(node) when resolved, None when external, Err(()) when it should
    /// have resolved inside the repo and did not.
    fn resolve_ts(&mut self, repo: &Repo, tree: &Tree, graph: &Graph, opts: &MapOptions, file: &str, spec: &str) -> Result<std::result::Result<Option<String>, ()>> {
        let spec = spec.split(['?', '#']).next().unwrap_or(spec);
        if spec.starts_with('.') {
            let dir = file.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
            // Relative to the file; or to the project root, for code a test
            // hands to a child process started there.
            let root = graph.owner(file).and_then(|o| graph.projects.get(o)).map(|p| p.root.as_str()).unwrap_or("");
            let candidates: Vec<String> = [dir, root].iter().filter_map(|d| normalize(&format!("{d}/{spec}"))).collect();
            for p in &candidates {
                if let Some(hit) = Self::file_candidate(tree, p) {
                    return Ok(Ok(Some(hit)));
                }
            }
            for p in &candidates {
                if opts.generated.as_ref().is_some_and(|g| g.is_match(p.as_str())) {
                    if let Some(owner) = graph.owner(p) {
                        return Ok(Ok(Some(format!("pkg:{owner}"))));
                    }
                }
            }
            return Ok(Err(()));
        }
        if spec.starts_with("node:") || spec.starts_with("bun:") || spec.starts_with("http") {
            return Ok(Ok(None));
        }
        let cfg = self.tsconfig(repo, tree, file)?;
        for (pre, suf, targets) in &cfg.paths {
            let matched = if suf == "\u{0}" {
                (spec == pre).then_some("")
            } else if spec.len() >= pre.len() + suf.len() && spec.starts_with(pre.as_str()) && spec.ends_with(suf.as_str()) {
                Some(&spec[pre.len()..spec.len() - suf.len()])
            } else {
                None
            };
            let Some(star) = matched else { continue };
            for t in targets {
                if let Some(hit) = Self::file_candidate(tree, &t.replace('*', star)) {
                    return Ok(Ok(Some(hit)));
                }
            }
            // A catch-all `*` pattern also matches real npm packages.
            if !pre.is_empty() && graph.package_of_specifier(spec).is_none() {
                return Ok(Err(()));
            }
        }
        if let Some(pkg) = graph.package_of_specifier(spec) {
            return Ok(Ok(Some(format!("pkg:{pkg}"))));
        }
        if let Some(base) = &cfg.base {
            if let Some(hit) = Self::file_candidate(tree, &format!("{base}/{spec}")) {
                return Ok(Ok(Some(hit)));
            }
        }
        Ok(Ok(None))
    }

    fn py_module(tree: &Tree, root: &str, dotted: &str) -> Option<String> {
        let rel = dotted.replace('.', "/");
        let base = if root.is_empty() { rel } else { format!("{root}/{rel}") };
        [format!("{base}.py"), format!("{base}/__init__.py")].into_iter().find(|c| tree.files.contains_key(c))
    }

    fn resolve_py(tree: &Tree, roots: &[String], file: &str, module: &str, names: &[String]) -> std::result::Result<Vec<String>, ()> {
        let mut out = Vec::new();
        let dots = module.chars().take_while(|c| *c == '.').count();
        let rest = &module[dots..];
        let search: Vec<String> = if dots > 0 {
            let mut dir = file.rsplit_once('/').map(|(d, _)| d).unwrap_or("").to_string();
            for _ in 1..dots {
                dir = dir.rsplit_once('/').map(|(d, _)| d).unwrap_or("").to_string();
            }
            vec![dir]
        } else {
            roots.to_vec()
        };
        for root in &search {
            let top = rest.split('.').next().unwrap_or("");
            let is_local = top.is_empty()
                || Self::py_module(tree, root, top).is_some()
                || tree.files.range(format!("{root}/{top}/")..).next().is_some_and(|(k, _)| k.starts_with(&format!("{root}/{top}/")));
            if !is_local {
                continue;
            }
            // Every package on the way down runs its __init__.
            let segs: Vec<&str> = rest.split('.').filter(|s| !s.is_empty()).collect();
            for i in 1..=segs.len() {
                if let Some(f) = Self::py_module(tree, root, &segs[..i].join(".")) {
                    out.push(f);
                }
            }
            for n in names {
                let dotted = if rest.is_empty() { n.clone() } else { format!("{rest}.{n}") };
                if let Some(f) = Self::py_module(tree, root, &dotted) {
                    out.push(f);
                }
            }
            if rest.is_empty() {
                let init = if root.is_empty() { "__init__.py".to_string() } else { format!("{root}/__init__.py") };
                if tree.files.contains_key(&init) {
                    out.push(init);
                }
            }
            if out.is_empty() && !segs.is_empty() {
                return Err(());
            }
            return Ok(out);
        }
        if dots > 0 {
            return Err(());
        }
        Ok(out)
    }

    /// Walk imports from `entrypoints` and return everything they reach.
    pub fn map(&mut self, repo: &Repo, tree: &Tree, graph: &Graph, opts: &MapOptions, entrypoints: &[String]) -> Result<TestMap> {
        let mut m = TestMap::default();
        let mut stack: Vec<String> = entrypoints.to_vec();
        while let Some(file) = stack.pop() {
            if !m.files.insert(file.clone()) {
                continue;
            }
            let Some(oid) = tree.files.get(&file) else { continue };
            let mut deps: BTreeSet<String> = BTreeSet::new();
            if ext(&file) == "py" {
                // conftest.py of every directory above the file is loaded by pytest.
                let mut dir = file.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
                loop {
                    let c = if dir.is_empty() { "conftest.py".to_string() } else { format!("{dir}/conftest.py") };
                    if c != file && tree.files.contains_key(&c) {
                        deps.insert(c);
                    }
                    match dir.rsplit_once('/') {
                        Some((up, _)) => dir = up,
                        None if !dir.is_empty() => dir = "",
                        None => break,
                    }
                }
                let parsed = self.parse(repo, &file, oid)?.clone();
                let mut roots: Vec<String> = Vec::new();
                if let Some(p) = graph.owner(&file).and_then(|o| graph.projects.get(o)) {
                    roots.extend(p.python_roots.iter().cloned());
                    roots.push(p.root.clone());
                    roots.push(format!("{}/src", p.root));
                }
                roots.push(String::new());
                for (module, names) in &parsed.py {
                    match Self::resolve_py(tree, &roots, &file, module, names) {
                        Ok(files) => deps.extend(files),
                        Err(()) => m.unresolved.push(format!("{file} -> {module}")),
                    }
                }
                if parsed.dynamic {
                    m.dynamic.push(file.clone());
                }
            } else if TS_EXT.contains(&ext(&file)) {
                let parsed = self.parse(repo, &file, oid)?.clone();
                for spec in &parsed.specs {
                    match self.resolve_ts(repo, tree, graph, opts, &file, spec)? {
                        Ok(Some(node)) => {
                            deps.insert(node);
                        }
                        Ok(None) => {}
                        Err(()) => m.unresolved.push(format!("{file} -> {spec}")),
                    }
                }
                if parsed.dynamic {
                    match opts.dynamic.iter().find(|(who, _)| who.is_match(file.as_str())).map(|(_, t)| t) {
                        Some(targets) => deps.extend(tree.files.keys().filter(|p| targets.is_match(p.as_str())).cloned()),
                        None => m.dynamic.push(file.clone()),
                    }
                }
            }
            for d in &deps {
                if let Some(pkg) = d.strip_prefix("pkg:") {
                    m.packages.insert(pkg.to_string());
                } else {
                    stack.push(d.clone());
                }
            }
            m.edges.insert(file, deps);
        }
        m.unresolved.sort();
        m.unresolved.dedup();
        m.dynamic.sort();
        Ok(m)
    }
}

/// Drop comments and trailing commas so a tsconfig parses as JSON.
fn strip_jsonc(s: &str) -> String {
    let b: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        let c = b[i];
        if in_str {
            out.push(c);
            if c == '\\' && i + 1 < b.len() {
                out.push(b[i + 1]);
                i += 1;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '"' {
            in_str = true;
            out.push(c);
        } else if c == '/' && b.get(i + 1) == Some(&'/') {
            while i < b.len() && b[i] != '\n' {
                i += 1;
            }
            continue;
        } else if c == '/' && b.get(i + 1) == Some(&'*') {
            i += 2;
            while i + 1 < b.len() && !(b[i] == '*' && b[i + 1] == '/') {
                i += 1;
            }
            i += 1;
        } else if c == ',' {
            let mut j = i + 1;
            while j < b.len() && b[j].is_whitespace() {
                j += 1;
            }
            if !matches!(b.get(j), Some('}') | Some(']')) {
                out.push(c);
            }
        } else {
            out.push(c);
        }
        i += 1;
    }
    out
}

/// Blank out `//` and `/* */` comments, keeping strings, so prose such as
/// "since the import (ENG-1)" is not read as code.
fn strip_comments(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    let mut quote: Option<u8> = None;
    while i < b.len() {
        let c = b[i];
        match quote {
            Some(q) => {
                out.push(c);
                if c == b'\\' && i + 1 < b.len() {
                    out.push(b[i + 1]);
                    i += 1;
                } else if c == q || (c == b'\n' && q != b'`') {
                    quote = None;
                }
            }
            None if c == b'"' || c == b'\'' || c == b'`' => {
                quote = Some(c);
                out.push(c);
            }
            None if c == b'/' && b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            None if c == b'/' && b.get(i + 1) == Some(&b'*') => {
                i += 2;
                while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                    i += 1;
                }
                i += 1;
                out.push(b' ');
            }
            None => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}
