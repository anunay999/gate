//! The file -> test map: the transitive imports of each test entrypoint, for
//! suites the project graph cannot see into (integration, E2E).
//!
//! Uses fast single-pass tokenizing lexers for TS/JS, Python, and Go (zero
//! regex compilation overhead, accurate handling of comments, regex literals,
//! template literals, Python docstrings, line continuations, and `import type`),
//! with fail-open semantics: any unresolved import or computed dynamic import
//! widens to the project, never narrows.

use crate::git::{Repo, Tree};
use crate::graph::{normalize, Graph};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// On-disk schema version for `.gate/parse-cache.json`. Bump on any lexer/parser change.
pub const PARSE_CACHE_VERSION: u32 = 1;
/// Maximum number of entries retained when persisting the parse cache to disk.
pub const MAX_PARSE_CACHE_ENTRIES: usize = 50_000;
/// Default entry TTL (days) when pruning the persisted parse cache on save.
pub const PARSE_CACHE_TTL_DAYS: u64 = 30;

const TS_EXT: [&str; 8] = ["ts", "tsx", "mts", "cts", "js", "jsx", "mjs", "cjs"];
const RESOLVE_EXT: [&str; 10] = ["ts", "tsx", "mts", "cts", "js", "jsx", "mjs", "cjs", "json", "d.ts"];
/// Modules whose runtime use means a file reads the file system (or starts a
/// process that may) at run time, which no import edge shows.
const FS_MODULES: [&str; 14] = [
    "fs", "node:fs", "fs/promises", "node:fs/promises", "fs-extra", "graceful-fs", "glob", "fast-glob", "globby", "tinyglobby", "dotenv",
    "child_process", "node:child_process", "execa",
];

fn is_false(b: &bool) -> bool {
    !*b
}

fn now_epoch() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub fn ext(path: &str) -> &str {
    let file = path.rsplit('/').next().unwrap_or(path);
    file.rsplit_once('.').map(|(_, e)| e).unwrap_or("")
}

/// Files whose imports this module parses. Anything else is a non-code input.
pub fn is_code(path: &str) -> bool {
    let e = ext(path);
    TS_EXT.contains(&e) || e == "py" || e == "go"
}

/// Language-namespaced parse cache key (`"{lang}:{oid}"`) so identical blob
/// content across TS/JS, Python, and Go files never collides.
pub fn parse_cache_key(path: &str, oid: &str) -> String {
    let lang = match ext(path) {
        "py" => "py",
        "go" => "go",
        _ => "ts",
    };
    format!("{lang}:{oid}")
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Parsed {
    /// TS/JS runtime import specifiers (and `import type` when needed).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub specs: Vec<String>,
    /// TS/JS `import type` / `export type` specifiers (do NOT trigger runtime `FS_MODULES`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub type_specs: Vec<String>,
    /// Named imports per specifier for barrel-file pruning (`spec -> imported names`; empty = star/default/side-effect).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub named_imports: Vec<(String, Vec<String>)>,
    /// Barrel re-exports: `exported_name -> (specifier, original_name)` when this file is a pure re-export barrel.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub reexports: BTreeMap<String, (String, String)>,
    /// True if the file contains only `export ... from ...` / comments (pure barrel).
    #[serde(skip_serializing_if = "is_false")]
    pub is_pure_barrel: bool,
    /// Python only: (module, imported names) pairs.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub py: Vec<(String, Vec<String>)>,
    /// Go only: imported package paths.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub go_imports: Vec<String>,
    /// Go only: `//go:embed` globs relative to the file's directory.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub go_embeds: Vec<String>,
    #[serde(skip_serializing_if = "is_false")]
    pub dynamic: bool,
    /// Reads files or lists directories at run time.
    #[serde(skip_serializing_if = "is_false")]
    pub reads: bool,
    /// Deterministic semantic content hash (comments, whitespace, Python docstrings stripped).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub semantic_hash: String,
    /// Top-level exported/defined symbol hashes (for opt-in HyRTS/NameRTS refinement).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub symbol_hashes: BTreeMap<String, String>,
    /// True when the file has top-level side effects / decorators / reflection that prevent safe symbol pruning.
    #[serde(skip_serializing_if = "is_false")]
    pub symbol_unsafe: bool,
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
    /// Files a declared reader may read: inputs of whatever reaches the reader,
    /// but not walked, since reading a file does not run its imports.
    pub read: BTreeSet<String>,
    /// Files that read the file system at run time and declare nothing they read.
    pub undeclared_reads: Vec<String>,
    /// Files identified as pure re-export barrels (for fan-out diagnostics).
    pub barrels: BTreeSet<String>,
    /// `(importer_file, output_path)` pairs where an import matched `opts.generated`
    /// without a narrower `generated_sources` mapping and failed open to `pkg:<owner>`.
    pub generated_fallbacks: Vec<(String, String)>,
    /// Lazily cached reverse adjacency list (target -> importers) so repeated
    /// `entrypoints_reaching` calls are O(reachable) instead of rebuilding every time.
    reverse_cache: OnceCell<HashMap<String, Vec<String>>>,
}

impl TestMap {
    fn reverse(&self) -> &HashMap<String, Vec<String>> {
        self.reverse_cache.get_or_init(|| {
            let mut rev: HashMap<String, Vec<String>> = HashMap::new();
            for (from, tos) in &self.edges {
                for to in tos {
                    rev.entry(to.clone()).or_default().push(from.clone());
                }
            }
            rev
        })
    }

    /// Entrypoints whose transitive imports include any of `targets`.
    pub fn entrypoints_reaching(&self, entrypoints: &[String], targets: &BTreeSet<String>) -> BTreeSet<String> {
        if targets.is_empty() || entrypoints.is_empty() {
            return BTreeSet::new();
        }
        let reverse = self.reverse();
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut stack: Vec<&str> = targets.iter().map(String::as_str).collect();
        while let Some(n) = stack.pop() {
            if !seen.insert(n) {
                continue;
            }
            if let Some(parents) = reverse.get(n) {
                stack.extend(parents.iter().map(String::as_str));
            }
        }
        entrypoints.iter().filter(|e| seen.contains(e.as_str())).cloned().collect()
    }

    /// Shortest import hop distance from each entrypoint to any target in `targets`.
    /// Used for fail-fast intra-shard test ordering and `minGraphHops` ranking feature.
    pub fn hop_distances(&self, targets: &BTreeSet<String>) -> HashMap<String, u32> {
        let mut dist: HashMap<String, u32> = HashMap::new();
        if targets.is_empty() {
            return dist;
        }
        let reverse = self.reverse();
        let mut q: VecDeque<(String, u32)> = VecDeque::new();
        for t in targets {
            dist.insert(t.clone(), 0);
            q.push_back((t.clone(), 0));
        }
        while let Some((node, d)) = q.pop_front() {
            if let Some(parents) = reverse.get(&node) {
                for p in parents {
                    if !dist.contains_key(p) {
                        dist.insert(p.clone(), d + 1);
                        q.push_back((p.clone(), d + 1));
                    }
                }
            }
        }
        dist
    }

    /// High-fan-out barrel files reached by >= 80% of entrypoints in suites with >= 4 tests.
    pub fn barrel_hotspots(&self, entrypoints: &[String]) -> Vec<(String, usize)> {
        if entrypoints.len() < 4 {
            return vec![];
        }
        let threshold = (entrypoints.len() * 4).div_ceil(5);
        let mut out = Vec::new();
        for b in &self.barrels {
            let one = BTreeSet::from([b.clone()]);
            let reached = self.entrypoints_reaching(entrypoints, &one).len();
            if reached >= threshold {
                out.push((b.clone(), reached));
            }
        }
        out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        out
    }
}

/// What the config declares about imports the parser cannot follow.
#[derive(Default, Clone)]
pub struct MapOptions {
    /// Build outputs that are not in git. Importing one depends on the whole
    /// project that owns the path, because its bundle can hold any of it.
    pub generated: Option<globset::GlobSet>,
    /// Build output (a glob) -> the source patterns it is built from, each
    /// pattern kept apart so one that matches nothing can fail open.
    pub generated_sources: Vec<(globset::GlobSet, Vec<globset::GlobSet>)>,
    /// Files with a computed import (a glob) -> the files they may load.
    pub dynamic: Vec<(globset::GlobSet, globset::GlobSet)>,
    /// Files that read other files at run time (a glob) -> the files they may read.
    pub reads: Vec<(globset::GlobSet, globset::GlobSet)>,
    /// Enable symbol-aware barrel pruning for pure re-export barrels.
    pub symbol_map: bool,
}

impl MapOptions {
    /// What a check's config declares, plus the config's build outputs.
    pub fn for_check(cfg: &crate::config::Config, check: &crate::config::Check) -> Result<MapOptions> {
        let pairs = |m: &BTreeMap<String, Vec<String>>| {
            m.iter()
                .map(|(k, v)| Ok((crate::config::globset(std::slice::from_ref(k))?, crate::config::globset(v)?)))
                .collect::<Result<Vec<_>>>()
        };
        Ok(MapOptions {
            generated: Some(crate::config::globset(&cfg.generated)?),
            generated_sources: cfg
                .generated_sources
                .iter()
                .map(|(k, v)| {
                    let each = v.iter().map(|g| crate::config::globset(std::slice::from_ref(g))).collect::<Result<Vec<_>>>()?;
                    Ok((crate::config::globset(std::slice::from_ref(k))?, each))
                })
                .collect::<Result<Vec<_>>>()?,
            dynamic: pairs(&check.dynamic_imports)?,
            reads: pairs(&check.reads)?,
            symbol_map: check.symbol_map,
        })
    }
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Deserialize)]
struct DiskCache {
    v: u32,
    #[serde(default)]
    entries: HashMap<String, DiskEntry>,
}

#[derive(Debug, Deserialize)]
struct DiskEntry {
    #[serde(default)]
    t: u64,
    #[serde(default)]
    p: Parsed,
}

#[derive(Serialize)]
struct DiskCacheRef<'a> {
    v: u32,
    entries: BTreeMap<&'a str, DiskEntryRef<'a>>,
}

#[derive(Serialize)]
struct DiskEntryRef<'a> {
    t: u64,
    p: &'a Parsed,
}

/// Thread-safe, persistent OID-keyed cache of parsed blobs so parallel `replay`,
/// `records`, `decide`, and sibling git worktrees never re-parse unchanged blobs.
pub struct SharedParseCache {
    parsed: RwLock<HashMap<String, (Arc<Parsed>, AtomicU64)>>,
    dirty: AtomicBool,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl Default for SharedParseCache {
    fn default() -> Self {
        Self {
            parsed: RwLock::new(HashMap::new()),
            dirty: AtomicBool::new(false),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }
}

impl SharedParseCache {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Load a persisted parse cache from `path`. Strictly fail-open: missing,
    /// corrupt, or version-mismatched files return a fresh empty cache.
    pub fn open_file(path: &Path) -> Result<Arc<Self>> {
        let cache = Self::new();
        if path.exists() {
            cache.load_into(path);
        }
        Ok(cache)
    }

    /// Load and merge both `local_path` (e.g. `.gate/parse-cache.json`) and
    /// `repo.common_dir()/gate-parse-cache.json` (shared across git worktrees),
    /// keeping the newest `t` timestamp on key collisions.
    pub fn open_shared(repo: &Repo, local_path: &Path) -> Arc<Self> {
        let cache = Self::new();
        if local_path.exists() {
            cache.load_into(local_path);
        }
        if let Ok(common) = repo.common_dir() {
            let shared_path = common.join("gate-parse-cache.json");
            if shared_path != local_path && shared_path.exists() {
                cache.load_into(&shared_path);
            }
        }
        cache
    }

    fn load_into(&self, path: &Path) {
        let Ok(bytes) = std::fs::read(path) else {
            return;
        };
        let Ok(disk) = serde_json::from_slice::<DiskCache>(&bytes) else {
            return;
        };
        if disk.v != PARSE_CACHE_VERSION {
            return;
        }
        let Ok(mut w) = self.parsed.write() else {
            return;
        };
        for (k, entry) in disk.entries {
            match w.get_mut(&k) {
                Some((existing_p, existing_ts)) => {
                    let prev_t = existing_ts.load(Ordering::Relaxed);
                    if entry.t > prev_t {
                        *existing_p = Arc::new(entry.p);
                        existing_ts.store(entry.t, Ordering::Relaxed);
                    }
                }
                None => {
                    w.insert(k, (Arc::new(entry.p), AtomicU64::new(entry.t)));
                }
            }
        }
    }

    /// Look up a cached `Parsed` entry taking ONLY a read lock and updating
    /// its last-used epoch timestamp via `Ordering::Relaxed`.
    pub fn get(&self, key: &str) -> Option<Arc<Parsed>> {
        let guard = self.parsed.read().ok()?;
        if let Some((parsed, ts)) = guard.get(key) {
            ts.store(now_epoch(), Ordering::Relaxed);
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(Arc::clone(parsed))
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    pub fn insert(&self, key: String, parsed: Arc<Parsed>) {
        self.insert_with_ts(key, parsed, now_epoch());
    }

    fn insert_with_ts(&self, key: String, parsed: Arc<Parsed>, ts: u64) {
        if let Ok(mut w) = self.parsed.write() {
            w.insert(key, (parsed, AtomicU64::new(ts)));
            self.dirty.store(true, Ordering::Release);
        }
    }

    /// Persist the cache atomically to `path` if dirty, pruning entries older
    /// than `ttl_days` and capping at `MAX_PARSE_CACHE_ENTRIES` (keeping newest `(t, key)`).
    /// Returns `Ok(false)` without touching disk when the cache is not dirty.
    pub fn save_file(&self, path: &Path, ttl_days: u64) -> Result<bool> {
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(false);
        }
        let wrote = self.write_file_with_limits(path, ttl_days, MAX_PARSE_CACHE_ENTRIES)?;
        if wrote {
            self.dirty.store(false, Ordering::Release);
        }
        Ok(wrote)
    }

    /// Persist the cache to `repo.common_dir()/gate-parse-cache.json` (shared across
    /// all git worktrees, inside `.git/` so never untracked), and ALSO to `local_path`
    /// ONLY when `local_path.parent()` (e.g. `.gate/`) already exists on disk.
    pub fn save_shared(&self, repo: &Repo, local_path: &Path) -> Result<bool> {
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(false);
        }
        let mut wrote = false;
        let mut last_err: Option<anyhow::Error> = None;
        if let Ok(common) = repo.common_dir() {
            let shared_path = common.join("gate-parse-cache.json");
            if shared_path != local_path {
                match self.write_file_with_limits(&shared_path, PARSE_CACHE_TTL_DAYS, MAX_PARSE_CACHE_ENTRIES) {
                    Ok(w) => wrote |= w,
                    Err(e) => last_err = Some(e),
                }
            }
        }
        if local_path.parent().is_some_and(|p| p.is_dir()) {
            match self.write_file_with_limits(local_path, PARSE_CACHE_TTL_DAYS, MAX_PARSE_CACHE_ENTRIES) {
                Ok(w) => wrote |= w,
                Err(e) => last_err = Some(e),
            }
        }
        if wrote {
            self.dirty.store(false, Ordering::Release);
            Ok(true)
        } else if let Some(e) = last_err {
            Err(e)
        } else {
            Ok(false)
        }
    }

    fn write_file_with_limits(&self, path: &Path, ttl_days: u64, max_entries: usize) -> Result<bool> {
        let now = now_epoch();
        let cutoff = now.saturating_sub(ttl_days.saturating_mul(86_400));
        let mut items: Vec<(u64, String, Arc<Parsed>)> = {
            let Ok(guard) = self.parsed.read() else {
                return Ok(false);
            };
            guard
                .iter()
                .filter_map(|(k, (p, ts))| {
                    let t = ts.load(Ordering::Relaxed);
                    (t >= cutoff).then(|| (t, k.clone(), Arc::clone(p)))
                })
                .collect()
        };
        if items.len() > max_entries {
            items.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let drop_n = items.len() - max_entries;
            items.drain(..drop_n);
        }
        let mut entries: BTreeMap<&str, DiskEntryRef<'_>> = BTreeMap::new();
        for (t, k, p) in &items {
            entries.insert(k.as_str(), DiskEntryRef { t: *t, p: p.as_ref() });
        }
        let disk = DiskCacheRef { v: PARSE_CACHE_VERSION, entries };
        let bytes = serde_json::to_vec(&disk)?;

        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir)?;
            }
        }
        let pid = std::process::id();
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "parse-cache.json".to_string());
        let tmp = path.with_file_name(format!("{file_name}.tmp.{pid}.{seq}"));
        if let Err(e) = std::fs::write(&tmp, &bytes) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        if let Err(e) = std::fs::rename(&tmp, path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        Ok(true)
    }

    /// Return `(hits, misses, len)`.
    pub fn stats(&self) -> (u64, u64, usize) {
        let len = self.parsed.read().map(|g| g.len()).unwrap_or(0);
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed), len)
    }
}

/// Parses and resolves imports. Parse results are cached by `(lang, blob oid)`, so the
/// same file content is never parsed twice, across commits, threads, and worktrees included.
pub struct Importer {
    parsed: HashMap<String, Arc<Parsed>>,
    shared: Option<Arc<SharedParseCache>>,
    /// Keyed by `(tree.oid, tsconfig_path)` so edits to parent `extends` files
    /// never return stale cached `paths`.
    tsconfigs: HashMap<(String, String), Arc<TsConfig>>,
    /// Cached parsed `package.json` (`exports` and `imports`) keyed by blob OID.
    pkg_manifests: HashMap<String, Arc<serde_json::Value>>,
}

impl Default for Importer {
    fn default() -> Self {
        Self::new()
    }
}

impl Importer {
    pub fn new() -> Importer {
        Importer {
            parsed: HashMap::new(),
            shared: None,
            tsconfigs: HashMap::new(),
            pkg_manifests: HashMap::new(),
        }
    }

    pub fn with_shared(shared: Arc<SharedParseCache>) -> Importer {
        Importer {
            parsed: HashMap::new(),
            shared: Some(shared),
            tsconfigs: HashMap::new(),
            pkg_manifests: HashMap::new(),
        }
    }

    /// Return the deterministic semantic content hash of a code file (or its raw OID for non-code).
    pub fn semantic_hash(&mut self, repo: &Repo, tree: &Tree, path: &str, oid: &str) -> Result<String> {
        if !is_code(path) {
            return Ok(oid.to_string());
        }
        let parsed = self.parse(repo, tree, path, oid)?;
        if parsed.semantic_hash.is_empty() {
            Ok(oid.to_string())
        } else {
            Ok(parsed.semantic_hash.clone())
        }
    }

    pub fn parse(&mut self, repo: &Repo, tree: &Tree, path: &str, oid: &str) -> Result<Arc<Parsed>> {
        let key = parse_cache_key(path, oid);
        if let Some(p) = self.parsed.get(&key) {
            return Ok(Arc::clone(p));
        }
        if let Some(s) = &self.shared {
            if let Some(p) = s.get(&key) {
                self.parsed.insert(key, Arc::clone(&p));
                return Ok(p);
            }
        }
        let bytes = repo.blob_in(tree, oid)?;
        let text = String::from_utf8_lossy(&bytes);
        let p = Arc::new(match ext(path) {
            "py" => parse_python(&text),
            "go" => parse_go(&text),
            _ => parse_ts(&text),
        });
        if let Some(s) = &self.shared {
            s.insert(key.clone(), Arc::clone(&p));
        }
        self.parsed.insert(key, Arc::clone(&p));
        Ok(p)
    }

    fn load_pkg_json(&mut self, repo: &Repo, tree: &Tree, path: &str) -> Result<Option<Arc<serde_json::Value>>> {
        let Some(oid) = tree.files.get(path) else {
            return Ok(None);
        };
        if let Some(v) = self.pkg_manifests.get(oid) {
            return Ok(Some(Arc::clone(v)));
        }
        let bytes = repo.blob_in(tree, oid)?;
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_default();
        let arc = Arc::new(v);
        self.pkg_manifests.insert(oid.clone(), Arc::clone(&arc));
        Ok(Some(arc))
    }

    fn tsconfig(&mut self, repo: &Repo, tree: &Tree, graph: &Graph, file: &str) -> Result<Arc<TsConfig>> {
        let mut dir = file.rsplit_once('/').map(|(d, _)| d).unwrap_or("").to_string();
        loop {
            for name in ["tsconfig.json", "jsconfig.json"] {
                let candidate = if dir.is_empty() { name.to_string() } else { format!("{dir}/{name}") };
                if tree.files.contains_key(&candidate) {
                    let key = (tree.oid.clone(), candidate.clone());
                    if let Some(c) = self.tsconfigs.get(&key) {
                        return Ok(Arc::clone(c));
                    }
                    let c = Arc::new(self.load_tsconfig(repo, tree, graph, &candidate, 0)?);
                    self.tsconfigs.insert(key, Arc::clone(&c));
                    return Ok(c);
                }
            }
            match dir.rsplit_once('/') {
                Some((up, _)) => dir = up.to_string(),
                None if !dir.is_empty() => dir.clear(),
                None => return Ok(Arc::new(TsConfig::default())),
            }
        }
    }

    fn load_tsconfig(&mut self, repo: &Repo, tree: &Tree, graph: &Graph, path: &str, depth: u8) -> Result<TsConfig> {
        let Some(oid) = tree.files.get(path) else {
            return Ok(TsConfig::default());
        };
        let text = strip_jsonc(&String::from_utf8_lossy(&repo.blob_in(tree, oid)?));
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            return Ok(TsConfig::default());
        };
        let dir = path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
        let co = &v["compilerOptions"];
        let mut cfg = TsConfig::default();
        if depth < 6 {
            let extends_list: Vec<&str> = match &v["extends"] {
                serde_json::Value::String(s) => vec![s.as_str()],
                serde_json::Value::Array(arr) => arr.iter().filter_map(|x| x.as_str()).collect(),
                _ => vec![],
            };
            for ext_spec in extends_list {
                let target = if ext_spec.starts_with('.') {
                    let mut t = normalize(&format!("{dir}/{ext_spec}")).unwrap_or_default();
                    if !t.ends_with(".json") && !tree.files.contains_key(&t) {
                        t.push_str(".json");
                    }
                    Some(t)
                } else if let Some(pkg) = graph.package_of_specifier(ext_spec) {
                    // Package extends e.g. `"@repo/tsconfig/base.json"`
                    let pkg_root = &graph.projects[pkg].root;
                    let sub = ext_spec.strip_prefix(pkg).unwrap_or("").trim_start_matches('/');
                    let mut t = if sub.is_empty() {
                        if pkg_root.is_empty() { "tsconfig.json".into() } else { format!("{pkg_root}/tsconfig.json") }
                    } else if pkg_root.is_empty() {
                        sub.to_string()
                    } else {
                        format!("{pkg_root}/{sub}")
                    };
                    if !t.ends_with(".json") && !tree.files.contains_key(&t) {
                        t.push_str(".json");
                    }
                    Some(t)
                } else {
                    None
                };
                if let Some(t) = target {
                    let parent_cfg = self.load_tsconfig(repo, tree, graph, &t, depth + 1)?;
                    if parent_cfg.base.is_some() {
                        cfg.base = parent_cfg.base;
                    }
                    if !parent_cfg.paths.is_empty() {
                        cfg.paths = parent_cfg.paths;
                    }
                }
            }
        }
        let expand_dir = |s: &str| -> String {
            if s.contains("${configDir}") {
                s.replace("${configDir}", if dir.is_empty() { "." } else { dir })
            } else if dir.is_empty() {
                s.to_string()
            } else {
                format!("{dir}/{s}")
            }
        };
        let base_url = co["baseUrl"].as_str().and_then(|b| normalize(&expand_dir(b)));
        if base_url.is_some() {
            cfg.base = base_url.clone();
        }
        if let Some(paths) = co["paths"].as_object() {
            let anchor = base_url.or_else(|| cfg.base.clone()).unwrap_or_else(|| dir.to_string());
            let mut merged: BTreeMap<(String, String), Vec<String>> =
                cfg.paths.into_iter().map(|(pre, suf, t)| ((pre, suf), t)).collect();
            for (pattern, targets) in paths {
                let (pre, suf) = pattern.split_once('*').unwrap_or((pattern.as_str(), "\u{0}"));
                let resolved_targets: Vec<String> = targets
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|t| t.as_str())
                            .filter_map(|t| {
                                if t.contains("${configDir}") {
                                    normalize(&t.replace("${configDir}", if dir.is_empty() { "." } else { dir }))
                                } else if anchor.is_empty() {
                                    normalize(t)
                                } else {
                                    normalize(&format!("{anchor}/{t}"))
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                merged.insert((pre.to_string(), suf.to_string()), resolved_targets);
            }
            cfg.paths = merged.into_iter().map(|((pre, suf), t)| (pre, suf, t)).collect();
        }
        Ok(cfg)
    }

    /// Resolve a repo-relative path stem against `tree.files` using a single reusable
    /// scratch buffer (avoids up to 23 heap allocations per import).
    fn file_candidate(tree: &Tree, p: &str, buf: &mut String) -> Option<String> {
        if tree.files.contains_key(p) {
            return Some(p.to_string());
        }
        for e in RESOLVE_EXT {
            buf.clear();
            buf.push_str(p);
            buf.push('.');
            buf.push_str(e);
            if tree.files.contains_key(buf.as_str()) {
                return Some(buf.clone());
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
                buf.clear();
                buf.push_str(stem);
                buf.push('.');
                buf.push_str(s);
                if tree.files.contains_key(buf.as_str()) {
                    return Some(buf.clone());
                }
            }
        }
        for e in RESOLVE_EXT {
            buf.clear();
            buf.push_str(p);
            buf.push_str("/index.");
            buf.push_str(e);
            if tree.files.contains_key(buf.as_str()) {
                return Some(buf.clone());
            }
        }
        None
    }

    /// Resolve Node `package.json#imports` (`#subpath`) from the nearest enclosing `package.json`.
    fn resolve_pkg_subpath_import(
        &mut self,
        repo: &Repo,
        tree: &Tree,
        file: &str,
        spec: &str,
        buf: &mut String,
    ) -> Result<std::result::Result<Option<String>, ()>> {
        let mut dir = file.rsplit_once('/').map(|(d, _)| d).unwrap_or("").to_string();
        loop {
            let pkg_path = if dir.is_empty() { "package.json".to_string() } else { format!("{dir}/package.json") };
            if let Some(v) = self.load_pkg_json(repo, tree, &pkg_path)? {
                if let Some(imports) = v.get("imports").and_then(|x| x.as_object()) {
                    if let Some(target) = match_export_map(imports, spec) {
                        if let Some(rel) = target.strip_prefix("./").or_else(|| target.strip_prefix('.')) {
                            let full = if dir.is_empty() {
                                normalize(rel)
                            } else {
                                normalize(&format!("{dir}/{rel}"))
                            };
                            if let Some(f) = full.and_then(|p| Self::file_candidate(tree, &p, buf)) {
                                return Ok(Ok(Some(f)));
                            }
                            return Ok(Err(()));
                        }
                        // Mapped to an external package name.
                        return Ok(Ok(None));
                    }
                }
                // Found enclosing package.json without matching `#imports`: fail open!
                return Ok(Err(()));
            }
            match dir.rsplit_once('/') {
                Some((up, _)) => dir = up.to_string(),
                None if !dir.is_empty() => dir.clear(),
                None => return Ok(Err(())),
            }
        }
    }

    /// Try to resolve a workspace package import (`@org/ui/button`) through its
    /// `package.json#exports` to an exact source file in `tree.files`. Returns
    /// `None` if no source file exists (caller falls back to coarse `pkg:<name>`).
    fn resolve_workspace_export(
        &mut self,
        repo: &Repo,
        tree: &Tree,
        pkg_root: &str,
        subpath: &str,
        buf: &mut String,
    ) -> Result<Option<String>> {
        let pkg_path = if pkg_root.is_empty() { "package.json".to_string() } else { format!("{pkg_root}/package.json") };
        let Some(v) = self.load_pkg_json(repo, tree, &pkg_path)? else {
            return Ok(None);
        };
        let key = if subpath.is_empty() { ".".to_string() } else { format!("./{subpath}") };
        let candidate_target = if let Some(exports) = v.get("exports") {
            match exports {
                serde_json::Value::String(s) if key == "." => Some(s.clone()),
                serde_json::Value::Object(map) => {
                    if map.keys().any(|k| k.starts_with('.')) {
                        match_export_map(map, &key)
                    } else if key == "." {
                        extract_condition_target(exports)
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else if key == "." {
            v.get("source")
                .or_else(|| v.get("module"))
                .or_else(|| v.get("main"))
                .and_then(|x| x.as_str())
                .map(str::to_string)
        } else {
            None
        };
        if let Some(t) = candidate_target {
            let rel = t.trim_start_matches("./");
            let joined = if pkg_root.is_empty() { rel.to_string() } else { format!("{pkg_root}/{rel}") };
            if let Some(norm) = normalize(&joined) {
                if let Some(hit) = Self::file_candidate(tree, &norm, buf) {
                    return Ok(Some(hit));
                }
            }
        }
        Ok(None)
    }

    /// Some(node) when resolved, None when external, Err(()) when it should
    /// have resolved inside the repo and did not.
    #[allow(clippy::too_many_arguments)]
    fn resolve_ts(
        &mut self,
        repo: &Repo,
        tree: &Tree,
        graph: &Graph,
        opts: &MapOptions,
        file: &str,
        spec: &str,
        tsconfig: &TsConfig,
        buf: &mut String,
        generated_fallbacks: &mut Vec<(String, String)>,
    ) -> Result<std::result::Result<Option<String>, ()>> {
        // Handle Node subpath `#imports` BEFORE stripping `#` query/fragment.
        if spec.starts_with('#') {
            return self.resolve_pkg_subpath_import(repo, tree, file, spec, buf);
        }
        let spec = spec.split(['?', '#']).next().unwrap_or(spec);
        if spec.starts_with('.') {
            let dir = file.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
            let root = graph.owner(file).and_then(|o| graph.projects.get(o)).map(|p| p.root.as_str()).unwrap_or("");
            let candidates: Vec<String> = [dir, root]
                .iter()
                .filter_map(|d| {
                    if d.is_empty() {
                        normalize(spec)
                    } else {
                        normalize(&format!("{d}/{spec}"))
                    }
                })
                .collect();
            for p in &candidates {
                if let Some(hit) = Self::file_candidate(tree, p, buf) {
                    return Ok(Ok(Some(hit)));
                }
            }
            for p in &candidates {
                if opts.generated_sources.iter().any(|(out, _)| out.is_match(p.as_str())) {
                    return Ok(Ok(Some(format!("gen:{p}"))));
                }
                if opts.generated.as_ref().is_some_and(|g| g.is_match(p.as_str())) {
                    if let Some(owner) = graph.owner(p) {
                        generated_fallbacks.push((file.to_string(), p.clone()));
                        return Ok(Ok(Some(format!("pkg:{owner}"))));
                    }
                }
            }
            return Ok(Err(()));
        }
        if spec.starts_with("node:") || spec.starts_with("bun:") || spec.starts_with("http://") || spec.starts_with("https://") || spec.starts_with("data:") {
            return Ok(Ok(None));
        }
        for (pre, suf, targets) in &tsconfig.paths {
            let matched = if suf == "\u{0}" {
                (spec == pre).then_some("")
            } else if spec.len() >= pre.len() + suf.len() && spec.starts_with(pre.as_str()) && spec.ends_with(suf.as_str()) {
                Some(&spec[pre.len()..spec.len() - suf.len()])
            } else {
                None
            };
            let Some(star) = matched else { continue };
            for t in targets {
                if let Some(hit) = Self::file_candidate(tree, &t.replace('*', star), buf) {
                    return Ok(Ok(Some(hit)));
                }
            }
            // A catch-all `*` pattern also matches real npm packages.
            if !pre.is_empty() && graph.package_of_specifier(spec).is_none() {
                return Ok(Err(()));
            }
        }
        if let Some(pkg) = graph.package_of_specifier(spec) {
            let pkg_root = graph.projects[pkg].root.clone();
            let sub = spec.strip_prefix(pkg).unwrap_or("").trim_start_matches('/');
            // Prefer exact source resolution through `package.json#exports` when
            // `symbol_map` is enabled (preserves conservative `pkg:<name>` default
            // when `unaffectedBy` or built artifacts apply).
            if opts.symbol_map {
                if let Some(hit) = self.resolve_workspace_export(repo, tree, &pkg_root, sub, buf)? {
                    return Ok(Ok(Some(hit)));
                }
            }
            return Ok(Ok(Some(format!("pkg:{pkg}"))));
        }
        if let Some(base) = &tsconfig.base {
            let joined = if base.is_empty() { spec.to_string() } else { format!("{base}/{spec}") };
            if let Some(hit) = Self::file_candidate(tree, &joined, buf) {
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
            let ns_prefix = if root.is_empty() {
                format!("{top}/")
            } else {
                format!("{root}/{top}/")
            };
            let is_local = top.is_empty()
                || Self::py_module(tree, root, top).is_some()
                || tree.files.range(ns_prefix.clone()..).next().is_some_and(|(k, _)| k.starts_with(&ns_prefix));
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

    /// A declared reader gets edges to every file matched by ALL matching `reads`
    /// rules (union, not first-only). An undeclared reader is recorded for fail-open.
    fn declare_reads(tree: &Tree, opts: &MapOptions, file: &str, reads: bool, deps: &mut BTreeSet<String>, m: &mut TestMap) {
        let mut matched_any = false;
        for (who, targets) in &opts.reads {
            if who.is_match(file) {
                matched_any = true;
                for p in tree.files.keys().filter(|p| targets.is_match(p.as_str()) && p.as_str() != file) {
                    deps.insert(format!("read:{p}"));
                    m.read.insert(p.clone());
                }
            }
        }
        if !matched_any && reads {
            m.undeclared_reads.push(file.to_string());
        }
    }

    /// Apply ALL matching `dynamicImports` rules for a file (union, not first-only).
    fn declare_dynamic(tree: &Tree, opts: &MapOptions, file: &str, deps: &mut BTreeSet<String>, m: &mut TestMap) {
        let mut matched_any = false;
        for (who, targets) in &opts.dynamic {
            if who.is_match(file) {
                matched_any = true;
                deps.extend(tree.files.keys().filter(|p| targets.is_match(p.as_str())).cloned());
            }
        }
        if !matched_any {
            m.dynamic.push(file.to_string());
        }
    }

    /// `gen:<output>` -> the files the output is built from. A listed pattern
    /// that matches nothing (or an empty source list) fails open to the owning project.
    fn expand_generated(tree: &Tree, graph: &Graph, opts: &MapOptions, file: &str, d: String, m: &mut TestMap) -> Vec<String> {
        let Some(out) = d.strip_prefix("gen:") else { return vec![d] };
        let fail_open = |m: &mut TestMap| match graph.owner(out) {
            Some(o) => vec![format!("pkg:{o}")],
            None => {
                m.unresolved.push(format!("{file} -> {out}"));
                Vec::new()
            }
        };
        let mut files = Vec::new();
        for (_, sources) in opts.generated_sources.iter().filter(|(who, _)| who.is_match(out)) {
            if sources.is_empty() {
                return fail_open(m);
            }
            for src in sources {
                let hits: Vec<String> = tree.files.keys().filter(|p| src.is_match(p.as_str())).cloned().collect();
                if hits.is_empty() {
                    return fail_open(m);
                }
                files.extend(hits);
            }
        }
        if files.is_empty() {
            return fail_open(m);
        }
        files
    }

    /// Walk imports from `entrypoints` and return everything they reach.
    pub fn map(&mut self, repo: &Repo, tree: &Tree, graph: &Graph, opts: &MapOptions, entrypoints: &[String]) -> Result<TestMap> {
        let mut m = TestMap::default();
        let mut stack: Vec<String> = entrypoints.to_vec();
        let mut buf = String::with_capacity(128);
        // Track requested symbols per barrel file when `opts.symbol_map` is enabled.
        let mut barrel_requests: HashMap<String, Option<BTreeSet<String>>> = HashMap::new();

        while let Some(file) = stack.pop() {
            if !m.files.insert(file.clone()) {
                continue;
            }
            let Some(oid) = tree.files.get(&file) else {
                continue;
            };
            let mut deps: BTreeSet<String> = BTreeSet::new();
            let file_ext = ext(&file);
            if file_ext == "py" {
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
                let parsed = self.parse(repo, tree, &file, oid)?;
                // Include roots of the file's owning project AND all its transitive
                // workspace dependencies so cross-package Python monorepo imports resolve!
                let mut roots: Vec<String> = Vec::new();
                let mut seen_roots: BTreeSet<String> = BTreeSet::new();
                let mut push_root = |r: String| {
                    if seen_roots.insert(r.clone()) {
                        roots.push(r);
                    }
                };
                if let Some(owner_name) = graph.owner(&file) {
                    for proj_name in graph.closure(owner_name) {
                        if let Some(p) = graph.projects.get(&proj_name) {
                            for pr in &p.python_roots {
                                push_root(pr.clone());
                            }
                            push_root(p.root.clone());
                            if p.root.is_empty() {
                                push_root("src".to_string());
                            } else {
                                push_root(format!("{}/src", p.root));
                            }
                        }
                    }
                }
                push_root(String::new());
                for (module, names) in &parsed.py {
                    match Self::resolve_py(tree, &roots, &file, module, names) {
                        Ok(files) => deps.extend(files),
                        Err(()) => m.unresolved.push(format!("{file} -> {module}")),
                    }
                }
                if parsed.dynamic {
                    Self::declare_dynamic(tree, opts, &file, &mut deps, &mut m);
                }
                Self::declare_reads(tree, opts, &file, parsed.reads, &mut deps, &mut m);
            } else if file_ext == "go" {
                let parsed = self.parse(repo, tree, &file, oid)?;
                // Go files in the same directory share one package.
                let dir = file.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
                let prefix = if dir.is_empty() { String::new() } else { format!("{dir}/") };
                for p in tree.files.range(prefix.clone()..).take_while(|(k, _)| k.starts_with(&prefix)).map(|(k, _)| k) {
                    let rest = &p[prefix.len()..];
                    if !rest.contains('/') && rest.ends_with(".go") && !rest.ends_with("_test.go") && p != &file {
                        deps.insert(p.clone());
                    }
                }
                for imp in &parsed.go_imports {
                    for (mod_path, proj_name) in &graph.go_modules {
                        if imp == mod_path || imp.starts_with(&format!("{mod_path}/")) {
                            let sub = imp.strip_prefix(mod_path).unwrap_or("").trim_start_matches('/');
                            let pkg_root = &graph.projects[proj_name].root;
                            let target_dir = match (pkg_root.is_empty(), sub.is_empty()) {
                                (true, true) => String::new(),
                                (true, false) => sub.to_string(),
                                (false, true) => pkg_root.clone(),
                                (false, false) => format!("{pkg_root}/{sub}"),
                            };
                            let tp = if target_dir.is_empty() { String::new() } else { format!("{target_dir}/") };
                            for p in tree.files.range(tp.clone()..).take_while(|(k, _)| k.starts_with(&tp)).map(|(k, _)| k) {
                                let rest = &p[tp.len()..];
                                if !rest.contains('/') && rest.ends_with(".go") && !rest.ends_with("_test.go") {
                                    deps.insert(p.clone());
                                }
                            }
                        }
                    }
                }
                for embed in &parsed.go_embeds {
                    let pat = if dir.is_empty() { embed.clone() } else { format!("{dir}/{embed}") };
                    if let Ok(gs) = crate::config::globset(&[pat.clone(), format!("{pat}/**")]) {
                        for p in tree.files.keys().filter(|p| gs.is_match(p.as_str())) {
                            deps.insert(format!("read:{p}"));
                            m.read.insert(p.clone());
                        }
                    }
                }
            } else if TS_EXT.contains(&file_ext) {
                let parsed = self.parse(repo, tree, &file, oid)?;
                if parsed.is_pure_barrel && !parsed.reexports.is_empty() {
                    m.barrels.insert(file.clone());
                }
                let tsconfig = self.tsconfig(repo, tree, graph, &file)?;

                // Barrel-file symbol pruning (opt-in via `symbol_map: true`):
                // If this file is a pure re-export barrel and every importer requested
                // specific named symbols that exist in `parsed.reexports`, follow only
                // the re-export specs for those symbols (fail open on star/wildcard).
                let pruned_specs: Option<BTreeSet<String>> = if opts.symbol_map && parsed.is_pure_barrel && !parsed.reexports.is_empty() {
                    match barrel_requests.get(&file) {
                        Some(Some(req_names)) if !req_names.is_empty() && req_names.iter().all(|n| parsed.reexports.contains_key(n)) => {
                            let mut subset = BTreeSet::new();
                            for name in req_names {
                                if let Some((spec, _)) = parsed.reexports.get(name) {
                                    subset.insert(spec.clone());
                                }
                            }
                            Some(subset)
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                let all_specs: Vec<&str> = match &pruned_specs {
                    Some(sub) => sub.iter().map(String::as_str).collect(),
                    None => parsed.specs.iter().chain(&parsed.type_specs).map(String::as_str).collect(),
                };
                for spec in all_specs {
                    match self.resolve_ts(repo, tree, graph, opts, &file, spec, &tsconfig, &mut buf, &mut m.generated_fallbacks)? {
                        Ok(Some(node)) => {
                            if opts.symbol_map && !node.starts_with("pkg:") {
                                // Record which named symbols `file` imported from `node`.
                                let names_for_spec: Vec<&String> = parsed
                                    .named_imports
                                    .iter()
                                    .filter(|(s, _)| s == spec)
                                    .flat_map(|(_, ns)| ns.iter())
                                    .collect();
                                let entry = barrel_requests.entry(node.clone()).or_insert_with(|| Some(BTreeSet::new()));
                                if names_for_spec.is_empty() {
                                    *entry = None; // Star/default/unknown import: disable pruning for `node`
                                } else if let Some(set) = entry {
                                    set.extend(names_for_spec.into_iter().cloned());
                                }
                            }
                            deps.insert(node);
                        }
                        Ok(None) => {}
                        Err(()) => m.unresolved.push(format!("{file} -> {spec}")),
                    }
                }
                if parsed.dynamic {
                    Self::declare_dynamic(tree, opts, &file, &mut deps, &mut m);
                }
                Self::declare_reads(tree, opts, &file, parsed.reads, &mut deps, &mut m);
            }
            let mut edges = BTreeSet::new();
            let deps: BTreeSet<String> = deps.into_iter().flat_map(|d| Self::expand_generated(tree, graph, opts, &file, d, &mut m)).collect();
            for d in deps {
                if let Some(pkg) = d.strip_prefix("pkg:") {
                    m.packages.insert(pkg.to_string());
                    edges.insert(d);
                } else if let Some(path) = d.strip_prefix("read:") {
                    edges.insert(path.to_string());
                } else {
                    if !m.files.contains(&d) {
                        stack.push(d.clone());
                    }
                    edges.insert(d);
                }
            }
            m.edges.insert(file, edges);
        }
        Ok(m)
    }
}

/// Match a subpath key against a `package.json` `"exports"` or `"imports"` map,
/// supporting exact keys and single-`*` wildcard patterns.
fn match_export_map(map: &serde_json::Map<String, serde_json::Value>, key: &str) -> Option<String> {
    if let Some(v) = map.get(key) {
        return extract_condition_target(v);
    }
    let mut best: Option<(usize, String)> = None;
    for (pat, v) in map {
        let Some((pre, suf)) = pat.split_once('*') else { continue };
        if key.len() >= pre.len() + suf.len() && key.starts_with(pre) && key.ends_with(suf) {
            let star = &key[pre.len()..key.len() - suf.len()];
            if let Some(t) = extract_condition_target(v) {
                let score = pre.len() + suf.len();
                if best.as_ref().is_none_or(|(b, _)| score > *b) {
                    best = Some((score, t.replace('*', star)));
                }
            }
        }
    }
    best.map(|(_, t)| t)
}

fn extract_condition_target(v: &serde_json::Value) -> Option<String> {
    match v {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Array(arr) => arr.iter().find_map(extract_condition_target),
        serde_json::Value::Object(o) => {
            for cond in ["source", "import", "types", "bun", "node", "default", "require"] {
                if let Some(val) = o.get(cond) {
                    if let Some(s) = extract_condition_target(val) {
                        return Some(s);
                    }
                }
            }
            o.values().find_map(extract_condition_target)
        }
        _ => None,
    }
}

// ===========================================================================
// Single-Pass Pure-Rust TS/JS Lexer & Parser
// ===========================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum JsTok {
    Ident(String),
    Str(String),
    TemplateHead(String),
    TemplateNoSub(String),
    Punct(char),
    Other(String),
}

/// Single-pass JS/TS tokenizer handling:
/// - `//` and `/* ... */` comments
/// - `'...'` and `"..."` strings with escape sequences
/// - nested template literals `` `...${...}...` ``
/// - JS regex literals `/.../` disambiguated from division `/` via previous-token context
fn lex_ts(src: &str) -> Vec<JsTok> {
    let b = src.as_bytes();
    let n = b.len();
    let mut i = 0;
    let mut out = Vec::with_capacity(n / 8);
    let mut regex_allowed = true;
    // Track brace nesting inside `${ ... }` template interpolations.
    let mut tpl_braces: Vec<usize> = Vec::new();

    while i < n {
        let c = b[i];
        // Whitespace
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment
        if c == b'/' && i + 1 < n && b[i + 1] == b'/' {
            i += 2;
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment
        if c == b'/' && i + 1 < n && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(n);
            continue;
        }
        // Regex literal when preceded by an operator/keyword/opener
        if c == b'/' && regex_allowed {
            let start = i;
            i += 1;
            let mut in_class = false;
            while i < n && b[i] != b'\n' {
                if b[i] == b'\\' {
                    i = (i + 2).min(n);
                    continue;
                }
                if b[i] == b'[' {
                    in_class = true;
                } else if b[i] == b']' {
                    in_class = false;
                } else if b[i] == b'/' && !in_class {
                    i += 1;
                    while i < n && b[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    break;
                }
                i += 1;
            }
            out.push(JsTok::Other(src[start..i].to_string()));
            regex_allowed = false;
            continue;
        }
        // String literal
        if c == b'\'' || c == b'"' {
            let q = c;
            i += 1;
            let mut s = String::new();
            while i < n && b[i] != q && b[i] != b'\n' {
                if b[i] == b'\\' && i + 1 < n {
                    i += 1;
                    s.push(b[i] as char);
                    i += 1;
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if i < n && b[i] == q {
                i += 1;
            }
            out.push(JsTok::Str(s));
            regex_allowed = false;
            continue;
        }
        // Template literal start
        if c == b'`' {
            i += 1;
            let mut s = String::new();
            let mut has_sub = false;
            while i < n {
                if b[i] == b'\\' && i + 1 < n {
                    i += 1;
                    s.push(b[i] as char);
                    i += 1;
                } else if b[i] == b'$' && i + 1 < n && b[i + 1] == b'{' {
                    has_sub = true;
                    i += 2;
                    tpl_braces.push(0);
                    break;
                } else if b[i] == b'`' {
                    i += 1;
                    break;
                } else {
                    let ch = src[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            if has_sub {
                out.push(JsTok::TemplateHead(s));
                regex_allowed = true;
            } else {
                out.push(JsTok::TemplateNoSub(s));
                regex_allowed = false;
            }
            continue;
        }
        // Closing `}` might resume an enclosing template literal
        if c == b'}' {
            if let Some(depth) = tpl_braces.last_mut() {
                if *depth == 0 {
                    tpl_braces.pop();
                    let start = i;
                    i += 1;
                    // Continue scanning the rest of the template literal
                    while i < n {
                        if b[i] == b'\\' && i + 1 < n {
                            i += 2;
                        } else if b[i] == b'$' && i + 1 < n && b[i + 1] == b'{' {
                            i += 2;
                            tpl_braces.push(0);
                            break;
                        } else if b[i] == b'`' {
                            i += 1;
                            break;
                        } else {
                            i += 1;
                        }
                    }
                    out.push(JsTok::Other(src[start..i].to_string()));
                    regex_allowed = false;
                    continue;
                } else {
                    *depth -= 1;
                }
            }
            out.push(JsTok::Punct('}'));
            i += 1;
            regex_allowed = true;
            continue;
        }
        if c == b'{' {
            if let Some(depth) = tpl_braces.last_mut() {
                *depth += 1;
            }
            out.push(JsTok::Punct('{'));
            i += 1;
            regex_allowed = true;
            continue;
        }
        // Identifier / keyword
        if c.is_ascii_alphabetic() || c == b'_' || c == b'$' {
            let start = i;
            i += 1;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'$') {
                i += 1;
            }
            let word = &src[start..i];
            regex_allowed = matches!(
                word,
                "return" | "throw" | "case" | "default" | "in" | "of" | "instanceof" | "typeof" | "void" | "delete" | "new" | "else" | "do" | "yield" | "await"
            );
            out.push(JsTok::Ident(word.to_string()));
            continue;
        }
        // Number
        if c.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.') {
                i += 1;
            }
            out.push(JsTok::Other(src[start..i].to_string()));
            regex_allowed = false;
            continue;
        }
        // Punctuation
        let ch = c as char;
        i += 1;
        out.push(JsTok::Punct(ch));
        regex_allowed = !matches!(ch, ')' | ']');
    }
    out
}

fn compute_semantic_hash_js(toks: &[JsTok]) -> String {
    let mut h = Sha256::new();
    h.update(b"sem-js-v1\0");
    for t in toks {
        match t {
            JsTok::Ident(s) => {
                h.update(b"I:");
                h.update(s.as_bytes());
                h.update(b"\0");
            }
            JsTok::Str(s) => {
                h.update(b"S:");
                h.update(s.as_bytes());
                h.update(b"\0");
            }
            JsTok::TemplateHead(s) => {
                h.update(b"TH:");
                h.update(s.as_bytes());
                h.update(b"\0");
            }
            JsTok::TemplateNoSub(s) => {
                h.update(b"TN:");
                h.update(s.as_bytes());
                h.update(b"\0");
            }
            JsTok::Punct(c) => {
                h.update(b"P:");
                h.update([*c as u8]);
                h.update(b"\0");
            }
            JsTok::Other(s) => {
                h.update(b"O:");
                h.update(s.as_bytes());
                h.update(b"\0");
            }
        }
    }
    format!("{:x}", h.finalize())
}

fn parse_ts(src: &str) -> Parsed {
    let toks = lex_ts(src);
    let mut p = Parsed::default();
    p.semantic_hash = compute_semantic_hash_js(&toks);

    let mut specs: BTreeSet<String> = BTreeSet::new();
    let mut type_specs: BTreeSet<String> = BTreeSet::new();

    // Pre-scan `const NAME = "literal"` and detect non-createRequire local `function require(...)`
    let mut consts: HashMap<String, String> = HashMap::new();
    let mut has_non_module_local_require = false;
    let n = toks.len();
    for i in 0..n {
        if let JsTok::Ident(kw) = &toks[i] {
            if kw == "const" && i + 3 < n {
                if let (JsTok::Ident(name), JsTok::Punct('='), JsTok::Str(val)) = (&toks[i + 1], &toks[i + 2], &toks[i + 3]) {
                    consts.insert(name.clone(), val.clone());
                }
            }
            if kw == "function" && i + 2 < n {
                if let (JsTok::Ident(name), JsTok::Punct('(')) = (&toks[i + 1], &toks[i + 2]) {
                    if name == "require" {
                        has_non_module_local_require = true;
                    }
                }
            }
            if matches!(kw.as_str(), "const" | "let" | "var") && i + 3 < n {
                if let (JsTok::Ident(name), JsTok::Punct('=')) = (&toks[i + 1], &toks[i + 2]) {
                    if name == "require" {
                        // `const require = createRequire(...)` is REAL Node module loading — do NOT suppress dynamic require!
                        let is_create_req = matches!(&toks[i + 3], JsTok::Ident(rhs) if rhs == "createRequire")
                            || (i + 5 < n && matches!(&toks[i + 5], JsTok::Ident(rhs) if rhs == "createRequire"));
                        if !is_create_req {
                            has_non_module_local_require = true;
                        }
                    }
                }
            }
        }
    }

    let mut pure_barrel = true;
    let mut i = 0;
    while i < n {
        let prev_is_dot = i > 0 && toks[i - 1] == JsTok::Punct('.');
        match &toks[i] {
            JsTok::Ident(w) if w == "import" && !prev_is_dot => {
                // `import.meta.glob` / `import.meta.resolve`
                if i + 4 < n
                    && toks[i + 1] == JsTok::Punct('.')
                    && matches!(&toks[i + 2], JsTok::Ident(m) if m == "meta")
                    && toks[i + 3] == JsTok::Punct('.')
                {
                    if let JsTok::Ident(prop) = &toks[i + 4] {
                        if prop == "glob" {
                            p.reads = true;
                            pure_barrel = false;
                        } else if prop == "resolve" {
                            // Check if static string or dynamic
                            if i + 6 < n && toks[i + 5] == JsTok::Punct('(') {
                                if let JsTok::Str(s) = &toks[i + 6] {
                                    if i + 7 < n && matches!(toks[i + 7], JsTok::Punct(')') | JsTok::Punct(',')) {
                                        specs.insert(s.clone());
                                    } else {
                                        p.dynamic = true;
                                    }
                                } else {
                                    p.dynamic = true;
                                }
                            }
                            pure_barrel = false;
                        }
                    }
                    i += 5;
                    continue;
                }
                // Dynamic `import(...)`
                if i + 1 < n && toks[i + 1] == JsTok::Punct('(') {
                    pure_barrel = false;
                    parse_call_arg(&toks, i + 2, &consts, &mut specs, &mut p.dynamic);
                    i += 2;
                    continue;
                }
                // Side-effect `import "spec"`
                if i + 1 < n {
                    if let JsTok::Str(s) | JsTok::TemplateNoSub(s) = &toks[i + 1] {
                        pure_barrel = false;
                        specs.insert(s.clone());
                        p.named_imports.push((s.clone(), vec![]));
                        i += 2;
                        continue;
                    }
                }
                // Static `import [type] ... from "spec"`
                pure_barrel = false;
                let mut j = i + 1;
                let mut is_type = false;
                if j < n && matches!(&toks[j], JsTok::Ident(t) if t == "type") {
                    if j + 1 < n && !matches!(&toks[j + 1], JsTok::Ident(f) if f == "from") && toks[j + 1] != JsTok::Punct(',') {
                        is_type = true;
                        j += 1;
                    }
                }
                let mut imported_names: Vec<String> = Vec::new();
                let mut only_named = true;
                let mut in_braces = false;
                let mut expect_alias = false;
                while j < n {
                    match &toks[j] {
                        JsTok::Ident(f) if f == "from" && !in_braces => {
                            if j + 1 < n {
                                if let JsTok::Str(s) | JsTok::TemplateNoSub(s) = &toks[j + 1] {
                                    if is_type {
                                        type_specs.insert(s.clone());
                                    } else {
                                        specs.insert(s.clone());
                                    }
                                    p.named_imports.push((s.clone(), if only_named { imported_names } else { vec![] }));
                                }
                            }
                            i = j + 2;
                            break;
                        }
                        JsTok::Punct('{') => {
                            in_braces = true;
                            j += 1;
                        }
                        JsTok::Punct('}') => {
                            in_braces = false;
                            expect_alias = false;
                            j += 1;
                        }
                        JsTok::Punct('*') => {
                            only_named = false;
                            j += 1;
                        }
                        JsTok::Punct(';') => {
                            i = j + 1;
                            break;
                        }
                        JsTok::Ident(id) => {
                            if in_braces {
                                if id == "as" {
                                    expect_alias = true;
                                } else if id == "type" && !expect_alias {
                                    // `import { type Foo }`
                                } else if expect_alias {
                                    expect_alias = false;
                                } else {
                                    imported_names.push(id.clone());
                                }
                            } else {
                                // Default import `import Foo from ...`
                                only_named = false;
                            }
                            j += 1;
                        }
                        _ => j += 1,
                    }
                }
                if j >= n {
                    break;
                }
                continue;
            }
            JsTok::Ident(w) if w == "export" && !prev_is_dot => {
                // `export [type] { a, b as c } from "spec"` or `export * from "spec"`
                let mut j = i + 1;
                let mut is_type = false;
                if j < n && matches!(&toks[j], JsTok::Ident(t) if t == "type") {
                    is_type = true;
                    j += 1;
                }
                if j < n && (toks[j] == JsTok::Punct('{') || toks[j] == JsTok::Punct('*')) {
                    let is_star = toks[j] == JsTok::Punct('*');
                    let mut pairs: Vec<(String, String)> = Vec::new();
                    let mut in_braces = toks[j] == JsTok::Punct('{');
                    let mut cur_orig: Option<String> = None;
                    let mut saw_as = false;
                    j += 1;
                    let mut found_from = false;
                    while j < n {
                        match &toks[j] {
                            JsTok::Ident(f) if f == "from" && !in_braces => {
                                if j + 1 < n {
                                    if let JsTok::Str(s) | JsTok::TemplateNoSub(s) = &toks[j + 1] {
                                        found_from = true;
                                        if is_type {
                                            type_specs.insert(s.clone());
                                        } else {
                                            specs.insert(s.clone());
                                        }
                                        if is_star {
                                            // `export * from ...` cannot be pruned unless we know all exports of target
                                            pure_barrel = false;
                                        } else {
                                            for (exported, orig) in pairs {
                                                p.reexports.insert(exported, (s.clone(), orig));
                                            }
                                        }
                                    }
                                }
                                i = j + 2;
                                break;
                            }
                            JsTok::Punct('}') => {
                                if let Some(orig) = cur_orig.take() {
                                    pairs.push((orig.clone(), orig));
                                }
                                in_braces = false;
                                saw_as = false;
                                j += 1;
                            }
                            JsTok::Punct(',') if in_braces => {
                                if let Some(orig) = cur_orig.take() {
                                    pairs.push((orig.clone(), orig));
                                }
                                saw_as = false;
                                j += 1;
                            }
                            JsTok::Ident(id) if in_braces => {
                                if id == "as" {
                                    saw_as = true;
                                } else if id == "type" && cur_orig.is_none() {
                                    // `export { type Foo }`
                                } else if saw_as {
                                    if let Some(orig) = cur_orig.take() {
                                        pairs.push((id.clone(), orig));
                                    }
                                    saw_as = false;
                                } else {
                                    cur_orig = Some(id.clone());
                                }
                                j += 1;
                            }
                            JsTok::Punct(';') => {
                                i = j + 1;
                                break;
                            }
                            _ => j += 1,
                        }
                    }
                    if !found_from {
                        pure_barrel = false;
                    }
                    if j >= n {
                        break;
                    }
                    continue;
                } else {
                    pure_barrel = false;
                    i += 1;
                    continue;
                }
            }
            JsTok::Ident(w) if w == "require" && !prev_is_dot => {
                pure_barrel = false;
                if i + 2 < n && toks[i + 1] == JsTok::Punct('.') {
                    if let JsTok::Ident(m) = &toks[i + 2] {
                        if m == "resolve" && i + 3 < n && toks[i + 3] == JsTok::Punct('(') {
                            parse_call_arg(&toks, i + 4, &consts, &mut specs, &mut p.dynamic);
                            i += 4;
                            continue;
                        } else if m == "context" {
                            p.dynamic = true;
                            i += 3;
                            continue;
                        }
                    }
                }
                if i + 1 < n && toks[i + 1] == JsTok::Punct('(') && !has_non_module_local_require {
                    // Ignore TypeScript interface/type method declarations like `require(cond: boolean): void`
                    let is_ts_decl = i + 3 < n && matches!(&toks[i + 2], JsTok::Ident(_)) && toks[i + 3] == JsTok::Punct(':');
                    if !is_ts_decl {
                        parse_call_arg(&toks, i + 2, &consts, &mut specs, &mut p.dynamic);
                    }
                    i += 2;
                    continue;
                }
                i += 1;
            }
            // Mock / test-runner loaders: `jest.mock`, `vi.mock`, `mock.module`, etc.
            JsTok::Ident(obj) if matches!(obj.as_str(), "jest" | "vi" | "mock") && !prev_is_dot => {
                pure_barrel = false;
                if i + 3 < n && toks[i + 1] == JsTok::Punct('.') && toks[i + 3] == JsTok::Punct('(') {
                    if let JsTok::Ident(m) = &toks[i + 2] {
                        if matches!(m.as_str(), "mock" | "doMock" | "requireActual" | "importActual" | "module") {
                            let mut dummy_dyn = false;
                            parse_call_arg(&toks, i + 4, &consts, &mut specs, &mut dummy_dyn);
                            i += 4;
                            continue;
                        }
                    }
                }
                i += 1;
            }
            // Runtime filesystem/process read signals: `Bun.file/Glob/spawn/spawnSync`, `new Glob(`, `process.cwd(`
            JsTok::Ident(obj) if obj == "Bun" && !prev_is_dot => {
                pure_barrel = false;
                if i + 2 < n && toks[i + 1] == JsTok::Punct('.') {
                    if let JsTok::Ident(m) = &toks[i + 2] {
                        if matches!(m.as_str(), "file" | "Glob" | "spawn" | "spawnSync") {
                            p.reads = true;
                        }
                    }
                }
                i += 1;
            }
            JsTok::Ident(obj) if obj == "new" && !prev_is_dot => {
                pure_barrel = false;
                if i + 2 < n && matches!(&toks[i + 1], JsTok::Ident(g) if g == "Glob") && toks[i + 2] == JsTok::Punct('(') {
                    p.reads = true;
                }
                i += 1;
            }
            JsTok::Ident(obj) if obj == "process" && !prev_is_dot => {
                pure_barrel = false;
                if i + 3 < n
                    && toks[i + 1] == JsTok::Punct('.')
                    && matches!(&toks[i + 2], JsTok::Ident(m) if m == "cwd")
                    && toks[i + 3] == JsTok::Punct('(')
                {
                    p.reads = true;
                }
                i += 1;
            }
            JsTok::Punct(';') => {
                i += 1;
            }
            _ => {
                pure_barrel = false;
                i += 1;
            }
        }
    }

    // Only RUNTIME specs trigger FS_MODULES (so `import type { Stats } from 'node:fs'` does NOT!)
    if specs.iter().any(|s| FS_MODULES.contains(&s.as_str())) {
        p.reads = true;
    }
    p.is_pure_barrel = pure_barrel && !p.reexports.is_empty();
    p.specs = specs.into_iter().collect();
    p.type_specs = type_specs.into_iter().collect();
    p
}

/// Inspect the argument inside `import(...)` / `require(...)` at token index `arg_idx`.
/// Properly detects concatenated expressions (`import('./dir/' + x)`) as dynamic!
fn parse_call_arg(
    toks: &[JsTok],
    arg_idx: usize,
    consts: &HashMap<String, String>,
    specs: &mut BTreeSet<String>,
    dynamic: &mut bool,
) {
    if arg_idx >= toks.len() {
        return;
    }
    let next_closes = arg_idx + 1 >= toks.len() || matches!(toks[arg_idx + 1], JsTok::Punct(')') | JsTok::Punct(','));
    match &toks[arg_idx] {
        JsTok::Str(s) | JsTok::TemplateNoSub(s) => {
            if next_closes {
                specs.insert(s.clone());
            } else {
                // e.g. `import('./dir/' + name)` -> computed dynamic import!
                *dynamic = true;
            }
        }
        JsTok::TemplateHead(head) => {
            // `import(\`./x?v=${n}\`)` always loads ./x; any other interpolated path is computed.
            match head.split_once('?') {
                Some((path, _)) if !path.is_empty() => {
                    specs.insert(path.to_string());
                }
                _ => *dynamic = true,
            }
        }
        JsTok::Ident(name) => {
            if next_closes {
                if let Some(lit) = consts.get(name) {
                    specs.insert(lit.clone());
                    return;
                }
            }
            *dynamic = true;
        }
        _ => {
            *dynamic = true;
        }
    }
}

// ===========================================================================
// Single-Pass Pure-Rust Python Lexer & Parser
// ===========================================================================

fn strip_python_comments_and_docstrings(src: &str) -> (String, String) {
    // Strip `#` comments, handle triple-quoted strings/docstrings cleanly, and
    // join `\` line continuations. Returns (clean_code_for_imports, semantic_hash).
    let b = src.as_bytes();
    let n = b.len();
    let mut i = 0;
    let mut clean = String::with_capacity(n);
    let mut sem = Sha256::new();
    sem.update(b"sem-py-v1\0");
    let mut line_has_code = false;

    while i < n {
        let c = b[i];
        // Line continuation `\` + newline
        if c == b'\\' && i + 1 < n && (b[i + 1] == b'\n' || (b[i + 1] == b'\r' && i + 2 < n && b[i + 2] == b'\n')) {
            i += if b[i + 1] == b'\r' { 3 } else { 2 };
            clean.push(' ');
            continue;
        }
        // Comment `#`
        if c == b'#' {
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // String prefixes (r, f, b, u, fr, rf, br, rb) followed by quote
        let mut prefix_len = 0;
        if matches!(c, b'r' | b'R' | b'f' | b'F' | b'b' | b'B' | b'u' | b'U') {
            if i + 1 < n && (b[i + 1] == b'\'' || b[i + 1] == b'"') {
                prefix_len = 1;
            } else if i + 2 < n
                && matches!(b[i + 1], b'r' | b'R' | b'f' | b'F' | b'b' | b'B' | b'u' | b'U')
                && (b[i + 2] == b'\'' || b[i + 2] == b'"')
            {
                prefix_len = 2;
            }
        }
        if prefix_len > 0 || c == b'\'' || c == b'"' {
            let start = i;
            let q_pos = i + prefix_len;
            let q = b[q_pos];
            let triple = q_pos + 2 < n && b[q_pos + 1] == q && b[q_pos + 2] == q;
            i = q_pos + if triple { 3 } else { 1 };
            while i < n {
                if b[i] == b'\\' && i + 1 < n {
                    i += 2;
                    continue;
                }
                if triple {
                    if i + 2 < n && b[i] == q && b[i + 1] == q && b[i + 2] == q {
                        i += 3;
                        break;
                    }
                    i += 1;
                } else {
                    if b[i] == q || b[i] == b'\n' {
                        if b[i] == q {
                            i += 1;
                        }
                        break;
                    }
                    i += 1;
                }
            }
            let literal = &src[start..i];
            if triple && !line_has_code {
                // Standalone triple-quoted docstring: omit from both import scan and semantic hash!
                clean.push_str("\"\"");
            } else if triple {
                // Multiline string assigned to a variable: keep semantic hash, blank newlines so fake `from x import y` inside string never matches.
                sem.update(literal.as_bytes());
                sem.update(b"\0");
                clean.push_str("\"\"");
                line_has_code = true;
            } else {
                sem.update(literal.as_bytes());
                sem.update(b"\0");
                clean.push_str(literal);
                line_has_code = true;
            }
            continue;
        }
        if c == b'\n' {
            clean.push('\n');
            line_has_code = false;
            i += 1;
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        clean.push(ch);
        if !ch.is_whitespace() {
            line_has_code = true;
            let mut b4 = [0u8; 4];
            sem.update(ch.encode_utf8(&mut b4).as_bytes());
        }
        i += ch.len_utf8();
    }
    (clean, format!("{:x}", sem.finalize()))
}

fn parse_python(src: &str) -> Parsed {
    let (clean, semantic_hash) = strip_python_comments_and_docstrings(src);
    let mut p = Parsed::default();
    p.semantic_hash = semantic_hash;

    // Join parenthesized `from ... import (\n ...\n)` into logical statements.
    let mut logical_lines: Vec<(usize, String)> = Vec::new();
    let mut cur = String::new();
    let mut cur_indent = 0usize;
    let mut paren_depth = 0i32;
    for raw_line in clean.lines() {
        let trimmed = raw_line.trim();
        if paren_depth == 0 {
            if trimmed.is_empty() {
                continue;
            }
            cur_indent = raw_line.len() - raw_line.trim_start().len();
            cur.clear();
            cur.push_str(trimmed);
        } else {
            cur.push(' ');
            cur.push_str(trimmed);
        }
        for ch in trimmed.chars() {
            match ch {
                '(' | '[' => paren_depth += 1,
                ')' | ']' => paren_depth = (paren_depth - 1).max(0),
                _ => {}
            }
        }
        if paren_depth == 0 && !cur.is_empty() {
            logical_lines.push((cur_indent, cur.clone()));
            cur.clear();
        }
    }
    if !cur.is_empty() {
        logical_lines.push((cur_indent, cur));
    }

    let mut type_checking_indent: Option<usize> = None;
    for (indent, line) in &logical_lines {
        if let Some(tc_ind) = type_checking_indent {
            if *indent <= tc_ind {
                type_checking_indent = None;
            }
        }
        if line.starts_with("if ") && (line.contains("TYPE_CHECKING:") || line.contains("typing.TYPE_CHECKING:")) {
            type_checking_indent = Some(*indent);
            continue;
        }
        // `pytest_plugins = ["pkg.fixtures", ...]`
        if let Some(rhs) = line.strip_prefix("pytest_plugins").map(str::trim).and_then(|s| s.strip_prefix('=')) {
            for lit in extract_py_string_literals(rhs) {
                p.py.push((lit, vec![]));
            }
        }
        // `from <mod> import <names>`
        if let Some(rest) = line.strip_prefix("from ") {
            if let Some((mod_part, imp_part)) = rest.split_once(" import ") {
                let module = mod_part.trim();
                let names: Vec<String> = imp_part
                    .trim()
                    .trim_matches(|c| c == '(' || c == ')')
                    .split(',')
                    .map(|n| n.split_whitespace().next().unwrap_or("").to_string())
                    .filter(|n| !n.is_empty() && n != "*")
                    .collect();
                if !module.is_empty() {
                    p.py.push((module.to_string(), names));
                }
            }
        } else if let Some(rest) = line.strip_prefix("import ") {
            for item in rest.split(',') {
                if let Some(name) = item.split_whitespace().next() {
                    if !name.is_empty() {
                        p.py.push((name.to_string(), vec![]));
                    }
                }
            }
        }

        // `import_module(...)` / `__import__(...)`
        for func in ["import_module(", "__import__("] {
            let mut search = line.as_str();
            while let Some(pos) = search.find(func) {
                let before_ok = pos == 0 || !search.as_bytes()[pos - 1].is_ascii_alphanumeric() && search.as_bytes()[pos - 1] != b'_';
                let after = &search[pos + func.len()..];
                if before_ok {
                    let arg = after.trim_start();
                    if let Some((lit, rest_after)) = take_py_string_literal(arg) {
                        let rest_t = rest_after.trim_start();
                        if rest_t.starts_with(')') || rest_t.starts_with(',') {
                            p.py.push((lit, vec![]));
                        } else {
                            // Concatenated e.g. `import_module("pkg." + name)` -> dynamic!
                            p.dynamic = true;
                        }
                    } else {
                        p.dynamic = true;
                    }
                }
                search = after;
            }
        }

        // Runtime file/process reads (outside strings — strings already stripped from multi-line,
        // and check identifiers directly on code outside single-line strings).
        if !p.reads && py_line_reads_fs(line) {
            p.reads = true;
        }
    }
    p
}

fn take_py_string_literal(s: &str) -> Option<(String, &str)> {
    let b = s.as_bytes();
    if b.is_empty() || (b[0] != b'\'' && b[0] != b'"') {
        return None;
    }
    let q = b[0];
    let mut i = 1;
    let mut out = String::new();
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            out.push(b[i + 1] as char);
            i += 2;
            continue;
        }
        if b[i] == q {
            return Some((out, &s[i + 1..]));
        }
        out.push(b[i] as char);
        i += 1;
    }
    None
}

fn extract_py_string_literals(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(idx) = rest.find(['\'', '"']) {
        if let Some((lit, after)) = take_py_string_literal(&rest[idx..]) {
            if !lit.is_empty() {
                out.push(lit);
            }
            rest = after;
        } else {
            break;
        }
    }
    out
}

fn strip_single_line_strings(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let b = line.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\'' || b[i] == b'"' {
            let q = b[i];
            i += 1;
            while i < b.len() {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 2;
                    continue;
                }
                if b[i] == q {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(' ');
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

fn py_line_reads_fs(line: &str) -> bool {
    let code = strip_single_line_strings(line);
    static RE_PY_READS: OnceLock<regex::Regex> = OnceLock::new();
    let re = RE_PY_READS.get_or_init(|| {
        regex::Regex::new(r"\bopen\s*\(|\.(?:read_text|read_bytes|iterdir|r?glob)\s*\(|\bos\.(?:listdir|walk|scandir)\s*\(|\bglob\.i?glob\s*\(|\bsubprocess\.").unwrap()
    });
    re.is_match(&code)
}

// ===========================================================================
// Zero-Dependency Pure-Rust Go Header Import & `//go:embed` Parser
// ===========================================================================

fn parse_go(src: &str) -> Parsed {
    let mut p = Parsed::default();
    let mut in_import = false;
    let mut sem = Sha256::new();
    sem.update(b"sem-go-v1\0");

    for raw in src.lines() {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix("//go:embed ") {
            for pat in rest.split_whitespace() {
                p.go_embeds.push(pat.to_string());
            }
            sem.update(trimmed.as_bytes());
            sem.update(b"\n");
            continue;
        }
        let code = trimmed.split("//").next().unwrap_or("").trim();
        if code.is_empty() {
            continue;
        }
        sem.update(code.as_bytes());
        sem.update(b"\n");
        if in_import {
            if code == ")" {
                in_import = false;
                continue;
            }
            if let Some(start) = code.find('"') {
                if let Some(end) = code[start + 1..].find('"') {
                    p.go_imports.push(code[start + 1..start + 1 + end].to_string());
                }
            }
            continue;
        }
        if code.starts_with("import (") || code == "import(" {
            in_import = true;
            continue;
        }
        if let Some(rest) = code.strip_prefix("import ") {
            if let Some(start) = rest.find('"') {
                if let Some(end) = rest[start + 1..].find('"') {
                    p.go_imports.push(rest[start + 1..start + 1 + end].to_string());
                }
            }
        }
    }
    p.semantic_hash = format!("{:x}", sem.finalize());
    p
}

/// Relative paths a file names in string literals that exist in `tree` (or are a
/// directory that holds files there). Used by `gate diagnose` to draft a `reads` entry.
pub fn suggest_reads(repo: &Repo, tree: &Tree, graph: &Graph, file: &str) -> Result<Vec<String>> {
    let Some(oid) = tree.files.get(file) else {
        return Ok(vec![]);
    };
    let raw = repo.blob_in(tree, oid)?;
    let text = String::from_utf8_lossy(&raw);
    let dir = file.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
    let root = graph.owner(file).and_then(|o| graph.projects.get(o)).map(|p| p.root.as_str()).unwrap_or("");
    let bases: Vec<&str> = [dir, root, ""].into_iter().collect();
    static RE_STR: OnceLock<regex::Regex> = OnceLock::new();
    let re = RE_STR.get_or_init(|| regex::Regex::new(r#"['"`]([^'"`\n$]{2,})['"`]"#).unwrap());
    let mut found: BTreeSet<String> = BTreeSet::new();
    for cap in re.captures_iter(&text) {
        let lit = cap[1].trim_end_matches('/');
        if !lit.contains('/') && !lit.contains('.') {
            continue;
        }
        for base in &bases {
            let joined = if base.is_empty() { lit.to_string() } else { format!("{base}/{lit}") };
            let Some(p) = normalize(&joined) else { continue };
            if p.is_empty() || p == file {
                continue;
            }
            if tree.files.contains_key(&p) {
                found.insert(p);
                break;
            }
            let prefix = format!("{p}/");
            if tree.files.range(prefix.clone()..).next().is_some_and(|(k, _)| k.starts_with(&prefix)) {
                found.insert(format!("{p}/**"));
                break;
            }
        }
    }
    Ok(found.into_iter().collect())
}

/// Remove `//`, `/* */` comments and trailing commas from JSONC (`tsconfig.json`).
fn strip_jsonc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < b.len() {
        if in_str {
            if b[i] == b'\\' && i + 1 < b.len() {
                out.push(b[i] as char);
                out.push(b[i + 1] as char);
                i += 2;
                continue;
            }
            if b[i] == b'"' {
                in_str = false;
            }
            out.push(b[i] as char);
            i += 1;
            continue;
        }
        if b[i] == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
        } else if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(b.len());
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    let mut clean = String::with_capacity(out.len());
    let cb = out.as_bytes();
    for j in 0..cb.len() {
        if cb[j] == b',' {
            let mut k = j + 1;
            while k < cb.len() && cb[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < cb.len() && (cb[k] == b'}' || cb[k] == b']') {
                continue;
            }
        }
        clean.push(cb[j] as char);
    }
    clean
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ts_lexer_handles_regex_template_import_type_concat_and_create_require() {
        // 1. Regex literal with `//` must NOT hide the next import
        let p = parse_ts("const re = /https?:\\/\\//;\nimport { a } from './a';\n");
        assert_eq!(p.specs, ["./a"]);

        // 2. Multiline template literal with SQL `from 'users'` must NOT become an import
        let p = parse_ts("const q = `\nselect * from 'users'\n`;\nimport { b } from './b';\n");
        assert_eq!(p.specs, ["./b"]);

        // 3. `import type { Stats } from 'node:fs'` must NOT trigger runtime reads
        let p = parse_ts("import type { Stats } from 'node:fs';\nexport const x = 1;\n");
        assert!(!p.reads);
        assert_eq!(p.type_specs, ["node:fs"]);

        // 4. Concatenated `import('./dir/' + name)` must set `dynamic = true`
        let p = parse_ts("const m = import('./dir/' + name);\n");
        assert!(p.dynamic);
        assert!(p.specs.is_empty());

        // 5. `createRequire` must NOT suppress dynamic `require(x)`
        let p = parse_ts("import { createRequire } from 'node:module';\nconst require = createRequire(import.meta.url);\nrequire(target);\n");
        assert!(p.dynamic);

        // 6. Method calls `auth.require(role)` must NOT set `dynamic = true`
        let p = parse_ts("auth.require(role); obj.import(item);\n");
        assert!(!p.dynamic);

        // 7. Semantic hash ignores comments & whitespace, but catches numbers, regexes, and template tails
        let h1 = parse_ts("export const x = 1; // comment\n").semantic_hash;
        let h2 = parse_ts("/* doc */\nexport   const x   =   1;\n").semantic_hash;
        let h3 = parse_ts("export const x = 2;\n").semantic_hash;
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);

        let r1 = parse_ts("export const re = /foo/;\n").semantic_hash;
        let r2 = parse_ts("export const re = /bar/;\n").semantic_hash;
        assert_ne!(r1, r2);

        let t1 = parse_ts("export const s = `${x}_a`;\n").semantic_hash;
        let t2 = parse_ts("export const s = `${x}_b`;\n").semantic_hash;
        assert_ne!(t1, t2);
    }

    #[test]
    fn python_lexer_handles_docstrings_continuations_dynamic_concat_and_semantic_hash() {
        let p = parse_python("\"\"\"\nfrom fake import nope\nopen('fake')\n\"\"\"\nfrom pkg import \\\n  mod\nimport_module('a.' + x)\n");
        assert_eq!(p.py, vec![("pkg".into(), vec!["mod".into()])]);
        assert!(p.dynamic);
        assert!(!p.reads);

        let p2 = parse_python("import importlib\nimportlib.import_module('my_pkg.sub')\n");
        assert!(!p2.dynamic);
        assert!(p2.py.iter().any(|(m, _)| m == "my_pkg.sub"));

        let s1 = parse_python("\"\"\"Docstring v1\"\"\"\ndef f(x):\n    # c1\n    return x + 1\n").semantic_hash;
        let s2 = parse_python("\"\"\"Docstring v2\"\"\"\ndef f(x):\n    # c2\n    return x + 1\n").semantic_hash;
        let s3 = parse_python("def f(x):\n    return x + 2\n").semantic_hash;
        assert_eq!(s1, s2);
        assert_ne!(s1, s3);
    }

    #[test]
    fn go_parser_reads_imports_and_embeds() {
        let p = parse_go("package main\nimport (\n  \"fmt\"\n  \"github.com/acme/lib/util\"\n)\n//go:embed templates/*.html\nvar fs embed.FS\n");
        assert_eq!(p.go_imports, ["fmt", "github.com/acme/lib/util"]);
        assert_eq!(p.go_embeds, ["templates/*.html"]);
    }

    fn run_git(dir: &Path, args: &[&str]) {
        let out = std::process::Command::new("git")
            .args(["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"])
            .args(args)
            .current_dir(dir)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    }

    #[test]
    fn parse_cache_round_trip_and_language_keys() {
        assert_eq!(parse_cache_key("src/a.ts", "abc"), "ts:abc");
        assert_eq!(parse_cache_key("src/a.jsx", "abc"), "ts:abc");
        assert_eq!(parse_cache_key("pkg/a.py", "abc"), "py:abc");
        assert_eq!(parse_cache_key("cmd/a.go", "abc"), "go:abc");

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("parse-cache.json");

        let ts = Arc::new(parse_ts("import { a } from './a';\nimport type { T } from 'node:fs';\nexport { a } from './a';\n"));
        let py = Arc::new(parse_python("from pkg import mod\nopen('data.txt')\n"));
        let go = Arc::new(parse_go("package main\nimport \"fmt\"\n//go:embed assets/*.txt\nvar x int\n"));

        let cache = SharedParseCache::new();
        assert_eq!(cache.stats(), (0, 0, 0));
        // Clean cache is a no-op on save.
        assert!(!cache.save_file(&path, PARSE_CACHE_TTL_DAYS).unwrap());
        assert!(!path.exists());

        cache.insert(parse_cache_key("a.ts", "oid1"), Arc::clone(&ts));
        cache.insert(parse_cache_key("a.py", "oid1"), Arc::clone(&py));
        cache.insert(parse_cache_key("a.go", "oid1"), Arc::clone(&go));
        assert_eq!(cache.stats(), (0, 0, 3));

        assert!(cache.save_file(&path, PARSE_CACHE_TTL_DAYS).unwrap());
        assert!(path.exists());
        // Second save without new inserts is a no-op.
        assert!(!cache.save_file(&path, PARSE_CACHE_TTL_DAYS).unwrap());

        // Verify compact wire format and version header.
        let raw = std::fs::read_to_string(&path).unwrap();
        let val: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(val["v"], PARSE_CACHE_VERSION);
        assert!(val["entries"]["ts:oid1"]["p"].get("goImports").is_none());
        assert!(val["entries"]["go:oid1"]["p"].get("dynamic").is_none());

        // Reload and verify round-trip equality and hit/miss tracking.
        let loaded = SharedParseCache::open_file(&path).unwrap();
        assert_eq!(loaded.stats(), (0, 0, 3));
        assert_eq!(loaded.get("ts:oid1").as_deref(), Some(ts.as_ref()));
        assert_eq!(loaded.get("py:oid1").as_deref(), Some(py.as_ref()));
        assert_eq!(loaded.get("go:oid1").as_deref(), Some(go.as_ref()));
        assert!(loaded.get("ts:missing").is_none());
        assert_eq!(loaded.stats(), (3, 1, 3));
        // Reads alone do not mark the cache dirty.
        assert!(!loaded.save_file(&path, PARSE_CACHE_TTL_DAYS).unwrap());
    }

    #[test]
    fn parse_cache_fail_open_on_missing_corrupt_and_version_mismatch() {
        let tmp = tempfile::tempdir().unwrap();

        // Missing file -> empty cache.
        let missing = tmp.path().join("does-not-exist.json");
        let c = SharedParseCache::open_file(&missing).unwrap();
        assert_eq!(c.stats(), (0, 0, 0));

        // Corrupt JSON -> empty cache.
        let corrupt = tmp.path().join("corrupt.json");
        std::fs::write(&corrupt, "{not valid json").unwrap();
        let c = SharedParseCache::open_file(&corrupt).unwrap();
        assert_eq!(c.stats(), (0, 0, 0));

        // Version mismatch -> empty cache.
        let mismatch = tmp.path().join("mismatch.json");
        std::fs::write(
            &mismatch,
            format!(r#"{{"v":{},"entries":{{"ts:abc":{{"t":1765500000,"p":{{"specs":["./x"]}}}}}}}}"#, PARSE_CACHE_VERSION + 99),
        )
        .unwrap();
        let c = SharedParseCache::open_file(&mismatch).unwrap();
        assert_eq!(c.stats(), (0, 0, 0));
    }

    #[test]
    fn parse_cache_ttl_and_max_entries_eviction() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("evict.json");
        let now = now_epoch();

        let cache = SharedParseCache::new();
        let p = Arc::new(parse_ts("import './a';\n"));
        // Expired entry (way older than 30 days).
        cache.insert_with_ts("ts:expired".into(), Arc::clone(&p), 100);
        // Five valid entries with ascending timestamps.
        cache.insert_with_ts("ts:k1".into(), Arc::clone(&p), now.saturating_sub(500));
        cache.insert_with_ts("ts:k2".into(), Arc::clone(&p), now.saturating_sub(400));
        cache.insert_with_ts("ts:k3".into(), Arc::clone(&p), now.saturating_sub(300));
        cache.insert_with_ts("ts:k4".into(), Arc::clone(&p), now.saturating_sub(200));
        cache.insert_with_ts("ts:k5".into(), Arc::clone(&p), now.saturating_sub(100));

        // Accessing `ts:k1` refreshes its last-used timestamp to `now` so it survives max-entries eviction.
        assert!(cache.get("ts:k1").is_some());

        // Write with cap = 3: drops `ts:expired` (TTL) and keeps the 3 newest (`ts:k1`, `ts:k5`, `ts:k4`).
        assert!(cache.write_file_with_limits(&path, PARSE_CACHE_TTL_DAYS, 3).unwrap());
        let reloaded = SharedParseCache::open_file(&path).unwrap();
        assert_eq!(reloaded.stats().2, 3);
        assert!(reloaded.get("ts:expired").is_none());
        assert!(reloaded.get("ts:k2").is_none());
        assert!(reloaded.get("ts:k3").is_none());
        assert!(reloaded.get("ts:k1").is_some());
        assert!(reloaded.get("ts:k4").is_some());
        assert!(reloaded.get("ts:k5").is_some());
    }

    #[test]
    fn parse_cache_shared_avoids_creating_untracked_gate_dir_and_merges_newest() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        run_git(dir, &["init", "-q", "-b", "main"]);
        std::fs::write(dir.join("a.ts"), "export const a = 1;\n").unwrap();
        run_git(dir, &["add", "-A"]);
        run_git(dir, &["commit", "-q", "-m", "init"]);

        let repo = Repo::open(dir).unwrap();
        let local_path = dir.join(".gate/parse-cache.json");
        let shared_path = repo.common_dir().unwrap().join("gate-parse-cache.json");

        // Without `.gate/`, save_shared writes ONLY to common_dir and does NOT create `.gate/`.
        let cache = SharedParseCache::open_shared(&repo, &local_path);
        let p_old = Arc::new(parse_ts("import './old';\n"));
        cache.insert_with_ts("ts:k".into(), Arc::clone(&p_old), now_epoch().saturating_sub(100));
        assert!(cache.save_shared(&repo, &local_path).unwrap());
        assert!(shared_path.exists());
        assert!(!dir.join(".gate").exists());

        // Create `.gate/` and write an even newer entry to `local_path`; verify merge picks newest `t`.
        std::fs::create_dir_all(dir.join(".gate")).unwrap();
        let local_only = SharedParseCache::new();
        let p_new = Arc::new(parse_ts("import './new';\n"));
        local_only.insert_with_ts("ts:k".into(), Arc::clone(&p_new), now_epoch());
        assert!(local_only.save_file(&local_path, PARSE_CACHE_TTL_DAYS).unwrap());

        let merged = SharedParseCache::open_shared(&repo, &local_path);
        assert_eq!(merged.get("ts:k").as_deref(), Some(p_new.as_ref()));

        // With `.gate/` already present, save_shared writes BOTH shared and local caches.
        let p_third = Arc::new(parse_ts("import './third';\n"));
        merged.insert("ts:k2".into(), Arc::clone(&p_third));
        assert!(merged.save_shared(&repo, &local_path).unwrap());
        assert!(SharedParseCache::open_file(&local_path).unwrap().get("ts:k2").is_some());
        assert!(SharedParseCache::open_file(&shared_path).unwrap().get("ts:k2").is_some());
    }

    #[test]
    fn test_map_records_generated_fallbacks_only_without_generated_sources() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        std::fs::create_dir_all(dir.join("apps/web/src")).unwrap();
        std::fs::create_dir_all(dir.join("apps/web/tests")).unwrap();
        std::fs::write(dir.join("package.json"), r#"{"name":"root","workspaces":["apps/*"]}"#).unwrap();
        std::fs::write(dir.join("apps/web/package.json"), r#"{"name":"web"}"#).unwrap();
        std::fs::write(dir.join("apps/web/src/origin.ts"), "export const x = 1;\n").unwrap();
        std::fs::write(
            dir.join("apps/web/tests/app.test.ts"),
            "import { a } from '../dist/unmapped.js';\nimport { b } from '../dist/mapped.js';\n",
        )
        .unwrap();
        run_git(dir, &["init", "-q", "-b", "main"]);
        run_git(dir, &["add", "-A"]);
        run_git(dir, &["commit", "-q", "-m", "init"]);

        let repo = Repo::open(dir).unwrap();
        let tree = repo.tree("HEAD").unwrap();
        let cfg = crate::config::Config::parse(
            r#"{
                "schema": 1,
                "generated": ["apps/*/dist/**"],
                "generatedSources": { "apps/web/dist/mapped.js": ["apps/web/src/origin.ts"] },
                "checks": {
                    "web:test": {
                        "project": "web",
                        "kind": "mapped",
                        "command": "true",
                        "entrypoints": ["apps/web/tests/*.test.ts"]
                    }
                }
            }"#,
        )
        .unwrap();
        let graph = Graph::build(&repo, &tree, &cfg).unwrap();
        let opts = MapOptions::for_check(&cfg, &cfg.checks["web:test"]).unwrap();
        let mut imp = Importer::new();
        let m = imp.map(&repo, &tree, &graph, &opts, &["apps/web/tests/app.test.ts".to_string()]).unwrap();

        assert_eq!(
            m.generated_fallbacks,
            vec![("apps/web/tests/app.test.ts".to_string(), "apps/web/dist/unmapped.js".to_string())]
        );
        assert!(m.packages.contains("web"));
        assert!(m.files.contains("apps/web/src/origin.ts"));
    }
}
