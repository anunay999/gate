//! gate: a decision engine for CI. For every commit it decides what must run,
//! what may run early, where and on what runner, and writes the decision down
//! as a record anyone can replay.

pub mod actions;
pub mod config;
pub mod cost;
pub mod diagnose;
pub mod engine;
pub mod generate;
pub mod git;
pub mod graph;
pub mod imports;
pub mod init;
pub mod learn;
pub mod ledger;
pub mod predict;
pub mod prove;
pub mod record;
pub mod replay;
pub mod risk;
pub mod score;
pub mod shard;
pub mod testlog;
pub mod trace;
pub mod train;

use anyhow::{bail, Result};
use config::{Config, Tier};
use record::{Hist, Lookup, Record};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// Gather the inputs a decision needs (git trees, ledger answers, history) and
/// decide. Everything impure happens here; `engine::decide` stays pure.
#[allow(clippy::too_many_arguments)]
pub fn decide_at(
    repo: &git::Repo,
    cfg: &Config,
    base: &str,
    head: &str,
    tier: Tier,
    event: &str,
    ledger: &ledger::Ledger,
    history: &BTreeMap<String, Hist>,
) -> Result<Record> {
    // Compute merge-base ONCE (fixes duplicate `git merge-base` spawn in WORKTREE mode).
    let diff_base = if tier == Tier::Main {
        repo.rev_parse(base)?
    } else if head == "WORKTREE" {
        match repo.merge_base(base, "HEAD") {
            Ok(mb) => mb,
            Err(_) => repo.rev_parse(base)?,
        }
    } else {
        repo.merge_base(base, head)?
    };

    let cache_path = repo.dir().join(".gate/parse-cache.json");
    let cache = imports::SharedParseCache::open_shared(repo, &cache_path);
    let mut engine = engine::Engine::with_shared_cache(Arc::clone(&cache));
    engine.skip_unaffected_hashes = true;
    let facts = if head == "WORKTREE" {
        // Fast zero-pollute working tree overlay without `git add -A` object bloat.
        let (tree, changed) = repo.worktree_snapshot(&diff_base)?;
        let tree_oid = tree.oid.clone();
        engine.facts_from_tree(repo, cfg, base, &tree_oid, &diff_base, tree, changed)?
    } else {
        engine.facts(repo, cfg, base, head, &diff_base)?
    };
    let _ = cache.save_shared(repo, &cache_path);

    let lookups: BTreeMap<String, Lookup> = facts
        .checks
        .iter()
        .filter(|(_, f)| f.reason.is_some())
        .map(|(id, f)| {
            // A full-suite ledger pass certifies both full runs and any partial slice.
            // A partial-slice ledger pass certifies only the exact same partial slice.
            let (matched_hash, hit) = if ledger.has(id, &f.hash) {
                (f.hash.clone(), Some("ledger".to_string()))
            } else if let Some(sh) = &f.slice_hash {
                if ledger.has(id, sh) {
                    (sh.clone(), Some("ledger".to_string()))
                } else {
                    (sh.clone(), None)
                }
            } else {
                (f.hash.clone(), None)
            };
            (id.clone(), Lookup { hash: matched_hash, hit })
        })
        .collect();

    // Pass live PR identifier when available from CI environment so Schema-2
    // same-PR features stay aligned with training.
    let pull_env = std::env::var("GATE_PULL").ok().filter(|s| !s.is_empty());
    let evidence = evidence_at(
        repo,
        cfg,
        &facts,
        &diff_base,
        if head == "WORKTREE" { "HEAD" } else { head },
        tier,
        pull_env.as_deref(),
    );
    engine::decide(cfg, &facts, tier, event, &lookups, history, evidence.as_ref())
}

/// The evidence a schema-2 model reads, for the checks the push tier could
/// pull forward. The clock is the head commit's time, so the same commit
/// reads the same evidence. None without such a model.
pub fn evidence_at(repo: &git::Repo, cfg: &Config, facts: &engine::Facts, diff_base: &str, head: &str, tier: Tier, pull: Option<&str>) -> Option<risk::Evidence> {
    if cfg.model.as_ref().is_none_or(|m| m.schema != 2) {
        return None;
    }
    // Single `git log -1` call for timestamp + author + subject (saves 1 git spawn).
    let (meta, at) = predict::gather_meta_with_time(repo, diff_base, head);
    let mut state = cfg.risk.as_deref().cloned().unwrap_or_default();
    state.advance(at);
    let keys = predict::summarize(facts.changed.iter().map(|c| c.path.clone())).keys;
    Some(state.evidence(at, pull, &meta, &keys, &candidates(cfg, facts, tier)))
}

/// (check, input hash) of the affected checks a later tier requires.
pub fn candidates(cfg: &Config, facts: &engine::Facts, tier: Tier) -> Vec<(String, String)> {
    let tier = tier.min(Tier::Push);
    facts.checks.iter().filter(|(id, f)| f.reason.is_some() && cfg.checks[*id].from > tier).map(|(id, f)| (id.clone(), f.hash.clone())).collect()
}

/// Recompute a record from its own inputs. The result must equal the record
/// byte for byte; anything else means the engine or the policy changed.
pub fn replay_record(repo: &git::Repo, cfg: &Config, record: &Record) -> Result<Record> {
    let mut engine = engine::Engine::new();
    engine.lenient = true;
    replay_record_with_engine(&mut engine, repo, cfg, record)
}

/// Recompute a record reusing a warm `Engine` (precompiled GlobSets, manifest cache,
/// incremental trees, shared parse cache) for fast `gate records` verification.
pub fn replay_record_with_engine(engine: &mut engine::Engine, repo: &git::Repo, cfg: &Config, record: &Record) -> Result<Record> {
    if cfg.policy_hash() != record.policy {
        bail!("this config hashes to {}, the record was decided under {}", cfg.policy_hash(), record.policy);
    }
    engine.lenient = true;
    engine.skip_unaffected_hashes = true;
    let facts = engine.facts(repo, cfg, &record.inputs.base, &record.inputs.head, &record.inputs.merge_base)?;
    engine::decide(cfg, &facts, record.inputs.tier, &record.inputs.event, &record.inputs.lookups, &record.inputs.history, record.inputs.evidence.as_ref())
}

pub fn load_history(path: &Path) -> Result<BTreeMap<String, Hist>> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}
