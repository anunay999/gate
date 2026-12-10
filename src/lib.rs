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
pub mod record;
pub mod replay;
pub mod risk;
pub mod score;
pub mod shard;
pub mod testlog;
pub mod train;

use anyhow::{bail, Result};
use config::{Config, Tier};
use record::{Hist, Lookup, Record};
use std::collections::BTreeMap;
use std::path::Path;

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
    let head_tree = if head == "WORKTREE" { repo.worktree_tree()? } else { head.to_string() };
    // Main compares with its first parent; everything else with the merge base.
    let diff_base = if tier == Tier::Main || head == "WORKTREE" && repo.merge_base(base, "HEAD").is_err() {
        repo.rev_parse(base)?
    } else {
        repo.merge_base(base, if head == "WORKTREE" { "HEAD" } else { head })?
    };
    let mut engine = engine::Engine::new();
    let facts = engine.facts(repo, cfg, base, &head_tree, &diff_base)?;
    let lookups: BTreeMap<String, Lookup> = facts
        .checks
        .iter()
        .filter(|(_, f)| f.reason.is_some())
        .map(|(id, f)| (id.clone(), Lookup { hash: f.hash.clone(), hit: ledger.has(id, &f.hash).then(|| "ledger".to_string()) }))
        .collect();
    let evidence = evidence_at(repo, cfg, &facts, &diff_base, if head == "WORKTREE" { "HEAD" } else { head }, tier, None);
    engine::decide(cfg, &facts, tier, event, &lookups, history, evidence.as_ref())
}

/// The evidence a schema-2 model reads, for the checks the push tier could
/// pull forward. The clock is the head commit's time, so the same commit
/// reads the same evidence. None without such a model.
pub fn evidence_at(repo: &git::Repo, cfg: &Config, facts: &engine::Facts, diff_base: &str, head: &str, tier: Tier, pull: Option<&str>) -> Option<risk::Evidence> {
    if cfg.model.as_ref().is_none_or(|m| m.schema != 2) {
        return None;
    }
    let meta = predict::gather_meta(repo, diff_base, head);
    let at: i64 = repo.git(&["log", "-1", "--format=%ct", head]).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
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
    if cfg.policy_hash() != record.policy {
        bail!("this config hashes to {}, the record was decided under {}", cfg.policy_hash(), record.policy);
    }
    let mut engine = engine::Engine::new();
    // A decision that named a project missing from the graph could only have been made leniently.
    engine.lenient = true;
    let facts = engine.facts(repo, cfg, &record.inputs.base, &record.inputs.head, &record.inputs.merge_base)?;
    engine::decide(cfg, &facts, record.inputs.tier, &record.inputs.event, &record.inputs.lookups, &record.inputs.history, record.inputs.evidence.as_ref())
}

pub fn load_history(path: &Path) -> Result<BTreeMap<String, Hist>> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}
