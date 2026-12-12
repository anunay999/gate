<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <img alt="gate" src="assets/logo-light.svg" width="360">
</picture>

### Half the CI. Zero missed failures.

**gate reads your diff and runs only the checks it can break.**<br>
**54% fewer runner minutes · 0 missed failures · decided in 39 ms**<sup>*</sup>

```bash
curl -fsSL https://raw.githubusercontent.com/anunay999/gate/main/install.sh | sh
```

[![CI](https://github.com/anunay999/gate/actions/workflows/ci.yml/badge.svg)](https://github.com/anunay999/gate/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Rust](https://img.shields.io/badge/built_with-Rust-orange.svg)
![GitHub Actions](https://img.shields.io/badge/runs_on-GitHub_Actions-2088FF.svg)

[Quickstart](#-try-it-in-60-seconds) · [How it works](#-how-it-decides) · [Prove it](#-prove-it-on-your-own-history) · [Adopt](docs/ADOPTION.md) · [For agents](#-built-for-coding-agents) · [Why gate](#why-not-the-tools-you-already-have)

</div>

<p align="center">
  <img alt="gate decide: one Python file changed, so 2 of 4 checks run, each with the reason, and 2 are skipped" src="assets/demo-decide.png" width="820">
</p>

## Why

Coding agents open pull requests faster than CI can keep up: dozens of small
pushes, rebases and reruns a day, each one running the full suite. The usual
fixes are both bad. `paths:` filters miss transitive breakage and leave required
checks stuck on "pending". ML test selection skips on a probability nobody can
audit.

`gate` takes a third path: **rules decide, history proves, and anything it
cannot prove still runs.**

| | Result on a synthetic monorepo with seeded breaks |
| --- | --- |
| **0** | real failures missed |
| **−54%** | runner minutes per merged pull request |
| **100%** | of failures caught at the push stage |
| **39 ms** | p95 time to decide |

<sub>* Synthetic benchmark: 8 packages, 30 pull requests, known ground truth. It runs in `cargo test`. Public-repo rows come from <a href="docs/BENCH.md">the bench harness</a>.</sub>

## ✨ What makes it different

- 🛡️ **Fails open.** If gate cannot prove a check is unaffected, the check runs.
  A file no rule claims, an import it cannot resolve, a lockfile change: each
  widens the decision, never narrows it.
- 🔍 **Explains itself.** Every skip is a fixed reason code (`NOT_AFFECTED`,
  `LEDGER_HIT`, `DEFERRED_TO_TIER`), never a score. `--explain` shows the evidence.
- 🔁 **Replayable.** Every decision is a JSON record that recomputes byte for
  byte. `gate replay` re-decides your past CI runs and counts the misses.
- ♻️ **Never runs the same thing twice.** Input hashes come from git blob ids.
  Once a hash has passed, a rebase, rerun or release PR with the same content is
  a `LEDGER_HIT`.
- 📈 **Earns trust per check.** New checks start in shadow mode: everything
  runs, and the record notes what *would* have skipped. A check is promoted only
  after real failures with zero misses, and demoted on the first miss.
- ⚡ **Fast and local.** No daemon, no service, no account. Reads git objects
  directly, so a historical commit needs no checkout or install.

## 🚀 Try it in 60 seconds

The demo needs git, Node and Python 3 (the example's tests use `node --test` and `unittest`).

```bash
curl -fsSL https://raw.githubusercontent.com/anunay999/gate/main/install.sh | sh
git clone https://github.com/anunay999/gate
cp -r gate/examples/monorepo /tmp/demo && cd /tmp/demo
git init -q -b main && git add -A && git commit -qm baseline

# break the Python tax rate, uncommitted
sed -i.bak 's/RATE = 0.2/RATE = 0.25/' services/pricing/pricing/tax.py && rm services/pricing/pricing/tax.py.bak

gate decide --tier ready --base main --head WORKTREE   # what must run, and why
gate check --changed --base main                       # run exactly that, locally
```

`gate check` runs only the selected checks, and inside `pricing:test` only the
test file that imports `tax.py`:

```console
  ▶ pricing:test  cd services/pricing && python3 -m unittest ...
  ✗ pricing:test  failed after 0.0s
      rerun  cd services/pricing && python3 -m unittest ...
      why    gate decide --explain pricing:test

  ▶ web:unit  node --test apps/web/test/unit.test.mjs
  ✓ web:unit  passed in 0.1s

  ✗ 1 of 2 checks failed: pricing:test
```

Colors show at a terminal; piped output and `NO_COLOR=1` print plain text, and
`--json` gives agents the full record.

Other changes in the same example:

| Change | Decision |
| --- | --- |
| `docs/notes.md` | nothing to run: 4 × `NOT_AFFECTED` (a `none` rule claims docs) |
| `apps/web/src/banner.mjs` (no test imports it) | `web:unit` runs, `web:integration` skipped |
| `apps/web/test/fixtures/catalog.json` | `web:integration` runs whole: `UNMAPPED_FILE_IN_SCOPE` |
| `Makefile` (no project owns it) | all 4 run: `UNCLAIMED_FILE: Makefile` |
| Same content again after a passing `gate check` | 3 × `LEDGER_HIT`: already passed with this exact content |

## 📦 Use it in your repo

gate runs its own CI: see [`ci.config.json`](ci.config.json) and the
[generated workflow](.github/workflows/gate.yml). A docs-only pull request here runs nothing.

Prebuilt binaries for macOS and Linux (x86_64, arm64). The script installs to
`~/.local/bin`; set `GATE_INSTALL_DIR` or `GATE_VERSION` to change that. Other
platforms: `cargo install --git https://github.com/anunay999/gate`.

```bash
gate init      # writes ci.config.json (every check in shadow) and .github/workflows/gate.yml
gate decide --tier ready
gate hook      # optional: pre-push hook that runs the local stage
```

`gate init` derives checks from each project's scripts (`lint`, `typecheck`,
`fmt:check` → `local`; `test` → `push`; `build`, `test:integration`,
`test:e2e` → `ready`) and from Ruff/pytest (Python), Cargo (Rust), and Go.
Commit the config, the workflow and `.gate/`. The generated workflow runs next
to your existing CI until you trust it.

For the full production checklist (branch protection, `CODEOWNERS`, JUnit &
`GATE_FILES` instrumentation, phased rollout, parallel agent worktrees, weekly
self-maintaining CI, and emergency kill-switch runbook), see
[`docs/ADOPTION.md`](docs/ADOPTION.md).

In GitHub Actions:

```yaml
- uses: anunay999/gate@main
  with:
    decide: true   # optional: also run `gate decide --tier auto`
```

The action builds the binary with the runner's `cargo` on first use, then restores it from the cache.

## 🧠 How it decides

```
base tree + head tree + ci.config.json
  → facts     project graph · file→test import map · input hash per check
  → Layer 1   required set: rules, fails open            (authoritative)
  → Layer 2   ranking: failure rate × proximity          (can add, never remove)
  → record    → CI matrix · local hook · gate job · replay · cost
```

1. **Required set.** Built from the workspace graph (`package.json` workspaces,
   `pyproject.toml`), path rules, declared cross-language edges, database schema
   globs and, for `mapped` suites, a TS/JS and Python import map down to test
   files. The first matching reason wins and goes in the record.
2. **Ranking.** A fixed score (`0.6 × recent failure rate + 0.4 × proximity`)
   can pull a heavy check forward to the push stage. It can only add work.
   **No model sits in the selection path.**

Checks are required from a stage onward: `local` (pre-push hook), `push` (every
push to a draft), `ready` (leaving draft, a label, or `merge_group`), `main`,
`release`. Ready and main run the full required set, so a bad ranking costs
time, never correctness.

The generated workflow has no `paths:` filter. One `gate` job always runs per
required check and passes only if a record for the head SHA exists, was made
under this config, and everything it requires passed or is a confirmed ledger
hit. That removes the two classic traps: a workflow skipped by `paths:` leaves a
required check pending forever, and a job skipped by `if:` reports success.

Full design, reason codes and config schema: [`docs/DESIGN.md`](docs/DESIGN.md).

## 🔬 Prove it on your own history

Don't trust it. Replay it.

```bash
gate fetch --github-repo owner/repo --workflow ci.yml --since 2026-01-01 --out .gate/history
gate replay --history .gate/history --records .gate/records --out replay.md
gate records .gate/records          # every record must recompute byte for byte
gate learn --report replay.json     # propose promotions and demotions
```

The replay decides every historical commit with every check enforced and
compares the result with what CI actually found. A **miss** is a real
(non-flaky) failure on a commit where gate said `NOT_AFFECTED`. That number must
be zero. The report also prints a 95% upper bound on the miss rate per check
(zero misses in `n` failures bounds it below `3/n`), so a check with four clean
failures is shown as having proven almost nothing.

<details>
<summary>Example replay report (synthetic history)</summary>

The example's seven regressions, each committed then reverted on `main`, every
check really run on every commit (job durations were assigned, not measured).

```
| Non-flaky failures on main                        | 7     |
| Main failures the required set would have skipped | **0** |

| Check           | Commits CI ran it | Decision runs it | Failures | Misses | Minutes before | Minutes after |
| math:test       | 14 | 2 | 1 | 0 | 14 | 2  |
| pricing:test    | 14 | 2 | 2 | 0 | 14 | 2  |
| web:integration | 14 | 4 | 3 | 0 | 56 | 16 |
| web:unit        | 14 | 7 | 1 | 0 | 14 | 7  |

`gate decide` took 30 ms at p50, 39 ms at p95 and 59 ms at most. 14 decision records written
```

</details>

`gate learn` turns the report into a reviewed config change. The default bar for
promotion is 300 non-flaky failures with no miss (below 1% at 95% confidence).
Durations and failure rates update without review, because they can only reorder
work. Anything that lets a check skip is a diff to `ci.config.json`, which you
put behind `CODEOWNERS`. **An agent may open that pull request; it cannot approve it.**

Limits of replay and the full workflow: [`docs/REPLAY.md`](docs/REPLAY.md).

## 🤖 Built for coding agents

- `gate check --changed` runs locally what CI will require. A local pass counts
  in CI only through the ledger: same check, same input hash.
- `gate decide --json` and `gate diagnose --json` give machine-readable output
  with a fixed set of reason codes.
- A failing check ends with the check name, the command to reproduce it, and why it ran.
- `gate diagnose` turns JUnit reports, timings and replay history into findings
  an agent can act on: `broken`, `flaky` (failed and passed on the same content:
  don't touch product code), `slow`, `imprecise`, `structure`.
- `gate guide` prints the operating manual ([`docs/AGENTS.md`](docs/AGENTS.md)).

```console
$ gate diagnose
STRUCTURE math:test
          The check takes 60 s but is first required at the push tier
          fix: It is fast enough to give its answer earlier. Set `from` to "local" (config change: needs review)
```

## Why not the tools you already have?

Every existing approach makes you pick two of three: **cheap to adopt**,
**precise**, **safe to trust**. gate is built to give you all three.

**Path filters are cheap but blind.** They match file globs, so a change to a
shared library doesn't trigger the services that import it. They also break
required checks: a skipped workflow leaves the check "pending" forever.
→ gate follows imports across packages, plus the cross-language edges you
declare, and its required check always reports.

**Affected-project graphs stop at the project.** Touch one file in a package and
every test in that package runs, plus every package that depends on it.
→ gate goes one level deeper, down to *the test files that import the changed
file*. In the demo, one changed line runs 1 of 2 test files, not the whole suite.

**Hermetic build systems are precise but expensive.** They know the exact
dependency graph because you rewrote your build to declare it. Most teams never
finish that migration. If you have one, use it: it is more precise than gate.
→ gate reads what you already have (`package.json`, `pyproject.toml`, import
statements) and needs no build rewrite. `gate init` gets you running in minutes.

**ML test selection is precise but unauditable.** It skips on a probability. When
it misses a break, nobody can say why, and nobody can prove it won't happen again.
→ gate never skips on a guess. Every skip has a fixed reason code you can read,
and every decision replays byte for byte.

### What only gate does

- 🔬 **Proves itself before it skips anything.** It replays your real CI history
  and counts every failure it would have missed, with a statistical bound per
  check. Other tools ask for your trust; gate lets you measure the risk first.
- 🧪 **Trust is earned per check.** New checks run in shadow mode. A check is
  allowed to skip only after real failures with zero misses, and loses that the
  first time it misses.
- 🛡️ **Unknown means run.** A file no rule claims or an import it can't resolve
  widens the decision, never narrows it.
- ♻️ **Same content never runs twice.** A rebase, rerun or release PR with
  identical content reuses the earlier pass, with no cache server to run.
- 🤖 **Agents can use it but can't loosen it.** Anything that lets a check skip
  is a config change behind code review. An agent can propose it; only a human
  can approve it.

gate works alongside your build tool. A check's `command` can be any script,
task runner or build-system target.

## 📊 Benchmarks

The harness in `bench/` fetches a repository's CI history, replays it and scores
it ([docs/BENCH.md](docs/BENCH.md)). The synthetic row runs in `cargo test`; rows
for public repositories are added by `bench/run.sh <name>`.

| Repository | Decisions replayed | Failures | Misses | Caught at push | Runner minutes per merged pull request |
| --- | ---: | ---: | ---: | ---: | ---: |
<!-- bench:start -->
| Synthetic workspace (8 packages, 30 pull requests, seeded breaks with known ground truth) | 85 | 32 | 0 | 100% | −53.9% |
<!-- bench:end -->

`gate decide` takes about 22 ms end to end on the example repo (4-core VM). That
repo is tiny: treat it as a floor, not a promise.

## 🚧 What it does not do (yet)

- **GitHub Actions only.** Other CI providers have no adapter.
- **TypeScript/JavaScript and Python only.** Projects come from `package.json`
  and `pyproject.toml`; anything else is declared in the config and gets
  project-level decisions, no import map.
- **Imports are parsed with regular expressions, not a compiler.** A file read
  with `fs` or `open` is invisible unless it sits where the tests' code lives
  (the whole suite runs) or is declared in `inputs`. Shadow mode exists to find these.
- **No remote cache lookups.** `CACHE_HIT` is in the schema; nothing emits it
  yet. Deduplication is through the ledger only.
- **No retry or quarantine of flaky tests.** Replay and diagnose classify them.
- **No deploy stage**, and no runner-size recommendations.
- **The graph reads `package.json` workspaces.** Globs that live only in
  `pnpm-workspace.yaml` go in the config's `workspaces` field.
- **It does not write `CODEOWNERS`.** Without it, an agent can relax its own
  gate by editing `ci.config.json`.

<details>
<summary><b>Command reference</b></summary>

| Command | What it does |
| --- | --- |
| `gate decide [--explain C] [--json] [--out F]` | Decide; `--out` writes the record, `--replay <record>` recomputes one byte for byte |
| `gate check --changed [--dry-run] [-j N]` | Run locally what CI will run, uncommitted changes included |
| `gate map <check>` / `gate trace <check>` | Inspect a mapped suite's import graph, or trace runtime file reads to suggest `reads` |
| `gate prove <check> --mutate 20` | Active deterministic mutation testing to prove zero selection escapes |
| `gate generate [--check] [--maintain]` | Write `.github/workflows/gate.yml` (and weekly `gate-maintain.yml`), or fail on drift |
| `gate fetch` / `replay` / `records` / `cost` | Pull Actions history, re-decide it, verify records, attribute runner cost |
| `gate score` / `gate train [--window-days 30]` | Score a replay against targets, or train the 30-day adaptive ranking model |
| `gate learn [--policy risk-budget] [--apply]` | Promote, demote, refresh estimates from a replay report |
| `gate shard advise [--apply]` | Propose and apply right-sized shard counts from observed timings |
| `gate diagnose [--fail-on structure] [--json]` | Broken, flaky, slow, imprecise and structural findings (incl. dead globs) with fixes |
| `gate init [--update]` / `gate hook [--claude]` / `gate guide` | Derive config; install git/Claude Code hooks; print agent guide |

</details>

## License

Apache-2.0. See [LICENSE](LICENSE).

<div align="center">
<sub>If gate saves you CI minutes, a ⭐ helps other people find it.</sub>
</div>
