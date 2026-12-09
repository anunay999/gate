# gate

[![CI](https://github.com/anunay999/gate/actions/workflows/ci.yml/badge.svg)](https://github.com/anunay999/gate/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**CI test selection you can replay against your own history before it skips anything.**

`gate` reads a diff and decides which CI checks must run, at which stage, and
why. Every skip carries a fixed reason code. Every decision is a JSON record
that recomputes byte for byte. Before a check is allowed to skip anything,
`gate replay` re-decides your past CI runs and counts what it would have
missed.

It is built for TypeScript and Python monorepos where coding agents open most
of the pull requests: lots of small pushes, lots of reruns, and nobody who
wants to read a 40-job log to learn why `e2e` ran on a README change.

```
$ gate decide --tier ready --base main --head WORKTREE
gate: tier ready · 1 changed files · 2 run, 2 skipped · ~2 runner min, ~60s wall, ~$0.01
  run   pricing:test     TEST_IMPORTS_CHANGED_FILE: services/pricing/pricing/tax.py [1 of 2 test files]
  run   web:unit         DECLARED_EDGE (web -> pricing: web calls the pricing service over HTTP): services/pricing/pricing/tax.py
  skip  2 × NOT_AFFECTED

$ gate decide --tier ready --base main --head WORKTREE --explain web:integration
web:integration is skipped: NOT_AFFECTED
```

## The idea in four lines

- **It fails open.** If gate cannot prove a check is unaffected, the check runs.
  A file no rule claims, an import it cannot resolve, a lockfile change: all
  widen the decision, never narrow it.
- **It explains itself.** A skip is `NOT_AFFECTED`, `LEDGER_HIT` or
  `DEFERRED_TO_TIER`, never a probability. `--explain` and `--json` give the
  evidence.
- **It never runs the same thing twice.** A check's input hash is built from
  git blob ids. Once a hash has passed, a rebase, a rerun or a release PR with
  the same content is a `LEDGER_HIT`.
- **It earns trust per check.** New checks start in shadow mode: everything
  still runs, and the record notes what would have been skipped. `gate learn`
  promotes a check only after enough real failures with zero misses, and
  demotes it on any miss.

## Try it in a few minutes

Needs Rust, git, Node and Python 3 (the example's tests use `node --test` and
`unittest`). The first `cargo install` compiles for about two minutes.

```bash
cargo install --git https://github.com/anunay999/gate
git clone https://github.com/anunay999/gate
cp -r gate/examples/monorepo /tmp/demo && cd /tmp/demo
git init -q -b main && git add -A && git commit -qm baseline

# break the Python tax rate, uncommitted
sed -i.bak 's/RATE = 0.2/RATE = 0.25/' services/pricing/pricing/tax.py && rm services/pricing/pricing/tax.py.bak

gate decide --tier ready --base main --head WORKTREE   # what must run, and why
gate check --changed --base main                       # run exactly that locally
```

`gate check` runs only the selected checks, and inside `pricing:test` only the
test file that imports `tax.py`:

```
gate: pricing:test · cd services/pricing && python3 -m unittest ...
gate: FAIL pricing:test · rerun: cd services/pricing && python3 -m unittest ... · why it ran: gate decide --explain pricing:test
gate: web:unit · node --test apps/web/test/unit.test.mjs
gate: 1 of 2 checks failed: pricing:test
```

Other changes in the same example, all real output:

| Change | Decision |
| --- | --- |
| `docs/notes.md` | `skip 4 × NOT_AFFECTED` (a `none` rule claims docs) |
| `apps/web/src/banner.mjs` (no test imports it) | `web:unit` runs; `web:integration` skipped |
| `apps/web/test/fixtures/catalog.json` | `web:integration` runs whole: `UNMAPPED_FILE_IN_SCOPE` |
| `Makefile` (no project owns it) | all 4 run: `UNCLAIMED_FILE: Makefile` |
| Same content again after a passing `gate check` | `skip 3 × LEDGER_HIT` |

`cargo test --release` applies the example's seven seeded regressions, checks
each decision, then runs the real tests: every selected check must catch the
break, and every skipped check must still pass.

## How it decides

```
base tree + head tree + ci.config.json
  → facts     project graph · file→test import map · input hash per check
  → Layer 1   required set: rules, fails open            (authoritative)
  → Layer 2   ranking: failure rate × proximity          (can add, never remove)
  → record    → CI matrix · local hook · gate job · replay · cost
```

1. **Required set.** Built from the workspace graph (`package.json` workspaces,
   `pyproject.toml`), path rules, declared cross-language edges, database
   schema globs and, for `mapped` suites, a TS/JS and Python import map down
   to test files. The first matching reason wins and goes in the record.
2. **Ranking.** A fixed score (`0.6 × recent failure rate + 0.4 × proximity`)
   can pull a heavy check forward into the push stage. The code path only
   moves items from deferred to run. No model sits in the selection path.

Checks are required from a stage onward: `local` (pre-push hook), `push`
(every push to a draft), `ready` (leaving draft, a label, or `merge_group`),
`main`, `release`. Ready and main run the full required set, so a bad ranking
costs time, never correctness. The generated workflow has no `paths:` filter. One `gate` job always runs per
required check name and passes only if a record for the head SHA exists, was
made under this config, and everything it requires passed or is a confirmed
ledger hit. That removes the two classic traps: a workflow skipped by `paths:`
leaves a required check pending forever, and a job skipped by `if:` reports
success.

Full design, reason codes and config schema: [`docs/DESIGN.md`](docs/DESIGN.md).

## Prove it on your history first

```bash
gate fetch --github-repo owner/repo --workflow ci.yml --since 2026-01-01 --out .gate/history
gate replay --history .gate/history --records .gate/records --out replay.md
gate records .gate/records          # every record must recompute byte for byte
gate learn --report replay.json     # propose promotions and demotions
```

The replay decides every historical commit with every check enforced and
compares with what CI actually found. A **miss** is a real (non-flaky) failure
on a commit where gate said `NOT_AFFECTED`. That number must be zero. The
report prints a 95% upper bound on the miss rate per check (zero misses in
`n` failures bounds it below `3/n`), so a check with four clean failures is
shown as having proven almost nothing.

Excerpt from a replay of a synthetic history: the example's seven regressions,
each committed then reverted on `main`, every check really run on every commit
(job durations were assigned, not measured).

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

`gate learn` turns the report into a reviewed config change. The default bar
for promotion is 300 non-flaky failures with no miss (below 1% at 95%
confidence). Durations and failure rates go to `.gate/history.json` without
review, because they can only reorder work. Anything that lets a check skip is
a diff to `ci.config.json`, which you put behind `CODEOWNERS`. An agent may
open that pull request; it cannot approve it.

Limits of replay, and the full workflow: [`docs/REPLAY.md`](docs/REPLAY.md).

## Built for agents

- `gate check --changed` runs locally what CI will require. A local pass
  counts in CI only through the ledger: same check, same input hash.
- `gate decide --json` and `gate diagnose --json` give machine-readable output
  with a fixed set of reason codes.
- A failing check ends with the check, the command to reproduce it, and why it
  ran.
- `gate diagnose` turns JUnit reports, timings and replay history into
  findings an agent can act on: `broken`, `flaky` (failed and passed on the
  same content: do not touch product code), `slow`, `imprecise`, `structure`.
- `gate guide` prints the operating manual ([`docs/AGENTS.md`](docs/AGENTS.md)).

```
$ gate diagnose
STRUCTURE math:test
          The check takes 60 s but is first required at the push tier
          fix: It is fast enough to give its answer earlier. Set `from` to "local" (config change: needs review)
```

## Use it in your repo

```bash
gate init        # writes ci.config.json (all checks in shadow) and .github/workflows/gate.yml
gate decide --tier ready
gate hook        # optional: pre-push hook that runs the local stage
```

`gate init` derives checks from each project's scripts (`lint`, `typecheck`,
`fmt:check` → `local`; `test` → `push`; `build`, `test:integration`,
`test:e2e` → `ready`) and from Ruff and pytest for Python. Commit the config,
the workflow and `.gate/`. The generated workflow runs next to your existing
CI until you trust it.

In GitHub Actions, the action in this repo builds the binary with the runner's
`cargo` on first use and restores it from the cache after that:

```yaml
- uses: anunay999/gate@main
  with:
    decide: true   # optional: also run `gate decide --tier auto`
```

| Command | What it does |
| --- | --- |
| `gate decide [--explain C] [--json] [--out F]` | Decide; `--out` writes the record, `--replay <record>` recomputes one byte for byte |
| `gate check --changed [--dry-run]` | Run locally what CI will run, uncommitted changes included |
| `gate map <check>` | What a mapped suite's tests import, and what the map could not resolve |
| `gate generate [--check]` | Write the workflow from the config, or fail on drift |
| `gate fetch` / `replay` / `records` / `cost` | Pull Actions history, re-decide it, verify records, attribute runner cost |
| `gate score` | Score a replay against targets, or `--compare` two replays to see what a change moved ([docs/BENCH.md](docs/BENCH.md)) |
| `gate learn [--apply]` | Promote, demote, refresh estimates from a replay report |
| `gate diagnose [--json]` | Broken, flaky, slow, imprecise and structural findings with a fix each |
| `gate init [--update]` / `gate guide` | Derive the config; print the agent guide |

## Why it is fast

One binary, no daemon, no service; the only network call is `gate fetch`
(through `gh`). Files are read from git objects by blob id, so a historical
tree needs no checkout or install, and an import parse is cached by blob id
across commits. On the example repo `gate decide` takes about 22 ms end to end
on a 4-core VM. That repo is tiny: treat it as a floor, not a promise.

## How it compares

gate composes with these. A check's `command` can be `turbo run`, `nx run` or
`bazel test`.

| Tool | Better than gate at | Where gate differs |
| --- | --- | --- |
| `paths:` filters | Zero setup | No transitive dependencies, no test-file level, and the pending-required-check trap |
| Nx / Turborepo affected | Task orchestration, remote caching, plugins for many languages | Goes below project level to test files, explains every skip, replays history |
| Bazel, Pants, Buck | Hermetic, exact dependency graphs and remote execution. If you have one, it is more precise | For repos that will not adopt a build system; reads existing manifests and imports |
| Merge queues | Ordering and batching merges | gate decides what runs; its ready stage triggers on `merge_group` |
| ML predictive test selection | Skipping more on very large suites | No model in the safety path: rules decide, statistics only decide when a rule has earned trust |

## What it does not do

- **GitHub Actions only.** Other CI providers have no adapter.
- **TypeScript/JavaScript and Python only.** Projects come from `package.json`
  and `pyproject.toml`; anything else must be declared in the config and gets
  project-level decisions, no import map.
- **Imports are parsed with regular expressions, not a compiler.** A file read
  with `fs` or `open` is invisible unless it sits where the tests' code lives
  (the whole suite runs) or is declared in `inputs`. Shadow mode exists to find these.
- **No remote cache lookups.** `CACHE_HIT` is in the schema; nothing emits it
  yet. Deduplication is through the ledger only.
- **No retry or quarantine of flaky tests.** Replay and diagnose classify them.
- **No deploy stage** (it returns an error), and no runner-size recommendations.
- **The graph reads `package.json` workspaces.** Globs that live only in
  `pnpm-workspace.yaml` go in the config's `workspaces` field.
- **It does not write `CODEOWNERS`.** Without it, an agent can relax its own
  gate by editing `ci.config.json`.

## Benchmarks

The bench harness in `bench/` fetches a repository's CI history, replays it and
scores it ([docs/BENCH.md](docs/BENCH.md)). The synthetic row runs in `cargo test`;
rows for public repositories are added by `bench/run.sh <name>`.

| Repository | Decisions replayed | Failures | Misses | Caught at push | Runner minutes per merged pull request |
| --- | ---: | ---: | ---: | ---: | ---: |
<!-- bench:start -->
| Synthetic workspace (8 packages, 30 pull requests, seeded breaks with known ground truth) | 85 | 32 | 0 | 100% | −53.9% |
<!-- bench:end -->

## License

Apache-2.0. See [LICENSE](LICENSE).
