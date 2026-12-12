# gate: design

`gate` gives a TypeScript/Python monorepo a CI structure for teams where
agents open and push most pull requests. Its centre is a decision engine: for
every commit it decides what must run, what may run early, where, on what
runner and why, and writes that down as a record anyone can replay.

How to measure it on your own history is in [REPLAY.md](REPLAY.md). For the
production prerequisites checklist, phased rollout playbook, 10× agentic
guidelines, and operational runbook, see [ADOPTION.md](ADOPTION.md). What v0
does not do yet is listed under [Scope](#scope).

## Architecture

```
            git trees (base, head)      ci.config.json
                    │                         │
                    ▼                         ▼
   ┌──────────────────────────────────────────────────────┐
   │ facts   (pure function of content)                   │
   │   project graph ── file→test map ── input hashes     │
   │   per check: affected? why? which test files? hash   │
   └──────────────────────────┬───────────────────────────┘
        ledger / cache answers │  history (durations, failure rates)
              (recorded)       ▼          (recorded)
   ┌──────────────────────────────────────────────────────┐
   │ decide  (pure: no clock, network or randomness)      │
   │   Layer 1 required set → mode → tier → Layer 2 rank  │
   └──────────────────────────┬───────────────────────────┘
                              ▼
                       decision record
        ┌───────────┬─────────┼───────────┬─────────────┐
        ▼           ▼         ▼           ▼             ▼
   plan matrix   gate job   local hook   replay/shadow  cost report
```

Two steps, split on purpose:

- **`facts`** (`src/engine.rs`) reads two git trees and the config. Everything
  it reads is addressed by tree or blob id, so it depends on content and never
  on a working directory. Import parses are cached by `(lang, blob_oid)` in
  memory and persisted to `.gate/parse-cache.json` (plus mirrored under
  `--git-common-dir` across parallel git worktrees, and cached in CI): the same
  file content is never parsed twice across commits or runs. In `gate/0.5`,
  root toolchain pins (`.nvmrc`, `.node-version`, `.python-version`,
  `rust-toolchain*`, `.tool-versions`, `mise.toml`, `go.mod`/`go.work` version
  directives, `Dockerfile` `FROM` lines) and optional `envFiles` globs fold
  directly into the check input hash with zero extra git subprocesses.
- **`decide`** takes the facts plus two things that are not content: the
  ledger/cache answers and the history. Both are written into the record, so a
  replay feeds `decide` the recorded answers and must reproduce the record
  byte for byte.

The engine is a library and a CLI. No service is required. The only network
adapter is `gate fetch`, which shells out to `curl` for Actions history.

### Why the graph is read from manifests and not from `turbo query`

The brief says to integrate Turborepo, not rebuild its graph. v0 reads
workspace manifests itself (`src/graph.rs`) for one reason: replay has to
rebuild the graph of thousands of historical trees, and `turbo query affected`
needs a checkout of each one. Reading `package.json` and `pyproject.toml` blobs
straight from the git tree takes milliseconds and needs no checkout or install.

What is traded away: Turborepo's task-level inputs and its hashing. To keep the
two honest, `gate graph --verify-turbo <base>` compares this adapter's affected
projects with `turbo query affected` on a checked-out head and fails if
Turborepo names a project this adapter missed. That command is written but was
not exercised here (Turborepo was not installed in the build environment).
Using the Turborepo remote cache for cacheable tasks is an adapter still to
write; v0 dedupes through the ledger only.

## The tier model

| Tier | Trigger | Runs | Where |
| --- | --- | --- | --- |
| `local` | pre-push hook, `gate check --changed --tier local` | Checks with `"from": "local"` that the change affects | Developer or agent machine |
| `push` | Every push to a draft pull request | Affected checks with `from` ≤ push, plus deferred heavy checks the ranking pulls forward (up to `ranking.pushBudget`, or by the expected-cost rule with a schema-2 model) | CI |
| `ready` | PR leaves draft, gets the ready label, or a `merge_group` event | The full required set on the head SHA | CI |
| `main` | Push to the default branch | The full required set of the merge commit against its first parent | CI |
| `release` | PR into a release branch | Only checks whose input hash has no pass in the ledger | CI |
| `deploy` | — | v1 | — |

A local result counts only through the ledger: same check, same input hash. A
claim that something passed locally is never trusted.

A check is required from its `from` tier onward. The ready and main tiers
always run the full required set, so a wrong ranking costs time, never
correctness.

## Layer 1: the required set

A check is affected when the first of these matches. Each is a reason code in
the record.

| Order | Code | Meaning |
| --- | --- | --- |
| 1 | `GLOBAL_INVALIDATOR` | A file in `globalInvalidators` changed (lockfile, root config, the gate config, generated workflows). Every check runs |
| 2 | `UNCLAIMED_FILE` | A changed file belongs to no project, rule, database or declared input. Every check runs |
| 3 | `RULE_MATCH` | A path rule names this check, or names `all` |
| 4 | `DATABASE_CHANGED` | Schema or migrations of a database the check uses changed |
| 5 | `DECLARED_INPUT_CHANGED` | A declared non-code input changed |
| 6 | `ALWAYS` | The check is `kind: always` |
| 7 | `TEST_FILE_CHANGED`, `TEST_IMPORTS_CHANGED_FILE`, `TEST_READS_CHANGED_FILE` | Mapped checks: a test file, a file its tests import, or a file its tests read at run time (declared in `reads`), changed |
| 7 | `UNDECLARED_FILE_READ` | Mapped checks: a test reaches a file that reads files no `reads` entry names, so that test file runs on every change to the project |
| 7 | `UNMAPPED_FILE_IN_SCOPE` | Mapped checks: a non-code file changed where the tests' code lives |
| 7 | `MAP_FALLBACK` | Mapped checks: the map is incomplete, so the check is treated as a project check |
| 8 | `PROJECT_CHANGED`, `DEPENDENCY_CHANGED`, `DECLARED_EDGE` | Project checks: the project, a project it depends on, or the target of a declared cross-language edge changed |

Reasons a check does not run:

| Code | Meaning |
| --- | --- |
| `NOT_AFFECTED` | None of the above matched |
| `LEDGER_HIT`, `CACHE_HIT` | The check's exact input hash already passed |
| `DEFERRED_TO_TIER` | Required, but from a later tier than this one |

Reasons a check runs although Layer 1 does not require it here:

| Code | Meaning |
| --- | --- |
| `SHADOW_MODE` | The check is not enforced yet. `wouldSkip` carries what an enforcing decision would have done |
| `RANKED_HIGH_RISK` | Layer 2 pulled a deferred check into the push tier |

### The file → test map

For `kind: mapped` checks, `src/imports.rs` walks the transitive imports of
every test entrypoint.

- **TypeScript/JavaScript:** `import`/`export … from`, `require`, dynamic
  `import()` with a literal, and `jest.mock`/`vi.mock`/`mock.module`. Resolves
  relative paths, `tsconfig` `paths` and `baseUrl` (through `extends`), `.js` →
  `.ts`, index files, and workspace package names. An import of a workspace
  package depends on the whole package and everything it depends on.
- **Python:** `import` and `from … import`, absolute and relative, against the
  project root, `src/` and declared roots. Every `conftest.py` above a test
  file and every package `__init__.py` on the way down is included.
- Setup files a runner loads without an import (`jest.config.*`,
  `vitest.setup.*`, `*global-setup*`, preload files, Jest `__mocks__`) are
  implicit entrypoints.
- **Run-time reads.** A file that imports `fs`, a glob library or
  `child_process`, or calls `import.meta.glob`, `Bun.file`, `process.cwd()` or
  `require` with a variable, reads files no import names. The check's `reads`
  maps such a file (a glob) to the globs it reads: a change there selects the
  tests that reach the reader (`TEST_READS_CHANGED_FILE`), and it is part of
  their hash. An empty list says it reads nothing in the repository.

The map may be imprecise in one direction only. These all widen the decision:

| Situation | What happens |
| --- | --- |
| A relative or aliased import does not resolve | `UNRESOLVED_IMPORT` fallback: the check becomes a project check |
| An import with a computed path, not declared in `dynamicImports` | `DYNAMIC_IMPORT` fallback: same |
| A reached file reads files at run time, not declared in `reads` | Only the test files reaching it run on every change to the project (`UNDECLARED_FILE_READ`, fallback `UNDECLARED_READ`); the rest of the map stays precise. `gate diagnose` names the file and the entry to add |
| An import of a build output (`generated`) | Depends on the whole project that owns the path |
| An import of a build output listed in `generatedSources` | Depends on the files it is built from; if one of those patterns matches no file, on the whole project |
| A non-code file changes where the tests' code lives | The whole suite runs (`UNMAPPED_FILE_IN_SCOPE`) |
| No entrypoint matches | `NO_ENTRYPOINTS` fallback |

Every fallback is listed in the record's `fallbacks`.

**Test-file selection.** When the only reason is an import reach, the run item
carries `files`: the test files whose imports reach a changed file, and
`fileReasons`: each selected file's own code. The check's command receives them
in `GATE_FILES`. Any other reason runs the whole suite.

### Content hashes and the ledger

Each check has an input hash: sha256 over its id, its command and the sorted
`(path, blob id)` of every file it reads. For a project check that is the
project, everything it depends on, global invalidators, declared inputs,
database globs and rule paths. For a mapped check with a complete map it is
only what the tests can reach. Files a `none` rule claims are left out, so a
README edit does not change a hash. A file nothing claims is mixed into every
hash, so a ledger hit can never skip what the fail-open rule just selected.

The ledger (`.gate/ledger.jsonl`) stores `(check, hash) → passed`. A release
PR, a rebase with no content change and a re-run are all hits. In the generated
workflow it travels through `actions/cache`.

## Layer 2: ranking

v0 ships a deterministic score and no trained model:

```
score = 0.6 × recent failure rate of the check + 0.4 × proximity
```

Proximity is 1.0 when the change is in the check's own code, 0.5 for a
dependency or rule, 0.2 for a global invalidator. At the push tier, up to
`ranking.pushBudget` deferred checks with a score of at least
`ranking.minScore` are pulled forward as `layer: "ranked"`, highest score per
estimated runner minute first. `ranking.pushMinutes`, when set,
caps the estimated runner minutes they bill together; a mapped check counts
only the test files it would run. Ranking cannot
remove an item: the code path that applies it only moves items from "deferred"
to "run".

No LLM is in the selection path. A committed `.gate/model.json` replaces the
score with a learned probability; see [Prediction](#prediction).

## Prediction

Advisory models, all in one committed file, `.gate/model.json`:

| Model | Predicts | Used by |
| --- | --- | --- |
| Evidence ranker (model schema 2, the default) | P(this check fails on this commit), calibrated, from evidence gate has seen | The push tier's expected-cost rule |
| Failure ranker (schema 1) | P(this check fails on this diff) | The push-tier budget: the score becomes the probability in percent |
| Flaky predictor | P(a failure of this check is flaky) | `flaky` on each run item of a record; `gate diagnose` findings |

**Advisory only.** No model can remove work. The ranker's output goes through
the same code path as the formula, which only moves items from "deferred" to
"run"; the required set, the ready and main tiers and every skip reason are
computed before it and do not read it. The flaky predictor never retries
anything: it words a finding ("retry once" at 50% or more, otherwise
"investigate").

### What the evidence ranker predicts

By default, a non-flaky failure of the check on this commit. `--transition-label`
trains on transitions instead: failures the commit caused, where the check's
latest main result was not a failure and those exact inputs had not failed
before, which is the event pulling a check forward saves a cycle on. On a
held-out period the failure label ranked transitions better than the
transition label did (the transitions are most of the failures, and the
failure label has more positives to learn from), so it is the default; the
report gives AUC on both.

### Evidence: what gate itself has seen

The evidence ranker reads counts of recent results, kept by `risk::RiskState`
and recorded in each decision as `inputs.evidence`:

| Feature group | From |
| --- | --- |
| Windowed counts per check | Pull request failures and transitions in the last 1, 3, 7 and 21 days, runs, smoothed all-time and decayed rates, hours since the last transition |
| Main state | Main failures per window; whether the latest main result was a failure |
| Per path key | Transitions, failures and runs of the check when each changed path key (first two directories) changed, and the most transitions under one changed top-level directory |
| Same pull request | The check's latest result at an earlier push of this pull request, the same when the inputs were identical, earlier pushes, whether an earlier push failed anything |
| Change metadata | Changed files and lines, path keys, share of test, doc and config files |
| Author and message | Transition rate of the author bucket (a hash into 256 buckets) and of the most telling subject-token bucket (a hash into 4096) |
| Layer 1 and cost | Proximity, reason code, the recorded recent failure rate, billed minutes |
| History frozen in the model | The schema-1 tables: the check's failure rate and decayed rate, and its path-key rates, over every CI result the model was trained on |

**Only what a decision ran.** The state learns a result only if a gate decision
would have produced it: on an early push, the checks the push decision ran; on
the last push (the ready tier) and on main, the checks the full decision ran. A
result becomes visible when the check would have finished (its start plus its
estimated duration). So "the previous push failed this check" is known only if
the push tier ran the check there, which is what a deployed gate knows; a check
nobody ran stays unknown. The history tables frozen in the model are the one
exception: they come from the CI history the model is trained on, from before
gate decided anything, and never update.

The clock is the commit's time (`git log -1 --format=%ct`), not the wall clock,
so the same commit reads the same evidence. Live, `gate decide` reads the state
from `.gate/risk.json` beside the model, which `gate train` writes; without it
the counts are zero. The state is as fresh as the last `gate train`, and
`gate decide` does not yet gather the pull request's earlier results, so live
the same-pull-request features are missing; `gate replay` keeps the state
current commit by commit and has them. Pull requests are kept by a hash of their id and authors by
bucket, so neither file names a person or a branch.

### The expected-cost rule

With a schema-2 model, the push tier pulls a deferred check forward when

```
P(it fails) x late cost > billed minutes of running it now
```

The late cost is what a failure found only at the ready tier costs: the full
(ready) decision's billed minutes plus one more push decision's, averaged over
the training history by `gate train` and stored in the model as
`lateCostMinutes`. `ranking.lateCostMinutes` overrides it: it is the one knob,
and raising it buys catches at push for runner minutes. `ranking.pushMinutes`
stays a hard cap on what the pulled checks bill together; `pushBudget` and
`minScore` belong to the budget rule that the formula and schema-1 models use.
The rule needs calibrated probabilities, so the trees' output goes through an
isotonic calibration fit on the last fifth of the training window. The score is
compared in thousandths, through integers, and the record holds it to three
decimals.

### Training

`gate replay --export-rows rows.jsonl` writes one row per (commit, check) once;
everything after that runs from the file in seconds. `gate train` walks commits
in time order through the same `RiskState` the replay keeps, so every row's
evidence is what a decision would have read then. Labels may look forward (a
failure whose exact inputs passed anywhere is flaky); features never do.

The learner is gradient-boosted trees written in this crate: logistic loss,
depth-3 trees, quantile-binned splits with a learned direction for missing
values, a fixed seed for row subsampling, the tree count chosen by log loss on
the last fifth of the training window. The evidence ranker trains on the
deferred candidates of an adaptive rolling window (`--window-days 30` by
default, expanding through `[45, 60, 90]` up to `--max-window-days 90` only
when fewer than `--min-positives 20` positive training examples exist in the
30-day window so low-volume repos never starve), with deterministic exponential
recency decay (`--half-life-days 14`, using platform-independent `det_exp`) on
training rows while validation and calibration slices remain unweighted, and
optional negative downsampling (`--neg-rate`, weighted back up).

**Evaluation** is a strict time split: the window before the first 60% of
commits trains, its last fifth calibrates, the rest is held out and the history
tables are frozen where the held-out period starts. The report gives, for
budgets of extra billed minutes per push ordered by score per minute and for
the expected-cost rule at several late costs, the share of pull request
failures caught at push and the total cost per push (extra minutes plus the
late cost of every failing push caught only at ready), for the formula, the
schema-1 model, the evidence ranker and an oracle; AUC and PR-AUC on failures
and on transitions; calibration by decile; feature importance (share of split
gain); and with `--ablations`, the same numbers with the other label, other
windows, downsampling, each feature group left out or alone, and counts built
from every CI result (which a deployed gate cannot know). The shipped model is
the same recipe on the latest window; `--measured-model` writes the evaluated
one instead, so `gate replay --holdout-from <first held-out commit>` can
measure it on a period it never saw.

**Determinism.** The model is data, not code: trees, thresholds, calibration
steps and frozen tables. Its sha256 joins the policy hash and is written to
`record.model`, so `gate decide --replay` refuses a record decided under
another model and reproduces one decided under the same model byte for byte;
the evidence it read is in the record, so the state is not needed to replay
it. Scoring adds leaf values and takes a sigmoid built from additions and
multiplications only, and the evidence is integers, so no libm difference can
change a record. Retraining is deterministic too: the same rows and seed give
the same file.

**Turning it off.** Delete `.gate/model.json`. A file that does not load is
reported and ignored, so the engine falls back to the formula (fail-open), and
records and policy hashes are exactly what they were without a model.

## The decision record

```json
{
  "schema": 1,
  "policy": "sha256:…",
  "model": null,
  "inputs": {
    "base": "…", "head": "…", "mergeBase": "…", "tree": "…",
    "tier": "push", "event": "pull_request", "changedFiles": 2,
    "lookups": { "web:integration": { "hash": "…", "hit": "ledger" } },
    "history": { "web:integration": { "p50Seconds": 170, "failPermille": 170 } }
  },
  "run": [
    {
      "check": "web:integration", "where": "ci", "runner": "small", "shards": 1,
      "layer": "required",
      "reason": { "code": "TEST_IMPORTS_CHANGED_FILE", "files": ["apps/web/src/search.mjs"] },
      "hash": "…",
      "files": ["apps/web/test/search.integration.test.mjs"], "filesTotal": 2,
      "estSeconds": 30
    }
  ],
  "skipped": [
    { "check": "pricing:test", "reason": { "code": "NOT_AFFECTED" } },
    { "check": "web:e2e", "reason": { "code": "DEFERRED_TO_TIER", "tier": "ready" } }
  ],
  "fallbacks": [],
  "estimate": { "runnerMinutes": 1, "wallSeconds": 30, "usd": 0.01 }
}
```

- `policy` is the sha256 of the engine version and the canonical config.
- `inputs.lookups` and `inputs.history` are the only non-content inputs, and
  only the entries the decision used. With a schema-2 model, `inputs.evidence`
  holds the counts it read (see [Prediction](#prediction)).
- `score` appears only on ranked items. Required items have a reason, never a
  probability.
- `gate decide --replay <record>` refuses a config whose policy hash differs,
  then requires byte-identical output.

## Config schema (`ci.config.json`)

`ci.config.ts` is also accepted: it is evaluated once to JSON by bun or node,
and the JSON is what gets hashed. The engine policy tag is `gate/0.5`.

| Field | Meaning |
| --- | --- |
| `schema` | `1` |
| `defaultBranch`, `releaseBranches` | Branch names for the main and release tiers |
| `mode` | `shadow` (default) or `enforce`; each check may override |
| `workspaces`, `projects` | Extra workspace globs; projects no manifest declares |
| `edges` | Cross-language edges: `{from, to, why}` |
| `globalInvalidators` | Globs whose change selects everything |
| `envFiles` | Optional globs folded into the per-tree toolchain/environment fingerprint (changes also trigger `GLOBAL_INVALIDATOR`) |
| `rules` | `{paths, run, why}`; `run` is check ids, `all` or `none` |
| `databases` | Name → schema and migration globs |
| `generated` | Build outputs that are not committed |
| `generatedSources` | Build output (a glob) -> the committed files it is built from, such as the bundler's entry and the build script |
| `checks` | See below |
| `runners` | Name → `{label, vcpu, usdPerMinute, billingUnitSeconds}`: the price table |
| `ranking` | `{pushBudget, minScore, pushMinutes, lateCostMinutes, explorePermille}`; `lateCostMinutes` only with a schema-2 model; `explorePermille` deterministically audits deferred checks at push |
| `requiredChecks` | `{name, checks}`: one commit status the gate job posts per required check name |
| `readyLabel` | Label that moves a pull request to the ready tier |
| `setup`, `services`, `install` | Shell setup lines, service containers by need, and how CI gets the binary |
| `ledgerBackend` | `cache` (default, Actions cache + artifact snapshot) or `git-ref` (orphan `refs/gate/ledger`) |
| `batchSeconds` | Optional duration threshold (seconds) to bin-pack short checks sharing a runner & service profile into one job |
| `baseConfig` | When `true`, `plan` runs `--base-config` so PRs evaluate against `base_sha:ci.config.json` and cannot weaken their own rules |
| `maintain` | Optional self-maintaining CI workflow config: `{enabled, schedule, windowDays, workflow, proveChecks, proveMutants, maxEscapesPerYear, branch}` |
| `ciIgnoreJobs`, `ciInfraSteps` | For replay: aggregate job names, and step names whose failure is infrastructure |

Per check:

| Field | Meaning |
| --- | --- |
| `project`, `kind` | Owning project; `project` (default), `mapped` or `always` |
| `command` | What runs. Receives `GATE_FILES`, `GATE_SHARD`, `GATE_SHARDS` |
| `entrypoints`, `inputs`, `unaffectedBy`, `alsoProjects`, `dynamicImports`, `reads` | Mapped checks: test globs, non-code inputs, files proven irrelevant, extra projects loaded from source, declared targets of computed imports, and what a file reads at run time (`{ "<file glob>": ["<glob>", …] }`) |
| `needs`, `databases` | Services, and databases whose schema invalidates the check |
| `from` | Earliest tier where the check is required (default `ready`) |
| `runner`, `shards`, `estimateSeconds` | Sizing and the fallback duration |
| `mode` | Per-check `shadow` or `enforce` (overrides top-level `mode`) |
| `junit` | JUnit reports the command writes. `gate run` reads them to name failing, flaky and slow tests |
| `shardFiles` | Timings file key and test file glob, for time-based shards |
| `semanticHash` | Opt-in comment/whitespace/docstring-insensitive hashing (fails open to raw blob hashes on parse uncertainty) |
| `symbolMap` | Opt-in static symbol and pure barrel-file pruning for mapped suites |
| `quarantine` | Explicit reviewed quarantine entries `{test, why, fixedIn, expires}` (run non-blockingly; expired entries flagged by `gate diagnose`) |
| `ciJobs` | Names the check's job had in hand-written CI, for replay |

Unknown fields are rejected, so a typo cannot silently disable a rule.

## Generated workflow

`gate generate` writes `.github/workflows/gate.yml` (and, with `--maintain` or
`maintain.enabled: true`, `.github/workflows/gate-maintain.yml`):

- **`plan`** checks the workflow for drift, restores the ledger and persistent
  OID parse cache (`.gate/parse-cache.json`), runs `gate decide --tier auto`,
  saves the parse cache under a content-addressed key, uploads the record +
  ledger snapshot, and emits one matrix per service profile.
- **`run-<profile>`** (one per distinct `needs` set) is a matrix job that runs
  `gate run` for each item (or batch of short checks when `batchSeconds` is set).
  There is no generated `if:` per path.
- **`gate`** (`verify`) runs once with `if: always()`. It records passes in the
  ledger, compacts stale entries (`gate ledger compact --max-age-days <ttl>`,
  default 30), saves/syncs the ledger, then posts one commit status per name in
  `requiredChecks`: `success` only when a record for the head SHA exists, was
  made under this commit's policy at tier `>= ready`, and every item the name
  covers passed with the recorded hash or is a verified ledger hit; `pending`
  (exit `3`) for draft PRs awaiting the ready tier. One job rather than one per
  name, because every job bills at least a full minute on every push. Posting
  needs `statuses: write`, which a pull request from a fork does not get: its
  required statuses stay pending until a maintainer reruns it from a branch.
- `concurrency` with `cancel-in-progress` cancels the superseded run of a pull
  request.
- **`gate-maintain.yml`** (opt-in weekly schedule + `workflow_dispatch`): runs
  `gate init --update`, fetches the last `windowDays` (default 30) of CI
  history, replays, runs `gate learn --policy risk-budget --apply`, retrains
  `.gate/model.json` on the 30-day adaptive window, runs `gate prove --mutate`
  on configured `proveChecks`, compacts the ledger, regenerates workflows, and
  opens/updates a single reviewable pull request on `maintain.branch` if any
  tracked file changed.

A workflow skipped by `paths:` leaves a required check pending forever, and a
job skipped by `if:` reports success. Both traps are gone because the workflow
has no `paths:` filter and the job that posts the required names always runs
and demands proof.

Changes to `ci.config.json`, `gate*.yml`, and `.gate/model.json` should be
owned in `CODEOWNERS`, or an agent can relax its own gate. `gate` does not
write `CODEOWNERS` (see [ADOPTION.md](ADOPTION.md)).

## How each problem maps to a feature

| # | Problem | Feature | Status |
| --- | --- | --- | --- |
| 1 | Every push reran every heavy suite | Push tier defers heavy checks; `cancel-in-progress` | v0 |
| 2 | Release PRs re-ran tested commits | Release tier runs only hashes with no ledger pass | v0 |
| 2 | CI and deploy both built images | Build once by content hash | v1 |
| 2 | Package tests ran in two jobs | One check per id; a hash runs once | v0 |
| 3 | Deploy ignored the change set | Deploy tier from input hashes | v1 |
| 4 | Wrong runner sizes, sub-minute jobs | Price table with billing unit; cost report flags short jobs; runner recommendations | report v0, recommendations v1 |
| 5 | Slow typecheck and lint | Config-level: point `command` at TypeScript 7 `tsc` and Oxlint | not automated |
| 6 | Shards split by file count | `gate shard`: JUnit durations, longest-first packing, `pytest-split` export | v0 |
| 7 | The integration suite is where most real failures are | It stays in the required set of ready and main; the map only narrows which files run | v0 |
| 8 | No merge queue | Ready tier triggers on draft state, a label, or `merge_group` | v0 |
| 9 | Required-check traps | An always-running gate job that demands a record | v0 |
| 10 | No cost visibility | `gate cost` | v0 |

## How the system improves itself

The engine never learns in the selection path. It learns around it, in a loop
that turns outcomes into evidence and evidence into a reviewed config change.

```
 decide ──► run ──► outcomes (CI history, JUnit timings)
    ▲                         │
    │                         ▼
 ci.config.json ◄── gate learn ◄── gate replay  (misses, flaky, durations)
 (reviewed PR)        │
                      └──► .gate/history.json, .gate/journal.jsonl  (no review needed)
```

| What is learned | From | Effect | Can it skip a needed check? |
| --- | --- | --- | --- |
| Durations per check and per test file | JUnit reports, job timings | Shard packing, estimates, cost | No |
| Failure rate per check | Non-flaky outcomes | Push-tier ranking | No: ranking only adds |
| Ranking and flaky models (`.gate/model.json`, `.gate/risk.json`) | Replay rows, `gate train` | Push-tier ranking; flaky findings | No: ranking only adds, flaky only advises |
| A check has earned enforcement | 300 failures, zero misses | Proposed `mode: enforce` | Only after a person merges it |
| A check missed | Any miss | Proposed `mode: shadow`, naming the uncovered files | It widens |
| Where precision is lost | Fallbacks, unclaimed files, global-invalidator share | A list of rules worth writing | No |

Two separate speeds, on purpose. Advisory state updates on every run with no
review, because the worst it can do is run the wrong thing early. Anything that
lets a check skip is a diff to `ci.config.json`, which runs every check and
goes through `CODEOWNERS`. An agent can run `gate learn --apply` and open that
pull request; it cannot approve it.

This is the shape of Google's TAP and Meta's predictive test selection with
the model removed from the safety path: selection is a reviewed rule, and the
statistics only decide when a rule has earned trust.

### `.gate/`: the engine's memory

| File | Committed | What it is |
| --- | --- | --- |
| `.gate/history.json` | Yes | Median duration and failure rate per check. Read by `decide`, written by `gate learn` |
| `.gate/journal.jsonl` | Yes | Append-only log: one line per `gate learn` run with its window, policy hash and every step proposed or applied |
| `.gate/model.json` | Yes, when trained | The advisory ranking and flaky models. Written by `gate train`; its hash is part of the policy |
| `.gate/risk.json` | Optional | The results gate has seen, which a schema-2 model reads as evidence. Written by `gate train`; not part of the policy, because each record holds the evidence it read |
| `.gate/timings.json` | Optional | Per-test-file durations for shard packing |
| `.gate/ledger.jsonl` | No (CI cache / `git-ref`) | `(check, input hash)` pairs that passed (also mirrored under `--git-common-dir` across parallel worktrees) |
| `.gate/parse-cache.json` | No (CI cache) | Persistent versioned OID-keyed TS/JS/Python/Go import parse cache (`50_000`-entry / 30-day TTL cap; shared across worktrees via `--git-common-dir`) |
| `.gate/decision.json`, `.gate/records/`, `.gate/results/` | No | Decision records and results of the current run |

`gate init` writes a `.gitignore` that keeps exactly the committed files. A
change under `.gate/` never selects a check: every decision already records
the history it used, so a replay does not need the file.

## Operating it as an agent

`gate guide` prints [AGENTS.md](AGENTS.md): what to run before a push, how to
read a decision, what to do when CI fails and what an agent may not touch.
Three properties make it workable without a person in the loop:

- One command (`gate check --changed`) runs locally what CI will require, and a
  local pass on the same content is honoured by CI through the ledger.
- Every output has a machine form (`--json`) with a fixed set of reason codes.
- A failing job ends with the check, the reproduce command and the reason it
  ran, followed by findings.

### Feedback an agent can act on

`gate diagnose` returns a ranked list of findings. Each one names a check, a
file or a test, gives the evidence, and states the smallest fix. Pass
`--fail-on <kind>` (`broken`, `flaky`, `slow`, `imprecise`, `structure`, or
`any`, comma-separated) in CI to exit `1` when matching findings appear.

| Kind | Source | Example |
| --- | --- | --- |
| `broken` | JUnit reports of the run | Test name, file and the first lines of the failure message |
| `flaky` | A retried pass in the same report; `shard_files` neighborhood comparison; history | "Failed and passed on the same content" or `ORDER_DEPENDENT_SUSPECT`: do not touch product code |
| `slow` | JUnit times, `.gate/timings.json`, `.gate/history.json` | A 10 s test; a file that is a quarter of its suite; an unsharded 10-minute check (`gate shard advise --apply`) |
| `imprecise` | Replay report, static import map, repo tree | A check selected on 90% of commits; a miss; barrel hotspots (`≥80%` fan-out); over-broad `globalInvalidators` or `run: ["all"]` rules; `generated` fallbacks without `generatedSources` |
| `structure` | Repo manifests, `HEAD` tree, `.gate/history.json` | A project script no check runs; undeclared runtime readers; dead globs matching 0 files in `reads`/`inputs`/`unaffectedBy`/`generatedSources`/`databases`/`envFiles`/non-inert `rules`; expired quarantines; a check at the wrong tier for its duration |

Telling flaky from broken matters most for agents: without it, an agent
"fixes" working code until the retry happens to pass. `imprecise` and
`structure` config findings are marked as needing review.

## Rollout

1. **Shadow.** `gate init` and `gate generate` with `"mode": "shadow"`, `CODEOWNERS`, and `"baseConfig": true`. Everything runs as today; each record says what it would have skipped.
2. **Precision & Proving.** `gate diagnose`, `gate trace <check>`, and `gate prove <check> --mutate 20` until zero mutants escape.
3. **Enforce per check** through `gate learn --policy risk-budget --apply` (SAVI risk-budget with Bonferroni control, or `--policy fixed --promote-after 300`), plus `gate train --window-days 30` and weekly `gate-maintain.yml` PRs. Keep a nightly full run on main as a permanent audit.

See [ADOPTION.md](ADOPTION.md) for the complete prerequisites checklist, phased
rollout playbook, agentic worktree setup, and operational runbook.

## Scope

**In v0:** config schema; `gate decide` with Layer 1; project graph from
workspace manifests; TypeScript and Python file → test map with test-file
selection; global invalidators; the decision record and replay; workflow
generator with plan and gate jobs; ledger; local hook and `gate check`;
time-based shards; cost report; history replay; shadow mode; a deterministic
ranking for the push tier, learned when `.gate/model.json` is present; `gate init`; a GitHub Action; `gate learn` and the
`.gate/` state directory; an agent guide.

**Not in v0:**

- Deploy change set and image promotion (the deploy tier returns an error).
- Turborepo remote-cache lookups. `CACHE_HIT` exists in the schema; nothing
  emits it yet.
- Automatic retries or quarantine. Replay classifies flaky failures and the
  flaky predictor advises a retry; `gate run` does not retry or quarantine.
- Runner recommendations from CPU history.
- Nx, Bazel, Pants and moon adapters; other CI providers.

**Known limits of the map:** it parses imports with regular expressions, not a
compiler. A file read with `fs` or `open` is invisible unless it is a non-code
file in scope (which runs the suite) or a declared input. Code loaded by a
runner's config in a way the implicit-entrypoint patterns do not cover has to
be listed in `entrypoints`. Shadow mode is how these are found before they can
cost anything.
