# gate: design

`gate` gives a TypeScript/Python monorepo a CI structure for teams where
agents open and push most pull requests. Its centre is a decision engine: for
every commit it decides what must run, what may run early, where, on what
runner and why, and writes that down as a record anyone can replay.

How to measure it on your own history is in [REPLAY.md](REPLAY.md). What v0 does not do yet
is listed under [Scope](#scope).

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
  on a working directory. Import parses are cached by blob id: the same file
  content is never parsed twice, across commits included.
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
| `push` | Every push to a draft pull request | Affected checks with `from` ≤ push, plus up to `ranking.pushBudget` deferred heavy checks | CI |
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
| 7 | `TEST_FILE_CHANGED`, `TEST_IMPORTS_CHANGED_FILE` | Mapped checks: a test file, or a file its tests import, changed |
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
  `vitest.setup.*`, `*global-setup*`, preload files) are implicit entrypoints.

The map may be imprecise in one direction only. These all widen the decision:

| Situation | What happens |
| --- | --- |
| A relative or aliased import does not resolve | `UNRESOLVED_IMPORT` fallback: the check becomes a project check |
| An import with a computed path, not declared in `dynamicImports` | `DYNAMIC_IMPORT` fallback: same |
| An import of a build output (`generated`) | Depends on the whole project that owns the path |
| A non-code file changes where the tests' code lives | The whole suite runs (`UNMAPPED_FILE_IN_SCOPE`) |
| No entrypoint matches | `NO_ENTRYPOINTS` fallback |

Every fallback is listed in the record's `fallbacks`.

**Test-file selection.** When the only reason is an import reach, the run item
carries `files`: the test files whose imports reach a changed file. The check's
command receives them in `GATE_FILES`. Any other reason runs the whole suite.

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

Two advisory models, both in one committed file, `.gate/model.json`:

| Model | Predicts | Used by |
| --- | --- | --- |
| Failure ranker | P(this check fails on this diff) | The push-tier ranking: the score becomes the probability in percent |
| Flaky predictor | P(a failure of this check is flaky) | `flaky` on each run item of a record; `gate diagnose` findings |

**Advisory only.** Neither can remove work. The ranker's output goes through the
same code path as the formula, which only moves items from "deferred" to "run";
the required set, the ready and main tiers and every skip reason are computed
before it and do not read it. The flaky predictor never retries anything: it
words a finding ("retry once" at 50% or more, otherwise "investigate").

**Features** of the ranker, each computable when `decide` runs:

| Feature | From |
| --- | --- |
| `checkRate`, `checkDecayed`, `checkFlakyRate` | The check's non-flaky failure rate (smoothed), the same with older runs decayed, and its flaky rate, frozen in the model |
| `recentFail` | The recent failure rate the decision records in `inputs.history` |
| `pathRateMax`, `pathRateMean` | The check's smoothed failure rate when each changed path key (first two directories) changed, frozen in the model |
| `proximity` | Own code 1.0, database 0.8, dependency or rule 0.5, global 0.2: the coarse graph distance |
| `reason` | The Layer 1 reason code that required the check |
| `logFiles`, `pathKeys`, `testShare` | Change size, spread and share of test files |
| `hoursSinceFail`, `prevPullFailed` | Dynamic: need a clock or the pull request's earlier results, which `decide` does not have. `gate train --dynamic` reports what they would add and writes no model |

The flaky predictor is a smoothed Bayesian rate per "touch" (the diff does not
reach the check's inputs, reaches them only through a fail-open reason, or
reaches them directly) over all checks, then per check and touch, shrunk toward
its touch's rate. How a diff relates to a check said more about whether its
failure was flaky than which check it was. `gate train` also fits trees over the
same evidence and reports both, so the simpler estimator stays only while it is
at least as good.

**Training.** `gate replay --export-rows rows.jsonl` writes one row per
(commit, check) once; everything after that runs from the file in seconds.
`gate train --rows rows.jsonl` walks commits in time order and computes each
row's features only from earlier commits. Labels may look forward (a failure
whose exact inputs passed anywhere is flaky); features never do. The learner is
gradient-boosted trees written in this crate: logistic loss, depth-3 trees,
quantile-binned splits with a learned direction for missing values, a fixed seed
for row subsampling, and the tree count chosen by log loss on the last fifth of
the training period.

**Evaluation** is a strict time split: train on the first 60% of commits, report
on the rest against the formula on the same commits. The report gives, for a
budget of extra push-tier minutes per commit, the deferred failures pulled
forward and the share of all pull request failures caught at push; AUC and
PR-AUC; calibration; feature importance (share of split gain); and the flaky
estimators' log loss, AUC and accuracy. The shipped model is then refit on every
commit with the chosen tree count.

**Determinism.** The model is data, not code: trees, thresholds and frozen
tables. Its sha256 joins the policy hash and is written to `record.model`, so
`gate decide --replay` refuses a record decided under another model and
reproduces one decided under the same model byte for byte. Scoring adds leaf
values and takes a sigmoid built from additions and multiplications only, and
the record holds the score rounded to whole percent, so no libm difference can
change a record. Retraining is deterministic too: the same rows and seed give
the same file.

**Turning it off.** Delete `.gate/model.json`. A file that does not load is
reported and ignored, so the engine falls back to the formula (fail-open). With
a model, `ranking.minScore` is a probability in percent: check the report's
budget table before reusing a threshold set for the formula.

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
  only the entries the decision used.
- `score` appears only on ranked items. Required items have a reason, never a
  probability.
- `gate decide --replay <record>` refuses a config whose policy hash differs,
  then requires byte-identical output.

## Config schema (`ci.config.json`)

`ci.config.ts` is also accepted: it is evaluated once to JSON by bun or node,
and the JSON is what gets hashed.

| Field | Meaning |
| --- | --- |
| `schema` | `1` |
| `defaultBranch`, `releaseBranches` | Branch names for the main and release tiers |
| `mode` | `shadow` (default) or `enforce`; each check may override |
| `workspaces`, `projects` | Extra workspace globs; projects no manifest declares |
| `edges` | Cross-language edges: `{from, to, why}` |
| `globalInvalidators` | Globs whose change selects everything |
| `rules` | `{paths, run, why}`; `run` is check ids, `all` or `none` |
| `databases` | Name → schema and migration globs |
| `generated` | Build outputs that are not committed |
| `checks` | See below |
| `runners` | Name → `{label, vcpu, usdPerMinute, billingUnitSeconds}`: the price table |
| `ranking` | `{pushBudget, minScore, pushMinutes}` |
| `requiredChecks` | `{name, checks}`: one commit status the gate job posts per required check name |
| `readyLabel` | Label that moves a pull request to the ready tier |
| `setup`, `services`, `install` | Shell setup lines, service containers by need, and how CI gets the binary |
| `ciIgnoreJobs`, `ciInfraSteps` | For replay: aggregate job names, and step names whose failure is infrastructure |

Per check:

| Field | Meaning |
| --- | --- |
| `project`, `kind` | Owning project; `project` (default), `mapped` or `always` |
| `command` | What runs. Receives `GATE_FILES`, `GATE_SHARD`, `GATE_SHARDS` |
| `entrypoints`, `inputs`, `unaffectedBy`, `alsoProjects`, `dynamicImports` | Mapped checks: test globs, non-code inputs, files proven irrelevant, extra projects loaded from source, declared targets of computed imports |
| `needs`, `databases` | Services, and databases whose schema invalidates the check |
| `from` | Earliest tier where the check is required (default `ready`) |
| `runner`, `shards`, `estimateSeconds` | Sizing and the fallback duration |
| `mode` | Per-check `shadow` or `enforce` |
| `junit` | JUnit reports the command writes. `gate run` reads them to name failing, flaky and slow tests |
| `ciJobs` | Names the check's job had in hand-written CI, for replay |

Unknown fields are rejected, so a typo cannot silently disable a rule.

## Generated workflow

`gate generate` writes one static file, `.github/workflows/gate.yml`:

- **`plan`** checks the workflow for drift, restores the ledger, runs
  `gate decide --tier auto`, uploads the record and emits one matrix per service
  profile.
- **`run-<profile>`** (one per distinct `needs` set) is a matrix job that runs
  `gate run` for each item. There is no generated `if:` per path.
- **`gate`** runs once with `if: always()`. It records passes in the ledger
  and saves it, then posts one commit status per name in `requiredChecks`:
  success only when a record for the head SHA exists, was made under this
  commit's policy, and every item the name covers passed with the recorded hash
  or is a ledger hit the ledger confirms. One job rather than one per name,
  because every job bills at least a full minute on every push. Posting needs
  `statuses: write`, which a pull request from a fork does not get: its
  required statuses stay pending until a maintainer reruns it from a branch.
- `concurrency` with `cancel-in-progress` cancels the superseded run of a pull
  request.

A workflow skipped by `paths:` leaves a required check pending forever, and a
job skipped by `if:` reports success. Both traps are gone because the workflow
has no `paths:` filter and the job that posts the required names always runs
and demands proof.

Changes to `ci.config.json` and `gate.yml` should be owned in `CODEOWNERS`, or
an agent can relax its own gate. `gate` does not write `CODEOWNERS`.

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
| Failure and flaky models (`.gate/model.json`) | Replay rows, `gate train` | Push-tier ranking; flaky findings | No: ranking only adds, flaky only advises |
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
| `.gate/timings.json` | Optional | Per-test-file durations for shard packing |
| `.gate/ledger.jsonl` | No (CI cache) | `(check, input hash)` pairs that passed |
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
file or a test, gives the evidence, and states the smallest fix.

| Kind | Source | Example |
| --- | --- | --- |
| `broken` | JUnit reports of the run | Test name, file and the first lines of the failure message |
| `flaky` | A retried pass in the same report; history for whole checks | "Failed and passed on the same content": do not touch product code |
| `slow` | JUnit times, `.gate/timings.json`, `.gate/history.json` | A 10 s test; a file that is a quarter of its suite; an unsharded 10-minute check |
| `imprecise` | Replay report | A check selected on 90% of commits; a rule that skipped a real failure; import-map fallbacks |
| `structure` | The repo's manifests, `.gate/history.json` | A project script no check runs; a 25 s check first required at `ready`; a 6-minute check required on every push |

Telling flaky from broken matters most for agents: without it, an agent
"fixes" working code until the retry happens to pass. `imprecise` findings are
config changes and are marked as needing review.

## Rollout

1. **Replay.** `gate fetch`, then `gate replay`: decide every historical commit
   and compare with what CI found.
2. **Shadow.** Commit the config with `"mode": "shadow"`. Everything runs as
   today; each record says what it would have skipped.
3. **Enforce per check** through `gate learn`, once a check has 300 non-flaky
   failures with zero misses (miss rate below 1% at 95% confidence). Keep a
   nightly full run on main as a permanent audit.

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
