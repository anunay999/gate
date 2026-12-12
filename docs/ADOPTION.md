# Adopting `gate` in Production

This guide covers everything an engineering team needs in place to adopt `gate` with zero risk—from branch protection and `CODEOWNERS` locks to test runner instrumentation, phased rollout, 10× AI-agent workflows, and an operational runbook.

For engine internals and schema details, see [DESIGN.md](DESIGN.md). For historical replay methodology, see [REPLAY.md](REPLAY.md). For the concise agent operating guide, run `gate guide` (or read [AGENTS.md](AGENTS.md)).

---

## 1. Prerequisites Checklist

Verify each area before enforcing `gate` on your default branch.

### A. Git & GitHub Setup

- [ ] **Branch protection requires `"gate / required"` only.**
  Require the commit status `"gate / required"` (or each custom `name` in `requiredChecks`) on `defaultBranch` (and `releaseBranches` if used). Do **not** mark individual `run-*` matrix jobs as required checks: `gate`'s always-running `verify` job posts every required commit status, eliminating both the `paths:` pending-forever trap and the `if:` skipped-equals-green trap.
- [ ] **Merge Queue enabled (recommended for high-velocity repos).**
  The generated `.github/workflows/gate.yml` already triggers on `merge_group` and evaluates merge-queue entries at the `ready` tier (full required set).
- [ ] **Draft PR workflow understood.**
  Draft PRs run at the `push` tier. When all push-tier checks pass, `gate verify` exits `3` and posts a **`pending`** commit status so drafts cannot satisfy branch protection. Marking a PR **Ready for review** (or adding `readyLabel`, default `"ready"`) triggers the `ready` tier and posts `success` once the full required set passes.
- [ ] **Least-privilege workflow permissions.**
  - Top-level `gate.yml`: `contents: read`.
  - `gate` (`verify`) job: `statuses: write` + `contents: read` (default `ledgerBackend: "cache"`) or `contents: write` (only when using `ledgerBackend: "git-ref"` to push `refs/gate/ledger`).
  - `gate-maintain.yml` (weekly maintenance workflow): `contents: write`, `pull-requests: write`, `actions: read`.
  - **Bot-opened PR trigger note:** GitHub Actions does not trigger CI workflows on PRs created with the default `GITHUB_TOKEN`. Configure a repository secret `GATE_MAINTAIN_TOKEN` (fine-grained PAT or GitHub App token with `contents: write` and `pull-requests: write`) so weekly maintenance PRs automatically run `gate.yml` and pass required checks. `gate-maintain.yml` uses `${{ secrets.GATE_MAINTAIN_TOKEN || github.token }}`.
- [ ] **Fork-PR security model preserved.**
  - All `run-*` jobs check out with `persist-credentials: false`.
  - Fork PRs run with a read-only `GITHUB_TOKEN`: `gate` detects HTTP `403` (`Resource not accessible by integration`) when posting commit statuses, skips the status write gracefully, and leaves required statuses `pending` until a maintainer reviews and runs from an internal branch.
  - With `ledgerBackend: "git-ref"`, `gate ledger sync-ref --push` is automatically guarded by `github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository`.
  - **Never** change `gate.yml` from `pull_request` to `pull_request_target` (that would run untrusted fork code with write tokens).
- [ ] **Clone & API token settings.**
  `plan` runs a fast treeless clone (`fetch-depth: 0`, `filter: blob:none`, `fetch-tags: false`). For offline `gate fetch` / `gate replay`, export `GH_TOKEN` or `GITHUB_TOKEN` (anonymous GitHub API is capped at 60 req/hr) and fetch unreferenced PR head SHAs (`git fetch origin <sha>...`).

### B. Governance & Anti-Tampering (Human + AI Agent Guardrails)

`gate` deliberately does not write `CODEOWNERS` for you, though `gate init` and `gate init --update` warn if policy files are unprotected.

- [ ] **Lock policy files in `.github/CODEOWNERS`:**

  ```text
  # Prevent humans or coding agents from silently weakening CI gates
  /ci.config.json              @org/ci-owners
  /ci.config.ts                @org/ci-owners
  /.github/workflows/gate*.yml @org/ci-owners
  /.gate/model.json            @org/ci-owners
  /.gate/history.json          @org/ci-owners
  ```

  Enable **Require review from Code Owners** in branch protection. An agent may propose a config or promotion PR; only a Code Owner can approve it.

- [ ] **Enable base-branch policy evaluation (`"baseConfig": true`).**
  Add `"baseConfig": true` to `ci.config.json` and run `gate generate`. `plan` then runs `gate decide --base-config`, loading `ci.config.json` from the PR's base commit so a PR cannot weaken the rules judging itself.
- [ ] **Workflow drift check stays enabled.**
  `plan` runs `gate generate --check` on every run and fails immediately if `.github/workflows/gate.yml` (or `gate-maintain.yml` when enabled) was hand-edited without regenerating from `ci.config.json`.
- [ ] **Strict schema & policy hash verification.**
  Unknown fields in `ci.config.json` fail parsing (`deny_unknown_fields`), so typos cannot silently disable rules. Every decision record embeds `policy` (SHA-256 of `gate/0.5`, canonical `ci.config.json`, and `.gate/model.json`), and `gate verify` fails if the record's policy hash or `head` SHA mismatches.

### C. Test Runner Instrumentation

- [ ] **Emit JUnit XML and set `checks.<id>.junit`.**
  Configure test checks to write JUnit XML (file path or directory) containing `file`/`classname`, `name`, `time`, and retry tags (`<flakyFailure>`, `<rerunFailure>`):

  | Runner | JUnit flag / reporter |
  | --- | --- |
  | **Vitest** | `vitest run --reporter=default --reporter=junit --outputFile=reports/junit.xml` |
  | **Jest** | `jest --reporters=default --reporters=jest-junit` |
  | **Playwright** | `playwright test --reporter=list,junit` |
  | **pytest** | `pytest --junitxml=reports/junit.xml` |
  | **Go** | `gotestsum --junitfile reports/junit.xml -- ./...` |
  | **Rust** | `cargo nextest run --profile ci` (with JUnit enabled in `.config/nextest.toml`) |

  Wiring `junit` unlocks per-test `BROKEN`, `FLAKY`, `ORDER_DEPENDENT_SUSPECT` (detecting tests that flip outcome across different `shard_files` neighborhoods on the exact same content hash), and `SLOW` (>10 s case or ≥25% of suite file) diagnostics, plus `gate shard record` → `.gate/timings.json` EWMA variance-aware sharding.

- [ ] **Keep standard console output for `gate fetch --logs-for`.**
  When replaying historical runs for mapped test-file slices, `gate fetch --logs-for` parses default per-file output from Jest (`PASS/FAIL path`), Vitest (`✓/× path`), `bun test`, pytest (`PASSED/FAILED path::test`), and JUnit XML. Avoid suppressing per-file reporter lines in CI.

- [ ] **Pass `GATE_FILES` to `kind: "mapped"` suites.**
  `gate run` and `gate check` export space-separated repo-relative test file paths in `GATE_FILES` when narrowing a mapped suite, and leave `GATE_FILES` empty when running the full suite:

  ```json
  {
    "web:integration": {
      "project": "web",
      "kind": "mapped",
      "command": "npx vitest run ${GATE_FILES:-apps/web/test}",
      "entrypoints": ["apps/web/test/**/*.integration.test.ts"],
      "junit": ["apps/web/reports/junit.xml"]
    },
    "pricing:test": {
      "project": "pricing",
      "kind": "mapped",
      "command": "cd services/pricing && uv run pytest --junitxml=reports/junit.xml $(echo \"${GATE_FILES:-tests}\" | sed 's#services/pricing/##g')",
      "entrypoints": ["services/pricing/tests/test_*.py"],
      "junit": ["services/pricing/reports/junit.xml"]
    }
  }
  ```

- [ ] **Wire `GATE_SHARD` / `GATE_SHARDS` for sharded checks (`shards > 1`).**
  Use variance-aware LPT packing with fail-fast intra-shard ordering:

  ```bash
  # Pass explicit shard file list to Vitest / Jest / Playwright
  FILES=$(gate shard plan --suite web:e2e --total "$GATE_SHARDS" --index "$GATE_SHARD" --sort variance < all-e2e-files.txt)
  npx playwright test $FILES

  # Or export pytest-split durations from .gate/timings.json
  gate shard pytest --suite api:pytest --out .test_durations
  pytest --splits "$GATE_SHARDS" --group "$GATE_SHARD" --durations-path .test_durations
  ```

### D. Monorepo & Build-Output Hygiene

- [ ] **Workspace manifests are clean.**
  `gate` reads `package.json` workspaces, `pnpm-workspace.yaml` (preserving `!` exclusions via `workspaces`), `pyproject.toml` (uv, poetry, hatch, setuptools, PEP 621), `Cargo.toml` workspaces, and `go.work`/`go.mod` directly from git trees (no checkout or install required). Declare non-standard directories in `projects` and cross-language boundaries (e.g., TS frontend calling a Python/Go service) in `edges`.
- [ ] **Declare uncommitted build outputs (`generated` & `generatedSources`).**
  - List uncommitted build outputs imported by tests (e.g., `packages/*/dist/**`, `**/generated/**`) in `generated` (fail-open to owning project).
  - For file-level precision, map build outputs to their committed sources in `generatedSources`:

    ```json
    "generatedSources": {
      "packages/sdk/dist/**": ["packages/sdk/src/**", "packages/sdk/tsup.config.ts"]
    }
    ```

    Every glob on the right-hand side **must** match at least one committed file; if any pattern matches 0 files, `gate` safely fails open to the whole project (and `gate diagnose` flags the dead glob).
- [ ] **Lockfiles, toolchains, and `envFiles`.**
  Keep lockfiles (`pnpm-lock.yaml`, `Cargo.lock`, `uv.lock`, `go.sum`), root configs (`tsconfig.base.json`, `turbo.json`), `ci.config.json`, and `.github/workflows/**` in `globalInvalidators`.
  In `gate/0.5`, root toolchain pins are **automatically fingerprinted** into every check's content hash with zero extra git subprocesses:
  - Whole-file OID pins: `.nvmrc`, `.node-version`, `.python-version`, `rust-toolchain.toml`, `rust-toolchain`, `.tool-versions`, `mise.toml`, `.mise.toml`.
  - Directive-only pins: `go.mod` & `go.work` (`go` and `toolchain` lines only—dependency `require` edits do not churn unrelated checks) and `Dockerfile` (`FROM` lines only—`RUN`/`COPY`/comments do not churn unrelated checks).
  - Add custom environment files (e.g. `docker/ci.Dockerfile`, `.env.test.template`) via top-level `"envFiles": [...]`; any change invalidates both affectedness (`GLOBAL_INVALIDATOR`) and ledger hashes.
- [ ] **Databases, non-code inputs, and sub-minute batching.**
  Declare schema/migration globs under `databases` and attach via `checks.<id>.databases`. Declare out-of-project fixtures or SQL files in `checks.<id>.inputs`. Set `"batchSeconds": 60` to bin-pack sub-minute checks sharing a runner and service profile into single jobs (avoiding GitHub's 1-minute billing rounding; `gate` also auto-compacts matrices past GitHub's 256-job cap).

### E. Cache & Artifact Hygiene

- [ ] **Choose your `ledgerBackend`:**

  | Backend | Config | Permissions on `gate` job | Best for |
  | --- | --- | --- | --- |
  | **`cache`** (default) | `"ledgerBackend": "cache"` | `contents: read`, `statuses: write` | Standard repos; bundles a ledger snapshot in the `gate-decision` artifact so concurrent cache evictions never cause false `verify` failures. |
  | **`git-ref`** | `"ledgerBackend": "git-ref"` | `contents: write`, `statuses: write` | High-velocity 10× agentic repos & Merge Queues; union-merges ledger entries into orphan `refs/gate/ledger`, sharing hits across PRs with zero 10 GB cache eviction pressure. |

- [ ] **Bounded ledger & persistent parse cache.**
  - `gate.yml`'s `verify` job automatically runs `gate ledger compact --max-age-days 30` (or `maintain.windowDays`) before saving/syncing the ledger, keeping `ledger.jsonl` bounded.
  - `gate.yml`'s `plan` job restores `.gate/parse-cache.json` via `actions/cache/restore@v4` (`gate-parse-v1-`) and saves it under a content-addressed key (`gate-parse-v1-${{ hashFiles('.gate/parse-cache.json') }}`), skipping upload when unchanged to preserve your 10 GB GitHub Actions cache quota.
  - Keep `.gate/.gitignore` intact so only `history.json`, `journal.jsonl`, `model.json` (and optional `timings.json`) are committed; `.gate/ledger.jsonl` and `.gate/parse-cache.json` stay untracked.

---

## 2. Phased Rollout Playbook (Zero-Risk Adoption Timeline)

| Phase | Mode | Goal | Exit Criteria |
| --- | --- | --- | --- |
| **Day 0: Shadow Mode** | `"mode": "shadow"` | Install & verify parity next to existing CI; skip nothing | `gate.yml` green on PRs + `main`; `CODEOWNERS` + `baseConfig: true` merged; `ciJobs` mapped |
| **Week 1: Precision & Proving** | Shadow (tuning) | Eliminate fallbacks, undeclared reads, barrels; prove soundness actively | `gate diagnose` clean on `structure`/`imprecise`; `gate prove --mutate 20` has **0 escapes** |
| **Weeks 2–4: SAVI Promotion & 30d Tuning** | Per-check `"enforce"` | Historical replay + risk-budget promotion + Layer 2 training | `gate score` passes (`misses == 0`, `unexplained == 0`); `"gate / required"` enforced; legacy CI retired |
| **Steady State: Self-Maintaining CI** | Enforced + Weekly PRs | Automated maintenance PRs, structural drift CI guard, exploration audits | `gate-maintain.yml` active; `diagnose --fail-on structure` in PR CI; `explorePermille > 0`; 0 expired quarantines |

### Day 0: Shadow Mode (~30 minutes)

```bash
gate init
```

1. Review the generated `ci.config.json` (every check defaults to `"mode": "shadow"`—nothing can be skipped).
2. Fix any `CODEOWNERS` warning printed by `gate init`.
3. Fill in `setup` (dependency install commands), `services` (Postgres/Redis containers), `junit` paths, cross-language `edges`, `databases`, and `"baseConfig": true`.
4. Confirm `ciJobs` (and `ciIgnoreJobs` / `ciInfraSteps`) map cleanly to your existing CI job names for replay.
5. Regenerate and smoke-test locally:
   ```bash
   gate generate
   gate decide --tier ready
   ```
6. Commit `ci.config.json`, `.github/workflows/gate.yml`, `.gate/.gitignore`, and `.github/CODEOWNERS`. Run `gate.yml` **in parallel** with your existing CI without marking `"gate / required"` as blocking yet.

### Week 1: Precision & Active Proving

Turn shadow observations into tight, proven dependency boundaries before enforcing any check:

```bash
# 1. Surface undeclared reads, missing scripts, dead globs, and barrel hotspots
gate diagnose

# 2. Inspect a mapped suite's import graph and any unresolved/dynamic imports
gate map web:integration

# 3. Dynamically trace runtime file reads (Linux strace or Python sys.addaudithook)
gate trace web:integration
```

- Paste reviewed `reads` suggestions from `gate trace` into `ci.config.json` (use `[]` if a file imports `fs` but only reads paths outside the repo).
- For barrel-file hotspots (`≥80%` test fan-out flagged by `gate diagnose`), enable `"symbolMap": true` on the check (or import from leaf modules).
- For build-output fallbacks (`generated` without `generatedSources`), add explicit `generatedSources` entries.
- Optionally enable `"semanticHash": true` on checks where comment/formatting-only edits should not re-run suites.
- **Actively prove soundness** via deterministic mutation testing (exits `1` on any escaped mutant):

  ```bash
  gate prove web:integration --mutate 20
  gate prove pricing:test --mutate 20
  ```

  If any mutant is killed by the test suite while `gate` failed to select it, fix the gap (`reads`, `inputs`, `dynamicImports`, `edges`, or `generatedSources`) and re-run `gate prove` until **0 escapes** remain.

### Weeks 2–4: SAVI Promotion & 30-Day Tuning

1. **Fetch the last 30 days of CI history** (plus job logs for mapped suites):
   ```bash
   export GH_TOKEN=...
   gate fetch --github-repo org/repo --workflow ci.yml --since "$(date -u -d '30 days ago' +%Y-%m-%d)" \
     --logs-for '*Jest*' --logs-sample 20 --out .gate/history
   ```
2. **Replay, verify determinism, and score:**
   ```bash
   gate replay --history .gate/history --workflow CI \
     --export-rows .gate/rows.jsonl --records .gate/records --out .gate/replay.md
   gate records .gate/records
   gate score .gate/replay.json
   ```
   Confirm `misses == 0`, `slice_misses == 0`, and inspect every `unexplained` entry (never ignore unexplained skipped failures—they indicate undeclared inputs or env dependencies).
3. **Promote checks using the SAVI risk-budget policy:**
   Instead of waiting for a flat 300 failures per check, `--policy risk-budget` uses an anytime-valid upper bound with Bonferroni family-wise correction (plus optional Empirical Bayes pooling across zero-miss sibling checks of the same kind):
   ```bash
   gate learn --report .gate/replay.json \
     --policy risk-budget --max-escapes-per-year 0.5 --min-failures 25 --pool-by-kind --apply
   ```
4. **Train Layer 2 advisory ranking on a 30-day adaptive sliding window** (14-day exponential recency half-life; auto-expands up to 90 days only if `< 20` positives exist in 30 days so low-volume repos never starve):
   ```bash
   gate train --rows .gate/rows.jsonl --window-days 30 --half-life-days 14 --min-positives 20 \
     --report .gate/model-eval.md
   ```
5. **Right-size shards from real timings:**
   ```bash
   gate shard advise --history .gate/history --target 180 --apply
   ```
6. Open a PR with the updated `ci.config.json`, `.github/workflows/gate.yml`, `.gate/history.json`, `.gate/journal.jsonl`, and `.gate/model.json`. After `CODEOWNERS` review and merge:
   - Mark `"gate / required"` as required in branch protection.
   - Retire duplicated legacy CI workflows (optionally keeping a nightly full-suite cron on `main` as a permanent backstop).

### Steady State: Self-Maintaining CI

1. **Enable weekly automated maintenance PRs.**
   Add a `maintain` block to `ci.config.json` and run `gate generate` (or pass `gate generate --maintain`):

   ```json
   "maintain": {
     "enabled": true,
     "schedule": "0 6 * * 1",
     "windowDays": 30,
     "workflow": "gate",
     "proveChecks": ["web:integration", "pricing:test"],
     "proveMutants": 20,
     "maxEscapesPerYear": 0.5,
     "branch": "gate/maintain"
   }
   ```

   `.github/workflows/gate-maintain.yml` runs weekly (and on `workflow_dispatch`):
   `gate init --update` → `gate fetch` (30d) → `gate replay --export-rows` → `gate learn --policy risk-budget --apply` → `gate train --window-days 30` → `gate prove --mutate 20` → `gate ledger compact --max-age-days 30` → `gate generate` → `gate diagnose`, then opens or updates a single reviewable PR on `gate/maintain` if anything changed.
2. **Enforce structural hygiene in PR CI.**
   Add a fast check (e.g., `"gate:lint"`) running `gate diagnose --fail-on structure` (`from: "push"`). It exits `1` on uncovered new workspace scripts, dead globs in `reads`/`inputs`/`rules`/`generatedSources`/`databases`/`envFiles`, undeclared runtime file readers, or expired quarantines.
3. **Prevent selective-feedback bias in Layer 2.**
   Set `"ranking": { "explorePermille": 50 }` (5% deterministic exploration audit) so deferred checks are periodically sampled at `push` tier and `RiskState` never goes blind.
4. **Enforce quarantine expiry discipline.**
   Quarantined tests still run non-blockingly so recovery stays visible. Every entry in `checks.<id>.quarantine` should include `why` (issue link), `expires` (`YYYY-MM-DD`, ≤14 days out), and `fixedIn` (the fix commit SHA, granting a grace window to older PR branches):

   ```json
   "quarantine": [
     {
       "test": "apps/web/test/checkout.test.ts::retries webhook",
       "why": "Flaky timer race — https://github.com/org/repo/issues/412",
       "expires": "2026-12-26",
       "fixedIn": "a1b2c3d4"
     }
   ]
   ```

   Once `expires` passes, `gate diagnose --fail-on structure` fails CI until the test is fixed and removed.

---

## 3. Agentic / 10× Velocity Guidelines

High-velocity teams using Claude Code, Cursor, Codex, or parallel `git worktree` swarms benefit most when agents use `gate` as their single verification oracle instead of guessing commands or hammering CI.

### Local Agent Hooks & Inner Loop

- **Git pre-push hook (all developers & agents):**
  ```bash
  gate hook
  ```
  Installs `.git/hooks/pre-push` running `gate check --changed --tier local`.
- **Claude Code `Stop` hook:**
  ```bash
  gate hook --claude
  ```
  Writes an executable `.claude/hooks/gate-check.sh`. Register it in `.claude/settings.json`:
  ```json
  {
    "hooks": {
      "Stop": [
        {
          "hooks": [
            {
              "type": "command",
              "command": ".claude/hooks/gate-check.sh"
            }
          ]
        }
      ]
    }
  }
  ```
- **Agent inner-loop commands:**
  - `gate check --changed --tier local` — fast feedback after edits (lint, typecheck, fmt).
  - `gate check --changed -j 4` — run the full `ready` required set in parallel before pushing.
  - `gate decide --head WORKTREE --tier ready --json` — machine-readable JSON decision record (`run`, `skipped`, `files`, `fallbacks`, exact reason codes) without running commands.
  - `gate decide --explain <check>` — exact reason a check ran or skipped.
  - `gate diagnose --json` — structured `broken` / `flaky` / `slow` / `imprecise` / `structure` findings with concrete fixes.

### Parallel `git worktree` Swarms

When running 5–10 coding agents concurrently in sibling `git worktree` checkouts:

- **Shared local ledger:** `gate check` and `gate decide` automatically merge and mirror passing `(check, hash)` entries into `$(git rev-parse --git-common-dir)/gate-ledger.jsonl`. Worktree B gets instant `LEDGER_HIT`s for unchanged checks that Worktree A already passed.
- **Shared persistent parse cache:** `gate/0.5` stores and merges OID-keyed TS/JS/Python/Go parse entries in `$(git rev-parse --git-common-dir)/gate-parse-cache.json` (atomic temp-file rename writes, safe under concurrent worktrees). Unchanged blobs are never re-lexed across worktrees.
- **Zero-pollute worktree inspection:** `gate check --changed` and `--head WORKTREE` overlay working-tree edits in memory without creating temporary commits or mutating the git index. Avoid running `git gc --prune=now` concurrently while agents execute `gate`.

### Rules to Embed in `AGENTS.md` / `CLAUDE.md`

Add the following section to your repo's `AGENTS.md` or `CLAUDE.md` (or instruct agents to run `gate guide`):

```markdown
## CI Verification (`gate`)
- Always verify changes with `gate check --changed --tier local` during iteration and `gate check --changed` before opening/updating a PR. Never guess test commands and never bypass hooks with `git push --no-verify`.
- **Never edit `ci.config.json`, `.github/workflows/gate*.yml`, or `.gate/*` to get a feature or bugfix PR green.** Those files are global invalidators owned by `CODEOWNERS` and ignored on PRs when `baseConfig: true`. Propose CI config changes only in dedicated infrastructure PRs.
- Run `gate diagnose --json` when a check fails:
  - `broken`: fix the product code or test, then re-run `gate check --changed`.
  - `flaky`: **do not edit product code.** Fix timing/shared state in the test, or open a reviewed quarantine PR with an `expires` date.
  - `ORDER_DEPENDENT_SUSPECT`: reproduce locally with the exact `shard_files` order shown in `evidence` to isolate the polluter test.
- If you add a new workspace package, script, or top-level directory, run `gate init --update && gate generate` (or add a `rules` entry) in a reviewed PR so `UNCLAIMED_FILE` does not widen CI to run every check.
```

---

## 4. Operational Runbook ("When X Happens, Do Y")

| Symptom / Alert | Root Cause | Action ("Do Y") |
| --- | --- | --- |
| **Sudden `DRIFT` alert in `gate learn`** (e-CUSUM triggered on fallback rate `>2%→10%` or unexplained skipped-failure rate `>1%→8%`) | A recent PR introduced an undeclared `fs`/glob reader, dynamic import, barrel refactor, or unmapped cross-service/env dependency. | 1. Read the `DRIFT` note in `gate learn` output (`fallbacks` vs `unexplained`).<br>2. **Fallback drift:** run `gate diagnose`, `gate map <check>`, and `gate trace <check>` → add `reads`, `dynamicImports`, or `generatedSources`.<br>3. **Unexplained drift:** immediately demote the affected check(s) to `"mode": "shadow"`, inspect `changed` files in `replay.json`, add missing `inputs`/`edges`/`rules`/`envFiles`, and re-verify with `gate prove <check> --mutate 20`. |
| **Unexpected `UNCLAIMED_FILE` selecting every check** | A new root-level file or folder (e.g., `scripts/`, `infra/`, `.cursor/`) is not owned by any project, rule, database, or declared input. | Run `gate decide --explain <check>` to see the exact unclaimed path. Add a `rules` entry targeting the checks it affects (or `"run": ["none"]` if truly inert like docs/editor config) in a `CODEOWNERS`-reviewed PR, then run `gate generate`. |
| **Unexpected `MAP_FALLBACK`** (`UNRESOLVED_IMPORT`, `DYNAMIC_IMPORT`, `NO_ENTRYPOINTS`, `UNDECLARED_READ`) | Unresolvable TS/JS/Py/Go alias, computed `import(var)`, renamed test glob, or new `fs`/`dotenv`/`child_process` import. | Run `gate map <check>` to print the exact offending files and specifiers. Fix `tsconfig` paths or `entrypoints`, declare `dynamicImports` or `generatedSources`, or run `gate trace <check>` to populate `reads` (use `[]` if the file reads nothing inside the repo). |
| **`FLAKY` vs `ORDER_DEPENDENT_SUSPECT` failure** | `FLAKY`: failed and passed on the same `(check, head, hash)` in the same shard. `ORDER_DEPENDENT_SUSPECT`: failed and passed on identical content under different `shard_files` neighborhoods. | **Do not touch product code.**<br>• For `ORDER_DEPENDENT_SUSPECT`: run the exact failing `shard_files` list in order locally to identify the state-leaking polluter test and fix teardown.<br>• If blocking merges: open a `CODEOWNERS` PR adding a `quarantine` entry (`test`, `why`, `expires` ≤14 days); add `fixedIn` once the fix merges. |
| **Stale `generatedSources` (silent precision loss)** | A source glob in `generatedSources` matches 0 committed files (source moved/renamed) → `gate` fails open to the whole project. | Run `gate diagnose --fail-on structure` (the dead-glob linter flags 0-match patterns) or `gate map <check>`. Update the `generatedSources` globs to match current committed files and confirm with `gate prove <check> --mutate 20`. |
| **`gate / required` is red or stuck `pending` while check jobs are green** | (a) PR is still a Draft (`gate verify` exits `3` → `pending`); (b) Fork PR (read-only token skips status write); (c) `plan` failed on `gate generate --check` drift; (d) Policy hash mismatch or ledger cache eviction. | Open the `verify` (or `plan`) job log:<br>• Draft PR → mark Ready for review or apply `readyLabel`.<br>• Fork PR → maintainer reviews and runs on an internal branch.<br>• Workflow drift → run `gate generate` and commit.<br>• Ledger cache miss → re-run the workflow, or switch to `"ledgerBackend": "git-ref"`. |
| **Emergency Kill-Switch (revert to shadow mode immediately)** | Suspected missed failure or broken selection rule in production CI. | **Important gotcha:** per-check `"mode": "enforce"` overrides top-level `"mode"` (`check.mode.unwrap_or(self.mode)`).<br>• **Single check (1 line):** set `"mode": "shadow"` on that check in `ci.config.json`.<br>• **Repo-wide:** set top-level `"mode": "shadow"` **and** remove any per-check `"mode"` overrides:<br>`jq 'del(.checks[].mode) \| .mode = "shadow"' ci.config.json > ci.config.json.tmp && mv ci.config.json.tmp ci.config.json`<br>• **If `"baseConfig": true` is enabled:** PRs evaluate `ci.config.json` from `defaultBranch`, so merge the kill-switch PR straight to `defaultBranch` immediately (`mode` does not affect `gate.yml`, so no `gate generate` diff is required). |
