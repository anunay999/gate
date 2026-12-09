# Benchmarking gate

A benchmark is a replay of real CI history (see [REPLAY.md](REPLAY.md)) scored
against fixed targets. Run it on your repo before enforcing anything, on public
repos to see where gate falls short, and on the synthetic workspace to check
replay itself.

## Your own repo

```bash
export GH_TOKEN=...   # or GITHUB_TOKEN; without one, 60 API requests an hour
gate fetch --github-repo me/app --workflow ci.yml --since 2026-10-01 --out .gate/history
gate replay --history .gate/history --workflow CI --threads 2 --out replay.md
gate score replay.json
```

`--workflow` on `fetch` takes the workflow file, id or name; on `replay` it is
the workflow's display name (the `name:` at the top of the file). `fetch`
resumes where it stopped, so rerun it after a rate limit or the next day to
add new runs. The replay needs every head commit in the clone; REPLAY.md says
how to fetch them by id.

## A public repo

```bash
bench/run.sh astro    # one repo from bench/repos.json
bench/run.sh all      # the synthetic benchmark and every repo
```

`run.sh` clones the repo (full history, no checkout) under `bench/work/`,
fetches its Actions history, fetches pull request heads by id, writes the
config, replays and scores. It writes `bench/results/<name>.json` and the table
in `bench/results/README.md`. `SAMPLE=10` replays every failing commit and one
pull request in ten; `THREADS` defaults to 2.

## The synthetic benchmark

```bash
cargo test --release --test synthetic   # assertions only
bench/run.sh synthetic                  # also replay and score through the CLI
```

CI history never says what a skipped check would have done. The generator
does: it builds a workspace of 8 packages with a seeded dependency graph, 30
pull requests where about a third push a break into one package (which fails
that package and everything depending on it) and then fix it, and the runs and
jobs a run-everything CI would record. The replay must report no miss, exactly
the failures injected, and exactly the runner minutes the ground truth implies.

A second history adds a dependency no manifest declares. Its failures land on
commits the decision skips, and the skipped check's input hash also passed
elsewhere, so history alone cannot tell them from a flaky test. Replay lists
each one under `unexplained` ("Skipped checks that failed on inputs that also
passed"). Zero misses with a non-empty `unexplained` list is not a clean
result: look at each entry before a check is promoted.

## Reading the scorecard

```
| Metric | Value | Target | Result | Gap |
| Misses (pull requests and main) | 0 | <= 0 | pass | +0 |
| Push tier catches failures | 100.0% | >= 95.0% | pass | +5.0% |
| Push tier catches failing commits | 100.0% | >= 99.0% | pass | +1.0% |
| Runner minutes per merged pull request vs history | -53.9% | <= -50.0% | pass | -3.9% |
| Median time to first signal | 150 s | < 180 s | pass | -30 s |
| Decide latency p95 | 0.04 s | < 10 s | pass | -9.96 s |
```

| Metric | From the report | Why |
| --- | --- | --- |
| Misses | `misses` + `mainMisses` | A real failure the decision skipped. The guardrail: any miss makes `gate score` exit 1 |
| Push tier catches failures | `pushFailuresCaught / failures` | Failures found on a draft, before the ready tier |
| Push tier catches failing commits | `pushFailingCommitsCaught / failingCommits` | A red commit gets at least one red signal at push |
| Runner minutes per merged PR | `minutesPerPullAfter / minutesPerPullBefore - 1` | The saving |
| Time to first signal | `signalSecondsAfterP50` | Median seconds to the last push-tier result |
| Decide latency | `decideMsP95` | What `gate decide` adds to every run |

`Gap` is value minus target. `no data` means the report had nothing to measure
(no failures, no merged pull request). Under the table: the number of
decisions and failures, and the miss-rate bound. Zero misses in 30 failures
proves the rate is below 10%, nothing more.

Override targets with a JSON file holding any of `maxMisses`,
`pushCatchFailures`, `pushCatchCommits`, `minutesPerPullChange`,
`signalSecondsP50`, `decideSecondsP95`: `gate score replay.json --targets t.json`.
`--json` prints the scorecard as JSON.

## Hill-climbing

1. Replay a sample once as the baseline:
   `gate replay --history H --sample 10 --threads 2 --out base.md`
2. Change the engine, the config or a rule.
3. Replay the same sample: `gate replay --history H --sample 10 --threads 2 --out new.md`
4. `gate score --compare base.json new.json` prints old, new and the delta
   per metric. A row is a `REGRESSION`, and the command exits 1, when a
   guardrail got worse or a metric got worse and is now off target.
5. Keep the change only if nothing regressed, then confirm on the full
   replay (no `--sample`) before merging. The sample keeps every failing
   commit, so its miss and catch numbers are exact; minutes are an estimate.

## Adding a repo

Add an entry to `bench/repos.json`:

| Field | Meaning |
| --- | --- |
| `name` | Results file name, and the folder under `bench/configs/` |
| `github` | `owner/name` |
| `workflow` | The workflow file whose runs are fetched |
| `runName` | That workflow's display name, for `replay --workflow` |
| `since` | First day of history |
| `config` | `init`. A committed `bench/configs/<name>/ci.config.json` replaces it; `bench/configs/<name>/overrides.json` is merged over the `gate init` output |
| `notes` | Why the repo fits, and what limits it |

A repo fits when `gate init` finds its packages (package.json workspaces or
pnpm-workspace.yaml) and their `lint`, `test`, `build`… scripts, and when its
CI jobs map to those checks. Name the mapping in the overrides: `ciJobs` per
check, `ciIgnoreJobs` for aggregate jobs, `ciInfraSteps` for setup steps. A CI
job that tests the whole workspace at once is claimed by every check it
covers; replay counts its failure against each of them, so leave such jobs
unmapped rather than map them to many checks.
