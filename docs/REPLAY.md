# Measuring gate on your own history

Before a check may skip anything, measure what the engine would have done on
commits whose outcome is already known. Nothing here changes CI.

## 1. Fetch the history

```bash
gate fetch --github-repo <owner>/<repo> --workflow ci.yml --since 2026-01-01 --out .gate/history
```

Writes `runs.jsonl` and `jobs.jsonl` (one row per workflow run and per job,
with steps and timings) from the GitHub REST API through `curl`, with the token
in `GH_TOKEN` or `GITHUB_TOKEN`, or anonymously on a public repo. It is
resumable: rerun it to continue after a rate limit or to add newer runs. Six
weeks is a good first window. Without `--workflow` it fetches every workflow's
runs (for `gate cost`) and the jobs of those named with `--jobs-for`.

The replay needs every head commit locally. Pull request heads are often on no
branch after the merge; fetch them by id:

```bash
git fetch origin <sha> <sha> ...
```

A commit that is not available is counted in the report and left out, never
guessed.

## 2. Tell gate which CI job is which check

In hand-written CI, job names are free text. Name them once per check:

```json
"web:unit": { "ciJobs": ["Web: Jest*"] },
"ciIgnoreJobs": ["Detect changes", "Web: CI"],
"ciInfraSteps": ["Install dependencies", "Set up *"]
```

For test-file evidence, fetch the logs of the jobs of mapped checks:

```bash
gate fetch --github-repo <owner>/<repo> --since 2026-01-01 --out .gate/history \
  --logs-for 'Web: Jest*' --logs-sample 20 --logs-only
```

It reads each job's log (`GET /repos/{owner}/{repo}/actions/jobs/{id}/logs`)
and writes one row per test file to `tests.jsonl`: seconds and outcome, from
Jest, Vitest, bun test or JUnit output, plus the job's test-step wall time.
Every failed job is read, and every job of one run in `--logs-sample`. It is
resumable and waits out rate limits. A log GitHub no longer keeps (404, 410)
is recorded as expired and counted. Jest prints no per-file time, so a file
gets the time since the previous result line.

`ciIgnoreJobs` are aggregate jobs with no result of their own. A failure whose
first failed step is in `ciInfraSteps` says nothing about the change and is
left out. Jobs of the generated `gate.yml` are named after their check and
need no mapping.

## 3. Replay

```bash
gate replay --history .gate/history --records .gate/records --out replay.md
gate records .gate/records     # every record must reproduce byte for byte
gate cost --history .gate/history --out cost.md
```

For every commit CI ran, the replay decides with every check enforced and
compares with what CI found.

| Term | Definition |
| --- | --- |
| Failure | A check failed on a commit and did not pass on that commit or on the same input hash anywhere |
| Flaky | It failed, and the same commit or the same input hash also passed |
| Inherited | The decision skipped the check, and those exact inputs had already failed on an earlier commit. The commit did not cause it |
| **Miss** | A failure on a commit where the decision said `NOT_AFFECTED`. The number that must be zero |
| Caught at push | A failure whose check the push tier would already have run |

The base of a pull request commit is the tip of its target branch when the run
started, not today's tip (which already contains the merged commit).

### Reading the confidence

Zero misses in `n` failures bounds the miss rate below `3 / n` at 95%
confidence. 300 failures with no miss means below 1%. The report prints the
bound for the whole run and for each check, because a check with four failures
has proven almost nothing however clean it looks.

### What the replay cannot tell you

- CI jobs report per job, not per test file. When the decision narrows a suite
  to some test files, the miss count checks that the suite was selected. With
  `tests.jsonl`, the **With slices** lines and the Slices table go further: a
  failure counts as caught only if a failing file is inside the slice, and a
  slice is billed as the jobs' setup plus the selected files' share of their
  test time, rounded to the billing unit and never more than the full jobs.
  Runs without rows use the check's median file times and are marked
  estimated. The other numbers are computed as without slices.
- Runs that were cancelled have no job results and are left out.
- A check that CI's own path filters skipped has no outcome. The replay counts
  the minutes the decision would add for it, and nothing else.
- Dollar figures use the price table in `runners`. Set it to your contract.

## 4. Let it learn

```bash
gate learn --report replay.json            # proposal, plus .gate/history.json and .gate/journal.jsonl
gate learn --report replay.json --apply    # also rewrites ci.config.json; open a pull request
```

| Evidence | What changes | Needs review |
| --- | --- | --- |
| A check has 300 non-flaky failures and no miss | `mode: enforce` for that check | Yes: it is a config change |
| An enforced check missed a failure | `mode: shadow` again, with the files the rules did not cover | Yes, and it should merge at once |
| Median duration moved by more than a quarter | `estimateSeconds` | Yes |
| Durations and failure rates | `.gate/history.json`: shard sizes, estimates, push-tier ranking | No: it can reorder and size work, never remove it |
| Import-map fallbacks, unclaimed files, unmapped jobs | Listed with the config field that would narrow them | A person or an agent writes the rule |

Run it on a schedule against the generated workflow's own history. In shadow
mode every check still runs, so each new failure is another data point for or
against the check that would have skipped it.

## 5. Train the advisory models

```bash
gate replay --history .gate/history --export-rows rows.jsonl --out replay.md   # once
gate train --rows rows.jsonl --report model-eval.md --ablations                # seconds; writes .gate/model.json and .gate/risk.json
```

`gate train` fits the evidence ranker (model schema 2; `--schema 1` fits the
older failure ranker) on a rolling window before the first 60% of commits,
calibrates it on the window's last fifth and reports on the rest: the share of
pull request failures caught at push for each budget of extra billed minutes
per push, the same for the expected-cost rule at several late costs, the total
cost per push, AUC, calibration, feature importance and, with `--ablations`,
what each label, window and feature group is worth. `--eval-only` reports
without writing anything. A replay with `--sample` keeps every failing commit
but only some passing ones, which biases both the counts the features are built
from and the labels: export rows from a full replay.

The model stores the late cost it derived from history (`lateCostMinutes`):
the full decision's minutes plus one more push decision's. Set
`ranking.lateCostMinutes` to trade minutes for catches at push; the report's
rule table shows what each value buys.

To measure the model on commits it never saw, write the evaluated model and
replay with its held-out period marked:

```bash
gate train --rows rows.jsonl --measured-model --out /tmp/m/model.json
gate --model /tmp/m/model.json replay --history .gate/history --holdout-from <first held-out commit> --out replay-model.md
gate score replay-model.json --compare replay.json
```

The report adds a section for the commits from `--holdout-from` on. With a late
cost (from the model, or `lateCostMinutes` in a targets file), `gate score`
adds one row to minimize: runner minutes plus late-discovery minutes per merged
pull request, where every failing push the push tier did not catch costs the
late cost.

## The example monorepo

`examples/monorepo` has seven seeded regressions in `regressions.json`.
`cargo test --release` applies each one as a commit, checks the decision, then
really runs the commands: every selected check must catch the break and every
skipped check must pass.

## Shard advice

```bash
gate shard advise --history .gate/history --check web:unit --target 180
```

For each shard count: the p50 and p90 wall time over the check's observed
runs, and the runner minutes it costs. Units are the test files in
`tests.jsonl` when the check has rows, else the job steps that run a part of
its command. Every shard pays the rest of the job again, units are dealt
longest first, and no shard ends before its longest unit, so this is the best
any split can do. When no count reaches the target it prints that floor.
