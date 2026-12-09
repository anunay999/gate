# Operating gate (for coding agents)

`gate` decides which checks a change must run. You never choose what to skip:
ask it, run what it says, and read its reasons.

## Before you push

```bash
gate check --changed
```

Runs exactly the checks your uncommitted and committed changes require, with
the same rules CI uses. A check that passes here is not run again in CI for the
same content. Add `--dry-run` to see the commands without running them, or
`--tier local` for only the fast ones.

## Why did (or didn't) something run?

```bash
gate decide --tier ready            # summary: every check, run or skip, and why (--json: reason codes)
gate decide --explain <check>       # why one check runs or is skipped
gate decide --tier ready --json     # the full decision record, for parsing
```

Every skip has a reason code. `NOT_AFFECTED` and `LEDGER_HIT` are the common
ones. `GLOBAL_INVALIDATOR` or `UNCLAIMED_FILE` on a run means a file you
touched selects every check; the reason names the file.

## When CI fails

The failing job's last line says which check failed, the exact command to
reproduce it and why it ran:

```
gate: FAIL web:unit shard 1/2 (exit 1) · reproduce: gate check --changed · why it ran: ...
```

Below it gate lists findings, and `gate diagnose --json` returns the same list
for parsing:

```
BROKEN    web:unit › src/cart.test.ts › applies a coupon
          This test fails
          | expected 90 but got 100
          fix: Fix the code or the test, then run `gate check --changed`
FLAKY     web:unit › src/cart.test.ts › syncs to the server
          This test failed and passed on the same content
          fix: Do not change product code for it. ...
```

| Kind | Meaning | What to do |
| --- | --- | --- |
| `broken` | A test fails on this content | Fix the code or the test |
| `flaky` | It failed and passed on the same content | Leave product code alone; fix the test's timing, order or shared state |
| `slow` | A test, a test file or a whole check is slow enough to matter | Speed it up or split it |
| `imprecise` | The config runs too much, or skipped something it should not | Propose the config change in a pull request; it needs review |
| `structure` | A project script no check runs, or a check at the wrong stage for its duration | `gate init --update`, or change the check's `from`; it needs review |

`gate diagnose --report replay.json` adds the findings that need history
(flaky checks, checks selected on nearly every commit).

Fix the code and push. Do not edit `ci.config.json`, `.github/workflows/gate.yml`
or `.gate/` to get green: those files select every check when they change, and
they are owned by reviewers.

The `gate / required` check never hangs and never passes by being skipped. If
it is red with no failing check, read its log: the decision record is missing
or was made under a different config.

## When you add code

| You added | Do this |
| --- | --- |
| A file inside an existing project | Nothing |
| A new project or package | Add its checks to `ci.config.json`, then `gate generate` |
| A top-level file or folder no project owns | Add a rule for it, or every check runs when it changes |
| An import with a computed path in test code | Declare its targets in the check's `dynamicImports` |
| Code reached by tests that reads files at run time (`fs`, globs, `import.meta.glob`) | Declare them in the check's `reads`; `gate diagnose` prints the entry |
| A test that reads a non-code file | Nothing if the file is inside the project; otherwise list it in `inputs` |

After any config edit:

```bash
gate generate          # rewrite the workflow
gate generate --check  # what CI runs to detect drift
```

## What you may and may not do

- You may run any `gate` command, and propose config changes in a pull request.
- You may run `gate learn --apply` and open a pull request with the result.
- You may not mark a check as passed. Only a real pass on the same content
  counts, and the ledger records it.
- A config change is a policy change. It runs every check and needs a human
  review.
