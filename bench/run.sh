#!/bin/sh
# Run a benchmark end to end: clone, fetch Actions history, write a config,
# replay, score. Results go to bench/results/<name>.json and the table in
# bench/results/README.md.
#
#   bench/run.sh synthetic     the generated workspace with known ground truth
#   bench/run.sh <name>        a repo from bench/repos.json
#   bench/run.sh all           every one of them, carrying on past failures
#
# Env: GATE (binary, default target/release/gate), BENCH_WORK (clones and
# history, default bench/work), THREADS (default 2), SAMPLE (replay --sample N),
# GH_TOKEN or GITHUB_TOKEN (else anonymous: 60 API requests an hour, resumable).
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BENCH="$ROOT/bench"
GATE=${GATE:-$ROOT/target/release/gate}
WORK=${BENCH_WORK:-$BENCH/work}
THREADS=${THREADS:-2}

[ -x "$GATE" ] || (cd "$ROOT" && cargo build --release)

field() { # field <name> <key>: one value of a repo entry
  python3 -I -c 'import json,sys
for r in json.load(open(sys.argv[1]))["repos"]:
    if r["name"] == sys.argv[2]: print(r.get(sys.argv[3], "")); break
else: sys.exit("no repo named %s in bench/repos.json" % sys.argv[2])' "$BENCH/repos.json" "$1" "$2"
}

# Replay a history against a repo and score it into bench/results/<name>.json.
replay_and_score() { # <name> <repo dir> <history dir> <run name>
  out="$WORK/$1"
  mkdir -p "$out" "$BENCH/results"
  "$GATE" --repo "$2" replay --history "$3" --workflow "$4" --threads "$THREADS" ${SAMPLE:+--sample "$SAMPLE"} --out "$out/replay.md"
  status=0
  "$GATE" score "$out/replay.json" || status=$?
  "$GATE" score "$out/replay.json" --json > "$BENCH/results/$1.json" || true
  echo "bench: $1 scored (exit $status); replay report in $out/replay.md"
}

run_synthetic() {
  (cd "$ROOT" && cargo test --release --test synthetic)
  dir="$ROOT/target/tmp/synthetic"
  replay_and_score synthetic "$dir/repo" "$dir/history" CI
}

run_repo() { # <name>
  name=$1
  github=$(field "$name" github)
  dir="$WORK/$name"
  repo="$dir/repo"
  mkdir -p "$dir"
  # History first: it is the step most likely to stop (token, rate limit), and it resumes.
  "$GATE" fetch --github-repo "$github" --workflow "$(field "$name" workflow)" --since "$(field "$name" since)" --out "$dir/history"
  if [ -d "$repo/.git" ]; then
    git -C "$repo" fetch -q origin
  else
    # Full history, no checkout: replay reads trees from the object store.
    git clone -q --no-checkout --no-tags "https://github.com/$github" "$repo"
  fi

  # Pull request heads sit on no branch once merged or force-pushed; fetch them by id.
  python3 -I -c 'import json,sys
seen = set()
for line in open(sys.argv[1]):
    if line.strip():
        sha = json.loads(line)["head_sha"]
        if sha not in seen: seen.add(sha); print(sha)' "$dir/history/runs.jsonl" \
    | git -C "$repo" cat-file --batch-check='%(objectname) %(objecttype)' 2>/dev/null \
    | awk '$2 == "missing" { print $1 }' > "$dir/missing.txt" || true
  if [ -s "$dir/missing.txt" ]; then
    echo "bench: fetching $(wc -l < "$dir/missing.txt") commits by id"
    xargs -n 50 git -C "$repo" fetch -q origin < "$dir/missing.txt" || echo "bench: some commits could not be fetched; replay counts them as unavailable"
  fi

  if [ -f "$BENCH/configs/$name/ci.config.json" ]; then
    cp "$BENCH/configs/$name/ci.config.json" "$repo/ci.config.json"
  else
    "$GATE" --repo "$repo" init --force
    if [ -f "$BENCH/configs/$name/overrides.json" ]; then
      # Objects merge key by key; anything else in the overrides replaces the init value.
      python3 -I -c 'import json,sys
def merge(a, b):
    for k, v in b.items():
        a[k] = merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return a
cfg = merge(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])))
open(sys.argv[1], "w").write(json.dumps(cfg, indent=2) + "\n")' "$repo/ci.config.json" "$BENCH/configs/$name/overrides.json"
    fi
  fi
  replay_and_score "$name" "$repo" "$dir/history" "$(field "$name" runName)"
}

summary() {
  python3 -I -c 'import json,os,sys
d = sys.argv[1]
names = sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))
cols = ["misses", "push_catch_failures", "push_catch_commits", "minutes_per_pull_change", "signal_seconds_p50", "decide_seconds_p95"]
out = ["# Benchmark results", "", "Written by `bench/run.sh`. Each row is `gate score` of one replay; see docs/BENCH.md.", "",
       "| Benchmark | Decisions | Failures | Misses | Push catches failures | Push catches failing commits | Minutes per merged PR | Signal p50 | Decide p95 | Guardrail |",
       "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
def cell(r):
    v = r["value"]
    if v is None: return "n/a"
    s = {"count": "%.0f" % v, "percent": "%.1f%%" % (v * 100), "seconds": "%.2f s" % v}[r["unit"]]
    return s if r["pass"] else s + " (miss target)"
for n in names:
    c = json.load(open(os.path.join(d, n + ".json")))
    rows = {r["metric"]: r for r in c["rows"]}
    out.append("| %s | %d | %d | %s | %s |" % (n, c["decisions"], c["failures"], " | ".join(cell(rows[k]) for k in cols), "FAIL" if c["guardrailFailed"] else "pass"))
open(os.path.join(d, "README.md"), "w").write("\n".join(out) + "\n")' "$BENCH/results"
  echo "bench: wrote bench/results/README.md"
}

case "${1:-}" in
  synthetic) run_synthetic ;;
  all)
    failed=""
    run_synthetic || failed="$failed synthetic"
    for name in $(python3 -I -c 'import json,sys; print(" ".join(r["name"] for r in json.load(open(sys.argv[1]))["repos"]))' "$BENCH/repos.json"); do
      (run_repo "$name") || failed="$failed $name"
    done
    summary
    [ -z "$failed" ] || { echo "bench: failed:$failed"; exit 1; }
    exit 0 ;;
  ""|-h|--help) sed -n '2,13p' "$0"; exit 2 ;;
  *) run_repo "$1" ;;
esac
summary
