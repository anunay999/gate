# Benchmark results

Written by `bench/run.sh`. Each row is `gate score` of one replay; see docs/BENCH.md.

| Benchmark | Decisions | Failures | Misses | Push catches failures | Push catches failing commits | Minutes per merged PR | Signal p50 | Decide p95 | Guardrail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| synthetic | 85 | 32 | 0 | 100.0% | 100.0% | -53.9% | 150.00 s | 0.04 s | pass |
