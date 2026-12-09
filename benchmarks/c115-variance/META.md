# c115 Run-to-Run Variance Study — Methodology

Five runs of the **same** 115-digit semiprime on the same laptop (RTX 5060 Laptop, WSL2). Purpose: measure intrinsic variance of the GPU pipeline and eliminate candidate mechanisms before trusting single-run comparisons.

## Runs

| Dir | Mode | Total (s) | Sieve window (s) | Notes |
|---|---|---|---|---|
| `cpu-baseline/` | cpu | 1645.0 | ~1400 | stock las, params.c115 |
| `gpu-run1/` | gpu | 1059.0 | 707 | half-pipeline era (no gpu-ropt) |
| `gpu-run2/` | gpu | 1051.9 | 729 | full pipeline, gpu-ropt |
| `gpu-run3-bucketdump/` | gpu | 1207.9 | 861 | `GLAS_BUCKET_DUMP=1` |
| `gpu-run4-instrumented/` | gpu | 1154.7 | 825 | GPU clock/temp + vmstat logging |

GPU totals: 1051.9 – 1207.9 s → **±10–15% run-to-run spread** even with identical inputs.

## Eliminated hypotheses (each tested, none assumed)

| Hypothesis | Evidence | Verdict |
|---|---|---|
| Bucket overflow / atomic ordering | `# GPU bucket max` ≈ 14.2k of 24.2k slots = **59% capacity** | eliminated |
| Overflow → CPU fallback | 0 `overflow`/`fallback` lines in all runs' stderr | eliminated |
| ECM randomness | `gmp_randseed_ui(random_state, 1)` — fixed seed in `eprime.cpp` | eliminated |
| Different polynomial | `diff` of `.poly` files: byte-identical, MurphyE 3.575e-06 | eliminated |
| GPU thermal throttle | 58–66 °C typical, 84 °C peak vs 87 °C limit; active clocks ~3090 MHz | eliminated (no throttle observed) |
| Host CPU saturation | vmstat: us+sy ~30–40%, swap=0, wa=0 | eliminated |

## What remains

GPU boost-clock / DVFS behavior + kernel scheduling. Clock trace (`gpu_clocks` samples, 5 s): active work sits at ~3090 MHz SM clock; 180 MHz samples are inter-workunit host-side gaps. Temperature reached 84 °C but never throttled — thermal excluded from the model.

**Methodological consequence:** single-run A/B comparisons at this scale are unreliable; use **median of ≥3 runs** or a ±10–15% confidence band.

## Downstream effects

Relation-count / matrix-size differences between runs shift `bwc`/`sqrt` times secondarily — small stages move proportionally more (e.g. sqrt 7.9→14.9 s) without indicating a separate cause.

## Files

Per-run `run.log`, `info.txt`, `FACTORS.txt`, `c115.poly`. Monitor logs (`gpu_clocks_*.txt`, `threads_*.txt`, `cpu_stats_*.txt`) were captured in WSL home and are not archived here.
