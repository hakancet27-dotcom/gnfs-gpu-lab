# End-to-End RSA-120 Verification — RTX 5060 Laptop vs CPU

**Number:** RSA-120 (real RSA Factoring Challenge number, factored 1993-07-09)
`N = 227010481295437363334259960947493668895875336466084780038173258247009162675779735389791151574049166747880487470296548479`
Known factors (verified against every run's output):
`327414555693498015751146303749141488063642403240171463406883` ×
`693342667110830181197325401899700641361965863127336680673013`

**Hardware:** laptop, NVIDIA RTX 5060 Laptop GPU (8 GB VRAM, SM 120), 24 threads, WSL2.
**Software:** `cognition-research/cado-nfs-public` fork provides `las-glas` (glas-gpu) and `polyselect-gps1` (upstream base `commit b5ca9c4`); `gpu-ropt` is this project's own CUDA implementation (`src/gpu_ropt/`). None of these are part of upstream CADO-NFS. CPU pipeline = stock `polyselect` + `ropt` + `las`. Same `params.c120`, `tasks.workdir` per run.
**Harness:** `factor.sh` (`cpu` / `gpu` modes; `POLY_IMPORT` for controlled experiments).

> **Scope:** single machine, single GPU, WSL2. All times are wall-clock on this laptop. Run-to-run variance is ~11% peak-to-peak (±5–6% about the median; see `../c115-variance/`); medians of 3 are reported where applicable. cuda-mpqs comparisons are a *different algorithm* (MPQS) and are not used for the GPU speedup claim.

## Results

| Run | Pipeline | Wall time | Notes |
|---|---|---|---|
| `cpu/` | stock CADO-NFS (las) | **3363.0 s (56 m 03 s)** | baseline, params.c120 |
| `gpu-run1/` | gps1 + gpu-ropt + las-glas | 1349.0 s | poly E = 3.796e-06 |
| `gpu-run2/` | same | 1496.4 s | byte-identical `.poly` |
| `gpu-run3/` | same | **1414.0 s (23 m 34 s)** ← median | byte-identical `.poly` |
| `gpu-import-cpu-poly/` | las-glas + **imported CPU polynomial** | 1303.0 s | polyselect stages skipped |

**GPU full pipeline median vs CPU: 2.38× faster.**

## Decomposition (controlled experiment)

`gpu-import-cpu-poly/` forces the exact CPU-selected polynomial via `tasks.polyselect.import`, isolating the sieving engine:

- **Pure sieving-engine speedup (same poly, same params):** sieve ~2100 s (cpu) → ~855 s (gpu) ≈ **2.46×**
- **Polynomial-quality contribution:** gpu-poly median ~1414 s − polyselect share (~280 s) ≈ ~1130 s vs 1303 s for the imported (weaker) poly → **~13–14%**
- **Per-q yield is *lower* on las-glas — root cause identified.** Controlled single-WU diff (`q=780000-790000`, 663 special-q's, byte-identical poly, identical sieve params): las-glas produced **48,196** relations vs cpu `las` **61,171** (**−21.2%**; common 47,868, cpu-only 13,303, gpu-only 328). Not a sieve-threshold effect: GPU buckets peaked at 55.6% (no overflow/redos; cpu `las` hit "1s buckets are full" 7×), special-q count identical, `adjust_strategy=0` is the `las` default on both sides, and `dup2` unique ratios match (~0.72). **98% of the cpu-only relations (13,044/13,303) carry a 2-large-prime side** (`(2,2)`, `(1,2)`, `(2,1)`, `(0,2)` patterns) — las-glas recovers hard 2LP candidates at a lower rate, consistent with shallower cofactorization (whole-WU `facul` stage: 0.97 CPU-s for 70,164 calls; `GLAS_ECM_*` env sweep had no effect). The 2.46× is pure throughput, partially offset by ~21% lower per-q yield.
- **Matrix consequence:** the 15M target is reached with a cleaner (2LP-depleted) relation pool — `purge` output 2.16M vs 2.97M relations (−27%), matrix **525K vs 661K rows** (−21%), `bwc` 268.6 s vs 419.5 s (matches matrix-ratio² prediction, 0.795² ≈ 0.63 → ~265 s expected). Stopping-point overshoot (gpu ~15.0M vs cpu ~16.05M) contributes as well.
- **Determinism:** all three gpu runs produced a byte-identical `c120.poly` (MurphyE 3.796e-06); gps1 + gpu-ropt converged reproducibly on this N
- **Variance:** gpu totals span 1349–1496 s (~11% peak-to-peak, ±5–6% about median); consistent with the c115 study (`../c115-variance/META.md`)

## Open leads from log forensics

Two findings from the same controlled WU (`GLAS_GPU_STATS=1`, `q=780000-790000`, 2.9 s wall):

- **Cofactorization knobs appear inert:** `GLAS_ECM_CURVES=50 GLAS_ECM_B=2000` produced a byte-identical report count (48,196) and identical survivor/facul counters (70,164). The 2LP yield gap is therefore likely structural (2LP cutoff / shallow cofactor path), not a tunable ECM-effort issue — worth checking `GLAS_COFAC_*` (`ORDER`, `BATCH`, `ADAPT`, `HYBRID`, `GPU`) next.
- **Host-sync dominates GPU wall time:** siever-state breakdown shows `sync_ctr` ~43.8% + `sync_out` ~41.8% of span — ~85% of GPU-side time is host synchronization, not math. `fill`+`filter`+`ecm` kernels total <2 s of the 2.9 s WU. Closing the host-gap (deeper pipelining / device-side queuing) is the largest remaining sieve-side lever and may also explain why Opt3 stays neutral on H100.

## Corrected MurphyE convention

In this CADO-NFS version **higher MurphyE = better polynomial** (`polyselect/murphyE.cpp`: E = mean of Dickman-rho products over sample points; `ropt_stage2.cpp` tracks the maximum as `best_MurphyE`). cpu poly 3.581e-06 < gpu poly 3.796e-06 → the gpu-selected polynomial is ~6% better.

## Files

Each run directory contains the lightweight audit trail only:

- `run.log` — full CADO-NFS log (stage timings, matrix sizes, factor output)
- `info.txt` — N, digits, mode, threads, START/END/RC
- `FACTORS.txt` — recovered factors
- `c120.poly` — selected polynomial
- `thermal.log` — GPU temp/power/clock samples (import run only; thermal watchdog was added afterwards)

Relation/matrix bulk data (`*.dep.*.gz`, `*.db`, `*.bwc`) is intentionally excluded.

## Reproduce

```
# CPU baseline
THREADS=24 ./factor.sh <N> cpu
# GPU full pipeline (median of 3 recommended)
THREADS=24 ./factor.sh <N> gpu
# Controlled: force a given polynomial
POLY_IMPORT=/path/to/c120.poly ./factor.sh <N> gpu
```

Environment: `GPS1_BIN`, `GLAS_BIN` point at the `cado-nfs-public` build; `THERMAL_WATCH=1` is set automatically in gpu mode (warn ≥75 °C, SIGTERM ≥80 °C, resume from `parameters_snapshot` after cooldown ≤65 °C).
