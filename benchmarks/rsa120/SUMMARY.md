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
- **Per-q yield is *lower* on las-glas:** median ~33.3k relations/workunit vs ~45.1k for cpu `las` (~26% fewer) — the 2.46× is pure throughput, not yield. The smaller matrix (525K vs 661K rows) is better explained by stopping-point overshoot (gpu stopped at ~15.0M relations vs cpu ~16.05M against the same 15M target) than by yield; bwc 268.6 s vs 419.5 s still matches the matrix-ratio² prediction (0.795² ≈ 0.63 → ~265 s expected)
- **Determinism:** all three gpu runs produced a byte-identical `c120.poly` (MurphyE 3.796e-06); gps1 + gpu-ropt converged reproducibly on this N
- **Variance:** gpu totals span 1349–1496 s (~11% peak-to-peak, ±5–6% about median); consistent with the c115 study (`../c115-variance/META.md`)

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
