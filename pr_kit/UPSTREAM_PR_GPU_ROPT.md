# Upstream Discussion / PR Draft for `cognition-research/cado-nfs-public`

**Suggested Title:** `gpu-ropt: CUDA 1D root sieving + batched Murphy-E for polyselect_ropt (1.93x on sm_120, 2.18x on H100 vs -t 16, 0 mismatch)`

---

## Summary

This proposal introduces **`gpu-ropt`**, a drop-in CUDA-accelerated companion binary for `polyselect_ropt` (`b5ca9c4`) that accelerates Stage-2 root sieving and Tuning Murphy-$E$ evaluation while keeping all existing CPU sources intact.

### Key Architectural Findings Behind `gpu-ropt`
1. **Stage-2 & Tuning root sieving is strictly 1D:** Profiling `polyselect_ropt` on degree-6 `c210` polynomials shows `max_len_A = 1` and `max_len_B = 8,388,609`, allowing entire 1D sublattice blocks to fit inside `33.8 KB` of shared memory (`gpu_ropt_sieve.cu`).
2. **87.7% of combined Stage-2 + Tuning runtime sits in `TUNE`:** Murphy-$E$ evaluation alone accounts for 33.1%.
3. **98.03% of primes `p <= 2000` are unramified:** Testing `gcd(f, f') mod p` across all 303 primes (`60,600` trials, `0` errors) lets GPU kernels (`gpu_ropt_murphy.cu`) evaluate the ~98% unramified prime contributions in parallel batches while routing solely the ~1.97% ramified primes to CPU Hanrot integration for exact accuracy.

---

## Verification & Cross-Architecture Benchmarks

All tests run cleanly alongside unmodified stock `polyselect_ropt` (`c210`, `true_best_0_8.polys`):

### 1. Mathematical Parity (`GPU_ROPT_VERIFY=1`)
- **RTX 5060 Laptop (`sm_120`):** `64` sieve blocks (`score_mismatch = 0`), `57,366` Murphy-$E$ evals (`mismatch = 0`, `max_rel_err = 1.873e-12`, `MurphyE = 2.180e-09`).
- **NVIDIA H100 SXM5 (`sm_90`):** `64` sieve blocks (`score_mismatch = 0`), `231,561` Murphy-$E$ evals (`mismatch = 0`, `max_rel_err = 5.258e-12`).

### 2. End-to-End 8-Polynomial Ablation
| Hardware & Effort | Stock CPU `polyselect_ropt` | Full GPU `gpu-ropt` | Wall Speedup | Stage-2 Speedup |
| :--- | :---: | :---: | :---: | :---: |
| RTX 5060 (`-t 8`, `-ropteffort 1`) | `118.31s` | `63.64s` | **`1.86x`** | **`14.98x`** (`112.49 -> 7.51s`) |
| RTX 5060 (`-t 8`, `-ropteffort 3`) | `180.29s` | `93.37s` | **`1.93x`** | **`16.35x`** (`133.24 -> 8.15s`) |
| H100 SXM5 (`-t 16`, `e1`, `VERIFY=1`) | `109.86s` | `67.20s` | **`1.63x`** | — |
| **H100 SXM5 (`-t 16`, `-ropteffort 3`)** | **`159.36s`** | **`73.15s`** | **`2.18x`** | Exact `MurphyE = 2.214e-09` |

### 3. Equal 60s Wall-Clock Race (`all52`, `-t 8 -ropteffort 1`)
- Stock CPU `polyselect_ropt`: **`0` completed polynomials** before 60s timeout.
- Full GPU `gpu-ropt`: **`6` completed polynomials** (`best E' = 3.425e-09`).

---

## Standalone Source Files & Reproducibility

- Source files: `src/gpu_ropt/{gpu_ropt_sieve.h, gpu_ropt_sieve.cu, gpu_ropt_murphy.h, gpu_ropt_murphy.cu, ropt_stage2_gpu.cpp}` in `https://github.com/hakancet27-dotcom/gnfs-gpu-lab`
- Reproducible H100 build/test script: `phase4_h100/bundle/setup_and_build_h100.sh` + `phase4_h100/bundle/run_phase4_h100_suite.py`
- Note on `glas-gpu` sieving experiments (companion findings in repo): `Opt 3A` (32-bit `qinv` resieve) and `Opt 3B` (VRAM split `d_mr64/96/128`) achieve `+7.88%–14.63%` on consumer single-slot runs and `+5.25%` (`c210`) / `+2.72%` (`RSA-240`) on H100, while exposing that multi-slot `c230` (`8-slot`) needs device-side dynamic launch to remove `d_mr_cnt` copyback overhead. Starting upstream integration with `gpu-ropt` keeps the diff self-contained, zero-regression, and immediately profitable (`2.18x` on H100).
