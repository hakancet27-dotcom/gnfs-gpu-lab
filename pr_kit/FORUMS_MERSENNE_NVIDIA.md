# Technical Forum Drafts — MersenneForum & NVIDIA Developer Forums

---

## 1. MersenneForum (`Number Field Sieve / CADO-NFS`)

**Title:**
`GNFS-GPU-Lab: Open-source CUDA polyselect_ropt (1.93x-2.18x) & Cross-Arch las_gpu Benchmarks (RTX 5060 sm_120 -> H100 sm_90)`

**Body:**
```text
Hi everyone,

I wanted to share an open-source CUDA + CADO-NFS research release — GNFS-GPU-Lab — developed on top of cognition-research/cado-nfs-public (b5ca9c4) and benchmarked across both an 8 GB RTX 5060 Laptop (sm_120) and an NVIDIA H100 80GB HBM3 SXM5 (sm_90):

- Repository: https://github.com/hakancet27-dotcom/gnfs-gpu-lab
- Essay & Interactive Figures: https://hakancet27-dotcom.github.io/gnfs-gpu-lab/
- Preprint PDF: https://hakancet27-dotcom.github.io/gnfs-gpu-lab/gnfs_gpu_cross_arch.pdf (submitted to IACR ePrint under CC BY-NC-ND 4.0, Paper ID xxxx/113905 pending)
- Upstream CADO-NFS issue: https://github.com/cognition-research/cado-nfs-public/issues/1

What is included:

1. gpu-ropt (CUDA Stage-2 1D Root Sieving + Batched Murphy-E for polyselect_ropt)
   - Exact CPU parity: 64 sieve blocks (score_mismatch=0) on both sm_120 and sm_90; 57,366 Murphy-E evals on sm_120 (mismatch=0, max_rel_err=1.873e-12) and 231,561 Murphy-E evals on H100 sm_90 (mismatch=0, max_rel_err=5.258e-12).
   - c210 (true_best_0_8.polys):
     * RTX 5060 (-t 8): e1 118.31s -> 63.64s (1.86x wall, Stage-2 14.98x), e3 180.29s -> 93.37s (1.93x wall, Stage-2 16.35x).
     * H100 SXM5 (-t 16): e1 (VERIFY=1) 109.86s -> 67.20s (1.63x), e3 159.36s -> 73.15s (2.18x wall).

2. glas-gpu-opt (Targeted resieve_small_kernel + 64/96/128-bit Heterogeneous MR + Host MR Toggle)
   - Zero-mismatch deterministic verification (sym_diff=0, cof_diff=(0,0), 0 overflow) on sm_120 and sm_90.
   - RTX 5060 sm_120 (49q): c195_6slot +11.11% (75.28 ab/s), c210_rw16 opt_hmr0 +7.81% (119.84 ab/s), c210_lpb33_34 opt_hmr1 +7.88% (69.12 ab/s).
   - Combined with E'-optimal poly selection on c230 (RSA-768, 45q): 1.791 ab/s (14,556.8 GPU-days) -> 4.475 ab/s (5,826.5 GPU-days, -60.0%).
   - H100 sm_90 rung validation (all 0 overflow):
     * c210_best_3x (45q): 156.99 -> 165.23 ab/s (+5.25%, 81.24 H100-days)
     * RSA-240 official (10q, 6-slot): 31.49 -> 32.35 ab/s (+2.72% opt_hmr0)
     * RSA-250 official (11q, 6-slot): 20.86 -> 24.64 ab/s (+18.12% stock_hmr1; 24.44 / +17.19% opt_hmr1), where HOST_MR=1 cut filter time from 0.72s to 0.24s (wall 18.16s -> 10.59s) by offloading 128-bit MR cofactors from GPU to CPU.
     * Single-slot 2^30 ceiling sweep on H100 (18q): 178.95 ab/s peak at logI=15/2^30; drops to 167.02 ab/s at 2^31 due to host pinning and 7.01% bucket holes.

3. Why hardware architecture shifts the bottleneck (sm_120 vs sm_90)
   - Moving the exact 76,528 B SMEM region_kernel (1024 thr/blk) from 100 KB SMEM/SM (sm_120: 1 blk/SM, 66.7% occupancy) to 228 KB SMEM/SM (sm_90: 2 blk/SM, 100% occupancy) doubles native occupancy.
   - Across our H100 measurements we also show why Amdahl's law limits isolated las_gpu kernel gains (~5.2% on c210/RSA-240 when host overhead dominates), and how CPU offloading (HOST_MR=1) flips the balance at RSA-250 widths.

Licensing: CADO-derived kernels under src/ are LGPL-2.1-or-later (matching upstream CADO-NFS), Python tooling/dashboard is GPL-3.0-or-later, and the preprint/docs are CC BY-NC-ND 4.0.

Would love feedback from CADO-NFS / GNFS practitioners, especially around testing larger-RAM GPUs or integrating Stage-2 polyselect_ropt upstream.
```

---

## 2. NVIDIA Developer Forums (`CUDA Programming and Performance`)

**Category:** `Accelerated Computing` -> `CUDA` -> `CUDA Programming and Performance`

**Title:**
`Porting 76 KB Shared-Memory GNFS Sieving & polyselect_ropt Kernels from RTX 5060 (sm_120) to H100 SXM5 (sm_90) — Occupancy, Bucket Scaling & Amdahl Findings`

**Body:**
```text
I recently benchmarked and extended GPU kernels for General Number Field Sieving (GNFS, atop cado-nfs) starting from an 8 GB RTX 5060 Laptop (sm_120) and validating on a live NVIDIA H100 80GB HBM3 SXM5 (sm_90), and ran into a few textbook architectural behaviors worth sharing with the CUDA community.

Links:
- Code & Reproducibility Scripts: https://github.com/hakancet27-dotcom/gnfs-gpu-lab
- Technical Writeup & Charts: https://hakancet27-dotcom.github.io/gnfs-gpu-lab/
- Preprint PDF: https://hakancet27-dotcom.github.io/gnfs-gpu-lab/gnfs_gpu_cross_arch.pdf

Three concrete CUDA observations from sm_120 -> sm_90:

1. Automatic Occupancy Doubling Without Kernel Changes (100 KB vs 228 KB SMEM/SM):
   Our main region sieving kernel allocates 76,528 B of static+dynamic shared memory at 1,024 threads/block.
   - On RTX 5060 (sm_120, 26 SMs, 100 KB SMEM/SM, 1,536 thr/SM): strictly 1 block/SM (66.7% thread occupancy).
   - On H100 (sm_90, 132 SMs, 233,472 B [~228 KB] SMEM/SM, 2,048 thr/SM): the exact same 76,528 B allocation fits 2 blocks/SM natively, jumping to 100% occupancy (2,048 threads/SM) with zero code changes.

2. Offloading 1D Root Sieving + Murphy-E (`gpu-ropt`, polyselect_ropt Stage-2):
   Moving 1D root sieving and batched Murphy-E evaluation onto CUDA cuts Stage-2 wall time on c210 by 14.98x-16.35x on sm_120 (total polyselect wall speedup 1.86x-1.93x vs -t 8 CPU) and achieves 2.18x end-to-end wall speedup on H100 vs -t 16 host CPU (159.36s -> 73.15s on effort 3), with exact parity across 231,561 Murphy-E evaluations (mismatch=0, max_rel_err=5.258e-12).

3. Warp-Divergence Reduction, Heterogeneous MR Queues, and When CPU Offloading Wins on H100:
   In resieving and cofactorization (`glas-gpu-opt`):
   - Using SMEM row lookups, pre-folded bases, and exact 32-bit reciprocal checks (v * qinv <= (uint32_t)(M >> 32)) + separating Miller-Rabin work into zero-divergence width-specific queues (d_mr64 < 2^63, d_mr96 in [2^63, 2^96), d_mr128 >= 2^96) yielded +7.81% to +11.11% end-to-end throughput gains on sm_120 (zero deterministic mismatch).
   - On H100, host launch/pinning overhead dominates small rings (measured Amdahl limit ~5.2% on c210 / RSA-240), and a single-slot memory sweep (18q) peaks at 178.95 ab/s at 2^30 before dropping to 167.02 ab/s at 2^31 (30.64 GB/slot, 0.85s pinned alloc + 7.01% bucket holes).
   - At RSA-250 widths, however, GPU 128-bit Miller-Rabin becomes the bottleneck; enabling HOST_MR=1 (offloading 128-bit MR back to the 16-thread host) cut the filter stage 3x (0.72s -> 0.24s) and lifted overall RSA-250 throughput +18.12% (20.86 -> 24.64 ab/s, zero overflow).

Licensing: CADO-derived CUDA/C++ kernels in src/ are LGPL-2.1-or-later, orchestration tools are GPL-3.0-or-later, and documentation/paper are CC BY-NC-ND 4.0.

Happy to discuss SMEM partitioning, bucket fill scaling, or heterogeneous GPU/CPU cofactorization tradeoffs.
```
