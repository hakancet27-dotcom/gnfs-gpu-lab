# Reddit Launch Drafts (`r/CUDA` & `r/crypto`)

---

## 1. Draft for `r/CUDA`

**Title:** `Porting GNFS CUDA kernels from an 8 GB RTX 5060 (sm_120) to a live H100 SXM5 ($3.60 cloud check): 2.18x gpu-ropt, 100 KB vs 228 KB SMEM, and where multi-stream concurrency hid our gains`

**Post Body:**

I spent the last few weeks optimizing CADO-NFS's CUDA GNFS pipeline locally on an 8 GB RTX 5060 Laptop GPU (`sm_120`, 26 SM, 100 KB SMEM/SM), then bundled everything into a standalone build script and ran live verification on a single H100 80 GB SXM5 (`sm_90`, 132 SM, 228 KB SMEM/SM) for ~$3.60 total.

Posting the architectural lessons because cross-architecture surprises were the most interesting part:

**1. `region_kernel` occupancy jump (`sm_120` -> `sm_90`):**
`glas-gpu`'s `region_kernel` requires `76,528 B` SMEM and 1,024 threads/block. That hard-caps RTX 5060 (`100 KB/SM`) to 1 block/SM (66.7% thread occupancy), whereas H100 (`233,472 B` SMEM/SM, 2,048 thr/SM) automatically runs 2 blocks/SM (100% occupancy) with zero code edits.

**2. `gpu-ropt` scaled BETTER on H100 (`2.18x` vs `-t 16`) than on RTX 5060 (`1.93x` vs `-t 8`):**
Profiling `polyselect_ropt` showed Stage-2 root sieving is strictly 1D (`max_len_A=1`, fits in 33.8 KB SMEM) and 98.03% of primes `p <= 2000` are unramified via `gcd(f,f') mod p`. Moving 1D root sieving + batched Murphy-E to CUDA held **0 mismatches across 231,561 Murphy-E evals** (`max_rel_err = 5.258e-12`) and cut H100 `-ropteffort 3` wall time from `159.36s` to `73.15s`.

**3. 32-bit `qinv` inverse resieving + separated `d_mr64/96/128` primality queues (`glas-gpu-opt`):**
Replacing division/mod with 32-bit multiplicative inverse tests (`v * qinv <= (uint32_t)(M >> 32)`) and compacting primality candidates into zero-divergence 64/96/128-bit VRAM queues gave **+7.88% to +14.63%** on RTX 5060 (`sym_diff=0` deterministic parity on both `sm_120` and `sm_90`), **+5.25%** on H100 `c210` (`165.23 ab/s`), and **+2.72%** on official `RSA-240`.
*The catch:* on 8-slot H100 `c230` (RSA-768, `49.96 ab/s = 11.2x` vs 5060) and 6-slot `RSA-250`, overlapping concurrent CUDA streams mask short `resieve/filter` execution behind `fill + region`, making Opt 3B's `d_mr_cnt` copyback slightly negative (`-1.30%` / `-4.07%`). Eliminating host sync via device-side queue dispatch is the obvious next fix.

**4. Slot-locked (`GLAS_GPU_SLOTS=1`) `1/chunk` law & H100 `2^28–2^30` sweet spot:**
Locking slots on RTX 5060 gives `fill_s = 2.232 + 0.03318 * sweeps` (`R^2 = 0.99497`). Live H100 measurements from `2^24..2^31` peaked at `2^28` (`177.24 ab/s`) and `2^30` (`178.95 ab/s`, 15.9 GB/slot), then dropped to `167.02 ab/s` at `2^31` (30.6 GB/slot) due to `0.85s` pinned allocation and 7% GPU scheduling holes.

- Interactive writeup & figures: `https://hakancet27-dotcom.github.io/gnfs-gpu-lab/`
- Code & raw H100 JSON/TXT logs (`GPL-3.0 / LGPL-2.1+`, paper `CC BY-NC-ND 4.0`): `https://github.com/hakancet27-dotcom/gnfs-gpu-lab`
- Preprint PDF: `https://hakancet27-dotcom.github.io/gnfs-gpu-lab/gnfs_gpu_cross_arch.pdf`

---

## 2. Draft for `r/crypto`

**Title:** `Open benchmarks: CUDA GNFS optimization on RTX 5060 vs live H100 SXM5 (RSA-768 11.2x scaling, official RSA-240/RSA-250, 2.18x gpu-ropt, and honest Amdahl bounds)`

**Post Body:**

Sharing an open engineering & measurement study on GPU-accelerated GNFS (`cado-nfs-public` `b5ca9c4`, `LGPL-2.1+` / `GPL-3.0` code + `CC BY-NC-ND 4.0` paper & raw logs):

1. **No fake baselines or double-counting:** We separate polynomial quality improvements (e.g., `-60.0%` on RSA-768 `c230` relative to an unoptimized 8-candidate polynomial) from portable algorithmic speedups against mature pipelines, using canonical RSA-240 phase weights (`0.08 / 0.80 / 0.12`, leaving `bwc` `S_la = 1.00`).
2. **`gpu-ropt` (CUDA 1D root sieving + batched Murphy-E):** Verified `0` mismatch across `231,561` Murphy-E evaluations (`max_rel_err = 5.258e-12`), reaching **1.93x** wall speedup on RTX 5060 (`-t 8`) and **2.18x** on H100 SXM5 (`-t 16`, `159.36s -> 73.15s`).
3. **Multi-rung H100 sieving (`0 overflows`):** `c210` `165.23 ab/s` (`+5.25%`), `RSA-768` `49.96 ab/s` (`521.8 H100-days`, `11.2x` vs RTX 5060), official `RSA-240` `32.35 ab/s` (`+2.72%`), and official `RSA-250` `24.64 ab/s` (`+18.12%` via `GLAS_FLT_HOST_MR=1`).
4. **Honest Amdahl end-to-end gain:** **-4.6% to -9.3%** on consumer GPUs and **-5.2%** (`1.055x`) verified on H100 `c210/RSA-240` (`~2.2–4.5%` on 8-slot `c230/250`), showing why `fill_kernel`, `GPU-ECM/facul`, and CUDA `bwc` SpMV are the next real bottlenecks.

Technical writeup: `https://hakancet27-dotcom.github.io/gnfs-gpu-lab/` | Repo & raw data: `https://github.com/hakancet27-dotcom/gnfs-gpu-lab` | Preprint PDF: `https://hakancet27-dotcom.github.io/gnfs-gpu-lab/gnfs_gpu_cross_arch.pdf`
