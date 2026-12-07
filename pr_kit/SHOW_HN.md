# Show HN Submission Draft

**URL to submit:** `https://hakancet27-dotcom.github.io/gnfs-gpu-lab/`

## Title Options (Pick 1 — all <= 80 chars, HN-native factual tone)

1. `Show HN: CUDA GNFS kernels (2.18x gpu-ropt on H100) via a $3.60 cloud benchmark` *(Recommended)*
2. `Show HN: Scaling GPU GNFS from an 8GB RTX 5060 to a live H100 SXM5 ($3.60)`
3. `Show HN: What actually scales in CUDA GNFS across RTX 5060 and H100 SXM5`

---

## Author First Comment (Post immediately after submitting)

Hi HN — I built this project to answer a practical engineering question before renting cloud clusters: how much genuine, architecture-independent speedup can you engineer in CADO-NFS's General Number Field Sieve (GNFS) on a single 8 GB consumer GPU (RTX 5060 Laptop, `sm_120`), and what actually survives when you recompile onto a live cloud H100 SXM5 (`sm_90`)?

Two strict rules kept us honest: (1) upstream `cognition-research/cado-nfs-public` (`b5ca9c4`) and stock `glas-gpu` remain untouched (every change lives in sibling binaries `gpu-ropt` and `glas-gpu-opt`), and (2) we never double-count polynomial selection improvements against raw baselines or mix laptop kernel gains with H100 end-to-end Amdahl bounds.

Spending ~45 minutes ($3.60) on a single H100 SXM5 verified two clear wins and one surprising caveat:

- **What scaled cleanly (`gpu-ropt`):** Profiling `polyselect_ropt` showed Stage-2 root sieving is 100% 1D (`max_len_A=1`), 87.7% of time sat in Tuning, and 98.03% of primes `p <= 2000` are unramified (`gcd(f,f') mod p`). Moving 1D root sieving + batched Murphy-E evaluation to CUDA achieved **1.93x** wall speedup on RTX 5060 (`-t 8`) and **2.18x** on H100 (`-t 16`, `159.36s -> 73.15s`), with `0` mismatches across `231,561` Murphy-E evaluations (`max_rel_err = 5.258e-12`).
- **What diverged (`glas-gpu-opt` Opt 3A/3B):** 32-bit `qinv` resieving and VRAM-compacted `d_mr64/96/128` primality queues delivered **+7.88% to +14.63%** on 1-slot/6-slot RTX 5060 (`sym_diff=0` parity on both `sm_120` and `sm_90`) and held at **+5.25%** on H100 `c210` (`165.23 ab/s`) and **+2.72%** on official `RSA-240` (`32.35 ab/s`). However, on 8-slot H100 `c230` (RSA-768, `49.96 ab/s` = `11.2x` vs 5060) and 6-slot `RSA-250`, overlapping streams hid those short kernel wins and exposed host sync overhead on Opt 3B's `d_mr_cnt` copyback (`-1.30%` / `-4.07%`), whereas host MR offloading (`GLAS_FLT_HOST_MR=1`) boosted `RSA-250` by **+18.12%** (`24.64 ab/s`).
- **Chunk scaling:** Locking `GLAS_GPU_SLOTS=1` gives a linear `1/chunk` fill curve (`R^2 = 0.99497` on 5060) and confirms **`2^28–2^30`** as H100's empirical peak (`178.95 ab/s`) before `2^31` dips due to 0.85s pinned allocation and 7% GPU holes.

Repo (GPL-3.0 / LGPL-2.1+ code & CC BY-NC-ND 4.0 paper, CUDA sources, H100 bundle, raw JSON/TXT logs, and preprint PDF): `https://github.com/hakancet27-dotcom/gnfs-gpu-lab`
Happy to answer questions about CUDA SMEM ceilings (100 KB `sm_120` vs 228 KB `sm_90`), CADO-NFS internals, or the numbers!
