# IACR ePrint Archive Submission Form Guide

Submit at: `https://eprint.iacr.org/submit`

## Required Form Fields

- **Title:**
  `Architecture-Independent GNFS Acceleration from Consumer GPUs to H100 SXM5: 1D Root Sieving, Separated Primality Filtering, Chunk Scaling, and Honest Amdahl Bounds`

- **Authors:**
  `Hakan Cetin` (`hakn.cetinn@gmail.com`, Independent Systems & Cryptography Researcher)

- **Category:**
  `Implementation` *(Primary)* — optionally cross-note `Public-key cryptography / Number theory`

- **Keywords:**
  `GNFS, integer factorization, CADO-NFS, CUDA, GPU acceleration, polynomial selection, root sieving, RSA-768, RSA-240, H100`

- **Plain-Text Abstract (Paste into ePrint Abstract box):**

```text
The General Number Field Sieve (GNFS) remains the asymptotically fastest known classical algorithm for factoring large RSA moduli, dominated sequentially by polynomial selection, special-q lattice sieving, and sparse GF(2) Block Wiedemann linear algebra. Prior to renting expensive multi-GPU cloud clusters, a fundamental systems question arises: how much genuine, architecture-portable speedup can be engineered on a single memory-constrained consumer GPU (NVIDIA RTX 5060 Laptop GPU, 8 GB GDDR7, sm_120, 26 SM), and how cleanly does each optimization transfer to data-center Hopper hardware (NVIDIA H100 80 GB HBM3 SXM5, sm_90, 132 SM)?

Built as unmodified side-by-side binaries atop cado-nfs-public (b5ca9c4), we present gpu-ropt (CUDA 1D root sieving plus batched alpha and Dickman-rho Murphy-E evaluation) and glas-gpu-opt (Opt 3A: shared-memory 32-bit qinv inverse resieving; Opt 3B: VRAM-compacted d_mr64/96/128 zero-divergence primality queues). Across RTX 5060 and live H100 SXM5 verification ($3.60 total cloud compute, zero overflows throughout), we show: (1) gpu-ropt maintains zero mismatches over 57,366 Murphy-E evaluations on RTX 5060 (max_rel_err = 1.873e-12) and 231,561 evaluations on H100 (max_rel_err = 5.258e-12), achieving 1.93x wall speedup on RTX 5060 (-t 8) and 2.18x on H100 (-t 16, 159.36s -> 73.15s); (2) under deterministic parity (sym_diff = 0 on both sm_120 and sm_90), glas-gpu-opt lifts steady throughput by +7.88% to +14.63% on RTX 5060 (contributing to a -60.0% combined RSA-768 cost reduction) and transfers positively to H100 on c210 (+5.25%, 165.23 ab/s) and official RSA-240 (+2.72%, 32.35 ab/s); (3) H100 scales RSA-768 to 49.96 ab/s (521.8 H100-days, 11.2x vs. RTX 5060) and reaches 24.64 ab/s (+18.12%) on official RSA-250 with host primality offloading (GLAS_FLT_HOST_MR=1); and (4) slot-locked chunk sweeps expose a linear 1/chunk fill law (R^2 = 0.99497) peaking at 2^28-2^30 on H100, while 8-slot H100 concurrency masks short kernel savings and exposes host synchronization overhead in Opt 3B. Combining these facts without double-counting establishes an honest Amdahl end-to-end gain of 4.6%-9.3% on consumer GPUs and 2.2%-5.2% on H100.
```

## Upload Bundle Checklist (`paper/`)
- `paper/gnfs_gpu_cross_arch.pdf` — Ready-to-upload 6-page PDF preprint
- `paper/gnfs_gpu_cross_arch.tex` + `paper/references.bib` + `paper/figures/fig1..5.pdf` — Clean LaTeX source bundle if submitting TeX directly
