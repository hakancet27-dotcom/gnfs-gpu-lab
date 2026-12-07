# CADO-NFS Mailing List Email Draft (`cado-nfs@inria.fr`)

- **To:** `cado-nfs@inria.fr`
- **From:** `Hakan Cetin <hakn.cetinn@gmail.com>`
- **Subject:** `[Release] GNFS-GPU-Lab: CUDA Stage-2 polyselect_ropt (1.93x-2.18x) & Cross-Arch las_gpu Benchmarks (sm_120 -> H100)`

---

Dear CADO-NFS developers and community,

I would like to share **GNFS-GPU-Lab**, a reproducible CUDA extension and cross-architecture benchmark study built alongside `cado-nfs` (`cognition-research/cado-nfs-public` commit `b5ca9c4`), verified cleanly from an 8 GB consumer GPU (`RTX 5060 Laptop`, `sm_120`) up to a live **NVIDIA H100 80GB HBM3 SXM5** (`sm_90`):

- **Repository:** https://github.com/hakancet27-dotcom/gnfs-gpu-lab
- **Project Essay / Figures:** https://hakancet27-dotcom.github.io/gnfs-gpu-lab/
- **Preprint PDF:** https://hakancet27-dotcom.github.io/gnfs-gpu-lab/gnfs_gpu_cross_arch.pdf (submitted to IACR ePrint under `CC BY-NC-ND 4.0`, Paper ID `xxxx/113905` pending editor assignment)
- **Upstream Tracking Issue:** https://github.com/cognition-research/cado-nfs-public/issues/1

### Summary of Contributions & Verified Results

1. **`gpu-ropt` (CUDA Stage-2 1D Root Sieving & Batched Murphy-E for `polyselect_ropt`, `LGPL-2.1-or-later`):**
   - Exact parity against CPU `polyselect_ropt`: `64` sieve blocks (`score_mismatch = 0`) on both `sm_120` and `sm_90`; `57,366` Murphy-E evaluations (`mismatch = 0`, `max_rel_err = 1.873e-12`) on `sm_120`, and `231,561` evaluations (`mismatch = 0`, `max_rel_err = 5.258e-12`) on H100 (`sm_90`).
   - On `c210` 8-poly (`true_best_0_8.polys`):
     - **RTX 5060 Laptop (`-t 8`):** `e1` `118.31s -> 63.64s` (`1.86x` wall; Stage-2 `112.49s -> 7.51s`, `14.98x`); `e3` `180.29s -> 93.37s` (`1.93x` wall; Stage-2 `133.24s -> 8.15s`, `16.35x`).
     - **H100 80GB SXM5 (`-t 16`):** `e1` (`VERIFY=1`) `109.86s -> 67.20s` (`1.63x`); `e3` `159.36s -> 73.15s` (**`2.18x` wall**).

2. **`glas-gpu-opt` (Targeted `las_gpu` Resieve & Heterogeneous MR Refactor, `LGPL-2.1-or-later`):**
   - Exact `sym_diff = 0`, `cof_diff = (0, 0)`, `0` overflow on `sm_120` (`c195_low`, `c210_rw16_low`) and `sm_90`.
   - `sm_120` (`49q` benchmarks): `c195_6slot` `+11.11%` (`75.28 ab/s`), `c210_rw16 opt_hmr0` `+7.81%` (`119.84 ab/s`), `c210_lpb33_34 opt_hmr1` `+7.88%` (`69.12 ab/s`). Combining polynomial selection + resieve/MR optimizations improved `c230` (`RSA-768`, `45q`) from `1.791 ab/s` (`14,556.8 GPU-days`) to `4.475 ab/s` (`5,826.5 GPU-days`, `-60.0%`).
   - Cross-architecture H100 `sm_90` rung checks (all `0` overflow):
     - `c210_best_3x` (`45q`): `156.99 -> 165.23 ab/s` (`+5.25%`)
     - Official `RSA-240` (`10q`, 6-slot): `31.49 -> 32.35 ab/s` (`+2.72%` with `opt_hmr0`)
     - Official `RSA-250` (`11q`, 6-slot): `20.86 -> 24.64 ab/s` (**`+18.12%`** with `stock_hmr1`, `24.44 ab/s` / `+17.19%` with `opt_hmr1`; setting `HOST_MR=1` reduced the filter stage from `0.72s` to `0.24s` and per-run wall time from `18.16s` to `10.59s`).
     - Single-slot (`GLAS_GPU_SLOTS=1`) `2^30` bucket ceiling (`18q`): **`178.95 ab/s`** peak on H100 (`2^31` drops to `167.02 ab/s` due to host pinning and `7.01%` bucket holes).

3. **Licensing Compatibility:**
   - All CADO-derived CUDA/C++ kernels (`src/gpu_ropt/*` and `src/glas_opt/*`) remain `LGPL-2.1-or-later`, matching upstream `cado-nfs`. The orchestration scripts and dashboard are `GPL-3.0-or-later`, and the preprint/docs are `CC BY-NC-ND 4.0`.

Reproducibility scripts for H100 (`phase4_h100/bundle/setup_and_build_h100.sh` and `run_phase4_h100_suite.py`) are included in the repository. Any feedback on upstreaming `gpu-ropt` or testing on additional Ada/Blackwell/Hopper cards is very welcome.

Best regards,  
Hakan Cetin  
https://github.com/hakancet27-dotcom/gnfs-gpu-lab
