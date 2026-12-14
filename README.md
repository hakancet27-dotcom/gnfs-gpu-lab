# GNFS-GPU-Lab: Cross-Architecture CUDA Optimization for GNFS (`RTX 5060 sm_120 -> Live H100 SXM5 sm_90`)

> [Interactive Technical Essay](https://hakancet27-dotcom.github.io/gnfs-gpu-lab/) · [Preprint PDF (IACR ePrint format)](https://hakancet27-dotcom.github.io/gnfs-gpu-lab/gnfs_gpu_cross_arch.pdf) · [LaTeX Source](paper/gnfs_gpu_cross_arch.tex) · [Open in Colab (`c130` Scan)](https://colab.research.google.com/github/hakancet27-dotcom/gnfs-gpu-lab/blob/main/notebooks/c130_colab_scan.ipynb) · [Türkçe README](README.tr.md)

**GNFS-GPU-Lab** investigates how much real, architecture-portable speedup can be engineered in CADO-NFS's General Number Field Sieve (GNFS) pipeline on a **single 8 GB consumer GPU (NVIDIA RTX 5060 Laptop, `sm_120`, 26 SM)** — and then tests every claim, kernel optimization, and scaling law live on a **cloud NVIDIA H100 80 GB HBM3 SXM5 (`sm_90`, 132 SM, 26 vCPU)** for **$3.60 total cloud compute**.

All optimizations leave upstream CADO-NFS and `glas-gpu` sources untouched (`commit b5ca9c4` of `cognition-research/cado-nfs-public`), running as side-by-side binaries (`gpu-ropt` and `glas-gpu-opt`) with bit-exact/deterministic parity checks and **zero overflows** across all reported runs including **RSA-768 (`c230`)**, **official RSA-240 (795-bit)**, and **official RSA-250 (829-bit)**.

![Cross-Architecture GNFS Benchmarks](docs/figures/fig2_cross_arch_sieving.png)

---

## Headline Results (RTX 5060 vs. Live H100 SXM5)

| Experiment / Workload | RTX 5060 Laptop (`sm_120`, 8 GB) | Live H100 SXM5 (`sm_90`, 80 GB) | Parity / Notes |
| :--- | :--- | :--- | :--- |
| **`gpu-ropt` (`c210`, 8-poly `-ropteffort 3`)** | `180.29s -> 93.37s` (**`1.93×`** wall, `-t 8`)<br>Stage-2: `133.24s -> 8.15s` (**`16.35×`**) | `159.36s -> 73.15s` (**`2.18×`** wall, `-t 16`) | `231,561` MurphyE evals on H100: **`0` mismatch**, `max_rel_err = 5.258e-12`; Stage-2 1D root sieve `0` score diff |
| **`gpu-ropt` (`c210`, 60s wall race, `52` cands)** | CPU **`0`** polys vs GPU **`6`** polys (`E'=3.425e-09`) | `e1` w/ `VERIFY=1`: `109.86s -> 67.20s` (`1.63×`) | Exact match (`MurphyE = 2.184e-09` / `2.214e-09`) |
| **`glas-gpu-opt` (`c195`, 6-slot, `49q`)** | `67.75 -> 75.28 ab/s` (**`+11.11%`** `opt_hmr1`) | — | Deterministic parity: `sym_diff = 0`, `cof_diff = (0,0)` |
| **`glas-gpu-opt` (`c210_best_3x`, `lpb=33/34`)** | `64.07 -> 69.12 ab/s` (**`+7.88%`** `opt_hmr1`)<br>Combined pipeline: `318.4 -> 177.85 GPU-d` (`-44.1%`) | `156.99 -> 165.23 ab/s` (**`+5.25%`**, `45q`)<br>**`81.24 H100-days`** (`2.39×` vs RTX 5060) | `sm_90` parity `89 = 89`, `sym_diff = 0`, `0 overflow` |
| **RSA-768 (`c230_best.poly`, `lpb=34/35`, `45q`)** | `1.791 -> 4.475 ab/s` (**`2.50×`** total, `-60.0%`)<br>`14,556.8 -> 5,826.5 GPU-d`; Opt 3B/3A: `+14.6%` | **`49.96 ab/s` (`521.8 H100-days`, `11.2×` vs 5060)**<br>`opt_hmr0`: `49.31 ab/s` (`-1.30%`, 8-slot saturated) | `c230_best.poly`: `E' = 2.1530e-11` (`+78.68%` vs 8-cand stock) |
| **Official `RSA-240` (795-bit, `10q`, `6 × 2^28`)** | Exceeds 8 GB VRAM budget | `31.49 -> 32.35 ab/s` (**`+2.72%`** `opt_hmr0`) | `0` overflows, `536` unique relations |
| **Official `RSA-250` (829-bit, `11q`, `6 × 2^28`)** | Exceeds 8 GB VRAM budget | `20.86 -> 24.64 ab/s` (**`+18.12%`** `stock_hmr1`)<br>`opt_hmr1`: `24.44 ab/s` (`+17.19%`); `opt_hmr0`: `-4.07%` | `HOST_MR=1` cut `filter` `0.72s -> 0.24s` (`3.0×`), wall `18.16s -> 10.59s` (`low 3q`) |
| **`1/chunk` Law & H100 Sweet Spot (`SLOTS=1`)** | `fill_s = 2.232 + 0.03318 × sweeps` (**`R² = 0.99497`**) | **`2^28` (`177.24`) / `2^30` (`178.95 ab/s`) peak**<br>`2^31` dips to `167.02 ab/s` (`pinned 0.85s` + `7%` holes) | `0` overflows from `2^22` up to `30.64 GB/slot` (`2^31`) |

---

## Core Engineering Contributions & What Scaled vs. What Didn't

1. **`gpu-ropt` (`src/gpu_ropt/`): An Unambiguous Cross-Architecture Win (`1.93×` on 5060 → `2.18×` on H100)**
   - Profiling CADO-NFS `polyselect_ropt` showed that Stage-2 & Tuning root sieving is **100% 1D** (`max_len_A = 1`, `max_len_B = 8,388,609`, fitting inside `33.8 KB` SMEM), `TUNE` consumes **87.7%** of combined time (`MurphyE` alone **33.1%**), and **98.03%** of small primes (`p <= 2000`) are unramified via `gcd(f, f') mod p`.
   - `gpu_ropt_sieve.cu` offloads the 1D root sieve (`14.98×–16.35×` Stage-2 speedup) and `gpu_ropt_murphy.cu` evaluates non-ramified primes on GPU in FP64/fast paths while routing the remaining `1.97%` ramified primes to CPU Hanrot integration (`max_rel_err = 5.258e-12` over `231,561` evals on H100). Next bottleneck: `93%` of remaining `ropt` time sits in CPU Stage-1 + Tuning.

2. **`glas-gpu-opt` Opt 3A & Opt 3B (`src/glas_opt/sieve_core_gpu_opt.cu`)**
   - **Opt 3A (`resieve_small_kernel`):** SMEM row-offset lookup (`sj[k] = x >> logI`), pre-folded `base = (nr*j0 + pad) mod q`, and exact 32-bit multiplicative inverse divisibility (`v * qinv <= (uint32_t)(M >> 32)`) instead of `div`/`mod` (`1.50×–2.53×` `resieve_s` speedup).
   - **Opt 3B (`filter_kernel` + split `filter_prime_{64,96,128}_kernel`):** Compacts composite-filtered candidates into three bit-width-separated VRAM queues (`d_mr64 < 2^63`, `d_mr96 [2^63, 2^96)`, `d_mr128 >= 2^96`, zero warp divergence) and streams only compact reject markers back over PCIe (`1.5×–2.4×` `filter_s` speedup).

3. **Honest H100 Multi-Slot Lesson (Why +14.6% Shrunk to +5.25% / -1.30%)**
   - On 1-slot consumer RTX 5060, `resieve` and `filter` reductions expose cleanly (`+7.8%` to `+14.6%`).
   - On H100 (`132 SM`) running `c210` and `RSA-240`, gains remain positive (`+5.25%` and `+2.72%`). However, on **8-slot concurrent `c230` (`7.40 GB/slot`)** and **6-slot `RSA-250`**, concurrent CUDA streams overlap short `resieve/filter` kernels behind `fill + region`, causing `Opt 3B`'s host synchronization (`d_mr_cnt` copyback) to turn `opt_hmr0` neutral/slightly negative (`-1.30%` on `c230`, `-4.07%` on `RSA-250`). Meanwhile, enabling `GLAS_FLT_HOST_MR=1` on `RSA-250` cuts device `filter` time `3.0×` (`0.72s -> 0.24s`) and lifts steady throughput by **`+18.12%`** (`20.86 -> 24.64 ab/s`).

4. **Slot-Locked `1/chunk` Scaling & H100 `2^28–2^30` Sweet Spot**
   - Locking `GLAS_GPU_SLOTS=1` isolates chunk size from concurrency: RTX 5060 `fill_s = 2.2321 + 0.03318 × sweeps` (`R² = 0.994972`) while `region_s` stays flat (`~1.98s`).
   - Live H100 testing across `2^24..2^31` (`1.42..30.64 GB/slot`) confirms **`2^28` (`177.24 ab/s`) and `2^30` (`178.95 ab/s`)** as the practical peak; pushing to single-sweep `2^31` (`30.64 GB/slot`) degrades to `167.02 ab/s` due to `pinned 0.85s` startup overhead and `7.01%` GPU scheduling holes.

---

## Honest Amdahl End-to-End Model (No Double-Counting)

Using canonical RSA-240 phase weights ($w_{\text{poly}} = 0.08$, $w_{\text{sieve}} = 0.80$, $w_{\text{la}} = 0.12$; Boudot et al., 2020), where `bwc` linear algebra remains untouched ($S_{\text{la}} = 1.00$) and `gpu-ropt` speedup is never double-counted for both runtime reduction and extra $E'$:

| Scenario | $s_{\text{opt3}}$ | $s_E$ | $T_{\text{poly}}$ | $S_{\text{sieve}}$ | $T_{\text{new}}$ | End-to-End Cost | Overall Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Stock CADO + `glas-gpu`)** | `1.00` | `1.00` | `0.0800` | `1.0000` | `1.0000` | `0.0%` | `1.000×` |
| **Conservative Model** | `1.05` | `1.01` | `0.0800` | `1.0605` | `0.9544` | **`-4.6%`** | **`1.048×`** |
| **Measured H100 (`c210`, `opt_hmr1` + `ropt`)** | `1.0525` | `1.00` | `0.0680` | `1.0525` | `0.9481` | **`-5.2%`** | **`1.055×`** |
| **Expected RTX 5060 Model** | `1.11` | `1.02` | `0.0800` | `1.1322` | `0.9066` | **`-9.3%`** | **`1.103×`** |
| **Optimistic Model (`s_reg = 1.05`)** | `1.12` | `1.04` | `0.0800` | `1.2230` | `0.8541` | **`-14.6%`** | **`1.171×`** |

*Note:* On 8-slot H100 `c230` and `RSA-250`, where `Opt 3` is neutral without device-side queuing, real end-to-end gain comes primarily from `gpu-ropt` + `HOST_MR=1` tuning (`~2.2%–4.5%`). Breaking past `~10%` on H100 requires tackling `fill_kernel` (`75–80%` of GPU time), `GPU-ECM/facul`, and CUDA `bwc` GF(2) SpMV.

---

## End-to-End RSA-120 Verification (RTX 5060 Laptop, WSL2)

Closing the loop on the consumer pipeline: the real RSA Factoring Challenge **RSA-120** was factored end-to-end by stock CPU CADO-NFS (`las`) and by the full GPU path (`polyselect-gps1` + `gpu-ropt` + `las-glas`) on the same 8 GB RTX 5060 Laptop.

| Pipeline | Wall time | Speedup |
| :--- | :--- | :--- |
| CPU (`las`, params.c120, 24 threads) | **3363 s (56 m 03 s)** | `1.00×` |
| GPU full pipeline (median of 3, byte-identical `.poly`) | **1414 s (23 m 34 s)** | **`2.38×`** |
| GPU + imported CPU polynomial (controlled) | 1303 s | isolates engine |

A controlled run forcing the CPU-selected polynomial (`tasks.polyselect.import`) decomposes the gain: **~2.46× pure sieving-engine speedup** (same polynomial, same params), **~13–14%** from the GPU-chosen polynomial. A single-WU relation diff (`q=780000-790000`) traced the ~21% yield gap to the GPU **skip tier**: primes `q<GLAS_SKIP_BOUND` (default 96) are unsieved and compensated by their *mean* log contribution, which over-tightens the bound for the smoothest (2LP) candidates — 98% of the missed relations. `GLAS_SKIP_BOUND=2` restores full las parity (**61,477 vs 61,171 relations, +18.6% rel/s** at equal speed). With the default bound, the cleaner relation pool produces a **21% smaller matrix** (525K vs 661K rows; purge −27%) that matches the `bwc` timing to the square. Run-to-run variance is **~11% peak-to-peak (±5–6% about the median)** — all raw logs, polynomials, and the methodology are archived under [`benchmarks/`](benchmarks/INDEX.md) (`rsa120/` + `c115-variance/`).

*Scope: single machine, single GPU, WSL2; cuda-MPQS figures are a different algorithm (MPQS) and excluded from the speedup claim.*

---

## Third Architecture (`NVIDIA L4 sm_89` Ada) & Conway Climb `777` Discovery (`FF`)

Extending beyond Blackwell (`sm_120`) and Hopper (`sm_90`), we tested **Ada Lovelace (`NVIDIA L4`, `sm_89`, `23,034 MiB VRAM`, `58 SMs`, `12 vCPU`, `53.0 GiB RAM`, CUDA `13.0`)**:

- **Breaking the `sm_90+` build gate:** Guarding `cooperative_groups::this_cluster()` / `cluster.sync()` / `cluster.map_shared_rank()` inside `fill_row_cluster_window` under `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` (falling back to `__syncthreads()` when `C == 1`) lets `glas-gpu`, `gps1`, and `gpu-ropt` compile cleanly on `sm_89` and execute with **`0` bucket overflows** and **`0.00%` GPU scheduling holes**.
- **Controlled `c130` `GLAS_SKIP_BOUND` verification (`q0=750,000`, `I=13`):** Stock `GLAS_SKIP_BOUND=96` yielded `96,000` rels in `3.11 s` (`30,868.2 rel/s`), while **`GLAS_SKIP_BOUND=2` yielded `117,456` rels in `3.48 s` (`33,751.7 rel/s`)** — **`+22.35%` more relations** and **`+9.34%` higher wall rate** (`21.43×` vs. 12-thread CPU `las` at `1,574.8 rel/s`).
- **End-to-end discovery (`Conway Climb 777` term 77, `c115` → FactorDB [`FF`](https://factordb.com/index.php?id=1100000004709961524)):** The full GPU pipeline (`gps1` + `gpu-ropt` + `las-glas`, `GLAS_SKIP_BOUND=2`) factored the previously unbroken 115-digit cofactor (`1100000004709961524`) in **`1189.81 s` (`19 m 50 s`)**, recovering verified `47`-digit and `68`-digit primes (`status: C -> FF` on FactorDB). Stage comparison vs. the local `24`-thread RTX 5060 (`sm_120`) confirms our host-bottleneck thesis: L4 cut GPU `ropt` (`59.42 s` vs `86.72 s`) and residual GPU sieve+poly1 (`~558.6 s` vs `~767.2 s`), while the `12 vCPU` cloud host stretched `filter + bwc + sqrt` to `570 s` vs `~192 s` locally ([`benchmarks/l4-sm89-conway777/`](benchmarks/l4-sm89-conway777/SUMMARY.md)).

---

## Fourth Architecture (`NVIDIA A100 sm_80` Ampere), Universal Fatbinary & `331#/5 - 1` (`c133`) Discovery

Extending to a fourth CUDA generation — **Ampere (`NVIDIA A100-SXM4-40GB`, `sm_80`, `40,960 MiB VRAM`, `12 vCPU`, CUDA `13.0`)** — we built a single relocatable **Universal Fatbinary** (`sm_80, sm_89, sm_90, sm_120`, `x86-64-v3`, `53.88 MiB` via [`scripts/build_universal_colab.py`](scripts/build_universal_colab.py)) verified with `cuobjdump --list-elf` across `glas-gpu`, `glas-gpu-opt`, `gpu-ropt`, `libmatmul_b64_cuda.so`, and `libbwclingenft_cuda.so`:

- **Controlled `c130` A100 benchmark (`q0=750,000`, `I=13`):** Stock `GLAS_SKIP_BOUND=96` yielded `96,000` rels in `2.03 s` (`47,290.6 rel/s`), while **`GLAS_SKIP_BOUND=2` (`glas-gpu` and `glas-gpu-opt`) yielded `117,456` rels in `2.07 s` (`56,742.0 rel/s`)** — **`+22.35%` more relations**, **`+20.0%` net `rel/s`**, `0` overflows, **`1.68×` vs. L4**, and **`36.0×` vs. 12-thread CPU `las`**.
- **End-to-end discovery (`331#/5 - 1`, `c133`, [FactorDB `1100000000001535440` `FF`](https://factordb.com/index.php?id=1100000000001535440)):** [`scripts/run_c133_a100.py`](scripts/run_c133_a100.py) (`gps1` + `gpu-ropt` + `glas-gpu-opt` `SB=2` + `qrange=40000`) factored the previously unbroken 133-digit composite (in FactorDB since before Nov 2018) in **`5,335.4 s` (`88 m 55 s`)** into verified `35`-digit and `99`-digit primes (`status: C -> FF`). `glas-gpu-opt` collected **`55,233,660` relations in `~8 m 32 s` (`9.6%` of total time)**, leaving **`52.2%` (`2,786.75 s` / `46 m 27 s`) inside 12-vCPU `bwc`** — starkly proving that GPU `bwc` (`mm_impl=cuda`) is now the primary lever past `c133` ([`benchmarks/a100-sm80-primorial331/`](benchmarks/a100-sm80-primorial331/SUMMARY.md)).

### Single-GPU `bwc-gpu` Combine Fix (`spmv_gf2.cu`) & End-to-End `401# + 25` (`c150`) Discovery

- **Upstream Single-GPU `spmv_gf2.cu` Bugfix ([`patches/spmv_gf2_single_gpu_combine.patch`](patches/spmv_gf2_single_gpu_combine.patch)):** On `SPMV_GF2_NGPU=1` (`mpi=1x1`), `spmv_gf2_gather` sets `in_place=true` so `replicas_publish()` leaves `p.nrep = 0` (`p.rep_wgen = 0`), causing `gmksol`'s `arena_dev_addmul64` check `if (!p.nrep || p.rep_wgen != p.wgen)` to abort (`rc=134`) even though downstream helpers already support `p.nrep == 0` via `copies[0]`. Changing `!p.nrep ||` to `p.nrep &&` resolved the crash across `c60` (`bwc_real = 1.79 s`), `c133` (`gkrylov` `77.49 s` vs. `~23 min` CPU, `~18×` speedup), and `c150`.
- **End-to-End `c150` (`(401# + 25) / 156470925075445`, [`1100000000004419006`](https://factordb.com/index.php?id=1100000000004419006) / [`401# + 25`](https://factordb.com/index.php?id=1000000000011262049) → `FF`):** On a single `NVIDIA A100-SXM4-80GB` (`12` vCPU, `167 GiB RAM`), [`scripts/run_c150_a100.py`](scripts/run_c150_a100.py) (`I=14`, `SB=2`, `163.4M` rels, `2.99M`-row matrix) recovered verified `30`-digit, `46`-digit, and `75`-digit primes in **`~3 h 58 m` net active compute** (`~99 min` GPU sieving, `20.4 min` filtering, **`~17.9 min` linear algebra** via GPU `gkrylov` + `lingen_b64` + patched GPU `gmksol` vs. `~5–6+ h` on 12-vCPU CPU; [`benchmarks/a100-sm80-primorial401/`](benchmarks/a100-sm80-primorial401/SUMMARY.md)).

---

## Reproducibility & Repository Layout

### Repository Structure
- `src/gpu_ropt/` — CUDA 1D root sieve & batched `alpha`/`MurphyE` sources (`gpu_ropt_sieve.{h,cu}`, `gpu_ropt_murphy.{h,cu}`, `ropt_stage2_gpu.cpp`)
- `src/glas_opt/` — Modified CUDA sieve core (`sieve_core_gpu_opt.cu` implementing Opt 3A + Opt 3B)
- `phase4_h100/` — Self-contained H100 cloud reproducibility bundle (`setup_and_build_h100.sh`, `run_phase4_h100_suite.py`, `params/`, `polys/`, `finalize_h100.py`)
- `reports/` — Raw verified JSON/CSV/TXT benchmark outputs (`phase4_h100_report.json`, `h100_gpu_stage_stats.txt`, `glas_opt3_bench.json`, `final_capstone_c230_report.json`, `gpu_ropt_bench.json`, `ropt_phase1_report.json`, `exp3_validation_and_roofline.json`, `sonnet_3checks_report.json`, `gpu_regime_bench_results.csv`, `native_vram_ladder.csv`, and `PAPER_DRAFT.md`)
- `benchmarks/` — End-to-end raw-data archive: `rsa120/`, `c115-variance/`, `l4-sm89-conway777/` (`NVIDIA L4 sm_89`, `Conway Climb 777` `FF`), `a100-sm80-primorial331/` (`NVIDIA A100 sm_80` universal fatbinary, `c130`, and `331#/5 - 1` `c133`), and `a100-sm80-primorial401/` (`spmv_gf2.cu` single-GPU fix + `401# + 25` `c150` `FF`)
- `patches/` — Upstream surgical fixes ([`spmv_gf2_single_gpu_combine.patch`](patches/spmv_gf2_single_gpu_combine.patch) for single-GPU `gmksol`)
- `notebooks/` — Google Colab reproducible runner ([`c130_colab_scan.ipynb`](notebooks/c130_colab_scan.ipynb))
- `docs/` — GitHub Pages interactive technical essay (`index.html`, `styles.css`, `figures/`)
- `paper/` — IACR ePrint / arXiv English LaTeX manuscript, BibTeX, PDF figures, and compiled `gnfs_gpu_cross_arch.pdf`
- `app/` — FastAPI + WSL2 local Research Console & Paper Reader (`python run.py` → `http://127.0.0.1:8795`)
- `scripts/` — Profiling utilities (`ropt_stage2_prof.cpp`) and figure generator (`generate_pr_figures.py`)
- `pr_kit/` — Upstream PR template (`gpu-ropt`), Show HN, Reddit, IACR ePrint submission, and launch drafts

### Build & Verify on CUDA (`sm_89` / `sm_90` / `sm_120`)

Upstream base: `cognition-research/cado-nfs-public` (`commit b5ca9c4`, `gpu-siever`).

```bash
# 1. Automated cloud/Linux H100 build + full verification suite (reads CADO tree, never alters stock files):
bash phase4_h100/bundle/setup_and_build_h100.sh -arch=sm_90
python3 phase4_h100/bundle/run_phase4_h100_suite.py --workdir /tmp/gnfs_h100_verify

# 2. Manual build of gpu-ropt (adjust -arch=sm_120 or sm_90):
nvcc -O3 -std=c++17 -arch=sm_90 -c src/gpu_ropt/gpu_ropt_sieve.cu -o gpu_ropt_sieve.o
nvcc -O3 -std=c++17 -arch=sm_90 -c src/gpu_ropt/gpu_ropt_murphy.cu -o gpu_ropt_murphy.o
# Link with ropt_stage2_gpu.cpp + CADO polyselect_ropt objects + libpolyselect_common.so + libutils.so -lcudart

# 3. Manual build of glas-gpu-opt:
nvcc -O3 -std=c++17 -arch=sm_90 --extended-lambda -c src/glas_opt/sieve_core_gpu_opt.cu -o sieve_core_gpu_opt.o
# Link with CADO glas.cpp + sieve_core_cpu.cpp + facul objects -lutils -lgmp -lpthread -fopenmp -lcudart
```

### Run the Local Research Console (Windows + WSL2)

```bash
pip install -r requirements.txt
python run.py
# Open http://127.0.0.1:8795
```

---

## Citation

```bibtex
@misc{cetin2026gnfsgpulab,
  author       = {Hakan Cetin},
  title        = {Architecture-Independent GNFS Acceleration from Consumer GPUs to H100 SXM5: 1D Root Sieving, Separated Primality Filtering, Chunk Scaling, and Honest Amdahl Bounds},
  year         = {2026},
  howpublished = {GNFS-GPU-Lab Preprint & Artifact Release}
}
```

## License

GNFS-GPU-Lab uses a multi-scope license structure ([LICENSE](LICENSE)) to combine strong copyleft protection for tools, direct upstream compatibility with CADO-NFS (`LGPL-2.1+`) for CUDA kernels, and academic protection matching our IACR ePrint submission (`CC BY-NC-ND 4.0`):

| Scope | Paths | License |
| :--- | :--- | :--- |
| **CUDA Kernels (`gpu-ropt`, `glas-gpu-opt`)** | `src/`, `phase4_h100/bundle/{polyselect,src}/` | **LGPL-2.1-or-later** ([src/LICENSE](src/LICENSE)) |
| **Dashboard, Lab Tools & Scripts** | `app/`, `scripts/`, `run.py`, `phase4_h100/*.{py,sh}` | **GPL-3.0-or-later** ([LICENSE](LICENSE)) |
| **Manuscripts, Web Essay & Figures** | `paper/`, `docs/`, `reports/PAPER_DRAFT.md` | **CC BY-NC-ND 4.0** ([paper/LICENSE](paper/LICENSE)) |

Upstream CADO-NFS / `cado-nfs-public` (`commit b5ca9c4`, `LGPL-2.1+`) files remain completely unmodified in their upstream tree under their original licenses.
