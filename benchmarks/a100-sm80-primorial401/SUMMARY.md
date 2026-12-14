# Single-GPU `bwc-gpu` Bugfix (`spmv_gf2.cu`) & End-to-End `401# + 25` (`c150`) Discovery on `NVIDIA A100-SXM4-80GB`

Completing our single-GPU `bwc-gpu` linear algebra milestone: diagnosing and fixing the single-GPU `gmksol` abort in upstream `cado-nfs-public`, verifying `c60` end-to-end and `c133` `gkrylov` (`18–19×`), and factoring the previously unbroken 150-digit cofactor `(401# + 25) / 156470925075445` (`c150`, FactorDB [`1100000000004419006`](https://factordb.com/index.php?id=1100000000004419006) → `FF`) in **~3h 58m** active compute on a single Colab Pro **NVIDIA A100-SXM4-80GB (`sm_80`, `81,920 MiB VRAM`, `12` vCPU, `167 GiB RAM`)**.

---

## 1. Upstream Single-GPU `spmv_gf2.cu` Combine Fix

- **Root Cause (`gpu-siever/src/spmv_gf2.cu:1016`, `arena_dev_addmul64`):**
  With `SPMV_GF2_NGPU=1` (`mpi=1x1`), `spmv_gf2_gather` sets `in_place = true`, keeping the live iterate on device 0 while `replicas_publish()` creates `0` external replicas (`p.nrep = 0`, `p.rep_wgen = 0`). `gmksol`'s `arena_dev_addmul64` then checked `if (!p.nrep || p.rep_wgen != p.wgen)` and aborted (`SIGABRT`, `rc=134`), even though `copies_of`, `copies_wait`, `terms`, and `copies_written` already handle `p.nrep == 0` via `copies[0]`.
- **Surgical Patch ([`patches/spmv_gf2_single_gpu_combine.patch`](../../patches/spmv_gf2_single_gpu_combine.patch)):**
  Changed `if (!p.nrep || p.rep_wgen != p.wgen)` → `if (p.nrep && p.rep_wgen != p.wgen)` and rebuilt `libmatmul_b{64,128,256}_cuda.so` (`sm_80/sm_89/sm_90/sm_120`, `36.8 s` incremental build).
- **Live Verification (`c60` + `c133`):**
  - `c60` end-to-end single-GPU smoke test: **`PASS`** (`26.01 s` total, **`bwc_real = 1.79 s`** with `mm_impl=cuda`, `gkrylov`, and patched `gmksol`).
  - `c133` real matrix (`1,305,093 rows × 1,284,213 cols`, `155.55M` nonzeros): `gkrylov` (`N=40960`) finished in **`77.49 s`** (`1.71–1.75 ms/iter`) vs. `~23 min` on 12 vCPU (**`~18×` speedup**).

---

## 2. End-to-End Factorization: `(401# + 25) / 156470925075445` (`c150`)

Using [`scripts/run_c150_a100.py`](../../scripts/run_c150_a100.py) (`params.c150`: `I=14`, `lim=28M/36M`, `lpb=31/31`, `qrange=60000`, `GLAS_SKIP_BOUND=2`, `12` vCPU, Google Drive checkpointing):

- **FactorDB Cofactor Record:** https://factordb.com/index.php?id=1100000000004419006 (`status: C -> FF`)
- **Parent Record (`401# + 25`):** https://factordb.com/index.php?id=1000000000011262049 (`5 × 6733 × 4647881333 × p30 × p46 × p75`, `CF -> FF`)
- **Target `N` (`150` digits):** `260664638168399088763641567480667035335823370915700092417344422308425477151877942156671521804389262294588600364285033787520931790019521420372989241167`
- **`p30` (`30` digits, prime):** `491854830792359387816545165799`
- **`p46` (`46` digits, prime):** `1073664447098973545697375422320238066984328739`
- **`p75` (`75` digits, prime):** `493601652716734185930675300303897198216121550205597629864262104906617630547`
- **Verification:** `p30 * p46 * p75 == N` (`true`), `401# + 25 == 5 * 6733 * 4647881333 * p30 * p46 * p75` (`true`), Miller-Rabin `all_prime: true`.

### Stage Breakdown (`Net Active Compute: ~3 h 58 m 24 s` on `A100-SXM4-80GB`)

| Stage | Backend | Duration | Notes |
| :--- | :--- | ---: | :--- |
| **`polyselect1`** | `gps1` (GPU) | `~67 min` | `02:49:41 -> 03:56:41 UTC` (`P=290k`, `nq=156,250`) |
| **`polyselect_ropt`** | **`gpu-ropt` (GPU)** | `~21 min` | `9733.39 s` worker aggregate (`Murphy_E = 6.501e-07`) |
| **`makefb` + `freerel`** | 12 vCPU | `5.91 s` + `252.79 s` | `876,388` free relations (`lim=28M/36M`) |
| **`Lattice Sieving`** (`163.4M` rels) | **`glas-gpu-opt` (`I=14`, `SB=2`)** | **`~99 min`** | Collected `163,402,213` rels (`~34–36k rel/s`) |
| **Filtering (`dup1 + dup2 + purge + merge`)** | 12 vCPU (`167 GiB RAM`) | **`20.4 min`** (`1,221.1 s`) | `2,990,722` rows, `419,522,285` entries (`140.3`/row) |
| **Linear Algebra (`bwc`)** | **Hybrid GPU `gkrylov` + `lingen_b64` + GPU `gmksol`** | **`~17.9 min`** | `gkrylov N=94208`: **~8.5 min** (`0.005 s/iter`); `lingen_b64 thr=3x4`: **`318.9 s`**; patched **`gmksol`**: **~4.1 min** (`0.005 s/iter`) |
| **`Characters` + `Square Root`** | 12 vCPU | `40.77 s` + `429.22 s` | Recovered all 3 primes (`1,051.7 s` total resumed tail) |

> **Honest engineering note (`glingen`):** Single-GPU `glingen` (`Cantor FFT`) entered a 1-thread CPU + idle-VRAM spin-loop right after reading `94,206` coefficients from `A0-64.0-94208`. Resuming cleanly from the saved `gkrylov` checkpoint with `BWC_LINGEN_PROG=lingen_b64` (`thr=3x4`, `318.9 s`) followed by our patched single-GPU `gmksol` (`0.005 s/iter`, `~4.1 min`) cut total `c150` linear algebra from **~5–6+ hours on 12-vCPU CPU** down to **~17.9 minutes** (`~18×` reduction) — keeping the entire `c150` run inside one Colab Pro session (`~3h 58m` net compute).
