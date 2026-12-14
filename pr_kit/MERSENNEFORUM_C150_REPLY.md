# MersenneForum Reply #4 Draft (Thread #1133412)

**Target URL:** https://www.mersenneforum.org/node/1133412?p=1133912#post1133912  
**Tone:** Grounded engineering follow-up — exact bugfix, controlled timings, zero hype.

---

### Draft Post

Following up on the A100 `c133` post (`52.2%` of total runtime spent in 12-vCPU `bwc`):

We fixed a single-GPU bug in `cognition-research/cado-nfs-public`'s `bwc-gpu` backend (`gpu-siever/src/spmv_gf2.cu:1016`, `arena_dev_addmul64`) and ran a 150-digit FactorDB target end-to-end on a single Colab Pro **NVIDIA A100-SXM4-80GB (`12` vCPU, `167 GiB RAM`)**.

#### 1. Single-GPU `spmv_gf2.cu` Combine Bugfix
When running `bwc-gpu` on 1 GPU (`SPMV_GF2_NGPU=1`, `mpi=1x1`), `spmv_gf2_gather` sets `in_place = true` when the source vector already lives on device 0, so `replicas_publish()` leaves `p.nrep = 0` (`p.rep_wgen = 0`). In `gmksol`, `arena_dev_addmul64` aborted on `if (!p.nrep || p.rep_wgen != p.wgen)` even though `copies_of` and the rest of the combine path already handle `p.nrep == 0` via the primary mirror (`copies[0]`).

Changing line 1016 to `if (p.nrep && p.rep_wgen != p.wgen)` preserves multi-GPU staleness checks while enabling single-GPU `gmksol`:
- **`c133` matrix (`1.305M` rows, `155.55M` nonzeros) `gkrylov` (`N=40960`):** **`77.49 s`** (`1.71–1.75 ms/iter`) vs. `~23 min` on 12 vCPU (`~18×`).
- **`c60` single-GPU `bwc-gpu` end-to-end smoke check:** `bwc_real = 1.79 s` (`mm_impl=cuda`, `gkrylov` + patched `gmksol`).

*(One caveat we ran into on single GPU: `glingen` (`GPU Cantor FFT`) entered a 1-thread `99.9% CPU` / `0% VRAM` spin-loop after reading `94,206` coefficients on the `c150` matrix, whereas `lingen_b64` `thr=3x4` completed cleanly in `318.9 s`, after which patched `gmksol` ran on A100 at `0.005 s/iter`.)*

#### 2. End-to-End `c150` Result: `(401# + 25) / 156470925075445` → `FF`
- **FactorDB:** [1100000000004419006](https://factordb.com/index.php?id=1100000000004419006) (`150` digits, `C -> FF`) · Parent [`401# + 25`](https://factordb.com/index.php?id=1000000000011262049) (`164` digits, `CF -> FF`)
- **Recovered Primes (`p30 × p46 × p75`):**
  - `491854830792359387816545165799` (`30` digits)
  - `1073664447098973545697375422320238066984328739` (`46` digits)
  - `493601652716734185930675300303897198216121550205597629864262104906617630547` (`75` digits)
- **Active Compute Breakdown (`~3h 58m` net active time on 1× A100-80GB + 12 vCPU, excluding the `glingen` stall):**
  - `polyselect1` (`gps1`): `~67 min`
  - `polyselect_ropt` (`gpu-ropt`): `~21 min` (`Murphy_E = 6.501e-07`)
  - `makefb` + `freerel`: `4.3 min` (`876,388` free rels)
  - `Lattice Sieving` (`glas-gpu-opt`, `I=14`, `GLAS_SKIP_BOUND=2`, `qrange=60000`): `~99 min` (`163,402,213` rels, `~34–36k rel/s`)
  - `Filtering` (`dup1 + dup2 + purge + merge`): `20.4 min` (`2,990,722` rows, `419.52M` entries)
  - `Linear Algebra` (`bwc`): **`~17.9 min`** total (`gkrylov N=94208`: ~8.5 min at `0.005 s/iter`, `lingen_b64 thr=3x4`: `318.9 s`, patched `gmksol N=45867`: ~4.1 min at `0.005 s/iter`)
  - `Characters` + `Square Root`: `40.8 s + 429.2 s` (`~7.8 min`)

Patch, universal build scripts (`sm_80/sm_89/sm_90/sm_120`), and benchmark archive:  
https://github.com/hakancet27-dotcom/gnfs-gpu-lab/tree/main/benchmarks/a100-sm80-primorial401
