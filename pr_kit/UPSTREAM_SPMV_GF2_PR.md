# Upstream Bugfix PR / Issue Draft for `cognition-research/cado-nfs-public`

**Target repository:** `cognition-research/cado-nfs-public` (`commit b5ca9c4`, `gpu-siever/`)  
**Title:** `spmv_gf2: allow single-GPU in-place mirror combine (p.nrep == 0) in arena_dev_addmul64 + env overrides for bwc-gpu`

---

## 1. Summary of Fix (`gpu-siever/src/spmv_gf2.cu:1016`)

Running single-GPU `bwc-gpu` (`SPMV_GF2_NGPU=1`, `mpi=1x1`) aborts inside `gmksol` at `arena_dev_addmul64`:

```text
spmv_gf2: the combine finds no current source replicas (0 replicas, written at generation 0 of 3)
```

### Root Cause
In `spmv_gf2_gather` (`gpu-siever/src/spmv_gf2.cu`), when running on 1 GPU (`m->devs.size() == 1`) with `asrc` already resident on `r.device`, `in_place` is `true`. `replicas_publish(m, asrc, vsrc, 0, nsrc * esz, in_place)` loops over `d = first_in_place; d < m->devs.size(); d++`, which executes **0 iterations** and leaves `p.nrep = 0` and `p.rep_wgen = 0`.

All downstream helpers in `arena_dev_addmul64` (`stale_check`, `copies_of`, `copies_wait`, `terms`, `copies_written`) already handle `p.nrep == 0` cleanly because `copies_of` prepends the primary mirror `copies[0]` on `cd->device`. However, the guard at line `1016` checked:

```cpp
if (!p.nrep || p.rep_wgen != p.wgen) {
```

which unconditionally aborted whenever `p.nrep == 0` on 1 GPU. Changing it to:

```cpp
if (p.nrep && p.rep_wgen != p.wgen) {
```

preserves replica staleness checks whenever multi-GPU source replicas exist (`p.nrep > 0`) while allowing single-GPU in-place mirror combines when `p.nrep == 0`.

Patch file: [`patches/spmv_gf2_single_gpu_combine.patch`](../patches/spmv_gf2_single_gpu_combine.patch)

---

## 2. Companion Observations (`bwc-gpu` & single-GPU `glingen`)

1. **Single-GPU `glingen` spin-loop at `L=94,208` (`c150`):**  
   On a `2,990,722`-row / `419,522,285`-entry `c150` GF(2) matrix (`NVIDIA A100-SXM4-80GB`, `mpi=1x1 thr=3x4`, `tuning_thresholds=recursive:128,ternary:6400,cantor:6400,notiming:0`), `glingen` printed:
   ```text
   Read 94206 coefficients (100.0%) in 0.2 s (613.0 MB/s)
   ```
   and then entered a `>2.5 h` spin-loop with thread 0 pinned at `99.9% CPU` (`STAT=Rl`, `wchan=0`), `9` `glingen` worker threads idle in `futex_wait_queue`, and `nvidia-smi` reporting `100% GPU`, `0% memory util`, `444 MiB` VRAM, `85.55 W` power draw with zero files written. Switching only `lingen` to host `lingen_b64` (`thr=3x4`) completed in **`318.9 s`** (`WCT`), after which patched `gmksol` resumed cleanly.
2. **Environment overrides in `gpu-siever/scripts/bwc-gpu`:**  
   Parameterizing `lingen_prog=${BWC_LINGEN_PROG:-glingen}` and `lingen_thr=${BWC_LINGEN_THR:-8x8}` avoids duplicate `lingen_thr` flags in `bwc.pl` (which fails argument validation if passed twice via `BWC_EXTRA`) and lets 8–16 vCPU single-GPU hosts tune or fall back to `lingen_b64` cleanly.

---

## 3. Live Verification on `NVIDIA A100-SXM4-80GB` (`sm_80`)

| Test / Target | Matrix / Scope | Observed Result |
| :--- | :--- | :--- |
| **`c60` end-to-end smoke test** | `mm_impl=cuda`, `gkrylov` + `lingen_b64` + patched `gmksol` | **`PASS`** (`26.01 s` total, **`bwc_real = 1.79 s`**) |
| **`c133` matrix `gkrylov`** | `1,305,093 × 1,284,213` (`155.55M` coeffs, `N=40960`) | **`77.49 s`** (`1.71–1.75 ms/iter`) vs. `~23 min` on 12 vCPU (`~18×`) |
| **`c150` (`(401# + 25)/156470925075445` → `FF`)** | `2,990,722` rows (`419.52M` coeffs), `N=45867` `gmksol` | Patched `gmksol` finished **`0.005 s/iter`** (`~4.1 min`); full `c150` factored `p30 × p46 × p75` in **`~3h 58m`** net active compute |

Full archive & logs: [`benchmarks/a100-sm80-primorial401/`](../benchmarks/a100-sm80-primorial401/SUMMARY.md)
