# Benchmarks

Raw-data archive for the GNFS-GPU-Lab measurements. Each subdirectory holds the lightweight audit trail (`run.log`, `info.txt`, `FACTORS.txt`, selected `.poly`, `thermal.log` where available) — bulk relation/matrix files are intentionally excluded.

| Directory | Content |
|---|---|
| [`rsa120/`](rsa120/SUMMARY.md) | **End-to-end RSA-120 verification** (real RSA Factoring Challenge number): CPU baseline vs GPU full pipeline (median of 3) vs controlled same-polynomial run. 2.38× total, ~2.46× pure sieving engine, polynomial contribution isolated. |
| [`c115-variance/`](c115-variance/META.md) | Five-run variance study on the same 115-digit input: ±10–15% spread, six eliminated hypotheses (bucket overflow, ECM seed, polynomial identity, thermals, host saturation), methodology rules (median-of-3). |
| [`l4-sm89-conway777/`](l4-sm89-conway777/SUMMARY.md) | **Third architecture (`NVIDIA L4 sm_89` Ada Lovelace)** portability (`#if __CUDA_ARCH__ >= 900`), controlled `c130` `GLAS_SKIP_BOUND=96 vs 2` validation (`+22.35%` rels, `33,751.7 rel/s`, `21.43×` vs 12-thr CPU `las`), and **Conway Climb `777` term 77 (`c115`)** end-to-end discovery ([FactorDB `1100000004709961524`](https://factordb.com/index.php?id=1100000004709961524) updated `C -> FF` in `1189.81 s`). |
| [`a100-sm80-primorial331/`](a100-sm80-primorial331/SUMMARY.md) | **Fourth architecture (`NVIDIA A100-SXM4-40GB sm_80` Ampere)** + **Universal Fatbinary** (`sm_80/89/90/120`), controlled `c130` benchmark (`56,742.0 rel/s`, `+20.0%` over stock `SB=96`, `1.68×` vs L4, `36.0×` vs CPU `las`), and end-to-end **`331#/5 - 1` (`c133`)** factorization ([FactorDB `1100000000001535440`](https://factordb.com/index.php?id=1100000000001535440) updated `C -> FF`, `p35 × p99` in `5335.4 s`; `55.23M` rels sieved in `~8m32s` vs `46m27s` host `bwc`). |
| [`a100-sm80-primorial401/`](a100-sm80-primorial401/SUMMARY.md) | **Single-GPU `spmv_gf2.cu` Combine Fix + End-to-End `c150`** (`NVIDIA A100-SXM4-80GB sm_80`): fixes `p.nrep == 0` abort in single-GPU `gmksol` ([`patches/spmv_gf2_single_gpu_combine.patch`](../patches/spmv_gf2_single_gpu_combine.patch)), cuts `c133` `gkrylov` from `~23m` to `77.49 s`, and factors unbroken **`(401# + 25) / 156470925075445` (`c150`)** ([FactorDB `1100000000004419006`](https://factordb.com/index.php?id=1100000000004419006) / [`401# + 25`](https://factordb.com/index.php?id=1000000000011262049) `FF`, `p30 × p46 × p75`, `~3h 58m` net compute; `bwc` cut to `~17.9m` via `gkrylov` + `lingen_b64` + patched `gmksol`). |

Earlier stage-level benchmarks (polyselect/gpu-ropt/las microbenchmarks, RTX 5060 c150–c190 ladder, H100 phase-4) live under `reports/` and `phase4_h100/` as JSON/CSV summaries.

**Hardware context for all data below:** single laptop, NVIDIA RTX 5060 Laptop (8 GB VRAM), 24 threads, WSL2 — unless a directory says otherwise (e.g. `phase4_h100/`, `l4-sm89-conway777/`).
