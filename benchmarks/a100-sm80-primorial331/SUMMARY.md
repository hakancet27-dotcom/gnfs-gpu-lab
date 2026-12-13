# Fourth Architecture Validation (`NVIDIA A100 sm_80`), Universal Fatbinary & `331#/5 - 1` (`c133`) Discovery

Porting and validating the full GNFS CUDA pipeline onto a fourth NVIDIA architecture — **Ampere Datacenter (`NVIDIA A100-SXM4-40GB`, `sm_80`, `40,960 MiB VRAM`, `12` vCPU, `83.5 GiB RAM`, CUDA `13.0`)** — packaged into a single relocatable **Universal Fatbinary** covering `sm_80`, `sm_89`, `sm_90`, and `sm_120`.

---

## 1. Universal Fatbinary Build (`sm_80 / sm_89 / sm_90 / sm_120` + `x86-64-v3`)

Using [`scripts/build_universal_colab.py`](../../scripts/build_universal_colab.py) (`1015.5 s` single build, `53.88 MiB` / `56.5 MB` compressed archive):
- Applies `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` cluster guards cleanly to both `sieve_core_gpu.cu` and `src/glas_opt/sieve_core_gpu_opt.cu`.
- Compiles host binaries with `-march=x86-64-v3` and `ENABLE_SHARED=1` (`libutils.so`, `libpolyselect_common.so`, CUDA `bwc` plugins).
- Verified via `cuobjdump --list-elf` across all core artifacts (`sm_80`, `sm_89`, `sm_90`, `sm_120`):
  - `glas-gpu` (`17.53 MB`), `glas-gpu-opt` (`13.67 MB`), `gpu-ropt` (`0.86 MB`), `gps1`, `eprime`
  - `libmatmul_b64_cuda.so` (`3.02 MB`), `libbwclingenft_cuda.so` (`2.35 MB`)

---

## 2. Controlled `c130` Smoke Benchmark on `A100-SXM4-40GB` (`params.c130`, `I=13`)

Window: `q = 750,000..760,000` on `parameters/polynomials/c130.poly` (`lim0=6,000,000`, `lim1=7,500,000`):

| Engine | `GLAS_SKIP_BOUND` | Relations | Wall (`s`) | Throughput (`rel/s`) | Overflows | 30M-Rel Sieve Projection |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **`glas-gpu` (stock)** | `96` | `96,000` | `2.03` | `47,290.6` | `0` | `~10.6 min` |
| **`glas-gpu` (parity fix)** | `2` | **`117,456`** | `2.07` | **`56,742.0`** | `0` | **`~8.8 min`** |
| **`glas-gpu-opt` (Opt 3A+3B)** | `2` | **`117,456`** | `2.07` | **`56,742.0`** | `0` | **`~8.8 min`** |

- **`+22.35%` more relations** and **`+20.0%` higher net `rel/s`** (`56,742.0` vs. `47,290.6`), **`1.68×` faster** than L4 `sm_89` (`33,751.7 rel/s`) and **`36.0×` faster** than 12-thread CPU `las` (`1,574.8 rel/s`).

---

## 3. End-to-End Factorization: `331#/5 - 1` (`c133`, FactorDB `1100000000001535440`)

Using [`scripts/run_c133_a100.py`](../../scripts/run_c133_a100.py) (`gps1` + `gpu-ropt` + `glas-gpu-opt` with `GLAS_SKIP_BOUND=2`, `qrange=40000`, `adjust_strategy=0`, `12` vCPU `params.c135` preset):

- **FactorDB Record:** https://factordb.com/index.php?id=1100000000001535440 (status updated **`C -> FF`** under `hakancetin`, created before Nov 2018)
- **Target `N` (`133` digits):** `1281723795614394493421808338595475589472283821952237521038240911821033818884509381256217913593131660328018583686649613506827278448933`
- **`p35` (`35` digits, prime):** `10708329571971815925518854399963423`
- **`p99` (`99` digits, prime):** `119694092995531493962291690856244802596727746404613577620796706140002173864924990689946495102253371`
- **Verification:** Exact product (`p35 * p99 == N`) and deterministic/Miller-Rabin primality verified (`product_match: true`, `all_prime: true`).

### Stage Breakdown (`Total: 5,335.4 s` CADO elapsed / `5,336.76 s` wall / `27,877.8 s` CPU)

| Stage | Backend | Duration | Share of Total | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **`polyselect1`** | `gps1` (GPU) | `14 m 18 s` | `16.1%` | Completed `ad` scan up to `90,000` |
| **`polyselect_ropt`** | **`gpu-ropt` (GPU)** | `499.1 s` (`8 m 19 s`) | `9.4%` | `Rootsieve: 497.64 s`; best `Murphy_E = 2.176e-06` |
| **`makefb` + `freerel`** | 12 vCPU | `1.83 s` + `125.65 s` | `2.4%` | `234,833` free relations |
| **`Lattice Sieving`** (`55.23M` rels) | **`glas-gpu-opt` (`SB=2`, `qrange=40k`)** | `~8 m 32 s` (`~512 s`) | **`9.6%`** | Effective `~108k rel/s`; collected `55,233,660` rels |
| **Filtering (`dup1 + dup2 + purge + merge`)** | 12 vCPU | `432.09 s` (`7 m 12 s`) | `8.1%` | `95.35 s + 230.38 s + 74.20 s + 32.16 s` |
| **Linear Algebra (`bwc`)** | 12 vCPU (CPU default) | **`2,786.75 s`** (`46 m 27 s`) | **`52.2%`** | `krylov N=42000` (`0.033 s/iter`), `lingen`, `mksol N=20067` |
| **`Characters` + `Square Root`** | 12 vCPU | `15.65 s` + `104.77 s` | `2.3%` | Recovered `p35 × p99` |

**Key architectural takeaway:** On A100 (`sm_80`), GPU sieving collected **55.2 million relations in ~8.5 minutes (`9.6%` of runtime)**, confirming that GNFS sieving is no longer the primary wall-time bottleneck at `c133`; **52.2%** of the entire run (`46 m 27 s`) sat inside host-CPU `bwc`. Enabling CUDA `bwc` (`mm_impl=cuda`, `lingen_ft_impl=cuda`) is the single highest-leverage next step for `c135–c150+`.
