# Third Architecture Validation (`NVIDIA L4 sm_89`) & FactorDB Discovery (`Conway Climb 777`, `FF`)

Porting and validating the GNFS CUDA pipeline beyond consumer Blackwell (`sm_120`) and datacenter Hopper (`sm_90`) onto **Ada Lovelace (`NVIDIA L4`, `sm_89`, `23,034 MiB VRAM`, `58 SMs`, `12 vCPU`, `53.0 GiB RAM`, CUDA `13.0`)** on Google Colab Pro.

---

## 1. Breaking the `sm_90+` Gate (`4-Line Guard` in `sieve_core_gpu.cu`)

Upstream `gpu-siever/README.md` specifies compute capability `>= 9.0` (`sm_90`/`sm_100`). Inspecting `sieve_core_gpu.cu` showed that only `fill_row_cluster_window` instantiates Hopper cluster intrinsics (`cooperative_groups::this_cluster()`, `cluster.sync()`, `cluster.map_shared_rank()`), which are unused when default `GLAS_FILL_ROW_CLUSTER=1` (`C == 1`).

Guarding those calls under `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` (falling back to `__syncthreads()` and identity pointer mapping when `< 900`) allowed **`glas-gpu`**, **`gps1`**, and **`gpu-ropt`** to compile cleanly on **`sm_89`** (`501.5 s` end-to-end build from source) and run with **`0` bucket overflows** and **`0.00%` GPU scheduling holes**.

---

## 2. Controlled `c130` Skip-Bound Validation on `sm_89` (`params.c130`, `I=13`)

Using `cado-nfs` `parameters/polynomials/c130.poly` (`lim0=6,000,000`, `lim1=7,500,000`, `q0=750,000`):

| Engine | Window (`q`) | Relations | Wall (`s`) | Throughput (`rel/s`) | Overflows | 30M-Rel Sieve Projection |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **CPU `las` (`12 vCPU`)** | `750,000..751,000` | `9,575` | `6.08` | `1,574.8` | `0` | `~317 min` |
| **`glas-gpu` (`GLAS_SKIP_BOUND=96`, stock)** | `750,000..760,000` | `96,000` | `3.11` | `30,868.2` | `0` | `~16.2 min` |
| **`glas-gpu` (`GLAS_SKIP_BOUND=2`, parity fix)** | `750,000..760,000` | **`117,456`** | `3.48` | **`33,751.7`** | **`0`** | **`~14.8 min`** |

- The RSA-120 `GLAS_SKIP_BOUND=2` yield fix generalized across both scale (`c120 -> c130`) and architecture (`sm_120 -> sm_89`): **`+22.35%` more relations**, **`+9.34%` higher net `rel/s`**, `0` overflows, and **`21.43×` vs. 12-thread CPU `las`** on this window.

---

## 3. End-to-End FactorDB Discovery: John Conway's *"Climb to a Prime"* `777` (Term 77, `c115` → `FF`)

Using the full GPU pipeline (`gps1` + `gpu-ropt` + `las-glas` with `GLAS_SKIP_BOUND=2`) on the live NVIDIA L4 runtime, we factored the previously unbroken 115-digit composite cofactor in **Conway's Climb to a Prime `777` (Base 10, term 77)**:

- **FactorDB Record:** https://factordb.com/index.php?id=1100000004709961524 (status updated **`C -> FF`**)
- **Target `N` (`115` digits):** `3368094668880119569588929119818857578712958409740172067939033485612324273184143984460597250695736366113079058467343`
- **Factor `p` (`47` digits, prime):** `85425682724876584324586740285825459725405268361`
- **Factor `q` (`68` digits, prime):** `39427190529193227503558553253405530297739538839399594561176896104663`
- **Total Wall Time:** **`1189.81 s` (`19 m 50 s`)** (`CADO elapsed: 1188.73 s`, `4338.11 s` CPU time)

---

## 4. Stage-by-Stage Architecture Comparison: RTX 5060 (`sm_120`, 24 thr) vs. NVIDIA L4 (`sm_89`, 12 vCPU) on `c115`

*(Scope note: `benchmarks/c115-variance/gpu-run2` used a different 115-digit semiprime with stock `GLAS_SKIP_BOUND=96`, whereas L4 factored `Conway Climb 777` with `GLAS_SKIP_BOUND=2`. Even with different inputs, the GPU-vs-host split confirms our Amdahl bottleneck model on a third architecture.)*

| Stage (`c115`) | RTX 5060 Laptop (`sm_120`, 26 SM, 24 thr CPU) | Colab NVIDIA L4 (`sm_89`, 58 SM, 12 vCPU) | Architectural Takeaway |
| :--- | :---: | :---: | :--- |
| **`gpu-ropt` (Stage-2)** | `86.72 s` (`ropt 84.97 s`) | **`59.42 s`** (`ropt 58.32 s`) | L4 `31.5%` faster |
| **Residual GPU Sieve + Stage-1** *(Total − Filter/LA/Sqrt/Ropt)* | `~767.2 s` *(sieve window `729 s`)* | **`~558.6 s`** | L4 GPU stages `~27%` faster (`58` vs. `26` SMs; both share `100 KB SMEM/SM` so `region_kernel` remains `1 blk/SM`) |
| **Filtering (`dup1 + dup2 + purge + merge`)** | **`54.86 s`** (`10.39 + 31.87 + 8.49 + 4.11`) | `115.09 s` (`16.03 + 69.56 + 20.93 + 8.57`) | Cloud `12 vCPU` is `2.10×` slower |
| **Linear Algebra (`bwc`, CPU)** | **`129.11 s`** (`Krylov 12.5k`) | `352.14 s` (`Krylov 17.5k`) | `12 vCPU` + denser `SKIP_BOUND=2` matrix (`2.73×` longer) |
| **Sqrt + Characters** | **`7.89 s`** (`sqrt`, `chars 1.43 s`; `run1` `20.30 s`) | `103.09 s` (`sqrt 97.49 s`, `chars 5.60 s`) | Sharp cloud vCPU tail bottleneck |
| **End-to-End Total** | **`1051.94 s` (`17 m 32 s`)** | `1188.73 s` (`19 m 49 s`) | GPU speedup (`~209 s`) eaten by host-CPU tail (`+378 s` on `filter+bwc+sqrt`) |

**Key takeaway:** On `NVIDIA L4` (`100 KB SMEM/SM`, `23 GB VRAM`), `gpu-ropt` and `las-glas` scale cleanly with SM count (`58` vs. `26` SMs), while keeping `bwc` on a `12 vCPU` host shifts `~48%` of total `c115` runtime (`570 s / 1189 s`) into host filtering, `bwc`, and `sqrt`. Attaching `bwc-gpu` (`mm_impl=cuda`) is the primary lever for cloud L4 runs past `c120`.
