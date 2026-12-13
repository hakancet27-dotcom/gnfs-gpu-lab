#@title GNFS-GPU-Lab — Build Universal Fatbinary (sm_80/89/90/120 + PTX), Verify & A100 c130 Smoke Benchmark
import os, pathlib, re, shutil, subprocess, sys, time

t_all = time.perf_counter()

WORK = pathlib.Path("/content/gnfs_uni")
CADO_DIR = WORK / "cado-nfs-gpu"
LAB_DIR = WORK / "gnfs-gpu-lab"
CADO_BUILD = CADO_DIR / "build" / "universal"
SIEVER = CADO_DIR / "gpu-siever"
SMOKE_DIR = WORK / "smoke"
TAR_PATH = pathlib.Path("/content/gnfs_bin_universal.tar.gz")
DRIVE_CACHE_DIR = pathlib.Path("/content/drive/MyDrive/gnfs_colab_cache")

os.environ["PATH"] = f"/usr/local/cuda/bin:/usr/local/nvidia/bin:{os.environ['PATH']}"
os.environ["LD_LIBRARY_PATH"] = f"{CADO_BUILD}/utils:{CADO_BUILD}/polyselect:/usr/local/cuda/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"

JOBS = os.cpu_count() or 8
FAT_GENCODE = (
    "-gencode arch=compute_80,code=sm_80 "
    "-gencode arch=compute_89,code=sm_89 "
    "-gencode arch=compute_90,code=sm_90 "
    "-gencode arch=compute_120,code=sm_120 "
    "-gencode arch=compute_80,code=compute_80"
)
FAT_NVCC_BASE = f"-O3 -std=c++17 -t 4 {FAT_GENCODE}"
HOST_CXXFLAGS = "-O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra"

def sh(cmd, cwd=None, env=None, check=True):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd, env=merged_env, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed (rc={r.returncode}): {cmd}")
    return r

def run_cap(cmd, env=None, cwd=None):
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=cwd, env=merged_env, text=True, capture_output=True)
    return r, round(time.perf_counter() - t0, 2)

# 1. System dependencies
sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
   "build-essential cmake git python3 libgmp-dev libhwloc-dev libecm-dev libmpfr-dev python3-flask perl bc")

# 2. Clone repos
WORK.mkdir(parents=True, exist_ok=True)
SMOKE_DIR.mkdir(parents=True, exist_ok=True)

if not (CADO_DIR / ".git").exists():
    sh(f"git clone --quiet https://github.com/cognition-research/cado-nfs-public {CADO_DIR}")
sh(f"git -C {CADO_DIR} checkout -f b5ca9c4")

if not (LAB_DIR / ".git").exists():
    sh(f"git clone --depth 1 --quiet https://github.com/hakancet27-dotcom/gnfs-gpu-lab {LAB_DIR}")
else:
    sh(f"git -C {LAB_DIR} pull --ff-only --quiet")

# 3. Copy gpu-ropt and glas-gpu-opt sources
for f in (LAB_DIR / "src" / "gpu_ropt").iterdir():
    if f.is_file():
        shutil.copy2(f, SIEVER / "polyselect" / f.name)
shutil.copy2(LAB_DIR / "src" / "glas_opt" / "sieve_core_gpu_opt.cu", SIEVER / "src" / "sieve_core_gpu_opt.cu")

# 4. Apply cluster guard (#if __CUDA_ARCH__ >= 900) to both sieve_core_gpu.cu and sieve_core_gpu_opt.cu
OLD_CLUSTER = """        auto const cluster = cooperative_groups::this_cluster();
        auto sync = [&] {
            if constexpr (C == 1) __syncthreads();
            else cluster.sync();
        };
        auto map = [&](uint32_t * p, uint32_t rank) {
            if constexpr (C == 1) return p;
            else return cluster.map_shared_rank(p, rank);
        };"""

NEW_CLUSTER = """#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        auto const cluster = cooperative_groups::this_cluster();
        auto sync = [&] {
            if constexpr (C == 1) __syncthreads();
            else cluster.sync();
        };
        auto map = [&](uint32_t * p, uint32_t rank) {
            if constexpr (C == 1) return p;
            else return cluster.map_shared_rank(p, rank);
        };
#else
        auto sync = [&] { __syncthreads(); };
        auto map = [&](uint32_t * p, uint32_t) { return p; };
#endif"""

for cu_name in ("sieve_core_gpu.cu", "sieve_core_gpu_opt.cu"):
    p = SIEVER / "src" / cu_name
    txt = p.read_text(encoding="utf-8")
    if "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900" not in txt:
        assert OLD_CLUSTER in txt, f"Expected cluster block not found in {cu_name}"
        p.write_text(txt.replace(OLD_CLUSTER, NEW_CLUSTER, 1), encoding="utf-8")
        print(f"Patched cluster guard in {cu_name}")

# 5. Patch gpu-siever/Makefile for Universal Fatbinary + x86-64-v3 CPU portability
mk_path = SIEVER / "Makefile"
mk_txt = mk_path.read_text(encoding="utf-8")
mk_txt = mk_txt.replace("-march=native", "-march=x86-64-v3")
arch_pat = re.compile(r"-arch=sm_\$\(CUDA_ARCH\)|-arch=\$\(CUDA_ARCH_FLAG\)|-gencode[^\s]*\$\(CUDA_ARCH\)[^\s]*")
assert arch_pat.search(mk_txt), f"Could not find CUDA_ARCH arch flag in {mk_path}"
mk_txt = arch_pat.sub(f"-t 4 {FAT_GENCODE}", mk_txt)
mk_path.write_text(mk_txt, encoding="utf-8")
print("Patched gpu-siever/Makefile with universal fatbinary gencode + -t 4 + -march=x86-64-v3")

# 6. Write local.sh for full shared CADO-NFS build (portable x86-64-v3) & build unified tree
local_sh = CADO_DIR / "local.sh"
local_sh.write_text(
    'ENABLE_SHARED=1\n'
    'CFLAGS="-O3 -march=x86-64-v3"\n'
    'CXXFLAGS="-O3 -std=c++20 -march=x86-64-v3"\n',
    encoding="utf-8",
)
sh(f"ENABLE_SHARED=1 NO_PYTHON_CHECK=1 force_build_tree={CADO_BUILD} make -C {CADO_DIR} -j {JOBS}")

# 7. Build Makefile GPU targets + install CUDA bwc plugins into CADO_BUILD/linalg/bwc/
sh(f"make clean", cwd=SIEVER, check=False)
sh(f"make -j {JOBS} glas-gpu gps1 eprime matmul-cuda libbwclingenft_cuda.so CADO_SRC={CADO_DIR} CADO_BUILD={CADO_BUILD}", cwd=SIEVER)
sh(f"make install-matmul install-lingenft CADO_SRC={CADO_DIR} CADO_BUILD={CADO_BUILD}", cwd=SIEVER)

# 8. Build glas-gpu-opt (fatbinary)
rpath_common = f"$ORIGIN:$ORIGIN/../build/universal/utils:$ORIGIN/../build/universal/polyselect:{CADO_BUILD}/utils:{CADO_BUILD}/polyselect:/usr/local/cuda/lib64"
sh(
    f"nvcc {FAT_NVCC_BASE} --extended-lambda -Isrc -I{CADO_DIR} -I{CADO_DIR}/utils -I{CADO_DIR}/sieve -I{CADO_BUILD} "
    f"-c src/sieve_core_gpu_opt.cu -o sieve_core_gpu_opt.o",
    cwd=SIEVER,
)
sh(
    f"g++ {HOST_CXXFLAGS} -fopenmp -I{CADO_DIR} -I{CADO_DIR}/utils -I{CADO_DIR}/utils/embedded -I{CADO_DIR}/sieve -I{CADO_BUILD} "
    f"-o glas-gpu-opt src/glas.cpp src/sieve_core_cpu.cpp sieve_core_gpu_opt.o "
    f"{CADO_BUILD}/sieve/ecm/CMakeFiles/facul.dir/*.o "
    f"-L{CADO_BUILD}/utils -lutils '-Wl,-rpath,{rpath_common}' "
    f"-lgmp -lpthread -lm -fopenmp -lcudart -L/usr/local/cuda/lib64",
    cwd=SIEVER,
)

# 9. Build gpu-ropt (fatbinary)
ropt_dir = CADO_BUILD / "polyselect" / "CMakeFiles" / "polyselect_ropt.dir"
ropt_objs = " ".join(str(p) for p in sorted(ropt_dir.glob("*.o")) if p.name != "ropt_stage2.cpp.o")
libpoly = CADO_BUILD / "polyselect" / ("libpolyselect_common.so" if (CADO_BUILD / "polyselect" / "libpolyselect_common.so").exists() else "libpolyselect_common.a")
libutils = CADO_BUILD / "utils" / ("libutils.so" if (CADO_BUILD / "utils" / "libutils.so").exists() else "libutils.a")

sh(f"nvcc {FAT_NVCC_BASE} -Ipolyselect -c polyselect/gpu_ropt_sieve.cu -o gpu_ropt_sieve.o", cwd=SIEVER)
sh(f"nvcc {FAT_NVCC_BASE} -Ipolyselect -c polyselect/gpu_ropt_murphy.cu -o gpu_ropt_murphy.o", cwd=SIEVER)
sh(
    f"g++ -O3 -std=c++20 -march=x86-64-v3 -fopenmp "
    f"-I{CADO_DIR} -I{CADO_DIR}/polyselect -I{CADO_DIR}/utils -I{CADO_DIR}/utils/embedded -I{CADO_BUILD} -I{SIEVER}/polyselect -I/usr/local/cuda/include "
    f"-c polyselect/ropt_stage2_gpu.cpp -o ropt_stage2_gpu.o",
    cwd=SIEVER,
)
sh(
    f"g++ -O3 -std=c++20 -march=x86-64-v3 -fopenmp -export-dynamic "
    f"{ropt_objs} ropt_stage2_gpu.o gpu_ropt_sieve.o gpu_ropt_murphy.o -o gpu-ropt "
    f"'-Wl,-rpath,{rpath_common}' {libpoly} {libutils} -lpthread -lgmp -lm -lhwloc -lcudart -L/usr/local/cuda/lib64",
    cwd=SIEVER,
)

build_s = round(time.perf_counter() - t_all, 1)
print(f"\n=== UNIVERSAL FATBINARY BUILD COMPLETE in {build_s}s ===", flush=True)

# 10. Verify cuobjdump ELF + PTX across binaries and CUDA bwc plugin
print("\n=== CUOBJDUMP VERIFICATION ===", flush=True)
check_bins = [
    SIEVER / "glas-gpu",
    SIEVER / "glas-gpu-opt",
    SIEVER / "gpu-ropt",
    CADO_BUILD / "linalg" / "bwc" / "libmatmul_b64_cuda.so",
    CADO_BUILD / "linalg" / "bwc" / "libbwclingenft_cuda.so",
]
for b in check_bins:
    assert b.exists(), f"Missing artifact: {b}"
    re_elf, _ = run_cap(["cuobjdump", "--list-elf", str(b)])
    re_ptx, _ = run_cap(["cuobjdump", "--list-ptx", str(b)])
    sms = sorted(set(re.findall(r"sm_\d+", re_elf.stdout)))
    ptxs = sorted(set(re.findall(r"compute_\d+", re_ptx.stdout)))
    print(f"OK {b.name:26s} | size={b.stat().st_size/1e6:5.2f} MB | ELF={sms} | PTX={ptxs}", flush=True)
    for req in ("sm_80", "sm_89", "sm_90", "sm_120"):
        assert req in sms, f"{b.name} missing {req} in ELF list: {sms}"

# 11. A100 (sm_80) c130 Smoke Benchmark (~15s)
print("\n=== A100 (sm_80) c130 SMOKE BENCHMARK (q=750000..760000, I=13) ===", flush=True)
c130_poly = CADO_DIR / "parameters" / "polynomials" / "c130.poly"
assert c130_poly.exists(), f"Missing {c130_poly}"
fb1 = SMOKE_DIR / "c130.roots1.gz"
r_fb, t_fb = run_cap([str(CADO_BUILD / "sieve" / "makefb"), "-poly", str(c130_poly), "-lim", "7500000", "-side", "1", "-t", str(JOBS), "-out", str(fb1)])
assert r_fb.returncode == 0, f"makefb failed: {r_fb.stderr[-500:]}"
print(f"[makefb] c130 lim1=7.5M -> {fb1.stat().st_size/1e6:.2f} MB in {t_fb}s", flush=True)

def parse_sieve(out_file: pathlib.Path, err_text: str):
    txt = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    comb = txt + "\n" + err_text
    rels = sum(1 for ln in txt.splitlines() if ln and not ln.startswith("#"))
    m_tot = re.search(r"#\s*Total\s+(\d+)\s+(?:unique relations|reports).*?(?:\(|in\s+)([\d.]+)", comb)
    m_ph = re.search(r"#\s*Phases:\s*wall\s+([\d.]+)s,\s*startup\s+([\d.]+)s,\s*steady\s+([\d.]+)s,\s*tail\s+([\d.]+)s,\s*gpu\s+([\d.]+)s", comb)
    m_ov = re.search(r"(\d+)\s+bucket overflows?", comb)
    m_span = re.search(r"gpu_chunk_span[=:\s]+([\d.]+)s?", comb)
    m_holes = re.search(r"holes[=:\s]+([\d.]+)%", comb)
    wall = float(m_ph.group(1)) if m_ph else (float(m_tot.group(2)) if m_tot else None)
    ov = int(m_ov.group(1)) if m_ov else 0
    return {
        "rels": rels,
        "wall_s": wall,
        "overflows": ov,
        "gpu_s": float(m_ph.group(5)) if m_ph else (float(m_span.group(1)) if m_span else None),
        "holes_pct": float(m_holes.group(1)) if m_holes else None,
    }

smoke_results = []
for label, exe_name, sb in [
    ("glas-gpu SB=96", "glas-gpu", "96"),
    ("glas-gpu SB=2", "glas-gpu", "2"),
    ("glas-gpu-opt SB=2", "glas-gpu-opt", "2"),
]:
    out_f = SMOKE_DIR / f"{label.replace(' ', '_').replace('=', '')}.rels"
    rg, tg = run_cap(
        [
            str(SIEVER / exe_name), "-gpu", "-stats-stderr",
            "-poly", str(c130_poly), "-fb1", str(fb1),
            "-q0", "750000", "-q1", "760000", "-I", "13", "-sqside", "1", "-t", str(JOBS),
            "-lim0", "6000000", "-lim1", "7500000", "-lpb0", "28", "-lpb1", "29",
            "-mfb0", "54", "-mfb1", "57", "-lambda0", "1.93", "-lambda1", "1.96",
            "-ncurves0", "11", "-ncurves1", "13", "-out", str(out_f),
        ],
        {"GLAS_GPU_STATS": "1", "GLAS_SKIP_BOUND": sb},
    )
    assert rg.returncode == 0, f"{label} failed (rc={rg.returncode}): {rg.stderr[-500:]}"
    st = parse_sieve(out_f, rg.stderr)
    wall_s = st["wall_s"] or tg
    rate = round(st["rels"] / wall_s, 1)
    est30m = round((30_000_000 / rate) / 60.0, 1)
    smoke_results.append((label, st["rels"], wall_s, rate, st["overflows"], est30m))
    print(f"[A100 c130 SMOKE] {label:18s} | rels={st['rels']:6d} | wall={wall_s:5.2f}s | rate={rate:8.1f} rel/s | ov={st['overflows']} | est30M={est30m:4.1f} min", flush=True)

# 12. Package Universal Archive cleanly (excluding .git, CMakeFiles, *.o, *.a, tests, gf2x-build, smoke)
if TAR_PATH.exists():
    TAR_PATH.unlink()
tar_cmd = (
    f"tar -czf {TAR_PATH} -C {WORK} "
    "--exclude='.git' --exclude='CMakeFiles' --exclude='*.o' --exclude='*.a' "
    "--exclude='tests' --exclude='smoke' --exclude='gnfs-gpu-lab' "
    "cado-nfs-gpu"
)
sh(tar_cmd)
tar_mb = round(TAR_PATH.stat().st_size / (1024 * 1024), 2)
print(f"Packaged local universal archive: {TAR_PATH} ({tar_mb} MB)", flush=True)

# 13. Mount Google Drive and save universal cache
from google.colab import drive
if not pathlib.Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")
DRIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
dst = DRIVE_CACHE_DIR / TAR_PATH.name
shutil.copy2(TAR_PATH, dst)
dst_mb = round(dst.stat().st_size / (1024 * 1024), 2)
print(f"UNIVERSAL_CACHE_SAVED: {dst} ({dst_mb} MB)", flush=True)
