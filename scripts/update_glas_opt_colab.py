#@title GNFS-GPU-Lab — Fast Update Universal glas-gpu-opt (sm_80/89/90/120 + PTX) in Drive Cache
import os, pathlib, re, shutil, subprocess, sys, tarfile, time, traceback

UNI_ROOT = pathlib.Path("/content/gnfs_uni")
CADO_DIR = UNI_ROOT / "cado-nfs-gpu"
CADO_BUILD = CADO_DIR / "build" / "universal"
SIEVER = CADO_DIR / "gpu-siever"
LAB_DIR = pathlib.Path("/content/gnfs-gpu-lab")
FACUL_SRC = pathlib.Path("/tmp/cado_facul_src")
FACUL_BUILD = pathlib.Path("/tmp/cado_facul_build")
TAR_PATH = pathlib.Path("/content/gnfs_bin_universal.tar.gz")
DRIVE_CACHE_DIR = pathlib.Path("/content/drive/MyDrive/gnfs_colab_cache")
MAIN_CACHE = DRIVE_CACHE_DIR / "gnfs_bin_universal.tar.gz"

FAT_GENCODE = (
    "-gencode arch=compute_80,code=sm_80 "
    "-gencode arch=compute_89,code=sm_89 "
    "-gencode arch=compute_90,code=sm_90 "
    "-gencode arch=compute_120,code=sm_120 "
    "-gencode arch=compute_80,code=compute_80"
)
FAT_NVCC_BASE = f"-O3 -std=c++17 -t 4 {FAT_GENCODE}"
HOST_CXXFLAGS = "-O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra"
JOBS = os.cpu_count() or 4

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


def sh(cmd, cwd=None, env=None, check=True):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    proc = subprocess.Popen(
        cmd,
        shell=isinstance(cmd, str),
        cwd=cwd,
        env=merged,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    tail = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line.rstrip("\r\n"))
        if len(tail) > 40:
            tail.pop(0)
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}\n--- output tail ---\n" + "\n".join(tail[-25:]))
    return subprocess.CompletedProcess(cmd, rc)


def run_cap(cmd, env=None, cwd=None):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    r = subprocess.run(cmd, cwd=cwd, env=merged, text=True, capture_output=True)
    return r


def check_nvcc():
    nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not pathlib.Path(nvcc_bin).exists():
        raise RuntimeError("SWITCH_TO_T4: nvcc not found on CPU runtime; switch Colab runtime to T4 GPU and re-run.")
    r = run_cap([nvcc_bin, "--version"])
    if r.returncode != 0:
        raise RuntimeError(f"SWITCH_TO_T4: nvcc --version failed ({r.stderr}); switch runtime to T4 GPU.")
    m = re.search(r"release\s+(\d+)\.(\d+)", r.stdout)
    ver = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    print(f"Found {nvcc_bin}: CUDA {ver[0]}.{ver[1]}", flush=True)
    if ver < (12, 8):
        raise RuntimeError(f"SWITCH_TO_T4: CUDA {ver[0]}.{ver[1]} < 12.8 cannot target sm_120; switch runtime to T4 GPU.")


def ensure_deps():
    need = (
        shutil.which("cmake") is None
        or shutil.which("g++") is None
        or not (
            pathlib.Path("/usr/include/x86_64-linux-gnu/gmp.h").exists()
            or pathlib.Path("/usr/include/gmp.h").exists()
        )
        or not pathlib.Path("/usr/include/hwloc.h").exists()
    )
    if need:
        sh(
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
            "build-essential cmake git python3 libgmp-dev libhwloc-dev libecm-dev libmpfr-dev perl bc"
        )


def main():
    t0 = time.perf_counter()
    os.environ["PATH"] = f"/usr/local/cuda/bin:/usr/local/nvidia/bin:{os.environ['PATH']}"

    check_nvcc()

    if not pathlib.Path("/content/drive/MyDrive").exists():
        from google.colab import drive
        drive.mount("/content/drive")
    assert MAIN_CACHE.exists(), f"Missing Drive cache archive: {MAIN_CACHE}"

    if UNI_ROOT.exists():
        shutil.rmtree(UNI_ROOT)
    UNI_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {MAIN_CACHE} -> {UNI_ROOT} ...", flush=True)
    with tarfile.open(MAIN_CACHE, "r:gz") as tf:
        tf.extractall(UNI_ROOT)
    assert (CADO_BUILD / "utils" / "libutils.so").exists(), f"Missing libutils.so under {CADO_BUILD}"

    ensure_deps()

    if not (LAB_DIR / "src" / "glas_opt" / "sieve_core_gpu_opt.cu").exists():
        if LAB_DIR.exists():
            shutil.rmtree(LAB_DIR)
        sh(f"git clone --depth 1 --quiet https://github.com/hakancet27-dotcom/gnfs-gpu-lab {LAB_DIR}")
    else:
        sh(f"git -C {LAB_DIR} pull --ff-only --quiet")

    # Build only facul object files in /tmp cleanly via CADO's CMake wrapper (~20s)
    for d in (FACUL_SRC, FACUL_BUILD):
        if d.exists():
            shutil.rmtree(d)
    sh(f"git clone --quiet https://github.com/cognition-research/cado-nfs-public {FACUL_SRC}")
    sh(f"git -C {FACUL_SRC} checkout -f b5ca9c4")
    (FACUL_SRC / "local.sh").write_text(
        'ENABLE_SHARED=1\n'
        'CFLAGS="-O3 -march=x86-64-v3"\n'
        'CXXFLAGS="-O3 -std=c++20 -march=x86-64-v3"\n',
        encoding="utf-8",
    )
    sh(f"ENABLE_SHARED=1 NO_PYTHON_CHECK=1 force_build_tree={FACUL_BUILD} make -C {FACUL_SRC} cmake")
    sh(f"cmake --build {FACUL_BUILD} --target facul -j {JOBS}")
    facul_objs = sorted((FACUL_BUILD / "sieve" / "ecm" / "CMakeFiles" / "facul.dir").glob("*.o"))
    assert facul_objs, f"No facul object files built under {FACUL_BUILD}"
    facul_glob = f"{FACUL_BUILD}/sieve/ecm/CMakeFiles/facul.dir/*.o"
    print(f"Built {len(facul_objs)} facul object files", flush=True)

    # Copy updated sieve_core_gpu_opt.cu and apply cluster guard (#if __CUDA_ARCH__ >= 900)
    dst_cu = SIEVER / "src" / "sieve_core_gpu_opt.cu"
    shutil.copy2(LAB_DIR / "src" / "glas_opt" / "sieve_core_gpu_opt.cu", dst_cu)
    cu_txt = dst_cu.read_text(encoding="utf-8")
    if "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900" not in cu_txt:
        assert OLD_CLUSTER in cu_txt, f"Expected cluster block not found in {dst_cu}"
        dst_cu.write_text(cu_txt.replace(OLD_CLUSTER, NEW_CLUSTER, 1), encoding="utf-8")
        print("Applied cluster guard to sieve_core_gpu_opt.cu", flush=True)

    # Compile & link glas-gpu-opt (fatbinary sm_80/89/90/120 + compute_80 PTX)
    rpath_common = (
        f"$ORIGIN:$ORIGIN/../build/universal/utils:$ORIGIN/../build/universal/polyselect:"
        f"{CADO_BUILD}/utils:{CADO_BUILD}/polyselect:/usr/local/cuda/lib64"
    )
    obj_path = SIEVER / "sieve_core_gpu_opt.o"
    out_bin = SIEVER / "glas-gpu-opt"
    sh(
        f"nvcc {FAT_NVCC_BASE} --extended-lambda -Isrc -I{CADO_DIR} -I{CADO_DIR}/utils "
        f"-I{CADO_DIR}/sieve -I{CADO_BUILD} -c src/sieve_core_gpu_opt.cu -o sieve_core_gpu_opt.o",
        cwd=SIEVER,
    )
    sh(
        f"g++ {HOST_CXXFLAGS} -fopenmp -I{CADO_DIR} -I{CADO_DIR}/utils "
        f"-I{CADO_DIR}/utils/embedded -I{CADO_DIR}/sieve -I{CADO_BUILD} "
        f"-o glas-gpu-opt src/glas.cpp src/sieve_core_cpu.cpp sieve_core_gpu_opt.o "
        f"{facul_glob} -L{CADO_BUILD}/utils -lutils '-Wl,-rpath,{rpath_common}' "
        f"-lgmp -lpthread -lm -fopenmp -lcudart -L/usr/local/cuda/lib64",
        cwd=SIEVER,
    )
    if obj_path.exists():
        obj_path.unlink()
    out_bin.chmod(out_bin.stat().st_mode | 0o755)

    # Verify standalone ldd + cuobjdump + new symbols
    clean_env = {"PATH": os.environ["PATH"]}
    r_ldd = run_cap(["ldd", str(out_bin)], env=clean_env)
    assert r_ldd.returncode == 0 and "not found" not in r_ldd.stdout, f"ldd check failed:\n{r_ldd.stdout}\n{r_ldd.stderr}"

    r_elf = run_cap(["cuobjdump", "--list-elf", str(out_bin)])
    r_ptx = run_cap(["cuobjdump", "--list-ptx", str(out_bin)])
    assert r_elf.returncode == 0 and r_ptx.returncode == 0, "cuobjdump failed"
    sms = sorted(set(re.findall(r"sm_\d+", r_elf.stdout)))
    ptxs = sorted(set(re.findall(r"(?:compute|sm)_\d+", r_ptx.stdout)))
    for req in ("sm_80", "sm_89", "sm_90", "sm_120"):
        assert req in sms, f"Missing {req} in ELF list: {sms}"
    assert any(x in ptxs for x in ("compute_80", "sm_80")), (
        f"Missing compute_80/sm_80 in PTX list: {ptxs}\n{r_ptx.stdout}"
    )

    raw_bin = out_bin.read_bytes()
    assert b"GLAS_SIDE0_CAP_SCALE" in raw_bin and b"GLAS_GPU_CHUNK_MAX" in raw_bin, "Missing expected optimization strings in binary"

    # Repack gnfs_bin_universal.tar.gz and atomically replace Drive cache
    if TAR_PATH.exists():
        TAR_PATH.unlink()
    tar_cmd = (
        f"tar -czf {TAR_PATH} -C {UNI_ROOT} "
        "--exclude='.git' --exclude='CMakeFiles' --exclude='*.o' --exclude='*.a' "
        "--exclude='tests' --exclude='smoke' --exclude='gnfs-gpu-lab' "
        "cado-nfs-gpu"
    )
    sh(tar_cmd)
    DRIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dst = DRIVE_CACHE_DIR / (MAIN_CACHE.name + ".tmp")
    shutil.copy2(TAR_PATH, tmp_dst)
    os.replace(tmp_dst, MAIN_CACHE)

    size_mb = round(MAIN_CACHE.stat().st_size / (1024 * 1024), 2)
    wall_s = round(time.perf_counter() - t0, 1)
    print(f"GLAS_OPT_DRIVE_CACHE_UPDATED_OK | size={size_mb} MB | ELF={sms} | PTX={ptxs} | wall={wall_s}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"UPDATE_FAILED: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        raise
