#@title GNFS-GPU-Lab — Build Universal CUDA bwc-gpu Add-on (sm_80/89/90/120 + OpenMPI), Patch 1-GPU gmksol, Verify & Save to Drive
import os, pathlib, re, shutil, subprocess, sys, tarfile, time, traceback

UNI_ROOT = pathlib.Path("/content/gnfs_uni")
CADO_DIR = UNI_ROOT / "cado-nfs-gpu"
CADO_BUILD = CADO_DIR / "build" / "universal"
CADO_LA_BUILD = CADO_DIR / "build" / "universal-la"
SIEVER = CADO_DIR / "gpu-siever"
SMOKE_DIR = pathlib.Path("/content/c60_bwc_smoke")
TAR_PATH = pathlib.Path("/content/gnfs_bwc_universal.tar.gz")
DRIVE_CACHE_DIR = pathlib.Path("/content/drive/MyDrive/gnfs_colab_cache")
MAIN_CACHE = DRIVE_CACHE_DIR / "gnfs_bin_universal.tar.gz"
BWC_CACHE = DRIVE_CACHE_DIR / "gnfs_bwc_universal.tar.gz"

FAT_GENCODE = (
    "-gencode arch=compute_80,code=sm_80 "
    "-gencode arch=compute_89,code=sm_89 "
    "-gencode arch=compute_90,code=sm_90 "
    "-gencode arch=compute_120,code=sm_120 "
    "-gencode arch=compute_80,code=compute_80"
)
JOBS = os.cpu_count() or 8

os.environ["PATH"] = f"/usr/local/cuda/bin:/usr/local/nvidia/bin:{os.environ['PATH']}"
os.environ["LD_LIBRARY_PATH"] = (
    f"{CADO_LA_BUILD}/utils:{CADO_LA_BUILD}/linalg/bwc:"
    f"{CADO_BUILD}/utils:{CADO_BUILD}/polyselect:/usr/local/cuda/lib64:"
    f"{os.environ.get('LD_LIBRARY_PATH', '')}"
)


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


def run_cap(cmd, env=None, cwd=None, timeout=None):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=cwd, env=merged, text=True, capture_output=True, timeout=timeout)
    return r, round(time.perf_counter() - t0, 2)


def ensure_openmpi_and_deps():
    have_mpirun = shutil.which("mpirun") is not None
    have_mpi_h = (
        pathlib.Path("/usr/include/x86_64-linux-gnu/openmpi/mpi.h").exists()
        or pathlib.Path("/usr/include/mpi.h").exists()
    )
    have_gmp_h = (
        pathlib.Path("/usr/include/x86_64-linux-gnu/gmp.h").exists()
        or pathlib.Path("/usr/include/gmp.h").exists()
    )
    have_hwloc_h = pathlib.Path("/usr/include/hwloc.h").exists()
    if not (have_mpirun and have_mpi_h and have_gmp_h and have_hwloc_h):
        sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
           "build-essential cmake git python3 libgmp-dev libhwloc-dev libecm-dev libmpfr-dev perl bc openmpi-bin libopenmpi-dev")


def patch_sources():
    """Idempotently patch gpu-siever/Makefile, spmv_gf2.cu (1-GPU combine fix), and bwc-gpu."""
    mk_path = SIEVER / "Makefile"
    mk_txt = mk_path.read_text(encoding="utf-8")
    if "compute_120,code=sm_120" not in mk_txt:
        mk_txt = mk_txt.replace("-march=native", "-march=x86-64-v3")
        arch_pat = re.compile(r"-arch=sm_\$\(CUDA_ARCH\)|-arch=\$\(CUDA_ARCH_FLAG\)|-gencode[^\s]*\$\(CUDA_ARCH\)[^\s]*")
        assert arch_pat.search(mk_txt), f"Could not find CUDA_ARCH arch flag in {mk_path}"
        mk_txt = arch_pat.sub(f"-t 4 {FAT_GENCODE}", mk_txt)
        mk_path.write_text(mk_txt, encoding="utf-8")
        print("Patched gpu-siever/Makefile with universal fatbinary gencodes", flush=True)

    spmv_path = SIEVER / "src" / "spmv_gf2.cu"
    spmv_txt = spmv_path.read_text(encoding="utf-8")
    old_guard = "if (!p.nrep || p.rep_wgen != p.wgen) {"
    new_guard = "if (p.nrep && p.rep_wgen != p.wgen) {"
    spmv_changed = False
    if old_guard in spmv_txt:
        spmv_txt = spmv_txt.replace(old_guard, new_guard, 1)
        spmv_changed = True
        print("Patched spmv_gf2.cu: allow single-GPU in-place arena_dev_addmul64 combine (p.nrep == 0)", flush=True)
    else:
        assert new_guard in spmv_txt, f"Expected single-GPU guard pattern not found in {spmv_path}"
    if spmv_changed:
        spmv_path.write_text(spmv_txt, encoding="utf-8")

    bwc_gpu_sh = SIEVER / "scripts" / "bwc-gpu"
    bwc_txt = bwc_gpu_sh.read_text(encoding="utf-8")
    old_tail = "lingen_prog=glingen\n       lingen_thr=8x8)"
    new_tail = 'lingen_prog=${BWC_LINGEN_PROG:-glingen}\n       lingen_thr=${BWC_LINGEN_THR:-8x8})'
    if old_tail in bwc_txt:
        bwc_txt = bwc_txt.replace(old_tail, new_tail, 1)
        bwc_gpu_sh.write_text(bwc_txt, encoding="utf-8")
        print("Patched bwc-gpu: BWC_LINGEN_PROG / BWC_LINGEN_THR env overrides enabled", flush=True)
    else:
        assert "BWC_LINGEN_PROG" in bwc_txt and "BWC_LINGEN_THR" in bwc_txt, f"Unexpected lingen block in {bwc_gpu_sh}"
    bwc_gpu_sh.chmod(bwc_gpu_sh.stat().st_mode | 0o755)
    return spmv_changed


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime(n: int) -> int:
    n |= 1
    while not is_prime(n):
        n += 2
    return n


def main():
    t_all = time.perf_counter()
    force_full = os.environ.get("FORCE_FULL_REBUILD") == "1"
    repatch_matmul = "--repatch-matmul" in sys.argv or os.environ.get("FORCE_REBUILD_MATMUL") == "1"

    from google.colab import drive
    if not pathlib.Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")

    # 1. Restore existing Drive caches onto /content if VM is fresh (saves ~100s on matmul-only patch!)
    if not force_full and not (CADO_DIR / ".git").exists() and MAIN_CACHE.exists():
        UNI_ROOT.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {MAIN_CACHE} ...", flush=True)
        with tarfile.open(MAIN_CACHE, "r:gz") as tf:
            tf.extractall(UNI_ROOT)
        if BWC_CACHE.exists() and not (CADO_LA_BUILD / "linalg" / "bwc" / "gkrylov").exists():
            print(f"Extracting {BWC_CACHE} ...", flush=True)
            with tarfile.open(BWC_CACHE, "r:gz") as tf:
                tf.extractall(UNI_ROOT)
    elif not (CADO_DIR / ".git").exists():
        UNI_ROOT.mkdir(parents=True, exist_ok=True)
        sh(f"git clone --quiet https://github.com/cognition-research/cado-nfs-public {CADO_DIR}")
        sh(f"git -C {CADO_DIR} checkout -f b5ca9c4")

    already_built = (
        not force_full
        and (CADO_LA_BUILD / "linalg" / "bwc" / "gkrylov").exists()
        and (CADO_LA_BUILD / "linalg" / "bwc" / "gmksol").exists()
        and (CADO_LA_BUILD / "linalg" / "bwc" / "libbwclingenft_cuda.so").exists()
        and any((CADO_LA_BUILD / "linalg" / "bwc").glob("libmatmul_common*"))
        and any((CADO_LA_BUILD / "utils").glob("libutils*"))
    )

    ensure_openmpi_and_deps()
    spmv_changed = patch_sources()

    if already_built:
        print("Found existing universal-la build.", flush=True)
        if spmv_changed or repatch_matmul:
            print("Rebuilding ONLY matmul-cuda (fast incremental patch build) ...", flush=True)
            for stale in [SIEVER / "spmv_gf2.o", *SIEVER.glob("libmatmul_b*_cuda.so")]:
                if stale.exists():
                    stale.unlink()
            (SIEVER / "src" / "spmv_gf2.cu").touch()
            sh(f"make -j {JOBS} matmul-cuda CADO_SRC={CADO_DIR} CADO_BUILD={CADO_LA_BUILD}", cwd=SIEVER)
            sh(f"make install-matmul CADO_SRC={CADO_DIR} CADO_BUILD={CADO_LA_BUILD}", cwd=SIEVER)
    else:
        local_sh = CADO_DIR / "local.sh"
        local_sh.write_text(
            'ENABLE_SHARED=1\n'
            'CFLAGS="-O3 -march=x86-64-v3"\n'
            'CXXFLAGS="-O3 -std=c++20 -march=x86-64-v3"\n',
            encoding="utf-8",
        )
        if not (CADO_LA_BUILD / "Makefile").exists():
            sh(f"ENABLE_SHARED=1 NO_PYTHON_CHECK=1 MPI=1 force_build_tree={CADO_LA_BUILD} make -C {CADO_DIR} -j {JOBS} cmake")
        sh(f"make -C {CADO_LA_BUILD} -j {JOBS} bwc_full_gf2")
        for req_bin in ("gkrylov", "gmksol", "glingen", "bwc.pl", "prep", "dispatch", "gather", "secure", "cleanup"):
            p = CADO_LA_BUILD / "linalg" / "bwc" / req_bin
            assert p.exists(), f"Missing MPI bwc binary: {p}"
        sh("make clean", cwd=SIEVER, check=False)
        sh(f"make -j {JOBS} matmul-cuda libbwclingenft_cuda.so CADO_SRC={CADO_DIR} CADO_BUILD={CADO_LA_BUILD}", cwd=SIEVER)
        sh(f"make install-matmul install-lingenft CADO_SRC={CADO_DIR} CADO_BUILD={CADO_LA_BUILD}", cwd=SIEVER)

    build_s = round(time.perf_counter() - t_all, 1)
    print(f"\n=== UNIVERSAL BWC-GPU BUILD COMPLETE in {build_s}s ===", flush=True)

    # Verify cuobjdump ELFs across CUDA bwc plugins in universal-la
    print("\n=== CUOBJDUMP BWC VERIFICATION ===", flush=True)
    for so_name in ("libmatmul_b64_cuda.so", "libmatmul_b128_cuda.so", "libmatmul_b256_cuda.so", "libbwclingenft_cuda.so"):
        so_path = CADO_LA_BUILD / "linalg" / "bwc" / so_name
        assert so_path.exists(), f"Missing plugin: {so_path}"
        re_elf, _ = run_cap(["cuobjdump", "--list-elf", str(so_path)])
        sms = sorted(set(re.findall(r"sm_\d+", re_elf.stdout)))
        print(f"OK {so_name:26s} | size={so_path.stat().st_size/1e6:5.2f} MB | ELF={sms}", flush=True)
        for req in ("sm_80", "sm_89", "sm_90", "sm_120"):
            assert req in sms, f"{so_name} missing {req}: {sms}"

    # Package universal-la + patched bwc-gpu cleanly and save to Google Drive
    if TAR_PATH.exists():
        TAR_PATH.unlink()
    sh(
        f"tar -czf {TAR_PATH} -C {UNI_ROOT} "
        "--exclude='CMakeFiles' --exclude='*.o' --exclude='*.a' --exclude='tests' "
        "cado-nfs-gpu/build/universal-la cado-nfs-gpu/gpu-siever/scripts/bwc-gpu"
    )
    tar_mb = round(TAR_PATH.stat().st_size / (1024 * 1024), 2)
    print(f"Packaged universal bwc-gpu archive: {TAR_PATH} ({tar_mb} MiB / {round(TAR_PATH.stat().st_size / 1e6, 2)} MB dec)", flush=True)

    DRIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = DRIVE_CACHE_DIR / TAR_PATH.name
    shutil.copy2(TAR_PATH, dst)
    print(f"BWC_UNIVERSAL_CACHE_SAVED: {dst} ({round(dst.stat().st_size / (1024 * 1024), 2)} MiB / {round(dst.stat().st_size / 1e6, 2)} MB)", flush=True)

    # Live A100 single-GPU bwc-gpu smoke test (c60 semiprime: gkrylov + patched gmksol + mm_impl=cuda)
    # Note: c60 matrix has L < 2048 so BWC_LINGEN_PROG=lingen_b64 avoids 1022 sequential basecase CUDA launches;
    # for large matrices (c133+/c150, L >= 4096) glingen can be used directly.
    p0 = next_prime(35 * 10**28 + 11)
    q0 = next_prime(41 * 10**28 + 107)
    N_smoke = str(p0 * q0)
    assert len(N_smoke) == 60

    if SMOKE_DIR.exists():
        shutil.rmtree(SMOKE_DIR)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    cado_py = CADO_BUILD / "cado-nfs.py"
    assert cado_py.exists(), f"Missing {cado_py} for smoke test"

    print(f"\n=== LIVE SINGLE-GPU BWC-GPU SMOKE TEST (c60: gkrylov + patched gmksol, timeout=90s) ===", flush=True)
    smoke_env = {
        "OMPI_ALLOW_RUN_AS_ROOT": "1",
        "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
        "OMPI_MCA_plm_rsh_agent": "false",
        "BWC_LA_BUILD": str(CADO_LA_BUILD),
        "BWC_MPI": "1x1",
        "BWC_HOSTS": "localhost",
        "BWC_LINGEN_PROG": "lingen_b64",
        "BWC_LINGEN_THR": "3x4",
    }
    try:
        rc_sm, dt_sm = run_cap(
            [
                sys.executable, "-u", str(cado_py),
                N_smoke,
                f"tasks.workdir={SMOKE_DIR}",
                f"tasks.execpath={CADO_BUILD}",
                f"tasks.linalg.bwc.execpath={SIEVER}/scripts",
                "tasks.linalg.bwc.execbin=bwc-gpu",
                "slaves.hostnames=localhost",
                "slaves.nrclients=1",
                "--client-threads", str(JOBS),
                "--server-threads", str(JOBS),
            ],
            env=smoke_env,
            timeout=90,
        )
        comb = rc_sm.stdout + "\n" + rc_sm.stderr
        if rc_sm.returncode != 0:
            raise RuntimeError(f"[BWC-GPU SMOKE] FAILED (rc={rc_sm.returncode}, dt={dt_sm}s)\n" + comb[-2000:])
        got_facs = set(int(x) for x in rc_sm.stdout.strip().splitlines()[-1].split())
        assert got_facs == {p0, q0}, f"Factor mismatch: got={got_facs} expected={{p0, q0}}"
        m_bwc = re.search(r"Linear Algebra: Total cpu/real time for bwc:\s*([\d.]+)/([\d.]+)", comb)
        bwc_t = m_bwc.group(2) if m_bwc else "?"
        print(f"[BWC-GPU SMOKE] PASS | total={dt_sm}s | bwc_real={bwc_t}s | mm_impl=cuda + gkrylov + single-GPU gmksol verified!", flush=True)
    except subprocess.TimeoutExpired as exc:
        out_tail = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err_tail = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        raise RuntimeError(f"[BWC-GPU SMOKE] TIMEOUT after 90s\nSTDOUT_TAIL:\n{out_tail[-1200:]}\nSTDERR_TAIL:\n{err_tail[-1200:]}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"SCRIPT_EXCEPTION: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        raise
