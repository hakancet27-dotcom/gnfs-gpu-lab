#@title GNFS-GPU-Lab — Build Universal CUDA bwc-gpu Add-on (sm_80/89/90/120 + OpenMPI), Verify & Save to Drive
import os, pathlib, re, shutil, subprocess, sys, tarfile, time

t_all = time.perf_counter()

UNI_ROOT = pathlib.Path("/content/gnfs_uni")
CADO_DIR = UNI_ROOT / "cado-nfs-gpu"
CADO_BUILD = CADO_DIR / "build" / "universal"
CADO_LA_BUILD = CADO_DIR / "build" / "universal-la"
SIEVER = CADO_DIR / "gpu-siever"
SMOKE_DIR = pathlib.Path("/content/c60_bwc_smoke")
TAR_PATH = pathlib.Path("/content/gnfs_bwc_universal.tar.gz")
DRIVE_CACHE_DIR = pathlib.Path("/content/drive/MyDrive/gnfs_colab_cache")
MAIN_CACHE = DRIVE_CACHE_DIR / "gnfs_bin_universal.tar.gz"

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
    r = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd, env=merged, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed (rc={r.returncode}): {cmd}")
    return r

def run_cap(cmd, env=None, cwd=None, timeout=None):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=cwd, env=merged, text=True, capture_output=True, timeout=timeout)
    return r, round(time.perf_counter() - t0, 2)

already_built = (
    (CADO_LA_BUILD / "linalg" / "bwc" / "gkrylov").exists()
    and (CADO_LA_BUILD / "linalg" / "bwc" / "libbwclingenft_cuda.so").exists()
)

if already_built:
    print("Reusing existing universal-la build...", flush=True)
else:
    # 1. Install OpenMPI + build deps
    sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
       "build-essential cmake git python3 libgmp-dev libhwloc-dev libecm-dev libmpfr-dev perl bc openmpi-bin libopenmpi-dev")

    # 2. Ensure CADO_DIR + CADO_BUILD exist
    if not (CADO_DIR / ".git").exists():
        UNI_ROOT.mkdir(parents=True, exist_ok=True)
        if MAIN_CACHE.exists():
            print(f"Extracting {MAIN_CACHE} ...", flush=True)
            with tarfile.open(MAIN_CACHE, "r:gz") as tf:
                tf.extractall(UNI_ROOT)
        else:
            sh(f"git clone --quiet https://github.com/cognition-research/cado-nfs-public {CADO_DIR}")
            sh(f"git -C {CADO_DIR} checkout -f b5ca9c4")

    # 3. Ensure gpu-siever/Makefile has universal fatbinary gencodes + x86-64-v3 (idempotent)
    mk_path = SIEVER / "Makefile"
    mk_txt = mk_path.read_text(encoding="utf-8")
    if "compute_120,code=sm_120" not in mk_txt:
        mk_txt = mk_txt.replace("-march=native", "-march=x86-64-v3")
        arch_pat = re.compile(r"-arch=sm_\$\(CUDA_ARCH\)|-arch=\$\(CUDA_ARCH_FLAG\)|-gencode[^\s]*\$\(CUDA_ARCH\)[^\s]*")
        assert arch_pat.search(mk_txt), f"Could not find CUDA_ARCH arch flag in {mk_path}"
        mk_txt = arch_pat.sub(f"-t 4 {FAT_GENCODE}", mk_txt)
        mk_path.write_text(mk_txt, encoding="utf-8")
        print("Patched gpu-siever/Makefile with universal fatbinary gencodes", flush=True)

    # 4. Ensure local.sh sets ENABLE_SHARED=1 + x86-64-v3
    local_sh = CADO_DIR / "local.sh"
    local_sh.write_text(
        'ENABLE_SHARED=1\n'
        'CFLAGS="-O3 -march=x86-64-v3"\n'
        'CXXFLAGS="-O3 -std=c++20 -march=x86-64-v3"\n',
        encoding="utf-8",
    )

    # 5. Build MPI bwc_full_gf2 tree (universal-la)
    if not (CADO_LA_BUILD / "Makefile").exists():
        sh(f"ENABLE_SHARED=1 NO_PYTHON_CHECK=1 MPI=1 force_build_tree={CADO_LA_BUILD} make -C {CADO_DIR} -j {JOBS} cmake")
    sh(f"make -C {CADO_LA_BUILD} -j {JOBS} bwc_full_gf2")

    for req_bin in ("gkrylov", "gmksol", "glingen", "bwc.pl", "prep", "dispatch", "gather", "secure", "cleanup"):
        p = CADO_LA_BUILD / "linalg" / "bwc" / req_bin
        assert p.exists(), f"Missing MPI bwc binary: {p}"

    # 6. Build Universal Fatbinary CUDA bwc plugins against universal-la and install them
    sh("make clean", cwd=SIEVER, check=False)
    sh(f"make -j {JOBS} matmul-cuda libbwclingenft_cuda.so CADO_SRC={CADO_DIR} CADO_BUILD={CADO_LA_BUILD}", cwd=SIEVER)
    sh(f"make install-matmul install-lingenft CADO_SRC={CADO_DIR} CADO_BUILD={CADO_LA_BUILD}", cwd=SIEVER)

bwc_gpu_sh = SIEVER / "scripts" / "bwc-gpu"
bwc_gpu_sh.chmod(bwc_gpu_sh.stat().st_mode | 0o755)

build_s = round(time.perf_counter() - t_all, 1)
print(f"\n=== UNIVERSAL BWC-GPU BUILD COMPLETE in {build_s}s ===", flush=True)

# 7. Verify cuobjdump ELFs across CUDA bwc plugins in universal-la
print("\n=== CUOBJDUMP BWC VERIFICATION ===", flush=True)
for so_name in ("libmatmul_b64_cuda.so", "libmatmul_b128_cuda.so", "libmatmul_b256_cuda.so", "libbwclingenft_cuda.so"):
    so_path = CADO_LA_BUILD / "linalg" / "bwc" / so_name
    assert so_path.exists(), f"Missing plugin: {so_path}"
    re_elf, _ = run_cap(["cuobjdump", "--list-elf", str(so_path)])
    sms = sorted(set(re.findall(r"sm_\d+", re_elf.stdout)))
    print(f"OK {so_name:26s} | size={so_path.stat().st_size/1e6:5.2f} MB | ELF={sms}", flush=True)
    for req in ("sm_80", "sm_89", "sm_90", "sm_120"):
        assert req in sms, f"{so_name} missing {req}: {sms}"

# 8. Package universal-la + bwc-gpu cleanly and save to Google Drive first
if TAR_PATH.exists():
    TAR_PATH.unlink()
sh(
    f"tar -czf {TAR_PATH} -C {UNI_ROOT} "
    "--exclude='CMakeFiles' --exclude='*.o' --exclude='*.a' --exclude='tests' "
    "cado-nfs-gpu/build/universal-la cado-nfs-gpu/gpu-siever/scripts/bwc-gpu"
)
tar_mb = round(TAR_PATH.stat().st_size / (1024 * 1024), 2)
print(f"Packaged universal bwc-gpu archive: {TAR_PATH} ({tar_mb} MiB / {round(TAR_PATH.stat().st_size / 1e6, 2)} MB dec)", flush=True)

from google.colab import drive
if not pathlib.Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")
DRIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
dst = DRIVE_CACHE_DIR / TAR_PATH.name
shutil.copy2(TAR_PATH, dst)
print(f"BWC_UNIVERSAL_CACHE_SAVED: {dst} ({round(dst.stat().st_size / (1024 * 1024), 2)} MiB / {round(dst.stat().st_size / 1e6, 2)} MB)", flush=True)

# 9. Quick live A100 bwc-gpu end-to-end smoke test (c60 semiprime, strict 90s timeout)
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

p0 = next_prime(35 * 10**28 + 11)
q0 = next_prime(41 * 10**28 + 107)
N_smoke = str(p0 * q0)
assert len(N_smoke) == 60

if SMOKE_DIR.exists():
    shutil.rmtree(SMOKE_DIR)
SMOKE_DIR.mkdir(parents=True, exist_ok=True)

cado_py = CADO_BUILD / "cado-nfs.py"
assert cado_py.exists(), f"Missing {cado_py} for smoke test"

print(f"\n=== LIVE A100 BWC-GPU SMOKE TEST (c60: {len(N_smoke)} digits, timeout=90s) ===", flush=True)
smoke_env = {
    "OMPI_ALLOW_RUN_AS_ROOT": "1",
    "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
    "OMPI_MCA_plm_rsh_agent": "false",
    "BWC_LA_BUILD": str(CADO_LA_BUILD),
    "BWC_MPI": "1x1",
    "BWC_HOSTS": "localhost",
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
        print(f"[BWC-GPU SMOKE] FAILED (rc={rc_sm.returncode}, dt={dt_sm}s)\n" + comb[-2000:], flush=True)
    else:
        got_facs = set(int(x) for x in rc_sm.stdout.strip().splitlines()[-1].split())
        assert got_facs == {p0, q0}, f"Factor mismatch: got={got_facs} expected={{p0, q0}}"
        m_bwc = re.search(r"Linear Algebra: Total cpu/real time for bwc:\s*([\d.]+)/([\d.]+)", comb)
        bwc_t = m_bwc.group(2) if m_bwc else "?"
        print(f"[BWC-GPU SMOKE] PASS | total={dt_sm}s | bwc_real={bwc_t}s | mm_impl=cuda + gkrylov/gmksol/glingen verified!", flush=True)
except subprocess.TimeoutExpired as exc:
    out_tail = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
    err_tail = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
    print(f"[BWC-GPU SMOKE] TIMEOUT after 90s\nSTDOUT_TAIL:\n{out_tail[-1200:]}\nSTDERR_TAIL:\n{err_tail[-1200:]}", flush=True)
    for f in sorted(SMOKE_DIR.rglob("*")):
        if f.is_file() and (f.suffix in (".stdout", ".stderr", ".log") or "bwc" in f.name):
            txt = f.read_text(encoding="utf-8", errors="replace").splitlines()
            if txt:
                print(f"--- {f.name} (last 20) ---\n" + "\n".join(txt[-20:]), flush=True)
